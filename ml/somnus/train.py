"""Train SomnusNet (CNN epoch encoder + BiLSTM/Transformer over L epochs).

    python -m somnus.train --config ml/configs/seq_model.yaml [model.seq_len=9 ...]

Model selection uses validation macro-F1 (subject-disjoint val set); the test
set is touched once, after training, with the selected checkpoint.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from somnus.config import REPO_ROOT, load_config, resolve_data_dir, seed_everything
from somnus.constants import N_CLASSES
from somnus.data.dataset import class_counts, load_dir, select, split_by_subject
from somnus.data.edf import Recording
from somnus.eval.metrics import evaluate, format_summary
from somnus.inference import normalize_recording, predict_night
from somnus.models.seqnet import SomnusNet, count_parameters

log = logging.getLogger("somnus.train")


class Night:
    """A normalised night held in memory as tensors."""

    def __init__(self, rec: Recording):
        assert rec.y is not None
        self.record_id = rec.record_id
        self.x = torch.from_numpy(normalize_recording(rec.x))
        self.y = torch.from_numpy(rec.y.astype(np.int64))

    @property
    def n(self) -> int:
        return int(self.x.shape[0])


def epoch_windows(
    nights: Sequence[Night], length: int, rng: np.random.Generator
) -> list[tuple[int, int]]:
    """Non-overlapping windows with a random phase per night, shuffled.

    Every 30 s epoch is seen about once per training epoch regardless of L,
    so runs with different context lengths get the same amount of data.
    """
    out: list[tuple[int, int]] = []
    for i, night in enumerate(nights):
        if night.n < length:
            continue
        phase = int(rng.integers(0, length))
        starts = list(range(phase, night.n - length + 1, length))
        if phase > 0:
            starts.insert(0, 0)
        out.extend((i, s) for s in starts)
    rng.shuffle(out)
    return out


def class_weights(counts: np.ndarray, mode: str) -> torch.Tensor:
    counts = np.maximum(counts.astype(np.float64), 1)
    if mode == "balanced":
        w = counts.sum() / (len(counts) * counts)
    elif mode == "sqrt":
        w = np.sqrt(counts.sum() / (len(counts) * counts))
    else:
        w = np.ones_like(counts)
    return torch.tensor(w / w.mean(), dtype=torch.float32)


def augment(x: torch.Tensor, gen: torch.Generator, cfg: dict[str, Any]) -> torch.Tensor:
    """Per-window random gain + additive noise (cheap, label-preserving)."""
    if not cfg.get("enabled", True):
        return x
    b = x.shape[0]
    lo, hi = cfg.get("scale", [0.8, 1.2])
    gain = lo + (hi - lo) * torch.rand(b, 1, 1, generator=gen)
    noise = cfg.get("noise_std", 0.05) * torch.randn(x.shape, generator=gen)
    return x * gain + noise


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def cpu_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}


@torch.no_grad()
def predict(model: nn.Module, night: Night, length: int, batch_size: int = 64) -> np.ndarray:
    model.eval()

    device = next(model.parameters()).device

    def run(batch: np.ndarray) -> np.ndarray:
        return model(torch.from_numpy(batch).to(device)).cpu().numpy()

    return predict_night(
        night.x.numpy(), run, length, stride=max(1, length // 2), batch_size=batch_size
    )


def evaluate_nights(
    model: nn.Module, nights: Sequence[Night], length: int
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    preds, trues, probs = [], [], {}
    for n in nights:
        p = predict(model, n, length)
        probs[n.record_id] = p
        preds.append(p.argmax(1))
        trues.append(n.y.numpy())
    return evaluate(np.concatenate(trues), np.concatenate(preds)), probs


def run(cfg: dict[str, Any], run_name: str | None = None) -> dict[str, Any]:
    seed = int(cfg.get("seed", 42))
    seed_everything(seed)
    torch.set_num_threads(int(cfg.get("threads", 0)) or torch.get_num_threads())
    tcfg = cfg["train"]
    length = int(cfg["model"]["seq_len"])
    run_name = run_name or f"{cfg['model'].get('sequence', 'lstm')}_L{length}"
    out_dir = REPO_ROOT / cfg.get("output", {}).get("checkpoints_dir", "ml/checkpoints") / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    data_dir, source = resolve_data_dir(cfg)
    recs = load_dir(data_dir, cfg.get("data", {}).get("max_subjects"))
    sp = cfg.get("split", {})
    split = split_by_subject(
        [r.subject_id for r in recs], sp.get("val_frac", 0.15), sp.get("test_frac", 0.2), seed
    )
    train_n = [Night(r) for r in select(recs, split.train)]
    val_n = [Night(r) for r in select(recs, split.val)]
    test_n = [Night(r) for r in select(recs, split.test)]
    counts = class_counts(select(recs, split.train), N_CLASSES)
    weights = class_weights(counts, tcfg.get("class_weight", "balanced"))
    log.info(
        "%s | data=%s train/val/test nights=%d/%d/%d | class w=%s",
        run_name,
        source,
        len(train_n),
        len(val_n),
        len(test_n),
        np.round(weights.numpy(), 2).tolist(),
    )

    device = resolve_device(str(cfg.get("device", "auto")))
    model = SomnusNet.from_config(cfg).to(device)
    log.info("device: %s", device)
    log.info("parameters: %s", f"{count_parameters(model):,}")
    criterion = nn.CrossEntropyLoss(
        weight=weights.to(device),
        ignore_index=-1,
        label_smoothing=float(tcfg.get("label_smoothing", 0.0)),
    )
    opt = torch.optim.AdamW(
        model.parameters(), lr=float(tcfg["lr"]), weight_decay=float(tcfg.get("weight_decay", 1e-3))
    )
    max_epochs = int(tcfg["epochs"])
    epochs_per_batch = int(tcfg.get("epochs_per_batch", 256))
    batch = max(1, math.ceil(epochs_per_batch / length))
    rng = np.random.default_rng(seed)
    gen = torch.Generator().manual_seed(seed)
    # Upper bound: the random phase can add one extra window per night.
    max_windows = sum(n.n // length + 1 for n in train_n)
    steps_per_epoch = math.ceil(max_windows / batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=float(tcfg["lr"]),
        total_steps=max_epochs * steps_per_epoch + 10,
        pct_start=0.15,
    )

    best_f1, best_epoch, bad, history = -1.0, -1, 0, []
    patience = int(tcfg.get("patience", 5))
    min_epochs = int(tcfg.get("min_epochs", 0))
    t_start = time.time()
    for ep in range(1, max_epochs + 1):
        model.train()
        t0 = time.time()
        wins = epoch_windows(train_n, length, rng)
        tot_loss, n_batches = 0.0, 0
        for i in range(0, len(wins), batch):
            chunk = wins[i : i + batch]
            xb = torch.stack([train_n[j].x[s : s + length] for j, s in chunk])
            yb = torch.stack([train_n[j].y[s : s + length] for j, s in chunk])
            xb = augment(xb, gen, tcfg.get("augment", {})).to(device)
            yb = yb.to(device)
            logits = model(xb)
            loss = criterion(logits.reshape(-1, N_CLASSES), yb.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), float(tcfg.get("grad_clip", 1.0)))
            opt.step()
            if sched.last_epoch < sched.total_steps - 1:
                sched.step()
            tot_loss += loss.item()
            n_batches += 1
        val_m, _ = evaluate_nights(model, val_n, length)
        history.append(
            {
                "epoch": ep,
                "loss": tot_loss / max(n_batches, 1),
                "val_macro_f1": val_m["macro_f1"],
                "val_kappa": val_m["kappa"],
                "seconds": round(time.time() - t0, 1),
            }
        )
        log.info(
            "%s ep %02d loss %.4f val macroF1 %.4f kappa %.4f (%.0fs)",
            run_name,
            ep,
            history[-1]["loss"],
            val_m["macro_f1"],
            val_m["kappa"],
            time.time() - t0,
        )
        if val_m["macro_f1"] > best_f1:
            best_f1, best_epoch, bad = val_m["macro_f1"], ep, 0
            torch.save(
                {"state_dict": cpu_state(model), "config": cfg, "epoch": ep}, out_dir / "best.pt"
            )
        else:
            bad += 1
            # Don't stop while the one-cycle LR is still high: early epochs are noisy.
            if bad >= patience and ep >= min_epochs:
                log.info("early stopping at epoch %d (best %d)", ep, best_epoch)
                break

    ckpt = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    val_m, _ = evaluate_nights(model, val_n, length)
    test_m, test_probs = evaluate_nights(model, test_n, length)
    log.info(format_summary(f"{run_name} TEST", test_m))
    result = {
        **test_m,
        "model": f"SomnusNet ({cfg['model'].get('sequence', 'lstm')}, L={length})",
        "run": run_name,
        "seq_len": length,
        "data_source": source,
        "val_macro_f1": val_m["macro_f1"],
        "val_kappa": val_m["kappa"],
        "best_epoch": best_epoch,
        "epochs_trained": len(history),
        "train_seconds": round(time.time() - t_start, 1),
        "n_parameters": count_parameters(model),
        "n_subjects": {"train": len(split.train), "val": len(split.val), "test": len(split.test)},
        "n_recordings": {"train": len(train_n), "val": len(val_n), "test": len(test_n)},
        "seed": seed,
        "history": history,
    }
    (out_dir / "result.json").write_text(json.dumps(result, indent=2))
    arrays: dict[str, Any] = dict(test_probs)
    arrays.update({f"{n.record_id}__y": n.y.numpy() for n in test_n})
    np.savez_compressed(out_dir / "test_predictions.npz", **arrays)
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=REPO_ROOT / "ml" / "configs" / "seq_model.yaml")
    p.add_argument("--name", default=None)
    p.add_argument("--no-report", action="store_true", help="don't write reports/metrics.json")
    p.add_argument("overrides", nargs="*")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config, args.overrides)
    result = run(cfg, args.name)
    if not args.no_report:
        from somnus.eval.metrics import update_metrics_json
        from somnus.eval.plots import plot_confusion

        reports = REPO_ROOT / cfg.get("output", {}).get("reports_dir", "reports")
        reports.mkdir(parents=True, exist_ok=True)
        slim = {k: v for k, v in result.items() if k != "history"}
        update_metrics_json(reports / "metrics.json", f"somnusnet_{result['run']}", slim)
        plot_confusion(
            np.array(result["confusion_matrix"]),
            f"{result['model']} - {result['data_source']} test",
            reports / f"confusion_{result['run']}.png",
        )


if __name__ == "__main__":
    main()
