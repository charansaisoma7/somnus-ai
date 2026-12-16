"""Context-length ablation: train SomnusNet for each L and compare.

    python -m somnus.ablation --config ml/configs/seq_model.yaml

The *selected* model is the run with the best **validation** macro-F1; test
scores for every L are reported for the ablation table only.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from somnus.config import REPO_ROOT, load_config
from somnus.eval.metrics import update_metrics_json
from somnus.eval.plots import plot_bar, plot_confusion, plot_hypnogram
from somnus.train import run

log = logging.getLogger("somnus.ablation")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=REPO_ROOT / "ml" / "configs" / "seq_model.yaml")
    p.add_argument("--seq-lens", type=int, nargs="+", default=None)
    p.add_argument("--resume", action="store_true", help="reuse finished runs")
    p.add_argument("overrides", nargs="*")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    base = load_config(args.config, args.overrides)
    seq_lens = args.seq_lens or base.get("ablation", {}).get("seq_lens", [1, 3, 5, 9, 15])
    reports = REPO_ROOT / base.get("output", {}).get("reports_dir", "reports")
    ckpts = REPO_ROOT / base.get("output", {}).get("checkpoints_dir", "ml/checkpoints")
    reports.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    for length in seq_lens:
        cfg = copy.deepcopy(base)
        cfg["model"]["seq_len"] = int(length)
        prev = ckpts / f"{cfg['model'].get('sequence', 'lstm')}_L{length}" / "result.json"
        if args.resume and prev.exists():
            log.info("resume: reusing %s", prev)
            results.append(json.loads(prev.read_text()))
            continue
        results.append(run(cfg))

    rows = [
        {
            "seq_len": r["seq_len"],
            "val_macro_f1": r["val_macro_f1"],
            "test_macro_f1": r["macro_f1"],
            "test_kappa": r["kappa"],
            "test_accuracy": r["accuracy"],
            "test_f1_n1": r["per_class"]["N1"]["f1"],
            "best_epoch": r["best_epoch"],
            "train_seconds": r["train_seconds"],
            "run": r["run"],
        }
        for r in results
    ]
    best = max(results, key=lambda r: r["val_macro_f1"])
    summary = {
        "data_source": best["data_source"],
        "selected_by": "val_macro_f1",
        "selected_seq_len": best["seq_len"],
        "rows": rows,
    }
    (reports / "ablation.json").write_text(json.dumps(summary, indent=2))
    update_metrics_json(reports / "metrics.json", "ablation_context_length", summary)
    update_metrics_json(
        reports / "metrics.json", "somnusnet", {k: v for k, v in best.items() if k != "history"}
    )

    xs = [r["seq_len"] for r in rows]
    plot_bar(
        xs,
        {
            "test macro-F1": [r["test_macro_f1"] for r in rows],
            "test kappa": [r["test_kappa"] for r in rows],
            "val macro-F1": [r["val_macro_f1"] for r in rows],
            "test F1 (N1)": [r["test_f1_n1"] for r in rows],
        },
        f"Context length ablation ({best['data_source']})",
        "L (epochs of context)",
        reports / "ablation_context_length.png",
    )
    plot_confusion(
        np.array(best["confusion_matrix"]),
        f"SomnusNet L={best['seq_len']} - {best['data_source']} test",
        reports / "confusion_somnusnet.png",
    )

    best_dir = ckpts / best["run"]
    shutil.copy(best_dir / "best.pt", ckpts / "best.pt")
    (ckpts / "best.json").write_text(
        json.dumps({"run": best["run"], "seq_len": best["seq_len"]}, indent=2)
    )
    with np.load(best_dir / "test_predictions.npz") as z:
        rid = sorted(k for k in z.files if not k.endswith("__y"))[0]
        plot_hypnogram(
            z[f"{rid}__y"],
            z[rid].argmax(1),
            f"{rid}: expert vs SomnusNet (held-out subject)",
            reports / "hypnogram_example.png",
        )
    for r in rows:
        log.info(
            "L=%-2d val F1 %.3f | test F1 %.3f kappa %.3f acc %.3f N1 %.3f",
            r["seq_len"],
            r["val_macro_f1"],
            r["test_macro_f1"],
            r["test_kappa"],
            r["test_accuracy"],
            r["test_f1_n1"],
        )
    log.info("selected L=%d (%s)", best["seq_len"], best["run"])


if __name__ == "__main__":
    main()
