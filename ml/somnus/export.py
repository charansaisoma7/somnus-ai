"""Export a trained SomnusNet checkpoint to ONNX + TorchScript and verify parity.

    python -m somnus.export                     # uses ml/checkpoints/best.pt
    python -m somnus.export --checkpoint path/to/best.pt --out ml/models

Writes ``somnus.onnx``, ``somnus.torchscript.pt`` and ``model.json`` (metadata the
API needs: L, stride, sampling rate, normalisation, stage names, metrics).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from somnus import __version__
from somnus.config import REPO_ROOT
from somnus.constants import DEFAULT_CHANNEL, EPOCH_SAMPLES, EPOCH_SEC, SFREQ, STAGES
from somnus.models.seqnet import SomnusNet, count_parameters

log = logging.getLogger("somnus.export")
ONNX_NAME = "somnus.onnx"
TS_NAME = "somnus.torchscript.pt"


def load_model(checkpoint: Path) -> tuple[SomnusNet, dict[str, Any]]:
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    model = SomnusNet.from_config(cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, cfg


def export_onnx(model: SomnusNet, path: Path, seq_len: int, opset: int = 18) -> None:
    example = torch.randn(2, seq_len, EPOCH_SAMPLES)
    batch = torch.export.Dim("batch", min=1, max=4096)
    torch.onnx.export(
        model,
        (example,),
        str(path),
        input_names=["eeg"],
        output_names=["logits"],
        dynamic_shapes={"x": {0: batch}},
        opset_version=opset,
        dynamo=True,
        external_data=False,
        verbose=False,
    )


def export_torchscript(model: SomnusNet, path: Path, seq_len: int) -> None:
    with torch.no_grad():
        traced = torch.jit.trace(model, torch.randn(2, seq_len, EPOCH_SAMPLES))
    traced.save(str(path))


def verify(model: SomnusNet, onnx_path: Path, ts_path: Path, seq_len: int) -> dict[str, float]:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ts = torch.jit.load(str(ts_path))
    x = torch.randn(7, seq_len, EPOCH_SAMPLES)  # batch size not seen at export time
    with torch.no_grad():
        ref = model(x).numpy()
        ts_out = ts(x).numpy()
    onnx_out = sess.run(["logits"], {"eeg": x.numpy()})[0]
    diff_onnx = float(np.abs(ref - onnx_out).max())
    diff_ts = float(np.abs(ref - ts_out).max())
    if diff_onnx > 1e-3 or diff_ts > 1e-3:
        raise AssertionError(f"export mismatch: onnx {diff_onnx:.2e}, torchscript {diff_ts:.2e}")

    # Latency of a full 8 h night (960 epochs) through ONNX Runtime on CPU.
    from somnus.inference import predict_night

    night = np.random.default_rng(0).standard_normal((960, EPOCH_SAMPLES)).astype(np.float32)

    def run(b: np.ndarray) -> np.ndarray:
        return sess.run(["logits"], {"eeg": b})[0]

    predict_night(night[:64], run, seq_len)  # warm-up
    t0 = time.perf_counter()
    predict_night(night, run, seq_len)
    night_ms = (time.perf_counter() - t0) * 1000
    return {
        "max_abs_diff_onnx": diff_onnx,
        "max_abs_diff_torchscript": diff_ts,
        "onnx_cpu_ms_per_8h_night": round(night_ms, 1),
    }


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, default=REPO_ROOT / "ml" / "checkpoints" / "best.pt")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "ml" / "models")
    p.add_argument("--metrics", type=Path, default=REPO_ROOT / "reports" / "metrics.json")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args.out.mkdir(parents=True, exist_ok=True)
    for stream in (sys.stdout, sys.stderr):  # torch.onnx prints emoji; Windows consoles
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    model, cfg = load_model(args.checkpoint)
    seq_len = int(cfg["model"]["seq_len"])
    onnx_path, ts_path = args.out / ONNX_NAME, args.out / TS_NAME
    export_onnx(model, onnx_path, seq_len)
    export_torchscript(model, ts_path, seq_len)
    checks = verify(model, onnx_path, ts_path, seq_len)
    log.info("parity + latency: %s", checks)

    metrics: dict[str, Any] = {}
    if args.metrics.exists():
        m = json.loads(args.metrics.read_text()).get("somnusnet", {})
        metrics = {
            k: m.get(k)
            for k in ("macro_f1", "kappa", "accuracy", "data_source", "n_subjects", "val_macro_f1")
        }
        metrics["per_class_f1"] = {s: m["per_class"][s]["f1"] for s in STAGES} if m else {}
    meta = {
        "name": "SomnusNet",
        "version": __version__,
        "exported_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "architecture": f"multi-scale CNN epoch encoder + {cfg['model'].get('sequence', 'lstm')}",
        "n_parameters": count_parameters(model),
        "input": {"name": "eeg", "shape": ["batch", seq_len, EPOCH_SAMPLES], "dtype": "float32"},
        "output": {"name": "logits", "shape": ["batch", seq_len, len(STAGES)]},
        "seq_len": seq_len,
        "stride": max(1, seq_len // 2),
        "sfreq": SFREQ,
        "epoch_sec": EPOCH_SEC,
        "channel": DEFAULT_CHANNEL,
        "bandpass_hz": [0.3, 35.0],
        "normalization": "per-recording robust z-score: (x - median) / (IQR / 1.349)",
        "stages": list(STAGES),
        "test_metrics": metrics,
        "export_checks": checks,
        "files": {ONNX_NAME: sha256(onnx_path), TS_NAME: sha256(ts_path)},
        "disclaimer": "Educational project. Not a medical device. Not for clinical use.",
    }
    (args.out / "model.json").write_text(json.dumps(meta, indent=2))
    log.info(
        "exported %s (%.1f MB) and %s", onnx_path.name, onnx_path.stat().st_size / 1e6, ts_path.name
    )


if __name__ == "__main__":
    main()
