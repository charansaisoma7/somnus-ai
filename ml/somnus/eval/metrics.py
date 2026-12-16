"""Sleep-staging metrics: macro-F1, Cohen's kappa, per-class F1, confusion matrix."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from somnus.constants import N_CLASSES, STAGES


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n: int = N_CLASSES) -> np.ndarray:
    cm = np.zeros((n, n), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def cohen_kappa(cm: np.ndarray) -> float:
    total = cm.sum()
    if total == 0:
        return 0.0
    po = np.trace(cm) / total
    pe = (cm.sum(0) * cm.sum(1)).sum() / total**2
    return float((po - pe) / (1 - pe)) if pe < 1 else 0.0


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Compute the full metric bundle. Epochs with y_true < 0 (unscored) are ignored."""
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    keep = y_true >= 0
    y_true, y_pred = y_true[keep], y_pred[keep]
    cm = confusion_matrix(y_true, y_pred)
    tp = np.diag(cm).astype(float)
    precision = np.divide(tp, cm.sum(0), out=np.zeros_like(tp), where=cm.sum(0) > 0)
    recall = np.divide(tp, cm.sum(1), out=np.zeros_like(tp), where=cm.sum(1) > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    present = cm.sum(1) > 0
    return {
        "n_epochs": int(cm.sum()),
        "accuracy": float(tp.sum()) / max(int(cm.sum()), 1),
        "macro_f1": float(f1[present].mean()) if present.any() else 0.0,
        "kappa": cohen_kappa(cm),
        "per_class": {
            s: {
                "f1": float(f1[i]),
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "support": int(cm[i].sum()),
            }
            for i, s in enumerate(STAGES)
        },
        "confusion_matrix": cm.tolist(),
        "labels": list(STAGES),
    }


def update_metrics_json(path: str | Path, key: str, payload: dict[str, Any]) -> None:
    """Merge ``payload`` under ``key`` into the shared reports/metrics.json file."""
    p = Path(path)
    data: dict[str, Any] = json.loads(p.read_text()) if p.exists() else {}
    data[key] = payload
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2))


def format_summary(name: str, m: dict[str, Any]) -> str:
    per = "  ".join(f"{s}={m['per_class'][s]['f1']:.3f}" for s in STAGES)
    return (
        f"{name}: acc={m['accuracy']:.3f} macroF1={m['macro_f1']:.3f} "
        f"kappa={m['kappa']:.3f} | F1 {per}"
    )
