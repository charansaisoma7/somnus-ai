"""Export the static data the frontend renders without the API.

* ``frontend/public/data/stage-eeg.json``: one real 30 s Fpz-Cz epoch per
  stage, taken from the bundled demo night (held-out subject, expert labels),
  plus that night's expert hypnogram. Used by the landing-page hero.
* ``frontend/src/generated/model-summary.json``: test metrics, confusion
  matrix, baselines and ablation from ``reports/metrics.json`` and
  ``ml/models/model.json``. Used by the Model pages, so the site can only show
  numbers that came out of an actual run.

    python scripts/export_frontend_assets.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import welch

from somnus.constants import STAGES
from somnus.data.edf import load_edf_epochs

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "backend" / "app" / "demo"
OUT_SFREQ = 50

# Band whose relative power best shows each stage's textbook signature.
SIGNATURE: dict[str, tuple[float, float, str]] = {
    "Wake": (8.0, 12.0, "Alpha rhythm, 8-12 Hz, as the eyes close"),
    "N1": (4.0, 7.0, "Alpha fades into slower theta waves"),
    "N2": (11.0, 16.0, "Sleep spindles and K-complexes"),
    "N3": (0.5, 2.0, "Large, slow delta waves"),
    "REM": (2.0, 6.0, "Low-voltage mixed waves, like light sleep"),
}


def _run_centres(y: np.ndarray, stage: int, min_run: int = 5) -> list[int]:
    """Centre epochs of runs of at least ``min_run`` epochs of ``stage``."""
    out, i = [], 0
    while i < y.size:
        if y[i] != stage:
            i += 1
            continue
        j = i
        while j < y.size and y[j] == stage:
            j += 1
        if j - i >= min_run:
            out.extend(range(i + 2, j - 2))
        i = j
    return out


def stage_examples(x: np.ndarray, y: np.ndarray) -> list[dict[str, Any]]:
    examples = []
    for k, name in enumerate(STAGES):
        lo, hi, caption = SIGNATURE[name]
        candidates = _run_centres(y, k)
        f, p = welch(x[candidates], fs=100, nperseg=400, axis=-1)
        total = p[:, (f >= 0.5) & (f <= 30)].sum(axis=1)
        rel = p[:, (f >= lo) & (f <= hi)].sum(axis=1) / total
        amp = np.ptp(x[candidates], axis=1)
        # Strongest signature among epochs without large artefacts.
        ok = amp < np.percentile(amp, 90)
        best = candidates[int(np.argmax(np.where(ok, rel, -1)))]
        sig = x[best].reshape(-1, 100 // OUT_SFREQ).mean(axis=1)
        examples.append(
            {
                "stage": name,
                "epoch": best,
                "caption": caption,
                "band_hz": [lo, hi],
                "samples": [round(float(v), 1) for v in sig],
            }
        )
    return examples


def model_summary() -> dict[str, Any]:
    metrics = json.loads((ROOT / "reports" / "metrics.json").read_text())
    model = json.loads((ROOT / "ml" / "models" / "model.json").read_text())
    sel = metrics["somnusnet"]

    def brief(m: dict[str, Any]) -> dict[str, Any]:
        return {
            "name": m["model"],
            "accuracy": m["accuracy"],
            "macro_f1": m["macro_f1"],
            "kappa": m["kappa"],
            "per_class_f1": {s: m["per_class"][s]["f1"] for s in STAGES},
        }

    return {
        "stages": STAGES,
        "model": {
            "name": model["name"],
            "version": model["version"],
            "architecture": model["architecture"],
            "n_parameters": model["n_parameters"],
            "seq_len": model["seq_len"],
            "sfreq": model["sfreq"],
            "channel": model["channel"],
            "bandpass_hz": model["bandpass_hz"],
            "export_checks": model["export_checks"],
        },
        "data": {
            "source": sel["data_source"],
            "n_subjects": sel["n_subjects"],
            "n_recordings": sel["n_recordings"],
            "test_epochs": sel["n_epochs"],
        },
        "selected": {
            **brief(sel),
            "per_class": sel["per_class"],
            "confusion_matrix": sel["confusion_matrix"],
            "val_macro_f1": sel["val_macro_f1"],
            "best_epoch": sel["best_epoch"],
            "train_seconds": sel["train_seconds"],
        },
        "baselines": [brief(metrics[k]) for k in ("baseline_lightgbm", "baseline_logreg")],
        "ablation": metrics["ablation_context_length"],
    }


def main() -> None:
    x, _, _ = load_edf_epochs(DEMO / "demo_night.edf")
    meta = json.loads((DEMO / "demo_night.json").read_text())
    y = np.asarray(meta["expert_hypnogram"])
    stage_eeg = {
        "source": f"Sleep-EDF {meta['record_id']}, Fpz-Cz, held-out subject {meta['subject_id']}",
        "sfreq": OUT_SFREQ,
        "unit": "uV",
        "expert_hypnogram": y.tolist(),
        "examples": stage_examples(x, y),
    }
    pub = ROOT / "frontend" / "public" / "data"
    gen = ROOT / "frontend" / "src" / "generated"
    pub.mkdir(parents=True, exist_ok=True)
    gen.mkdir(parents=True, exist_ok=True)
    (pub / "stage-eeg.json").write_text(json.dumps(stage_eeg, separators=(",", ":")))
    (gen / "model-summary.json").write_text(json.dumps(model_summary(), indent=1))
    for e in stage_eeg["examples"]:
        s = np.asarray(e["samples"])
        print(f"{e['stage']:5s} epoch {e['epoch']:4d}  range {s.min():7.1f}..{s.max():6.1f} uV")


if __name__ == "__main__":
    main()
