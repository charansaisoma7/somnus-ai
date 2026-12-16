"""Classical baseline: band-power features + LightGBM / logistic regression.

python -m somnus.baseline --config ml/configs/baseline.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from somnus.config import REPO_ROOT, load_config, resolve_data_dir, seed_everything
from somnus.constants import N_CLASSES
from somnus.data.dataset import class_counts, load_dir, select, split_by_subject
from somnus.data.edf import Recording
from somnus.eval.metrics import evaluate, format_summary, update_metrics_json
from somnus.eval.plots import plot_confusion
from somnus.features.bandpower import recording_features

log = logging.getLogger("somnus.baseline")


def build_xy(recs: Sequence[Recording], context: int) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for r in recs:
        assert r.y is not None
        f = recording_features(r.x, context=context)
        keep = r.y >= 0
        xs.append(f[keep])
        ys.append(r.y[keep])
    return np.concatenate(xs), np.concatenate(ys)


def make_model(name: str, params: dict[str, Any], seed: int) -> Any:
    if name == "lightgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            objective="multiclass",
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
            **params,
        )
    if name == "logreg":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed, **params),
        )
    raise ValueError(f"unknown baseline model {name!r}")


def run(cfg: dict[str, Any]) -> dict[str, Any]:
    seed = int(cfg.get("seed", 42))
    seed_everything(seed)
    data_dir, source = resolve_data_dir(cfg)
    recs = load_dir(data_dir, cfg.get("data", {}).get("max_subjects"))
    sp_cfg = cfg.get("split", {})
    split = split_by_subject(
        [r.subject_id for r in recs],
        val_frac=sp_cfg.get("val_frac", 0.15),
        test_frac=sp_cfg.get("test_frac", 0.2),
        seed=seed,
    )
    bcfg = cfg["baseline"]
    context = int(bcfg.get("context", 2))
    # The baseline has no early stopping, so train on train+val and report test.
    train_recs = select(recs, split.train + split.val)
    test_recs = select(recs, split.test)
    t0 = time.time()
    Xtr, ytr = build_xy(train_recs, context)
    Xte, yte = build_xy(test_recs, context)
    log.info("features: train %s test %s (%.1fs)", Xtr.shape, Xte.shape, time.time() - t0)

    reports = REPO_ROOT / cfg.get("output", {}).get("reports_dir", "reports")
    reports.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    for name in bcfg.get("models", ["lightgbm", "logreg"]):
        t0 = time.time()
        model = make_model(name, dict(bcfg.get(name, {}) or {}), seed)
        model.fit(Xtr, ytr)
        pred = model.predict(Xte)
        m = evaluate(yte, pred)
        m.update(
            {
                "model": f"bandpower+{name}",
                "context_epochs_each_side": context,
                "data_source": source,
                "n_subjects": {"train": len(split.train) + len(split.val), "test": len(split.test)},
                "n_recordings": {"train": len(train_recs), "test": len(test_recs)},
                "train_class_counts": class_counts(train_recs, N_CLASSES).tolist(),
                "fit_seconds": round(time.time() - t0, 1),
                "seed": seed,
            }
        )
        log.info(format_summary(name, m))
        plot_confusion(
            np.array(m["confusion_matrix"]),
            f"Baseline ({name}) - {source} test set",
            reports / f"confusion_baseline_{name}.png",
        )
        update_metrics_json(reports / "metrics.json", f"baseline_{name}", m)
        results[name] = m
    (reports / "split.json").write_text(json.dumps({"source": source, **split.to_dict()}, indent=2))
    return results


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=REPO_ROOT / "ml" / "configs" / "baseline.yaml")
    p.add_argument("overrides", nargs="*", help="dotted overrides, e.g. data.source=synthetic")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(load_config(args.config, args.overrides))


if __name__ == "__main__":
    main()
