"""YAML config loading, seeding and data-source resolution."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict[str, Any]:
    """Load YAML and apply ``a.b.c=value`` overrides (values parsed as YAML)."""
    cfg: dict[str, Any] = yaml.safe_load(Path(path).read_text()) or {}
    for item in overrides or []:
        key, _, raw = item.partition("=")
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(raw)
    return cfg


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass


def resolve_data_dir(cfg: dict[str, Any]) -> tuple[Path, str]:
    """Pick processed Sleep-EDF data if present, otherwise the synthetic fallback."""
    data = cfg.get("data", {})
    base = REPO_ROOT / data.get("processed_dir", "data/processed")
    source = data.get("source", "auto")
    if source == "auto":
        source = "sleep-edf" if any((base / "sleep-edf").glob("*.npz")) else "synthetic"
    d = base / source
    if not any(d.glob("*.npz")):
        hint = "--source synthetic" if source == "synthetic" else "--source sleep-edf"
        raise FileNotFoundError(f"No processed data in {d}; run scripts/prepare_data.py {hint}")
    return d, source
