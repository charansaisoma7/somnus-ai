"""Processed-recording storage (one .npz per night) and subject-wise splitting."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from somnus.data.edf import Recording

log = logging.getLogger(__name__)


def save_recording(rec: Recording, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{rec.record_id}.npz"
    y = rec.y if rec.y is not None else np.full(rec.n_epochs, -1, dtype=np.int64)
    np.savez_compressed(
        path,
        x=rec.x.astype(np.float32),
        y=y.astype(np.int8),
        record_id=rec.record_id,
        subject_id=rec.subject_id,
        channel=rec.channel,
        sfreq=rec.sfreq,
        meta=json.dumps(rec.meta, default=str),
    )
    return path


def load_recording(path: str | Path) -> Recording:
    with np.load(path, allow_pickle=False) as z:
        return Recording(
            x=z["x"],
            y=z["y"].astype(np.int64),
            record_id=str(z["record_id"]),
            subject_id=str(z["subject_id"]),
            channel=str(z["channel"]),
            sfreq=int(z["sfreq"]),
            meta=json.loads(str(z["meta"])),
        )


def discover(processed_dir: str | Path) -> list[Path]:
    return sorted(Path(processed_dir).glob("*.npz"))


def load_dir(processed_dir: str | Path, max_subjects: int | None = None) -> list[Recording]:
    paths = discover(processed_dir)
    recs = [load_recording(p) for p in paths]
    if max_subjects is not None:
        keep = sorted({r.subject_id for r in recs})[:max_subjects]
        recs = [r for r in recs if r.subject_id in keep]
    log.info("loaded %d recordings from %s", len(recs), processed_dir)
    return recs


@dataclass(frozen=True)
class SubjectSplit:
    train: tuple[str, ...]
    val: tuple[str, ...]
    test: tuple[str, ...]

    def assert_disjoint(self) -> None:
        a, b, c = set(self.train), set(self.val), set(self.test)
        if a & b or a & c or b & c:
            raise AssertionError("subject leakage between splits")

    def to_dict(self) -> dict[str, list[str]]:
        return {"train": list(self.train), "val": list(self.val), "test": list(self.test)}


def split_by_subject(
    subject_ids: Iterable[str], val_frac: float = 0.15, test_frac: float = 0.2, seed: int = 42
) -> SubjectSplit:
    """Random split at the *subject* level, so both nights of a person stay together."""
    subjects = np.array(sorted(set(subject_ids)))
    if subjects.size < 3:
        raise ValueError("need at least 3 subjects for a train/val/test split")
    rng = np.random.default_rng(seed)
    rng.shuffle(subjects)
    n = subjects.size
    n_test = max(1, round(n * test_frac))
    n_val = max(1, round(n * val_frac))
    split = SubjectSplit(
        test=tuple(sorted(subjects[:n_test])),
        val=tuple(sorted(subjects[n_test : n_test + n_val])),
        train=tuple(sorted(subjects[n_test + n_val :])),
    )
    split.assert_disjoint()
    return split


def select(recs: Sequence[Recording], subjects: Iterable[str]) -> list[Recording]:
    keep = set(subjects)
    return [r for r in recs if r.subject_id in keep]


def class_counts(recs: Sequence[Recording], n_classes: int = 5) -> np.ndarray:
    counts = np.zeros(n_classes, dtype=np.int64)
    for r in recs:
        if r.y is None:
            continue
        y = r.y[r.y >= 0]
        counts += np.bincount(y, minlength=n_classes)[:n_classes]
    return counts
