"""Shared constants: stage vocabulary, sampling, annotation mapping."""

from __future__ import annotations

STAGES: tuple[str, ...] = ("Wake", "N1", "N2", "N3", "REM")
N_CLASSES = len(STAGES)
STAGE_TO_ID: dict[str, int] = {s: i for i, s in enumerate(STAGES)}

WAKE, N1, N2, N3, REM = range(N_CLASSES)
UNSCORED = -1  # label for unscored / movement epochs (ignored in loss + metrics)

SFREQ = 100  # Hz, Sleep-EDF Fpz-Cz native rate
EPOCH_SEC = 30
EPOCH_SAMPLES = SFREQ * EPOCH_SEC

DEFAULT_CHANNEL = "EEG Fpz-Cz"

# Sleep-EDF (R&K) hypnogram annotations -> AASM 5-class. S3 + S4 merge into N3.
ANNOTATION_MAP: dict[str, int] = {
    "Sleep stage W": WAKE,
    "Sleep stage 1": N1,
    "Sleep stage 2": N2,
    "Sleep stage 3": N3,
    "Sleep stage 4": N3,
    "Sleep stage R": REM,
    "Sleep stage ?": UNSCORED,
    "Movement time": UNSCORED,
}

# Canonical frequency bands (Hz) used by the band-power baseline.
BANDS: dict[str, tuple[float, float]] = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 12.0),
    "sigma": (12.0, 16.0),
    "beta": (16.0, 30.0),
}
