"""EDF loading and 30-second epoching.

This module only depends on numpy / scipy / mne so it can be shared by the
training pipeline and by the (torch-free) inference API.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import mne
import numpy as np
from scipy import signal

from somnus.constants import (
    ANNOTATION_MAP,
    DEFAULT_CHANNEL,
    EPOCH_SAMPLES,
    EPOCH_SEC,
    SFREQ,
    UNSCORED,
    WAKE,
)

log = logging.getLogger(__name__)

# Alternative spellings seen in exported EDFs from other systems.
CHANNEL_ALIASES: tuple[str, ...] = (
    "EEG Fpz-Cz",
    "Fpz-Cz",
    "FPZ-CZ",
    "EEG FPZ-CZ",
    "Fpz",
    "EEG Fpz",
)


class EDFError(ValueError):
    """Raised when an EDF file cannot be turned into scorable epochs."""


@dataclass
class Recording:
    """One night of single-channel EEG cut into 30 s epochs.

    x: (n_epochs, EPOCH_SAMPLES) float32, microvolts.
    y: (n_epochs,) int64 stage ids, UNSCORED (-1) where not scored; None if unlabeled.
    """

    x: np.ndarray
    y: np.ndarray | None
    record_id: str
    subject_id: str
    sfreq: int = SFREQ
    channel: str = DEFAULT_CHANNEL
    meta: dict[str, object] = field(default_factory=dict)

    @property
    def n_epochs(self) -> int:
        return int(self.x.shape[0])


def pick_channel(raw: mne.io.BaseRaw, preferred: str = DEFAULT_CHANNEL) -> str:
    """Return the best matching EEG channel name in ``raw``."""
    names = raw.ch_names
    if preferred in names:
        return preferred
    lower = {n.lower().replace(" ", ""): n for n in names}
    for alias in (preferred, *CHANNEL_ALIASES):
        key = alias.lower().replace(" ", "")
        if key in lower:
            return lower[key]
    eeg = [n for n in names if "eeg" in n.lower()]
    if eeg:
        log.warning("channel %s not found, falling back to %s", preferred, eeg[0])
        return eeg[0]
    raise EDFError(f"No EEG channel found. Available channels: {names}")


def preprocess_signal(
    data: np.ndarray,
    sfreq: float,
    target_sfreq: int = SFREQ,
    band: tuple[float, float] | None = (0.3, 35.0),
) -> np.ndarray:
    """Resample to ``target_sfreq`` and band-pass filter a 1-D signal (in volts or uV)."""
    x = np.asarray(data, dtype=np.float64)
    if abs(sfreq - target_sfreq) > 1e-6:
        x = mne.filter.resample(x, up=float(target_sfreq), down=float(sfreq), verbose="ERROR")
    if band is not None:
        sos = signal.butter(4, band, btype="bandpass", fs=target_sfreq, output="sos")
        x = signal.sosfiltfilt(sos, x)
    return x


def epoch_signal(x: np.ndarray, samples_per_epoch: int = EPOCH_SAMPLES) -> np.ndarray:
    """Cut a 1-D signal into non-overlapping epochs, discarding the trailing partial epoch."""
    n = x.shape[0] // samples_per_epoch
    if n == 0:
        raise EDFError("Recording is shorter than a single 30 s epoch.")
    return x[: n * samples_per_epoch].reshape(n, samples_per_epoch).astype(np.float32)


def labels_from_annotations(
    annotations: mne.Annotations, n_epochs: int, epoch_sec: float = EPOCH_SEC
) -> np.ndarray:
    """Map Sleep-EDF hypnogram annotations to one label per epoch (UNSCORED by default)."""
    y = np.full(n_epochs, UNSCORED, dtype=np.int64)
    for onset, duration, desc in zip(
        annotations.onset, annotations.duration, annotations.description, strict=True
    ):
        label = ANNOTATION_MAP.get(str(desc))
        if label is None:
            continue
        start = round(onset / epoch_sec)
        stop = min(n_epochs, start + round(duration / epoch_sec))
        if start < n_epochs and stop > start:
            y[start:stop] = label
    return y


def trim_wake(
    x: np.ndarray, y: np.ndarray, margin_epochs: int = 60
) -> tuple[np.ndarray, np.ndarray, int]:
    """Keep only ``margin_epochs`` of wake before sleep onset and after final sleep.

    Sleep-EDF cassette recordings span ~20 h, mostly daytime wake; the standard
    protocol (Supratak et al., 2017) keeps 30 min (60 epochs) on either side.
    Returns the trimmed arrays and the index of the first kept epoch.
    """
    sleep_idx = np.flatnonzero((y != WAKE) & (y != UNSCORED))
    if sleep_idx.size == 0:
        return x, y, 0
    start = max(0, int(sleep_idx[0]) - margin_epochs)
    stop = min(len(y), int(sleep_idx[-1]) + margin_epochs + 1)
    return x[start:stop], y[start:stop], start


def read_raw(path: str | Path) -> mne.io.BaseRaw:
    try:
        return mne.io.read_raw_edf(str(path), preload=False, verbose="ERROR")
    except Exception as exc:  # mne raises a zoo of exception types for bad files
        raise EDFError(f"Could not parse EDF file: {exc}") from exc


def load_edf_epochs(
    psg_path: str | Path,
    channel: str = DEFAULT_CHANNEL,
    band: tuple[float, float] | None = (0.3, 35.0),
) -> tuple[np.ndarray, str, float]:
    """Unlabeled path used by the API: EDF -> (n_epochs, 3000) uV epochs."""
    raw = read_raw(psg_path)
    ch = pick_channel(raw, channel)
    raw.pick([ch])
    data = raw.get_data(units="uV")[0]
    x = preprocess_signal(data, raw.info["sfreq"], band=band)
    return epoch_signal(x), ch, float(raw.info["sfreq"])


def load_sleep_edf_recording(
    psg_path: str | Path,
    hyp_path: str | Path,
    channel: str = DEFAULT_CHANNEL,
    band: tuple[float, float] | None = (0.3, 35.0),
    trim_margin_epochs: int | None = 60,
) -> Recording:
    """Load a Sleep-EDF PSG + hypnogram pair into a labeled :class:`Recording`."""
    psg_path, hyp_path = Path(psg_path), Path(hyp_path)
    raw = read_raw(psg_path)
    ch = pick_channel(raw, channel)
    raw.pick([ch])
    annotations = mne.read_annotations(str(hyp_path))
    raw.set_annotations(annotations, emit_warning=False)

    data = raw.get_data(units="uV")[0]
    x = epoch_signal(preprocess_signal(data, raw.info["sfreq"], band=band))
    y = labels_from_annotations(raw.annotations, x.shape[0])
    offset = 0
    if trim_margin_epochs is not None:
        x, y, offset = trim_wake(x, y, trim_margin_epochs)

    name = psg_path.name  # e.g. SC4001E0-PSG.edf
    record_id = name.split("-")[0]
    subject_id = record_id[3:5] if record_id.startswith("SC4") else record_id
    return Recording(
        x=x,
        y=y,
        record_id=record_id,
        subject_id=subject_id,
        channel=ch,
        meta={"source": "sleep-edf", "epoch_offset": offset, "psg": name},
    )
