"""Hand-crafted spectral + time-domain features for the classical baseline."""

from __future__ import annotations

import numpy as np
from scipy import signal, stats

from somnus.constants import BANDS, SFREQ

BAND_NAMES = tuple(BANDS)
_EPS = 1e-12


def feature_names() -> list[str]:
    names = [f"logpow_{b}" for b in BAND_NAMES]
    names += [f"relpow_{b}" for b in BAND_NAMES]
    names += [
        "log_total_power",
        "log_theta_alpha",
        "log_delta_beta",
        "log_slow_fast",
        "sef95",
        "peak_freq",
        "hjorth_activity",
        "hjorth_mobility",
        "hjorth_complexity",
        "zero_cross_rate",
        "kurtosis",
        "skewness",
        "log_line_length",
    ]
    return names


def epoch_features(x: np.ndarray, sfreq: int = SFREQ) -> np.ndarray:
    """Features for epochs ``x`` of shape (n_epochs, n_samples) -> (n_epochs, n_features)."""
    x = np.asarray(x, dtype=np.float64)
    freqs, psd = signal.welch(x, fs=sfreq, nperseg=2 * sfreq, noverlap=sfreq, axis=-1)
    df = freqs[1] - freqs[0]
    in_range = (freqs >= 0.5) & (freqs <= 30.0)
    total = psd[:, in_range].sum(axis=1) * df + _EPS

    band_pow = {}
    for name, (lo, hi) in BANDS.items():
        m = (freqs >= lo) & (freqs < hi)
        band_pow[name] = psd[:, m].sum(axis=1) * df + _EPS

    cols: list[np.ndarray] = [np.log(band_pow[b]) for b in BAND_NAMES]
    cols += [band_pow[b] / total for b in BAND_NAMES]
    cols.append(np.log(total))
    cols.append(np.log(band_pow["theta"] / band_pow["alpha"]))
    cols.append(np.log(band_pow["delta"] / band_pow["beta"]))
    cols.append(
        np.log((band_pow["delta"] + band_pow["theta"]) / (band_pow["alpha"] + band_pow["beta"]))
    )
    psd_r = psd[:, in_range]
    cum = np.cumsum(psd_r, axis=1)
    sef_idx = (cum >= 0.95 * cum[:, -1:]).argmax(axis=1)
    cols.append(freqs[in_range][sef_idx])
    cols.append(freqs[in_range][psd_r.argmax(axis=1)])

    d1 = np.diff(x, axis=1)
    d2 = np.diff(d1, axis=1)
    var0, var1, var2 = x.var(axis=1) + _EPS, d1.var(axis=1) + _EPS, d2.var(axis=1) + _EPS
    mobility = np.sqrt(var1 / var0)
    complexity = np.sqrt(var2 / var1) / mobility
    cols += [np.log(var0), mobility, complexity]
    centered = x - x.mean(axis=1, keepdims=True)
    cols.append((np.diff(np.sign(centered), axis=1) != 0).mean(axis=1))
    cols.append(stats.kurtosis(x, axis=1))
    cols.append(stats.skew(x, axis=1))
    cols.append(np.log(np.abs(d1).sum(axis=1) + _EPS))
    return np.stack(cols, axis=1).astype(np.float32)


def normalize_per_recording(f: np.ndarray) -> np.ndarray:
    """Robust z-score within one night; removes between-subject gain differences."""
    med = np.median(f, axis=0, keepdims=True)
    iqr = np.subtract(*np.percentile(f, [75, 25], axis=0, keepdims=True))
    return ((f - med) / (iqr + 1e-6)).astype(np.float32)


def add_context(f: np.ndarray, context: int) -> np.ndarray:
    """Concatenate features of the ``context`` epochs on each side (edge-padded)."""
    if context <= 0:
        return f
    padded = np.pad(f, ((context, context), (0, 0)), mode="edge")
    n = f.shape[0]
    blocks = [padded[k : k + n] for k in range(2 * context + 1)]
    return np.concatenate(blocks, axis=1)


def recording_features(x: np.ndarray, context: int = 2, normalize: bool = True) -> np.ndarray:
    f = epoch_features(x)
    if normalize:
        f = normalize_per_recording(f)
    return add_context(f, context)
