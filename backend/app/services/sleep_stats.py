"""Standard sleep-architecture statistics computed from a hypnogram."""

from __future__ import annotations

import numpy as np

from app.schemas import SleepStats, StageStat
from somnus.constants import N2, REM, STAGES, WAKE

EPOCH_MIN = 0.5
AUTO_TRIM_HOURS = 12  # longer recordings (e.g. 20 h ambulatory) get a detected sleep window
MARGIN_EPOCHS = 60  # 30 min of wake kept on each side, as in training


def detect_sleep_window(hyp: np.ndarray, margin: int = MARGIN_EPOCHS) -> tuple[int, int]:
    """Main sleep period: longest run where 30-min smoothed sleep fraction > 0.5, padded.

    Returns ``(start, end)`` epoch indices, end exclusive.
    """
    n = hyp.size
    sleep = (hyp != WAKE).astype(float)
    if sleep.sum() == 0:
        return 0, n
    k = min(60, n)
    smooth = np.convolve(sleep, np.ones(k) / k, mode="same")
    mask = smooth > 0.5
    if not mask.any():
        idx = np.flatnonzero(sleep)
        return max(0, int(idx[0]) - margin), min(n, int(idx[-1]) + margin + 1)
    edges = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    i = int(np.argmax(ends - starts))
    # Smoothing blurs the edges by up to half a window; search that far for sleep.
    lo, hi = max(0, int(starts[i]) - k // 2), min(n, int(ends[i]) + k // 2)
    seg = np.flatnonzero(sleep[lo:hi]) + lo
    return max(0, int(seg[0]) - margin), min(n, int(seg[-1]) + margin + 1)


def _runs(mask: np.ndarray) -> int:
    """Number of contiguous True runs."""
    if mask.size == 0:
        return 0
    return int(mask[0]) + int(np.sum(mask[1:] & ~mask[:-1]))


def compute_stats(hyp: np.ndarray, probs: np.ndarray) -> SleepStats:
    """Statistics over the whole recording, or over the detected main sleep period
    for recordings longer than ``AUTO_TRIM_HOURS``."""
    hyp = np.asarray(hyp, dtype=np.int64)
    start, end = 0, hyp.size
    auto = hyp.size * EPOCH_MIN > AUTO_TRIM_HOURS * 60
    if auto:
        start, end = detect_sleep_window(hyp)
    stats = _window_stats(hyp[start:end], probs[start:end])
    return stats.model_copy(
        update={"analysis_start_epoch": start, "analysis_end_epoch": end, "auto_trimmed": auto}
    )


def _window_stats(hyp: np.ndarray, probs: np.ndarray) -> SleepStats:
    n = hyp.size
    sleep = hyp != WAKE
    sleep_idx = np.flatnonzero(sleep)
    tib = n * EPOCH_MIN
    tst = float(sleep.sum()) * EPOCH_MIN

    if sleep_idx.size:
        onset, last = int(sleep_idx[0]), int(sleep_idx[-1])
        period = hyp[onset : last + 1]
        spt = (last - onset + 1) * EPOCH_MIN
        sol: float | None = onset * EPOCH_MIN
        waso = float(np.sum(period == WAKE)) * EPOCH_MIN
        awakenings = _runs(period == WAKE)
        n2_hits = np.flatnonzero(hyp == N2)
        rem_hits = np.flatnonzero(hyp == REM)
        n2_lat = float(n2_hits[0]) * EPOCH_MIN if n2_hits.size else None
        rem_lat = float(rem_hits[0] - onset) * EPOCH_MIN if rem_hits.size else None
    else:
        spt, sol, waso, awakenings, n2_lat, rem_lat = 0.0, None, 0.0, 0, None, None

    stages: dict[str, StageStat] = {}
    for i, name in enumerate(STAGES):
        cnt = int(np.sum(hyp == i))
        pct = None if i == WAKE else (100 * cnt * EPOCH_MIN / tst if tst > 0 else 0.0)
        stages[name] = StageStat(
            minutes=cnt * EPOCH_MIN,
            percent_of_tst=None if pct is None else round(pct, 2),
            epochs=cnt,
        )

    conf = probs.max(axis=1) if probs.size else np.zeros(0)
    return SleepStats(
        time_in_bed_min=tib,
        total_sleep_time_min=tst,
        sleep_period_time_min=spt,
        sleep_efficiency_pct=round(100 * tst / tib, 2) if tib else 0.0,
        sleep_onset_latency_min=sol,
        n2_latency_min=n2_lat,
        rem_latency_min=rem_lat,
        waso_min=waso,
        awakenings=awakenings,
        stage_transitions=int(np.sum(np.diff(hyp) != 0)) if n > 1 else 0,
        stages=stages,
        mean_confidence=round(float(conf.mean()), 4) if conf.size else 0.0,
        low_confidence_epochs=int(np.sum(conf < 0.5)),
    )
