"""Synthetic single-channel sleep EEG for offline development and tests.

The generator is *not* physiologically faithful; it reproduces the coarse
spectral signatures each AASM stage is scored on, so that the whole pipeline
(data -> model -> API -> UI) can run without downloading Sleep-EDF:

* Wake - posterior alpha (8-12 Hz), beta, eye blinks, muscle noise
* N1   - theta (4-7 Hz), attenuated alpha, vertex sharp waves
* N2   - theta background + sleep spindles (11-15 Hz) + K-complexes
* N3   - high-amplitude slow waves (0.5-2 Hz)
* REM  - low-amplitude mixed theta, saw-tooth waves, rapid eye movements

Stage boundaries are blended so transitions are not trivially separable, and
per-subject gain / frequency jitter forces models to generalise across people.
Metrics on synthetic data say nothing about real-world performance.
"""

from __future__ import annotations

import numpy as np

from somnus.constants import EPOCH_SAMPLES, N1, N2, N3, REM, SFREQ, WAKE
from somnus.data.edf import Recording

_T = np.arange(EPOCH_SAMPLES) / SFREQ


def _pink_noise(rng: np.random.Generator, n: int) -> np.ndarray:
    white = rng.standard_normal(n)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, d=1 / SFREQ)
    freqs[0] = freqs[1]
    spec /= np.sqrt(freqs)
    pink = np.fft.irfft(spec, n)
    return pink / (pink.std() + 1e-9)


def _osc(rng: np.random.Generator, f_lo: float, f_hi: float, amp: float) -> np.ndarray:
    """Narrow-band oscillation with slowly drifting frequency and amplitude."""
    f = rng.uniform(f_lo, f_hi) + 0.3 * np.sin(2 * np.pi * rng.uniform(0.02, 0.1) * _T)
    phase = 2 * np.pi * np.cumsum(f) / SFREQ + rng.uniform(0, 2 * np.pi)
    env = 1 + 0.4 * np.sin(2 * np.pi * rng.uniform(0.05, 0.3) * _T + rng.uniform(0, 6))
    return amp * env * np.sin(phase)


def _burst(
    rng: np.random.Generator, freq: float, dur: float, amp: float, center: float | None = None
) -> np.ndarray:
    c = rng.uniform(dur, 30 - dur) if center is None else center
    env = np.exp(-0.5 * ((_T - c) / (dur / 4)) ** 2)
    return amp * env * np.sin(2 * np.pi * freq * _T + rng.uniform(0, 2 * np.pi))


def _k_complex(rng: np.random.Generator, amp: float) -> np.ndarray:
    c = rng.uniform(2, 28)
    neg = -amp * np.exp(-0.5 * ((_T - c) / 0.15) ** 2)
    pos = 0.6 * amp * np.exp(-0.5 * ((_T - c - 0.45) / 0.25) ** 2)
    return neg + pos


def _eye_events(rng: np.random.Generator, n: int, amp: float, width: float) -> np.ndarray:
    out = np.zeros(EPOCH_SAMPLES)
    for _ in range(n):
        c = rng.uniform(0.5, 29.5)
        out += rng.choice([-1, 1]) * amp * np.exp(-0.5 * ((_T - c) / width) ** 2)
    return out


def synth_epoch(stage: int, rng: np.random.Generator, gain: float, alpha_f: float) -> np.ndarray:
    """Generate one 30 s epoch (uV) for ``stage``."""
    x = 6.0 * _pink_noise(rng, EPOCH_SAMPLES)
    if stage == WAKE:
        x += _osc(rng, alpha_f - 1, alpha_f + 1, rng.uniform(2, 22))  # eyes open: weak alpha
        x += _osc(rng, 18, 28, 5)
        x += rng.uniform(2, 9) * rng.standard_normal(EPOCH_SAMPLES)  # EMG contamination
        x += _eye_events(rng, rng.poisson(3), rng.uniform(60, 120), 0.12)
    elif stage == N1:
        x += _osc(rng, 4, 7, rng.uniform(8, 16))
        x += _osc(rng, alpha_f - 1, alpha_f + 1, rng.uniform(1, 12))
        x += 3 * rng.standard_normal(EPOCH_SAMPLES)
        for _ in range(rng.poisson(1)):
            x += _burst(rng, 3.0, 0.6, rng.uniform(25, 45))  # vertex sharp wave
        x += _eye_events(rng, rng.poisson(1), 40, 0.6)  # slow eye movements
    elif stage == N2:
        x += _osc(rng, 4, 7, rng.uniform(10, 18))
        x += _osc(rng, 1, 2.5, rng.uniform(5, 15))
        for _ in range(rng.poisson(2.0)):
            x += _burst(rng, rng.uniform(12, 14.5), rng.uniform(0.6, 1.6), rng.uniform(12, 25))
        for _ in range(rng.poisson(0.7)):
            x += _k_complex(rng, rng.uniform(60, 110))
    elif stage == N3:
        x += _osc(rng, 0.6, 1.8, rng.uniform(45, 90))
        x += _osc(rng, 1.5, 3, rng.uniform(15, 30))
        x += _osc(rng, 4, 7, 6)
        for _ in range(rng.poisson(0.5)):
            x += _burst(rng, rng.uniform(12, 14), 1.0, 10)
    elif stage == REM:
        x += _osc(rng, 4.5, 7.5, rng.uniform(7, 14))
        x += _osc(rng, alpha_f - 2, alpha_f, rng.uniform(1, 5))
        for _ in range(rng.poisson(1.5)):
            x += _burst(rng, rng.uniform(2, 3), 1.2, rng.uniform(15, 30))  # saw-tooth
        x += _eye_events(rng, rng.poisson(2), rng.uniform(30, 90), 0.08)  # phasic REMs
    else:  # pragma: no cover - guarded by callers
        raise ValueError(f"unknown stage {stage}")
    return (gain * x).astype(np.float32)


AMBIGUOUS_FRAC = 0.25
CONFUSERS: dict[int, tuple[int, ...]] = {
    WAKE: (N1, REM),
    N1: (WAKE, REM, N2),
    N2: (N1, N3),
    N3: (N2,),
    REM: (N1, WAKE),
}


def synth_hypnogram(rng: np.random.Generator, hours: float = 8.0) -> np.ndarray:
    """Cycle-structured hypnogram: ~90 min NREM/REM cycles, N3 early, REM late."""
    total = int(hours * 120)
    y: list[int] = [WAKE] * int(rng.integers(20, 60))
    cycle = 0
    while len(y) < total - 20:
        frac = cycle / 4
        segs: list[tuple[int, int]] = [
            (N1, int(rng.integers(2, 14))),
            (N2, int(rng.integers(20, 50))),
            (N3, int(max(0, rng.normal(50 * (1 - frac), 12)))),
            (N2, int(rng.integers(10, 30))),
            (REM, int(max(6, rng.normal(14 + 30 * frac, 8)))),
        ]
        for stage, dur in segs:
            y.extend([stage] * int(dur))
            if rng.random() < 0.25:  # brief arousal
                y.extend([WAKE] * int(rng.integers(1, 5)))
                y.extend([N1] * int(rng.integers(1, 4)))
        cycle += 1
    y = y[: total - 10]
    y.extend([WAKE] * int(rng.integers(10, 40)))
    arr = np.asarray(y, dtype=np.int64)
    # sprinkle isolated N1 transitions, as human scorers do
    flips = rng.random(arr.size) < 0.02
    arr[flips & (arr != N3)] = N1
    return arr


def synth_recording(subject: int, night: int = 1, hours: float = 8.0, seed: int = 0) -> Recording:
    rng = np.random.default_rng([seed, subject, night])
    y = synth_hypnogram(rng, hours)
    gain = rng.uniform(0.7, 1.3)
    alpha_f = rng.uniform(9.0, 11.0)
    x = np.stack([synth_epoch(int(s), rng, gain, alpha_f) for s in y])
    # Ambiguous epochs: mix in a physiologically plausible "confuser" stage, the
    # way real N1 sits between Wake/REM/N2 and N2 grades into N3.
    for i in np.flatnonzero(rng.random(y.size) < AMBIGUOUS_FRAC).tolist():
        other = int(rng.choice(CONFUSERS[int(y[i])]))
        w = rng.uniform(0.3, 0.9)  # w > 0.5: signal looks like the confuser
        x[i] = (1 - w) * x[i] + w * synth_epoch(other, rng, gain, alpha_f)
    # Blend epochs at stage changes so transitions are ambiguous.
    change = np.flatnonzero(np.diff(y) != 0) + 1
    for i in change.tolist():
        w = rng.uniform(0.25, 0.5)
        x[i] = (1 - w) * x[i] + w * x[i - 1]
    record_id = f"SYN{subject:03d}N{night}"
    return Recording(
        x=x,
        y=y,
        record_id=record_id,
        subject_id=f"syn{subject:03d}",
        meta={"source": "synthetic", "seed": seed},
    )


def synth_dataset(
    n_subjects: int = 12, nights: int = 1, hours: float = 8.0, seed: int = 0
) -> list[Recording]:
    return [
        synth_recording(s, n, hours, seed) for s in range(n_subjects) for n in range(1, nights + 1)
    ]
