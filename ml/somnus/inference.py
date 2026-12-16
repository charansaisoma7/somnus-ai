"""Framework-free inference helpers shared by training eval and the ONNX API.

A night of ``n`` epochs is covered by overlapping windows of ``L`` epochs; the
model emits per-epoch probabilities for every window and the probabilities of
all windows covering an epoch are averaged.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from somnus.constants import N_CLASSES


def normalize_recording(x: np.ndarray, max_samples: int = 2_000_000) -> np.ndarray:
    """Robust per-recording standardisation: (x - median) / (IQR / 1.349).

    Removes between-subject / between-device gain differences while keeping
    the *relative* amplitude differences between stages (e.g. N3 slow waves).
    """
    flat = x.reshape(-1)
    if flat.size > max_samples:  # deterministic subsample for speed
        flat = flat[:: flat.size // max_samples + 1]
    med = float(np.median(flat))
    q75, q25 = np.percentile(flat, [75, 25])
    scale = float(q75 - q25) / 1.349
    scale = scale if scale > 1e-6 else 1.0
    return ((x - med) / scale).astype(np.float32)


def window_starts(n: int, length: int, stride: int) -> np.ndarray:
    """Start indices of windows of ``length`` covering ``range(n)`` (last one end-aligned)."""
    if n <= length:
        return np.zeros(1, dtype=np.int64)
    starts = list(range(0, n - length + 1, max(1, stride)))
    if starts[-1] != n - length:
        starts.append(n - length)
    return np.asarray(starts, dtype=np.int64)


def make_windows(x: np.ndarray, length: int, stride: int) -> tuple[np.ndarray, np.ndarray]:
    """(n, S) epochs -> (W, length, S) windows; short recordings are edge-padded."""
    n = x.shape[0]
    if n < length:
        x = np.concatenate([x, np.repeat(x[-1:], length - n, axis=0)])
    starts = window_starts(n, length, stride)
    idx = starts[:, None] + np.arange(length)[None, :]
    return x[idx], starts


def aggregate(probs: np.ndarray, starts: np.ndarray, n: int) -> np.ndarray:
    """Average (W, L, C) window probabilities back onto (n, C) epochs."""
    _w, length, c = probs.shape
    acc = np.zeros((max(n, starts.max() + length), c), dtype=np.float64)
    cnt = np.zeros(acc.shape[0], dtype=np.float64)
    for s, p in zip(starts.tolist(), probs, strict=True):
        acc[s : s + length] += p
        cnt[s : s + length] += 1
    out = acc[:n] / np.maximum(cnt[:n, None], 1)
    return out.astype(np.float32)


def softmax(z: np.ndarray, axis: int = -1) -> np.ndarray:
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def predict_night(
    x: np.ndarray,
    run_logits: Callable[[np.ndarray], np.ndarray],
    length: int,
    stride: int | None = None,
    batch_size: int = 32,
    progress: Callable[[float], None] | None = None,
) -> np.ndarray:
    """Per-epoch class probabilities (n, 5) for a normalised night ``x`` (n, 3000).

    ``run_logits`` maps a float32 batch (B, L, 3000) to logits (B, L, 5); it can be
    a torch model wrapper or an onnxruntime session wrapper.
    """
    stride = stride or max(1, length // 2)
    windows, starts = make_windows(x, length, stride)
    outs = []
    for i in range(0, len(windows), batch_size):
        outs.append(softmax(run_logits(np.ascontiguousarray(windows[i : i + batch_size]))))
        if progress is not None:
            progress(min(1.0, (i + batch_size) / len(windows)))
    probs = np.concatenate(outs, axis=0)
    assert probs.shape[-1] == N_CLASSES
    return aggregate(probs, starts, x.shape[0])
