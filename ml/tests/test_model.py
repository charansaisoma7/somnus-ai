from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from somnus.constants import EPOCH_SAMPLES
from somnus.inference import (
    aggregate,
    make_windows,
    normalize_recording,
    predict_night,
    window_starts,
)

torch = pytest.importorskip("torch")

from somnus.models.seqnet import SomnusNet, count_parameters  # noqa: E402
from somnus.train import Night, class_weights, epoch_windows  # noqa: E402


@pytest.mark.parametrize("sequence", ["lstm", "transformer"])
@pytest.mark.parametrize("seq_len", [1, 5])
def test_forward_shape(sequence: str, seq_len: int) -> None:
    torch.manual_seed(0)
    m = SomnusNet(seq_len=seq_len, sequence=sequence).eval()
    out = m(torch.randn(3, seq_len, EPOCH_SAMPLES))
    assert out.shape == (3, seq_len, 5)
    assert torch.isfinite(out).all()


def test_parameter_budget() -> None:
    assert count_parameters(SomnusNet(seq_len=15)) < 1_000_000


def test_loss_ignores_unscored() -> None:
    logits = torch.randn(4, 5, requires_grad=True)
    y = torch.tensor([0, -1, 2, -1])
    loss = torch.nn.CrossEntropyLoss(ignore_index=-1)(logits, y)
    ref = torch.nn.CrossEntropyLoss()(logits[[0, 2]], y[[0, 2]])
    assert torch.allclose(loss, ref)


def test_class_weights_upweight_rare_class() -> None:
    w = class_weights(np.array([1000, 100, 3000, 800, 1200]), "balanced")
    assert int(w.argmax()) == 1
    assert w.mean().item() == pytest.approx(1.0)


def test_window_starts_cover_every_epoch() -> None:
    for n, length, stride in [(10, 3, 1), (100, 15, 7), (16, 15, 7), (5, 9, 4)]:
        starts = window_starts(n, length, stride)
        covered = np.zeros(max(n, length), bool)
        for s in starts:
            covered[s : s + length] = True
        assert covered[:n].all()
        assert starts.max() + length >= n


def test_aggregate_averages_overlaps() -> None:
    probs = np.zeros((2, 3, 2), np.float32)
    probs[0, :, 0] = 1.0  # window 0 says class 0
    probs[1, :, 1] = 1.0  # window 1 says class 1
    out = aggregate(probs, np.array([0, 2]), n=5)
    np.testing.assert_allclose(out[2], [0.5, 0.5])
    np.testing.assert_allclose(out[0], [1, 0])
    np.testing.assert_allclose(out[4], [0, 1])


def test_short_recording_is_padded() -> None:
    x = np.random.default_rng(0).standard_normal((3, EPOCH_SAMPLES)).astype(np.float32)
    win, _starts = make_windows(x, 5, 2)
    assert win.shape == (1, 5, EPOCH_SAMPLES)

    def run(b: np.ndarray) -> np.ndarray:
        return np.zeros((b.shape[0], b.shape[1], 5), np.float32)

    p = predict_night(x, run, 5)
    assert p.shape == (3, 5)
    np.testing.assert_allclose(p.sum(1), 1, rtol=1e-5)


def test_normalize_recording_is_gain_invariant() -> None:
    x = np.random.default_rng(1).standard_normal((20, EPOCH_SAMPLES)).astype(np.float32)
    np.testing.assert_allclose(normalize_recording(x), normalize_recording(5 * x), atol=1e-4)


def test_epoch_windows_see_each_epoch_about_once() -> None:
    from somnus.data.synthetic import synth_recording

    nights = [Night(synth_recording(i, hours=0.5)) for i in range(2)]
    wins = epoch_windows(nights, 9, np.random.default_rng(0))
    total = sum(n.n for n in nights)
    assert total - 2 * 9 <= len(wins) * 9 <= total + 2 * 9


def test_onnx_export_parity(tmp_path: Path) -> None:
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    from somnus.export import export_onnx, export_torchscript, verify

    torch.manual_seed(0)
    m = SomnusNet(seq_len=3).eval()
    export_onnx(m, tmp_path / "m.onnx", 3)
    export_torchscript(m, tmp_path / "m.pt", 3)
    checks = verify(m, tmp_path / "m.onnx", tmp_path / "m.pt", 3)
    assert checks["max_abs_diff_onnx"] < 1e-3
    assert checks["max_abs_diff_torchscript"] < 1e-3


def test_window_count_never_exceeds_scheduler_bound() -> None:
    # Regression: OneCycleLR total_steps must cover the extra window a random phase adds.
    from somnus.data.synthetic import synth_recording

    nights = [Night(synth_recording(i, hours=0.3)) for i in range(3)]
    for length in (1, 3, 5, 9, 15):
        bound = sum(n.n // length + 1 for n in nights)
        for seed in range(20):
            assert len(epoch_windows(nights, length, np.random.default_rng(seed))) <= bound
