from __future__ import annotations

import numpy as np
import pytest

from somnus.constants import EPOCH_SAMPLES, N3, SFREQ, WAKE
from somnus.data.synthetic import synth_epoch
from somnus.eval.metrics import cohen_kappa, confusion_matrix, evaluate
from somnus.features.bandpower import add_context, epoch_features, feature_names


def _sine(f: float, amp: float = 20.0) -> np.ndarray:
    t = np.arange(EPOCH_SAMPLES) / SFREQ
    return amp * np.sin(2 * np.pi * f * t)


def test_feature_shape_matches_names() -> None:
    x = np.stack([_sine(10), _sine(2)])
    f = epoch_features(x)
    assert f.shape == (2, len(feature_names()))
    assert np.isfinite(f).all()


def test_band_power_picks_dominant_band() -> None:
    names = feature_names()
    f = epoch_features(np.stack([_sine(10), _sine(2), _sine(14)]))
    rel = {b: names.index(f"relpow_{b}") for b in ("delta", "alpha", "sigma")}
    assert f[0, rel["alpha"]] > 0.9
    assert f[1, rel["delta"]] > 0.9
    assert f[2, rel["sigma"]] > 0.9
    assert f[0, names.index("peak_freq")] == pytest.approx(10, abs=0.5)


def test_synthetic_stages_are_spectrally_distinct() -> None:
    rng = np.random.default_rng(0)
    names = feature_names()
    wake = epoch_features(np.stack([synth_epoch(WAKE, rng, 1.0, 10.0) for _ in range(20)]))
    n3 = epoch_features(np.stack([synth_epoch(N3, rng, 1.0, 10.0) for _ in range(20)]))
    i = names.index("relpow_delta")
    assert n3[:, i].mean() > wake[:, i].mean() + 0.2


def test_add_context_edge_padding() -> None:
    f = np.arange(6, dtype=np.float32).reshape(3, 2)
    c = add_context(f, 1)
    assert c.shape == (3, 6)
    np.testing.assert_array_equal(c[0], [0, 1, 0, 1, 2, 3])
    np.testing.assert_array_equal(c[2], [2, 3, 4, 5, 4, 5])


def test_metrics_perfect_and_ignore_unscored() -> None:
    y = np.array([0, 1, 2, 3, 4, -1])
    m = evaluate(y, np.array([0, 1, 2, 3, 4, 2]))
    assert m["accuracy"] == 1.0
    assert m["macro_f1"] == 1.0
    assert m["kappa"] == pytest.approx(1.0)
    assert m["n_epochs"] == 5


def test_metrics_match_sklearn() -> None:
    sk = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    yt = rng.integers(0, 5, 500)
    yp = np.where(rng.random(500) < 0.7, yt, rng.integers(0, 5, 500))
    m = evaluate(yt, yp)
    assert m["kappa"] == pytest.approx(sk.cohen_kappa_score(yt, yp))
    assert m["macro_f1"] == pytest.approx(sk.f1_score(yt, yp, average="macro"))
    np.testing.assert_array_equal(confusion_matrix(yt, yp), sk.confusion_matrix(yt, yp))


def test_kappa_chance_is_zero() -> None:
    cm = np.full((5, 5), 10)
    assert cohen_kappa(cm) == pytest.approx(0.0)
