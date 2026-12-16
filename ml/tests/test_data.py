from __future__ import annotations

from pathlib import Path

import mne
import numpy as np
import pytest

from somnus.constants import EPOCH_SAMPLES, N1, N2, N3, REM, UNSCORED, WAKE
from somnus.data.dataset import load_recording, save_recording, split_by_subject
from somnus.data.edf import (
    EDFError,
    epoch_signal,
    labels_from_annotations,
    load_edf_epochs,
    pick_channel,
    trim_wake,
)
from somnus.data.synthetic import synth_dataset, synth_hypnogram, synth_recording


def test_epoch_signal_drops_partial_epoch() -> None:
    x = np.arange(EPOCH_SAMPLES * 3 + 123, dtype=float)
    ep = epoch_signal(x)
    assert ep.shape == (3, EPOCH_SAMPLES)
    assert ep.dtype == np.float32
    np.testing.assert_array_equal(ep[1, :3], [3000, 3001, 3002])


def test_epoch_signal_too_short() -> None:
    with pytest.raises(EDFError):
        epoch_signal(np.zeros(100))


def test_annotation_mapping_merges_s3_s4_and_marks_unscored() -> None:
    ann = mne.Annotations(
        onset=[0, 60, 90, 120, 150, 180, 240],
        duration=[60, 30, 30, 30, 30, 60, 30],
        description=[
            "Sleep stage W",
            "Sleep stage 1",
            "Sleep stage 2",
            "Sleep stage 3",
            "Sleep stage 4",
            "Sleep stage R",
            "Movement time",
        ],
    )
    y = labels_from_annotations(ann, n_epochs=10)
    assert y.tolist() == [WAKE, WAKE, N1, N2, N3, N3, REM, REM, UNSCORED, UNSCORED]


def test_trim_wake_keeps_margin() -> None:
    y = np.array([WAKE] * 100 + [N2] * 10 + [WAKE] * 100)
    x = np.zeros((y.size, 4), dtype=np.float32)
    xt, yt, off = trim_wake(x, y, margin_epochs=5)
    assert off == 95
    assert yt.size == 5 + 10 + 5
    assert xt.shape[0] == yt.size


def test_synthetic_recording_is_deterministic_and_valid() -> None:
    a = synth_recording(3, hours=1.0, seed=7)
    b = synth_recording(3, hours=1.0, seed=7)
    np.testing.assert_array_equal(a.x, b.x)
    assert a.x.shape == (a.y.shape[0], EPOCH_SAMPLES)  # type: ignore[union-attr]
    assert set(np.unique(a.y)) <= {0, 1, 2, 3, 4}


def test_synthetic_hypnogram_has_all_stages() -> None:
    y = synth_hypnogram(np.random.default_rng(0), hours=8)
    assert set(np.unique(y)) == {0, 1, 2, 3, 4}
    assert 850 < y.size < 1000


def test_npz_roundtrip(tmp_path: Path) -> None:
    rec = synth_recording(1, hours=0.5)
    path = save_recording(rec, tmp_path)
    back = load_recording(path)
    np.testing.assert_allclose(back.x, rec.x)
    np.testing.assert_array_equal(back.y, rec.y)  # type: ignore[arg-type]
    assert back.subject_id == rec.subject_id
    assert back.meta["source"] == "synthetic"


def test_split_is_by_subject_and_disjoint() -> None:
    recs = synth_dataset(n_subjects=10, nights=2, hours=0.2)
    split = split_by_subject([r.subject_id for r in recs], seed=1)
    split.assert_disjoint()
    assert len(split.train) + len(split.val) + len(split.test) == 10
    # Both nights of every subject land in exactly one split.
    for r in recs:
        hits = [r.subject_id in s for s in (split.train, split.val, split.test)]
        assert sum(hits) == 1


def test_split_is_seeded() -> None:
    ids = [f"s{i}" for i in range(20)]
    assert split_by_subject(ids, seed=3) == split_by_subject(ids, seed=3)
    assert split_by_subject(ids, seed=3) != split_by_subject(ids, seed=4)


def _write_edf(path: Path, ch: str, sfreq: float, seconds: int) -> None:
    pytest.importorskip("edfio")
    rng = np.random.default_rng(0)
    info = mne.create_info([ch, "EMG submental"], sfreq, ch_types=["eeg", "emg"])
    data = rng.standard_normal((2, int(sfreq * seconds))) * 20e-6
    raw = mne.io.RawArray(data, info, verbose="ERROR")
    mne.export.export_raw(str(path), raw, fmt="edf", overwrite=True, verbose="ERROR")


def test_load_edf_epochs_resamples_and_picks_alias(tmp_path: Path) -> None:
    p = tmp_path / "night.edf"
    _write_edf(p, "Fpz-Cz", 200.0, 95)
    x, ch, sf = load_edf_epochs(p)
    assert ch == "Fpz-Cz"
    assert sf == 200.0
    assert x.shape == (3, EPOCH_SAMPLES)
    assert 1 < float(np.std(x)) < 100  # microvolts, not volts


def test_pick_channel_falls_back_to_eeg(tmp_path: Path) -> None:
    p = tmp_path / "other.edf"
    _write_edf(p, "EEG C3-A2", 100.0, 60)
    raw = mne.io.read_raw_edf(str(p), verbose="ERROR")
    assert pick_channel(raw) == "EEG C3-A2"


def test_invalid_edf_raises(tmp_path: Path) -> None:
    p = tmp_path / "bad.edf"
    p.write_bytes(b"not an edf file at all" * 20)
    with pytest.raises(EDFError):
        load_edf_epochs(p)
