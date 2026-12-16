from __future__ import annotations

import numpy as np
import pytest

from app.services.analysis import eeg_overview
from app.services.sleep_stats import compute_stats, detect_sleep_window
from somnus.constants import EPOCH_SAMPLES, N1, N2, N3, REM, WAKE


def _probs(hyp: np.ndarray, conf: float = 0.9) -> np.ndarray:
    p = np.full((hyp.size, 5), (1 - conf) / 4, np.float32)
    p[np.arange(hyp.size), hyp] = conf
    return p


def test_standard_night_statistics() -> None:
    # 10 W | 4 N1 | 20 N2 | 10 N3 | 2 W | 6 N2 | 8 REM | 6 W  (66 epochs = 33 min)
    hyp = np.array(
        [WAKE] * 10
        + [N1] * 4
        + [N2] * 20
        + [N3] * 10
        + [WAKE] * 2
        + [N2] * 6
        + [REM] * 8
        + [WAKE] * 6
    )
    s = compute_stats(hyp, _probs(hyp))
    assert s.time_in_bed_min == 33.0
    assert s.total_sleep_time_min == 24.0  # 48 sleep epochs
    assert s.sleep_onset_latency_min == 5.0
    assert s.n2_latency_min == 7.0  # first N2 at epoch 14
    assert s.rem_latency_min == 21.0  # epoch 52 - onset 10
    assert s.waso_min == 1.0
    assert s.awakenings == 1
    assert s.sleep_period_time_min == 25.0
    assert s.sleep_efficiency_pct == pytest.approx(100 * 24 / 33, abs=0.01)
    assert s.stages["N2"].minutes == 13.0
    assert s.stages["Wake"].percent_of_tst is None
    pct = sum(s.stages[k].percent_of_tst or 0 for k in ("N1", "N2", "N3", "REM"))
    assert pct == pytest.approx(100.0)
    assert s.stage_transitions == 7
    assert s.mean_confidence == pytest.approx(0.9, abs=1e-4)
    assert s.low_confidence_epochs == 0


def test_all_wake_night() -> None:
    hyp = np.zeros(20, dtype=int)
    s = compute_stats(hyp, _probs(hyp, conf=0.4))
    assert s.total_sleep_time_min == 0
    assert s.sleep_onset_latency_min is None
    assert s.rem_latency_min is None
    assert s.sleep_efficiency_pct == 0
    assert s.low_confidence_epochs == 20


def test_eeg_overview_envelope() -> None:
    x = np.zeros((2, EPOCH_SAMPLES), np.float32)
    x[1, 10] = 50.0
    x[1, 400] = -20.0
    ov = eeg_overview(x, points=10)
    assert len(ov.min) == len(ov.max) == 20
    assert ov.max[10] == 50.0  # epoch 1, segment 0
    assert ov.min[11] == -20.0  # epoch 1, segment 1


def test_short_recording_uses_whole_night() -> None:
    hyp = np.array([WAKE] * 10 + [N2] * 50 + [WAKE] * 10)
    s = compute_stats(hyp, _probs(hyp))
    assert not s.auto_trimmed
    assert (s.analysis_start_epoch, s.analysis_end_epoch) == (0, 70)


def test_long_ambulatory_recording_is_trimmed_to_main_sleep() -> None:
    # 20 h: 9 h day wake with a short nap, 8 h night sleep, 3 h morning wake
    day = [WAKE] * 400 + [N1] * 6 + [N2] * 10 + [WAKE] * 664
    night = ([N1] * 4 + [N2] * 60 + [N3] * 30 + [REM] * 26) * 8
    hyp = np.array(day + night + [WAKE] * 360)
    s = compute_stats(hyp, _probs(hyp))
    assert s.auto_trimmed
    assert s.analysis_start_epoch == 1080 - 60
    assert s.analysis_end_epoch == 1080 + 960 + 60
    assert s.time_in_bed_min == (960 + 120) * 0.5
    assert s.sleep_onset_latency_min == 30.0
    assert s.sleep_efficiency_pct > 85
    start, end = detect_sleep_window(hyp)
    assert (start, end) == (s.analysis_start_epoch, s.analysis_end_epoch)
