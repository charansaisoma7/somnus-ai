"""The analysis pipeline: EDF -> epochs -> model -> hypnogram + statistics.

Pure function of its inputs so the in-process executor and the Redis worker
run exactly the same code.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from app.schemas import (
    Agreement,
    AnalysisResult,
    EEGOverview,
    PipelineStep,
    RecordingInfo,
)
from app.services.engine import InferenceEngine
from app.services.sleep_stats import compute_stats
from app.services.storage import ResultStore, now
from somnus.constants import EPOCH_SAMPLES, STAGES
from somnus.data.edf import EDFError, epoch_signal, pick_channel, preprocess_signal, read_raw
from somnus.eval.metrics import evaluate

log = logging.getLogger(__name__)

Reporter = Callable[[PipelineStep, float, str], None]
MAX_HOURS = 48
OVERVIEW_POINTS = 10  # min/max envelope points per 30 s epoch

# Overall-progress range for each step (start, end).
STEP_RANGE: dict[PipelineStep, tuple[float, float]] = {
    PipelineStep.reading: (0.05, 0.2),
    PipelineStep.preprocessing: (0.2, 0.35),
    PipelineStep.inference: (0.35, 0.9),
    PipelineStep.summarizing: (0.9, 0.99),
}


def _report(reporter: Reporter, step: PipelineStep, frac: float, msg: str) -> None:
    lo, hi = STEP_RANGE[step]
    reporter(step, lo + (hi - lo) * max(0.0, min(1.0, frac)), msg)


def eeg_overview(epochs: np.ndarray, points: int = OVERVIEW_POINTS) -> EEGOverview:
    seg = epochs.reshape(epochs.shape[0], points, EPOCH_SAMPLES // points)
    return EEGOverview(
        points_per_epoch=points,
        min=np.round(seg.min(axis=2), 1).ravel().tolist(),
        max=np.round(seg.max(axis=2), 1).ravel().tolist(),
    )


def run_analysis(
    job_id: str,
    edf_path: Path,
    filename: str,
    engine: InferenceEngine,
    store: ResultStore,
    reporter: Reporter,
    expert: list[int] | None = None,
) -> AnalysisResult:
    t0 = time.perf_counter()
    _report(reporter, PipelineStep.reading, 0, "Reading EDF header")
    raw = read_raw(edf_path)
    sfreq = float(raw.info["sfreq"])
    hours = raw.n_times / sfreq / 3600
    if hours > MAX_HOURS:
        raise EDFError(f"Recording is {hours:.1f} h long; the limit is {MAX_HOURS} h.")
    ch = pick_channel(raw)
    raw.pick([ch])
    _report(reporter, PipelineStep.reading, 0.5, f"Loading channel {ch}")
    data = raw.get_data(units="uV")[0]

    _report(reporter, PipelineStep.preprocessing, 0, "Resampling and band-pass filtering")
    x = epoch_signal(preprocess_signal(data, sfreq))
    if not np.isfinite(x).all():
        raise EDFError("Signal contains NaN or infinite values.")
    _report(reporter, PipelineStep.preprocessing, 1, f"Cut {len(x)} epochs of 30 s")

    def inf_progress(f: float) -> None:
        _report(reporter, PipelineStep.inference, f, "Scoring epochs with SomnusNet")

    probs = engine.predict(x, progress=inf_progress)
    hyp = probs.argmax(axis=1)

    _report(reporter, PipelineStep.summarizing, 0, "Computing sleep statistics")
    agreement = None
    if expert is not None and len(expert) == len(hyp):
        m = evaluate(np.asarray(expert), hyp)
        agreement = Agreement(
            accuracy=round(m["accuracy"], 4),
            macro_f1=round(m["macro_f1"], 4),
            kappa=round(m["kappa"], 4),
            n_epochs=m["n_epochs"],
        )
    result = AnalysisResult(
        job_id=job_id,
        created_at=now(),
        stages=list(STAGES),
        model=engine.info,
        recording=RecordingInfo(
            filename=filename,
            channel=ch,
            original_sfreq=sfreq,
            n_epochs=len(x),
            duration_min=len(x) * 0.5,
        ),
        hypnogram=hyp.astype(int).tolist(),
        probabilities=np.round(probs, 4).tolist(),
        confidence=np.round(probs.max(axis=1), 4).tolist(),
        stats=compute_stats(hyp, probs),
        eeg_overview=eeg_overview(x),
        expert_hypnogram=list(expert) if expert is not None else None,
        agreement=agreement,
    )
    store.save(result, x)
    log.info(
        "analysis complete",
        extra={"job_id": job_id, "epochs": len(x), "seconds": round(time.perf_counter() - t0, 2)},
    )
    return result
