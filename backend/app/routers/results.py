"""Analysis results and per-epoch raw EEG for the synchronized viewer."""

from __future__ import annotations

from typing import Annotated

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Path, Query
from fastapi.concurrency import run_in_threadpool

from app.deps import ServicesDep, default_limit
from app.schemas import AnalysisResult, EpochSignal, ErrorResponse, JobState
from app.services.demo import DEMO_JOB_ID
from somnus.constants import SFREQ, STAGES

router = APIRouter(prefix="/api", tags=["results"])


@router.get(
    "/results/{job_id}",
    name="get_result",
    response_model=AnalysisResult,
    dependencies=[Depends(default_limit)],
    responses={404: {"model": ErrorResponse}, 409: {"model": ErrorResponse}},
    summary="Hypnogram, per-epoch probabilities, sleep statistics and EEG overview",
)
async def get_result(job_id: str, services: ServicesDep) -> AnalysisResult:
    result = services.jobs.results.load(job_id)
    if result is not None:
        return result
    st = services.jobs.statuses.get(job_id)
    if st is None:
        raise HTTPException(404, "Result not found (it may have expired).")
    if st.status == JobState.failed:
        raise HTTPException(409, f"Job failed: {st.error}")
    raise HTTPException(409, f"Job is {st.status.value}; result not ready yet.")


@router.get(
    "/results/{job_id}/epochs/{index}",
    response_model=EpochSignal,
    dependencies=[Depends(default_limit)],
    responses={404: {"model": ErrorResponse}},
    summary="Raw (filtered) EEG of one 30 s epoch, optionally downsampled",
)
async def get_epoch(
    job_id: str,
    services: ServicesDep,
    index: Annotated[int, Path(ge=0)],
    sfreq: Annotated[int, Query(ge=10, le=SFREQ, description="Output rate (Hz)")] = SFREQ,
) -> EpochSignal:
    if job_id == DEMO_JOB_ID and services.demo.available:
        await run_in_threadpool(services.demo.result)
    result = services.jobs.results.load(job_id)
    epochs = services.jobs.results.load_epochs(job_id)
    if result is None or epochs is None:
        raise HTTPException(404, "Result not found.")
    if index >= epochs.shape[0]:
        raise HTTPException(404, f"Epoch {index} out of range (0..{epochs.shape[0] - 1}).")
    sig = np.asarray(epochs[index], dtype=np.float32)
    step = max(1, SFREQ // sfreq)
    sig = sig[::step]
    return EpochSignal(
        index=index,
        start_sec=index * 30.0,
        sfreq=SFREQ // step,
        samples=np.round(sig, 2).tolist(),
        stage=STAGES[result.hypnogram[index]],
        probabilities=result.probabilities[index],
    )


@router.get(
    "/demo",
    response_model=AnalysisResult,
    dependencies=[Depends(default_limit)],
    responses={503: {"model": ErrorResponse}},
    summary="Pre-computed analysis of the bundled demo night (held-out Sleep-EDF subject)",
)
async def demo(services: ServicesDep) -> AnalysisResult:
    if not services.engine.loaded or not services.demo.available:
        raise HTTPException(503, "Demo is not available (model or demo file missing).")
    return await run_in_threadpool(services.demo.result)
