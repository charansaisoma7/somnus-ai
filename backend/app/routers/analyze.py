"""Upload endpoints: validate, store, enqueue."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile, status

from app.deps import ServicesDep, analyze_limit
from app.schemas import ErrorResponse, JobCreated
from app.services.jobs import new_job_id

router = APIRouter(prefix="/api", tags=["analysis"])

EDF_MAGIC = b"0       "  # EDF/EDF+ header: version field "0" padded to 8 bytes
CHUNK = 1 << 20


def _created(request: Request, job_id: str) -> JobCreated:
    return JobCreated(
        job_id=job_id,
        status="queued",  # type: ignore[arg-type]
        status_url=str(request.url_for("job_status", job_id=job_id).path),
        events_url=str(request.url_for("job_events", job_id=job_id).path),
        result_url=str(request.url_for("get_result", job_id=job_id).path),
    )


@router.post(
    "/analyze",
    response_model=JobCreated,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(analyze_limit)],
    responses={
        413: {"model": ErrorResponse},
        415: {"model": ErrorResponse},
        429: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    summary="Upload an EDF recording and start an analysis job",
)
async def analyze(
    request: Request,
    services: ServicesDep,
    file: Annotated[UploadFile, File(description="Overnight EEG recording (.edf, EDF/EDF+)")],
) -> JobCreated:
    if not services.engine.loaded:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Model is not loaded.")
    limit = services.settings.max_upload_bytes
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > limit + 64 * 1024:
        raise HTTPException(
            status.HTTP_413_CONTENT_TOO_LARGE,
            f"File exceeds {services.settings.max_upload_mb} MB.",
        )
    name = (file.filename or "recording.edf").replace("\\", "/").rsplit("/", 1)[-1][:200]
    if not name.lower().endswith(".edf"):
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "Only .edf files are accepted.")
    head = await file.read(8)
    if head != EDF_MAGIC:
        raise HTTPException(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "File does not have a valid EDF header."
        )

    job_id = new_job_id()
    dest = services.jobs.results.upload_path(job_id)
    size = len(head)
    with dest.open("wb") as out:
        out.write(head)
        while chunk := await file.read(CHUNK):
            size += len(chunk)
            if size > limit:
                out.close()
                services.jobs.results.delete(job_id)
                raise HTTPException(
                    status.HTTP_413_CONTENT_TOO_LARGE,
                    f"File exceeds {services.settings.max_upload_mb} MB.",
                )
            out.write(chunk)
    services.jobs.submit(job_id, name)
    return _created(request, job_id)


@router.post(
    "/demo/jobs",
    response_model=JobCreated,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(analyze_limit)],
    summary="Run the full pipeline on the bundled demo night (live progress)",
)
async def demo_job(request: Request, services: ServicesDep) -> JobCreated:
    if not services.engine.loaded or not services.demo.available:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Demo is not available.")
    job_id = new_job_id()
    services.jobs.submit(
        job_id, services.demo.filename, edf_path=services.demo.edf, expert=services.demo.expert
    )
    return _created(request, job_id)
