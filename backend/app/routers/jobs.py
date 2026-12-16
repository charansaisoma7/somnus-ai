"""Job status: polling, Server-Sent Events and WebSocket."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse

from app.deps import Services, ServicesDep, default_limit
from app.schemas import ErrorResponse, JobState, JobStatus

router = APIRouter(prefix="/api/jobs", tags=["jobs"])
POLL_S = 0.25
TERMINAL = {JobState.done, JobState.failed}


def _get(services: Services, job_id: str) -> JobStatus:
    st = services.jobs.statuses.get(job_id)
    if st is None:
        raise HTTPException(404, "Job not found (it may have expired).")
    return st


@router.get(
    "/{job_id}",
    name="job_status",
    response_model=JobStatus,
    dependencies=[Depends(default_limit)],
    responses={404: {"model": ErrorResponse}},
    summary="Job status and progress",
)
async def job_status(job_id: str, services: ServicesDep) -> JobStatus:
    return _get(services, job_id)


async def _status_stream(services: Services, job_id: str) -> AsyncIterator[JobStatus]:
    last = None
    while True:
        st = services.jobs.statuses.get(job_id)
        if st is None:
            return
        if st.updated_at != last:
            last = st.updated_at
            yield st
        if st.status in TERMINAL:
            return
        await asyncio.sleep(POLL_S)


@router.get(
    "/{job_id}/events",
    name="job_events",
    dependencies=[Depends(default_limit)],
    responses={200: {"content": {"text/event-stream": {}}}, 404: {"model": ErrorResponse}},
    summary="Server-Sent Events stream of job progress",
)
async def job_events(job_id: str, request: Request, services: ServicesDep) -> StreamingResponse:
    _get(services, job_id)

    async def gen() -> AsyncIterator[str]:
        async for st in _status_stream(services, job_id):
            if await request.is_disconnected():
                return
            yield f"event: {st.status.value}\ndata: {st.model_dump_json()}\n\n"

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.websocket("/{job_id}/ws")
async def job_ws(websocket: WebSocket, job_id: str) -> None:
    services: Services = websocket.app.state.services
    await websocket.accept()
    if services.jobs.statuses.get(job_id) is None:
        await websocket.close(code=4404, reason="job not found")
        return
    try:
        async for st in _status_stream(services, job_id):
            await websocket.send_text(st.model_dump_json())
        await websocket.close()
    except WebSocketDisconnect:
        return
