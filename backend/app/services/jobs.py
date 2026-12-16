"""Job orchestration: create, queue, execute, report progress.

Two queue backends share the same execution code (``execute_job``):

* ``local`` - a bounded thread pool in the API process (default, zero deps).
  ONNX Runtime and NumPy release the GIL, so analyses don't block the event loop.
* ``redis`` - jobs are pushed onto a Redis list and executed by
  ``python -m app.worker`` processes; status lives in Redis, files on a shared volume.
"""

from __future__ import annotations

import json
import logging
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from app.schemas import JobState, JobStatus, PipelineStep
from app.services.analysis import run_analysis
from app.services.engine import InferenceEngine, ModelNotLoadedError
from app.services.storage import MemoryStatusStore, RedisStatusStore, ResultStore, StatusStore
from somnus.data.edf import EDFError

log = logging.getLogger(__name__)
QUEUE_KEY = "somnus:queue"


def new_job_id() -> str:
    return uuid.uuid4().hex


def execute_job(
    job_id: str,
    filename: str,
    engine: InferenceEngine,
    statuses: StatusStore,
    results: ResultStore,
    edf_path: Path | None = None,
    expert: list[int] | None = None,
) -> None:
    """Run one analysis and keep the status record up to date. Never raises."""

    def report(step: PipelineStep, progress: float, msg: str) -> None:
        statuses.update(
            job_id, status=JobState.running, step=step, progress=round(progress, 3), message=msg
        )

    path = edf_path or results.upload_path(job_id)
    try:
        run_analysis(job_id, path, filename, engine, results, report, expert)
        statuses.update(
            job_id,
            status=JobState.done,
            step=PipelineStep.complete,
            progress=1.0,
            message="Analysis complete",
        )
    except (EDFError, ModelNotLoadedError) as exc:
        log.warning("job failed", extra={"job_id": job_id, "error": str(exc)})
        statuses.update(job_id, status=JobState.failed, error=str(exc), message="Failed")
    except Exception as exc:  # pragma: no cover - defensive: surface, don't crash worker
        log.exception("job crashed", extra={"job_id": job_id})
        statuses.update(
            job_id,
            status=JobState.failed,
            error=f"Internal error while analysing the recording ({type(exc).__name__}).",
            message="Failed",
        )
    finally:
        up = results.root / job_id / "upload.edf"
        if up.exists():
            up.unlink(missing_ok=True)


class JobService:
    def __init__(
        self,
        engine: InferenceEngine,
        results: ResultStore,
        statuses: StatusStore,
        backend: str = "local",
        max_workers: int = 2,
        redis_client: Any = None,
    ):
        self.engine = engine
        self.results = results
        self.statuses = statuses
        self.backend = backend
        self.redis = redis_client
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="somnus-job")

    @classmethod
    def from_settings(cls, settings: Any, engine: InferenceEngine) -> JobService:
        results = ResultStore(settings.work_dir / "jobs")
        if settings.queue_backend == "redis":
            import redis

            client = redis.Redis.from_url(settings.redis_url)
            statuses: StatusStore = RedisStatusStore(client, settings.job_ttl_minutes * 60)
            return cls(engine, results, statuses, "redis", settings.max_concurrent_jobs, client)
        return cls(engine, results, MemoryStatusStore(), "local", settings.max_concurrent_jobs)

    def submit(
        self,
        job_id: str,
        filename: str,
        edf_path: Path | None = None,
        expert: list[int] | None = None,
    ) -> JobStatus:
        status = self.statuses.create(job_id, filename)
        if self.backend == "redis":
            payload = {
                "job_id": job_id,
                "filename": filename,
                "edf_path": str(edf_path) if edf_path else None,
                "expert": expert,
            }
            self.redis.rpush(QUEUE_KEY, json.dumps(payload))
        else:
            self._pool.submit(
                execute_job,
                job_id,
                filename,
                self.engine,
                self.statuses,
                self.results,
                edf_path,
                expert,
            )
        return status

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
