"""Background worker for the Redis queue backend.

SOMNUS_QUEUE_BACKEND=redis python -m app.worker
"""

from __future__ import annotations

import json
import logging
import signal
from pathlib import Path
from types import FrameType
from typing import Any

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.services.engine import InferenceEngine
from app.services.jobs import QUEUE_KEY, execute_job
from app.services.storage import RedisStatusStore, ResultStore, StatusStore

log = logging.getLogger("somnus.worker")
_running = True


def _stop(signum: int, frame: FrameType | None) -> None:
    global _running
    _running = False
    log.info("shutdown requested", extra={"signal": signum})


def main() -> None:
    import redis

    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    client = redis.Redis.from_url(settings.redis_url)
    engine = InferenceEngine(settings.model_dir)
    statuses = RedisStatusStore(client, settings.job_ttl_minutes * 60)
    results = ResultStore(settings.work_dir / "jobs")
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    log.info("worker ready", extra={"model_loaded": engine.loaded, "queue": QUEUE_KEY})
    while _running:
        process_next(client, engine, statuses, results, timeout=2)


def process_next(
    client: Any,
    engine: InferenceEngine,
    statuses: StatusStore,
    results: ResultStore,
    timeout: int = 2,
) -> str | None:
    """Pop one job from the queue and run it. Returns the job id, or None on timeout."""
    item = client.blpop([QUEUE_KEY], timeout=timeout)
    if item is None:
        return None
    job = json.loads(item[1])
    log.info("job picked up", extra={"job_id": job["job_id"]})
    execute_job(
        job["job_id"],
        job["filename"],
        engine,
        statuses,
        results,
        Path(job["edf_path"]) if job.get("edf_path") else None,
        job.get("expert"),
    )
    return str(job["job_id"])


if __name__ == "__main__":
    main()
