from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from app.schemas import JobState
from app.services.engine import InferenceEngine
from app.services.jobs import QUEUE_KEY, JobService
from app.services.storage import RedisStatusStore, ResultStore
from app.worker import process_next

fakeredis = pytest.importorskip("fakeredis")


def test_redis_backend_enqueues_and_worker_executes(
    tmp_path: Path, model_dir: Path, edf_night: Path
) -> None:
    r = fakeredis.FakeRedis()
    engine = InferenceEngine(model_dir)
    results = ResultStore(tmp_path / "jobs")
    statuses = RedisStatusStore(r, ttl_s=600)
    svc = JobService(engine, results, statuses, backend="redis", redis_client=r)

    shutil.copy(edf_night, results.upload_path("abc123"))
    st = svc.submit("abc123", "night.edf")
    assert st.status == JobState.queued
    assert r.llen(QUEUE_KEY) == 1
    assert json.loads(r.lindex(QUEUE_KEY, 0))["job_id"] == "abc123"
    assert r.ttl("somnus:job:abc123") > 0

    # A separate worker process would do exactly this:
    assert process_next(r, engine, statuses, results, timeout=1) == "abc123"
    final = statuses.get("abc123")
    assert final is not None and final.status == JobState.done
    assert results.load("abc123") is not None
    assert process_next(r, engine, statuses, results, timeout=1) is None
