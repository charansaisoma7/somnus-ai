"""Job status stores (memory / Redis) and the on-disk result store."""

from __future__ import annotations

import json
import shutil
import threading
import time
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from app.schemas import AnalysisResult, JobState, JobStatus, PipelineStep


def now() -> datetime:
    return datetime.now(UTC)


class StatusStore(ABC):
    @abstractmethod
    def get(self, job_id: str) -> JobStatus | None: ...

    @abstractmethod
    def put(self, status: JobStatus) -> None: ...

    def update(self, job_id: str, **changes: Any) -> JobStatus | None:
        cur = self.get(job_id)
        if cur is None:
            return None
        new = cur.model_copy(update={**changes, "updated_at": now()})
        self.put(new)
        return new

    def create(self, job_id: str, filename: str | None) -> JobStatus:
        t = now()
        st = JobStatus(
            job_id=job_id,
            status=JobState.queued,
            step=PipelineStep.upload,
            progress=0.02,
            message="Queued",
            filename=filename,
            created_at=t,
            updated_at=t,
        )
        self.put(st)
        return st


class MemoryStatusStore(StatusStore):
    def __init__(self) -> None:
        self._data: dict[str, JobStatus] = {}
        self._lock = threading.Lock()

    def get(self, job_id: str) -> JobStatus | None:
        with self._lock:
            return self._data.get(job_id)

    def put(self, status: JobStatus) -> None:
        with self._lock:
            self._data[status.job_id] = status

    def purge_older_than(self, seconds: float) -> list[str]:
        cutoff = time.time() - seconds
        with self._lock:
            old = [k for k, v in self._data.items() if v.updated_at.timestamp() < cutoff]
            for k in old:
                del self._data[k]
        return old


class RedisStatusStore(StatusStore):
    def __init__(self, client: Any, ttl_s: int):
        self.r = client
        self.ttl_s = ttl_s

    def _key(self, job_id: str) -> str:
        return f"somnus:job:{job_id}"

    def get(self, job_id: str) -> JobStatus | None:
        raw = self.r.get(self._key(job_id))
        return JobStatus.model_validate_json(raw) if raw else None

    def put(self, status: JobStatus) -> None:
        self.r.set(self._key(status.job_id), status.model_dump_json(), ex=self.ttl_s)


class ResultStore:
    """Per-job directory: the upload, epochs (float16, uV) and result.json."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def job_dir(self, job_id: str) -> Path:
        if not job_id.isalnum():  # job ids are uuid4 hex; never trust path parts
            raise ValueError("invalid job id")
        d = self.root / job_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def upload_path(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "upload.edf"

    def save(self, result: AnalysisResult, epochs_uv: np.ndarray) -> None:
        d = self.job_dir(result.job_id)
        np.save(d / "epochs.npy", epochs_uv.astype(np.float16))
        (d / "result.json").write_text(result.model_dump_json())
        up = d / "upload.edf"
        if up.exists():  # raw EEG is not kept after analysis
            up.unlink()

    def load(self, job_id: str) -> AnalysisResult | None:
        p = self.root / job_id / "result.json"
        if not job_id.isalnum() or not p.exists():
            return None
        return AnalysisResult.model_validate_json(p.read_text())

    def load_epochs(self, job_id: str) -> np.ndarray | None:
        p = self.root / job_id / "epochs.npy"
        if not job_id.isalnum() or not p.exists():
            return None
        return np.load(p, mmap_mode="r")

    def delete(self, job_id: str) -> None:
        if job_id.isalnum():
            shutil.rmtree(self.root / job_id, ignore_errors=True)

    def purge_older_than(self, seconds: float, keep: set[str] | None = None) -> int:
        cutoff = time.time() - seconds
        n = 0
        for d in self.root.iterdir():
            if d.is_dir() and d.name not in (keep or set()) and d.stat().st_mtime < cutoff:
                shutil.rmtree(d, ignore_errors=True)
                n += 1
        return n


def dumps(obj: dict[str, Any]) -> str:
    return json.dumps(obj, separators=(",", ":"))
