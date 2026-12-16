"""The bundled demo night: a held-out Sleep-EDF recording with its expert hypnogram."""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path

from app.schemas import AnalysisResult
from app.services.analysis import run_analysis
from app.services.engine import InferenceEngine
from app.services.storage import ResultStore

log = logging.getLogger(__name__)
DEMO_JOB_ID = "demo"


class DemoService:
    def __init__(self, demo_dir: Path, engine: InferenceEngine, results: ResultStore):
        self.edf = Path(demo_dir) / "demo_night.edf"
        self.meta_path = Path(demo_dir) / "demo_night.json"
        self.engine = engine
        self.results = results
        self._lock = threading.Lock()
        self._cached: AnalysisResult | None = None

    @property
    def available(self) -> bool:
        return self.edf.exists() and self.meta_path.exists()

    @property
    def meta(self) -> dict[str, object]:
        data: dict[str, object] = json.loads(self.meta_path.read_text())
        return data

    @property
    def expert(self) -> list[int] | None:
        labels = self.meta.get("expert_hypnogram")
        return [int(v) for v in labels] if isinstance(labels, list) else None

    @property
    def filename(self) -> str:
        return str(self.meta.get("display_name", self.edf.name))

    def result(self) -> AnalysisResult:
        """Analyse the demo night once and cache it (thread-safe)."""
        with self._lock:
            if self._cached is None:
                cached = self.results.load(DEMO_JOB_ID)
                if cached is None or cached.model.version != self.engine.info.version:
                    cached = run_analysis(
                        DEMO_JOB_ID,
                        self.edf,
                        self.filename,
                        self.engine,
                        self.results,
                        lambda *_: None,
                        self.expert,
                    )
                self._cached = cached
            return self._cached
