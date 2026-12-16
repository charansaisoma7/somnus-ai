"""ONNX Runtime inference engine (no PyTorch in the API image)."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from app.schemas import ModelInfo
from somnus.inference import normalize_recording, predict_night

log = logging.getLogger(__name__)


class ModelNotLoadedError(RuntimeError):
    pass


class InferenceEngine:
    """Loads ``somnus.onnx`` + ``model.json`` once and serves per-night predictions."""

    def __init__(self, model_dir: Path, threads: int | None = None):
        self.model_dir = Path(model_dir)
        self.meta: dict[str, Any] = {}
        self._session: Any = None
        onnx_path = self.model_dir / "somnus.onnx"
        meta_path = self.model_dir / "model.json"
        if not onnx_path.exists() or not meta_path.exists():
            log.warning("model files missing in %s; inference disabled", self.model_dir)
            return
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads or max(1, (os.cpu_count() or 2) // 2)
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(
            str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.meta = json.loads(meta_path.read_text())
        log.info("model loaded", extra={"model_version": self.version, "seq_len": self.seq_len})

    @property
    def loaded(self) -> bool:
        return self._session is not None

    @property
    def version(self) -> str | None:
        return f"{self.meta.get('name')}-{self.meta.get('version')}" if self.meta else None

    @property
    def seq_len(self) -> int:
        return int(self.meta.get("seq_len", 1))

    @property
    def info(self) -> ModelInfo:
        tm = self.meta.get("test_metrics", {}) or {}
        return ModelInfo(
            name=str(self.meta.get("name", "SomnusNet")),
            version=str(self.meta.get("version", "?")),
            seq_len=self.seq_len,
            test_macro_f1=tm.get("macro_f1"),
            test_kappa=tm.get("kappa"),
        )

    def logits(self, batch: np.ndarray) -> np.ndarray:
        if self._session is None:
            raise ModelNotLoadedError("model not loaded")
        out = self._session.run(["logits"], {"eeg": batch.astype(np.float32, copy=False)})
        return np.asarray(out[0])

    def predict(
        self, epochs_uv: np.ndarray, progress: Callable[[float], None] | None = None
    ) -> np.ndarray:
        """(n, 3000) microvolt epochs -> (n, 5) probabilities."""
        if not self.loaded:
            raise ModelNotLoadedError("model not loaded")
        x = normalize_recording(epochs_uv)
        stride = int(self.meta.get("stride", max(1, self.seq_len // 2)))
        return predict_night(x, self.logits, self.seq_len, stride=stride, progress=progress)
