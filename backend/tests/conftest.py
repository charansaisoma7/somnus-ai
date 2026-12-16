"""Fixtures: a tiny hand-built ONNX model (no torch needed) and synthetic EDF nights."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import mne
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from somnus.constants import EPOCH_SAMPLES, SFREQ
from somnus.data.synthetic import synth_recording

SEQ_LEN = 3


def build_tiny_onnx(path: Path, seq_len: int = SEQ_LEN) -> None:
    """eeg (B, L, 3000) -> logits (B, L, 5): log-power of the epoch times fixed weights."""
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    w = numpy_helper.from_array(np.array([[1.5, -0.5, 0.2, 2.0, -1.0]], np.float32), "w")
    b = numpy_helper.from_array(np.array([0.0, 0.1, 0.6, -2.0, 0.3], np.float32), "b")
    axes = numpy_helper.from_array(np.array([2], np.int64), "axes")
    nodes = [
        helper.make_node("Mul", ["eeg", "eeg"], ["sq"]),
        helper.make_node("ReduceMean", ["sq", "axes"], ["pw"], keepdims=1),
        helper.make_node("Log", ["pw"], ["lp"]),
        helper.make_node("MatMul", ["lp", "w"], ["mm"]),
        helper.make_node("Add", ["mm", "b"], ["logits"]),
    ]
    graph = helper.make_graph(
        nodes,
        "tiny",
        [
            helper.make_tensor_value_info(
                "eeg", TensorProto.FLOAT, ["batch", seq_len, EPOCH_SAMPLES]
            )
        ],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", seq_len, 5])],
        initializer=[w, b, axes],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def write_edf(
    path: Path, hours: float = 1.0, subject: int = 1, ch: str = "EEG Fpz-Cz"
) -> list[int]:
    """Synthetic night as an EDF file; returns its stage labels."""
    pytest.importorskip("edfio")
    rec = synth_recording(subject, hours=hours, seed=3)
    data = rec.x.reshape(1, -1).astype(np.float64) * 1e-6  # uV -> V
    info = mne.create_info([ch], SFREQ, ch_types=["eeg"])
    raw = mne.io.RawArray(data, info, verbose="ERROR")
    mne.export.export_raw(str(path), raw, fmt="edf", overwrite=True, verbose="ERROR")
    assert rec.y is not None
    return rec.y.astype(int).tolist()


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    d = tmp_path_factory.mktemp("model")
    build_tiny_onnx(d / "somnus.onnx")
    meta = {
        "name": "TinyTestNet",
        "version": "0.0.1",
        "seq_len": SEQ_LEN,
        "stride": 1,
        "test_metrics": {"macro_f1": 0.5, "kappa": 0.4},
    }
    (d / "model.json").write_text(json.dumps(meta))
    return d


@pytest.fixture(scope="session")
def edf_night(tmp_path_factory: pytest.TempPathFactory) -> Path:
    p = tmp_path_factory.mktemp("edf") / "night.edf"
    write_edf(p, hours=1.0)
    return p


@pytest.fixture()
def settings(tmp_path: Path, model_dir: Path) -> Settings:
    demo = tmp_path / "demo"
    demo.mkdir()
    labels = write_edf(demo / "demo_night.edf", hours=0.5, subject=2)
    (demo / "demo_night.json").write_text(
        json.dumps({"display_name": "Demo night.edf", "expert_hypnogram": labels})
    )
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "metrics.json").write_text(
        json.dumps({"somnusnet": {"macro_f1": 0.5}, "baseline_lightgbm": {"macro_f1": 0.4}})
    )
    return Settings(
        model_dir=model_dir,
        work_dir=tmp_path / "work",
        demo_dir=demo,
        reports_dir=reports,
        log_json=False,
        rate_limit_analyze_per_min=100,
        rate_limit_default_per_min=10_000,
    )


@pytest.fixture()
def client(settings: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(settings)) as c:
        yield c
