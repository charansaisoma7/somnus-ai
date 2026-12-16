from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app


def _upload(client: TestClient, path: Path, name: str = "night.edf") -> Any:
    with path.open("rb") as f:
        return client.post("/api/analyze", files={"file": (name, f, "application/octet-stream")})


def _wait(client: TestClient, job_id: str, timeout: float = 60) -> dict[str, Any]:
    t0 = time.time()
    while time.time() - t0 < timeout:
        st = client.get(f"/api/jobs/{job_id}").json()
        if st["status"] in ("done", "failed"):
            return st  # type: ignore[no-any-return]
        time.sleep(0.1)
    raise AssertionError("job did not finish")


def test_health_and_openapi(client: TestClient) -> None:
    h = client.get("/api/health").json()
    assert h == {
        "status": "ok",
        "model_loaded": True,
        "model_version": "TinyTestNet-0.0.1",
        "queue_backend": "local",
        "version": "0.1.0",
    }
    spec = client.get("/openapi.json").json()
    assert "/api/analyze" in spec["paths"]
    assert "/api/results/{job_id}" in spec["paths"]
    assert client.get("/docs").status_code == 200


def test_upload_analyze_result_roundtrip(client: TestClient, edf_night: Path) -> None:
    r = _upload(client, edf_night)
    assert r.status_code == 202, r.text
    body = r.json()
    assert body["status"] == "queued"
    assert body["result_url"] == f"/api/results/{body['job_id']}"
    st = _wait(client, body["job_id"])
    assert st["status"] == "done", st
    assert st["progress"] == 1.0 and st["step"] == "complete"

    res = client.get(body["result_url"]).json()
    n = res["recording"]["n_epochs"]
    assert 100 < n < 200  # ~1 h of synthetic EEG
    assert len(res["hypnogram"]) == len(res["probabilities"]) == len(res["confidence"]) == n
    assert all(abs(sum(p) - 1) < 1e-3 for p in res["probabilities"])
    assert res["recording"]["channel"] == "EEG Fpz-Cz"
    assert res["stages"] == ["Wake", "N1", "N2", "N3", "REM"]
    assert len(res["eeg_overview"]["min"]) == n * res["eeg_overview"]["points_per_epoch"]
    assert res["stats"]["time_in_bed_min"] == n * 0.5
    assert "Not a medical device" in res["disclaimer"]
    assert res["expert_hypnogram"] is None

    ep = client.get(f"{body['result_url']}/epochs/5").json()
    assert ep["index"] == 5 and ep["start_sec"] == 150.0
    assert len(ep["samples"]) == 3000 and ep["sfreq"] == 100
    ep50 = client.get(f"{body['result_url']}/epochs/5?sfreq=50").json()
    assert len(ep50["samples"]) == 1500
    assert client.get(f"{body['result_url']}/epochs/999").status_code == 404

    # The raw upload is deleted after analysis; only derived epochs remain.
    job_dir = Path(client.app.state.services.jobs.results.root) / body["job_id"]  # type: ignore[attr-defined]
    assert not (job_dir / "upload.edf").exists()


def test_sse_stream_reports_progress(client: TestClient, edf_night: Path) -> None:
    job = _upload(client, edf_night).json()
    with client.stream("GET", job["events_url"]) as r:
        assert r.headers["content-type"].startswith("text/event-stream")
        events = [json.loads(line[5:]) for line in r.iter_lines() if line.startswith("data:")]
    assert events[-1]["status"] == "done"
    progress = [e["progress"] for e in events]
    assert progress == sorted(progress)


def test_websocket_reports_progress(client: TestClient, edf_night: Path) -> None:
    job = _upload(client, edf_night).json()
    msgs = []
    with client.websocket_connect(f"/api/jobs/{job['job_id']}/ws") as ws:
        while True:
            msg = json.loads(ws.receive_text())
            msgs.append(msg)
            if msg["status"] in ("done", "failed"):
                break
    assert msgs[-1]["status"] == "done"


@pytest.mark.parametrize(
    ("name", "content", "code"),
    [
        ("night.txt", b"0       rest", 415),
        ("night.edf", b"PK\x03\x04 zip file", 415),
    ],
)
def test_rejects_bad_files(client: TestClient, name: str, content: bytes, code: int) -> None:
    r = client.post("/api/analyze", files={"file": (name, content)})
    assert r.status_code == code
    assert "detail" in r.json()


def test_rejects_oversized_upload(settings: Settings) -> None:
    settings.max_upload_mb = 1
    with TestClient(create_app(settings)) as c:
        blob = b"0       " + b"\0" * (2 * 1024 * 1024)
        r = c.post("/api/analyze", files={"file": ("big.edf", blob)})
        assert r.status_code == 413


def test_corrupt_edf_fails_gracefully(client: TestClient) -> None:
    r = client.post("/api/analyze", files={"file": ("bad.edf", b"0       " + b"garbage" * 100)})
    assert r.status_code == 202
    st = _wait(client, r.json()["job_id"])
    assert st["status"] == "failed"
    assert "EDF" in st["error"]
    res = client.get(f"/api/results/{r.json()['job_id']}")
    assert res.status_code == 409


def test_unknown_job_and_result(client: TestClient) -> None:
    assert client.get("/api/jobs/doesnotexist").status_code == 404
    assert client.get("/api/results/doesnotexist").status_code == 404
    assert client.get("/api/results/..%2F..%2Fetc").status_code == 404


def test_rate_limit(settings: Settings, edf_night: Path) -> None:
    settings.rate_limit_analyze_per_min = 2
    with TestClient(create_app(settings)) as c:
        codes = [
            c.post("/api/analyze", files={"file": ("x.txt", b"x")}).status_code for _ in range(3)
        ]
        assert codes[:2] == [415, 415]
        assert codes[2] == 429


def test_cors_preflight(client: TestClient) -> None:
    r = client.options(
        "/api/analyze",
        headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "POST"},
    )
    assert r.headers["access-control-allow-origin"] == "http://localhost:3000"
    r = client.options(
        "/api/analyze",
        headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"},
    )
    assert "access-control-allow-origin" not in r.headers


def test_demo_endpoints(client: TestClient) -> None:
    res = client.get("/api/demo").json()
    assert res["job_id"] == "demo"
    assert res["recording"]["filename"] == "Demo night.edf"
    assert len(res["expert_hypnogram"]) == len(res["hypnogram"]) == res["recording"]["n_epochs"]
    assert 0 <= res["agreement"]["accuracy"] <= 1
    assert client.get("/api/results/demo/epochs/0").status_code == 200

    job = client.post("/api/demo/jobs").json()
    st = _wait(client, job["job_id"])
    assert st["status"] == "done"
    assert client.get(job["result_url"]).json()["agreement"] is not None


def test_model_endpoint(client: TestClient) -> None:
    m = client.get("/api/model").json()
    assert m["model"]["name"] == "TinyTestNet"
    assert m["evaluation"] == {"macro_f1": 0.5}
    assert "baseline_lightgbm" in m["baselines"]


def test_degraded_without_model(settings: Settings, tmp_path: Path, edf_night: Path) -> None:
    settings.model_dir = tmp_path / "missing"
    with TestClient(create_app(settings)) as c:
        assert c.get("/api/health").json()["status"] == "degraded"
        assert _upload(c, edf_night).status_code == 503
        assert c.get("/api/demo").status_code == 503


def test_request_id_header(client: TestClient) -> None:
    r = client.get("/api/health", headers={"X-Request-ID": "abc123"})
    assert r.headers["x-request-id"] == "abc123"
