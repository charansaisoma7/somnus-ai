"""End-to-end smoke test against a running stack (docker compose or local).

    python scripts/smoke_test.py --api http://localhost:8000 --web http://localhost:3000

Checks the API health, runs the bundled demo night through the queue and the
model, fetches one epoch of EEG, and checks that the web app serves its pages.
Standard library only, so it runs on a bare CI runner.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from typing import Any


def get(url: str, timeout: float = 10) -> tuple[int, bytes]:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.status, r.read()


def get_json(url: str) -> Any:
    return json.loads(get(url)[1])


def post_json(url: str) -> Any:
    req = urllib.request.Request(url, method="POST", data=b"")
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read())


def wait_for(url: str, seconds: float) -> None:
    deadline = time.monotonic() + seconds
    while True:
        try:
            get(url, timeout=3)
            return
        except OSError as e:
            if time.monotonic() > deadline:
                raise SystemExit(f"FAIL {url} not reachable after {seconds:.0f}s: {e}") from e
            time.sleep(1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--web", default="http://localhost:3000", help="'' to skip the web checks")
    ap.add_argument("--timeout", type=float, default=120, help="seconds to wait for each step")
    args = ap.parse_args()
    api = args.api.rstrip("/")

    wait_for(f"{api}/api/health", args.timeout)
    health = get_json(f"{api}/api/health")
    print("health", health)
    if not health["model_loaded"]:
        raise SystemExit("FAIL model not loaded")

    job = post_json(f"{api}/api/demo/jobs")
    job_id = job["job_id"]
    deadline = time.monotonic() + args.timeout
    while True:
        status = get_json(f"{api}/api/jobs/{job_id}")
        if status["status"] in ("done", "failed"):
            break
        if time.monotonic() > deadline:
            raise SystemExit(f"FAIL demo job still {status['status']} after {args.timeout:.0f}s")
        time.sleep(1)
    if status["status"] != "done":
        raise SystemExit(f"FAIL demo job failed: {status.get('error')}")

    result = get_json(f"{api}/api/results/{job_id}")
    n = len(result["hypnogram"])
    print(f"demo night: {n} epochs, agreement with expert {result['agreement']}")
    if n == 0:
        raise SystemExit("FAIL empty hypnogram")
    eeg = get_json(f"{api}/api/results/{job_id}/epochs/{n // 2}")
    if len(eeg.get("samples", [])) != 30 * eeg.get("sfreq", 0):
        raise SystemExit("FAIL epoch endpoint did not return 30 s of EEG")

    if args.web:
        web = args.web.rstrip("/")
        wait_for(web, args.timeout)
        for path in ("/", "/model", "/model/confusion", f"/results/{job_id}"):
            code, _ = get(web + path)
            print(f"web {path} {code}")
            if code != 200:
                raise SystemExit(f"FAIL {path} returned {code}")

    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
