"""Minimal in-memory sliding-window rate limiter (per client IP and bucket).

Good enough for a single API replica; swap for a Redis-backed limiter when
running several replicas behind a load balancer.
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request, status


class RateLimiter:
    def __init__(self, window_s: float = 60.0):
        self.window_s = window_s
        self._hits: dict[tuple[str, str], deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def hit(self, key: str, bucket: str, limit: int) -> float | None:
        """Record a hit. Returns None if allowed, else seconds until a slot frees up."""
        now = time.monotonic()
        with self._lock:
            q = self._hits[(key, bucket)]
            while q and now - q[0] > self.window_s:
                q.popleft()
            if len(q) >= limit:
                return max(0.0, self.window_s - (now - q[0]))
            q.append(now)
            return None

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


def client_key(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for")
    if fwd:
        return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def enforce(limiter: RateLimiter, request: Request, bucket: str, limit: int) -> None:
    retry = limiter.hit(client_key(request), bucket, limit)
    if retry is not None:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Rate limit exceeded for {bucket}; try again in {int(retry) + 1}s.",
            headers={"Retry-After": str(int(retry) + 1)},
        )
