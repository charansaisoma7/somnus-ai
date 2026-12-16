"""SomnusAI API: FastAPI app factory.

uvicorn app.main:app --port 8000          # docs at /docs, schema at /openapi.json
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware

from app import __version__
from app.core.config import Settings, get_settings
from app.core.logging import configure_logging, request_id_var
from app.core.ratelimit import RateLimiter
from app.deps import Services
from app.routers import analyze, jobs, meta, results
from app.schemas import DISCLAIMER
from app.services.demo import DEMO_JOB_ID, DemoService
from app.services.engine import InferenceEngine
from app.services.jobs import JobService
from app.services.storage import MemoryStatusStore

log = logging.getLogger("somnus.api")


async def _janitor(services: Services) -> None:
    """Delete expired jobs and their files every minute."""
    ttl = services.settings.job_ttl_minutes * 60
    while True:
        await asyncio.sleep(60)
        if isinstance(services.jobs.statuses, MemoryStatusStore):
            services.jobs.statuses.purge_older_than(ttl)
        services.jobs.results.purge_older_than(ttl, keep={DEMO_JOB_ID})


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.log_json)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        engine = InferenceEngine(settings.model_dir)
        job_service = JobService.from_settings(settings, engine)
        services = Services(
            settings=settings,
            engine=engine,
            jobs=job_service,
            demo=DemoService(settings.demo_dir, engine, job_service.results),
            limiter=RateLimiter(),
        )
        app.state.services = services
        janitor = asyncio.create_task(_janitor(services))
        log.info("api started", extra={"model_loaded": engine.loaded, "queue": job_service.backend})
        yield
        janitor.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await janitor
        job_service.shutdown()

    app = FastAPI(
        title="SomnusAI API",
        version=__version__,
        description=(
            "Automatic sleep staging from single-channel EEG (Sleep-EDF, Fpz-Cz).\n\n"
            f"**{DISCLAIMER}**"
        ),
        lifespan=lifespan,
        openapi_tags=[
            {"name": "analysis", "description": "Upload recordings and start jobs"},
            {"name": "jobs", "description": "Job progress (poll, SSE, WebSocket)"},
            {"name": "results", "description": "Hypnograms, statistics and EEG"},
            {"name": "meta", "description": "Health and model information"},
        ],
    )
    app.add_middleware(GZipMiddleware, minimum_size=2048)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID", "Retry-After"],
    )

    @app.middleware("http")
    async def access_log(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        token = request_id_var.set(rid)
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            request_id_var.reset(token)
        response.headers["X-Request-ID"] = rid
        response.headers["X-Content-Type-Options"] = "nosniff"
        log.info(
            "request",
            extra={
                "request_id": rid,
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "ms": round((time.perf_counter() - t0) * 1000, 1),
            },
        )
        return response

    for r in (analyze.router, jobs.router, results.router, meta.router):
        app.include_router(r)
    return app


app = create_app()
