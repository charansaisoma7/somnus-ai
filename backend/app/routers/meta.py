"""Health check and model metadata (powers the frontend "Model" page)."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, Depends

from app import __version__
from app.deps import ServicesDep, default_limit
from app.schemas import DISCLAIMER, Health

router = APIRouter(prefix="/api", tags=["meta"])


@router.get("/health", response_model=Health, summary="Liveness / readiness")
async def health(services: ServicesDep) -> Health:
    return Health(
        status="ok" if services.engine.loaded else "degraded",
        model_loaded=services.engine.loaded,
        model_version=services.engine.version,
        queue_backend=services.jobs.backend,
        version=__version__,
    )


@router.get(
    "/model",
    dependencies=[Depends(default_limit)],
    summary="Model card summary: architecture, test metrics, confusion matrix, ablation",
)
async def model_info(services: ServicesDep) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    path = services.settings.reports_dir / "metrics.json"
    if path.exists():
        metrics = json.loads(path.read_text())
    baselines = {
        k: {f: v.get(f) for f in ("model", "macro_f1", "kappa", "accuracy", "per_class")}
        for k, v in metrics.items()
        if k.startswith("baseline_") and isinstance(v, dict)
    }
    return {
        "disclaimer": DISCLAIMER,
        "model": services.engine.meta,
        "evaluation": metrics.get("somnusnet"),
        "ablation": metrics.get("ablation_context_length"),
        "baselines": baselines,
    }
