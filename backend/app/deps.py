"""Dependency helpers: services live on ``app.state`` and are injected per request."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, Request

from app.core.config import Settings
from app.core.ratelimit import RateLimiter, enforce
from app.services.demo import DemoService
from app.services.engine import InferenceEngine
from app.services.jobs import JobService


@dataclass
class Services:
    settings: Settings
    engine: InferenceEngine
    jobs: JobService
    demo: DemoService
    limiter: RateLimiter


def get_services(request: Request) -> Services:
    services: Services = request.app.state.services
    return services


ServicesDep = Annotated[Services, Depends(get_services)]


def default_limit(request: Request, services: ServicesDep) -> None:
    enforce(services.limiter, request, "default", services.settings.rate_limit_default_per_min)


def analyze_limit(request: Request, services: ServicesDep) -> None:
    enforce(services.limiter, request, "analyze", services.settings.rate_limit_analyze_per_min)
