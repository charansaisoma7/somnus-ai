"""Runtime settings, read from environment variables prefixed with ``SOMNUS_``."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SOMNUS_", env_file=".env", extra="ignore")

    env: str = "development"
    log_level: str = "INFO"
    log_json: bool = True

    model_dir: Path = REPO_ROOT / "ml" / "models"
    reports_dir: Path = REPO_ROOT / "reports"
    demo_dir: Path = Path(__file__).resolve().parents[1] / "demo"
    work_dir: Path = REPO_ROOT / ".somnus-work"

    max_upload_mb: int = Field(default=300, ge=1)
    job_ttl_minutes: int = Field(default=60, ge=1)
    max_concurrent_jobs: int = Field(default=2, ge=1)

    # Job queue: "local" runs analyses in a thread pool inside the API process;
    # "redis" enqueues them for `python -m app.worker` (docker-compose setup).
    queue_backend: str = "local"
    redis_url: str = "redis://localhost:6379/0"

    cors_origins: list[str] = ["http://localhost:3000", "http://127.0.0.1:3000"]
    rate_limit_analyze_per_min: int = 10
    rate_limit_default_per_min: int = 240

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    return Settings()
