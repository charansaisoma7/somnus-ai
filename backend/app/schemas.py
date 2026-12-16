"""Pydantic request / response models (also drive the OpenAPI docs)."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field

DISCLAIMER = "Educational project. Not a medical device. Not for diagnosis or clinical use."


class JobState(StrEnum):
    queued = "queued"
    running = "running"
    done = "done"
    failed = "failed"


class PipelineStep(StrEnum):
    upload = "upload"
    reading = "reading"
    preprocessing = "preprocessing"
    inference = "inference"
    summarizing = "summarizing"
    complete = "complete"


class JobCreated(BaseModel):
    job_id: str
    status: JobState
    status_url: str
    events_url: str
    result_url: str


class JobStatus(BaseModel):
    job_id: str
    status: JobState
    step: PipelineStep
    progress: float = Field(ge=0, le=1, description="Overall progress 0..1")
    message: str = ""
    error: str | None = None
    filename: str | None = None
    created_at: datetime
    updated_at: datetime


class StageStat(BaseModel):
    minutes: float
    percent_of_tst: float | None = Field(
        None, description="Share of total sleep time (sleep stages only)"
    )
    epochs: int


class SleepStats(BaseModel):
    analysis_start_epoch: int = Field(0, description="First epoch of the analysed window")
    analysis_end_epoch: int = Field(0, description="End (exclusive) of the analysed window")
    auto_trimmed: bool = Field(
        False,
        description="True if the recording was > 12 h and statistics use the detected main "
        "sleep period (+/- 30 min) instead of the whole recording",
    )
    time_in_bed_min: float = Field(description="Length of the analysed window")
    total_sleep_time_min: float
    sleep_period_time_min: float = Field(description="Sleep onset to final awakening")
    sleep_efficiency_pct: float = Field(description="TST / time in bed x 100")
    sleep_onset_latency_min: float | None = Field(
        description="Recording start to the first epoch of any sleep stage"
    )
    n2_latency_min: float | None = Field(description="Recording start to the first N2 epoch")
    rem_latency_min: float | None = Field(description="Sleep onset to the first REM epoch")
    waso_min: float = Field(description="Wake after sleep onset (within the sleep period)")
    awakenings: int = Field(description="Wake bouts within the sleep period")
    stage_transitions: int
    stages: dict[str, StageStat]
    mean_confidence: float
    low_confidence_epochs: int = Field(description="Epochs whose top probability is < 0.5")


class ModelInfo(BaseModel):
    name: str
    version: str
    seq_len: int
    test_macro_f1: float | None = None
    test_kappa: float | None = None


class RecordingInfo(BaseModel):
    filename: str
    channel: str
    original_sfreq: float
    n_epochs: int
    duration_min: float


class EEGOverview(BaseModel):
    points_per_epoch: int
    min: list[float]
    max: list[float]


class Agreement(BaseModel):
    accuracy: float
    macro_f1: float
    kappa: float
    n_epochs: int


class AnalysisResult(BaseModel):
    job_id: str
    created_at: datetime
    disclaimer: str = DISCLAIMER
    epoch_sec: int = 30
    stages: list[str]
    model: ModelInfo
    recording: RecordingInfo
    hypnogram: list[int] = Field(description="Predicted stage index per 30 s epoch")
    probabilities: list[list[float]] = Field(description="Per-epoch class probabilities")
    confidence: list[float] = Field(description="Per-epoch max probability")
    stats: SleepStats
    eeg_overview: EEGOverview
    expert_hypnogram: list[int] | None = Field(
        None, description="Expert scoring (bundled demo night only; -1 = unscored)"
    )
    agreement: Agreement | None = None


class EpochSignal(BaseModel):
    index: int
    start_sec: float
    sfreq: int
    unit: str = "uV"
    samples: list[float]
    stage: str
    probabilities: list[float]


class Health(BaseModel):
    status: str
    model_loaded: bool
    model_version: str | None
    queue_backend: str
    version: str


class ErrorResponse(BaseModel):
    detail: str
