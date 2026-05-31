"""Pydantic schemas for the browser-facing run API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class RunRequest(BaseModel):
    prompt: str = Field(min_length=10, max_length=2000)
    budget: float = Field(gt=0, le=500)
    task_type: Literal["classification", "regression", "fine-tuning"] = "fine-tuning"
    data_path: str | None = Field(default=None, max_length=1000)


class RunCreated(BaseModel):
    run_id: str
    status: Literal["running"]


class RunInferenceRequest(BaseModel):
    text: str = Field(min_length=1, max_length=8000)
    maxNewTokens: int = Field(default=16, ge=1, le=256)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)


class RunInferenceResponse(BaseModel):
    run_id: str
    modelName: str | None = None
    samplerPath: str | None = None
    taskType: str | None = None
    labelSpace: list[str] = Field(default_factory=list)
    promptUsed: str
    outputText: str
    predictedLabel: str | None = None


class PipelineStage(BaseModel):
    id: int
    label: str
    status: Literal["pending", "in-progress", "complete", "failed", "cancelled"]


class MetricPoint(BaseModel):
    loss: float
    accuracy: float
    primaryMetric: float | None = None
    primaryMetricLabel: str = "Primary Score"
    iteration: int


class IterationView(BaseModel):
    id: str
    experiment: str
    diff: str | None = None
    loss: float
    f1: float
    primaryMetric: float | None = None
    primaryMetricLabel: str = "Primary Score"
    status: Literal["KEPT", "REVERTED", "PENDING"]


class LogEntryView(BaseModel):
    time: str
    component: str
    message: str
    type: Literal["default", "success", "warning", "error"]


class ArtifactView(BaseModel):
    name: str
    label: str
    path: str | None = None
    exists: bool
    sizeBytes: int | None = None
    contentType: str
    downloadPath: str | None = None


class RunArtifactsView(BaseModel):
    modelPath: str | None = None
    checkpoints: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, Any] | None = None
    sample: dict[str, Any] | None = None
    files: list[ArtifactView] = Field(default_factory=list)


class RunProvenanceView(BaseModel):
    spendMode: str = "unknown"
    trainingBackend: str | None = None
    dataMode: str | None = None
    modeCFallback: str | None = None
    budgetPreflightSkipped: bool = False
    budgetSkipReason: str | None = None
    liveServices: list[str] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)



class DataPreviewView(BaseModel):
    mode: str
    record_count: int
    sample_records: list[dict[str, Any]] = Field(default_factory=list)
    schema_info: dict[str, Any] = Field(default_factory=dict)
    source_summary: str = ""

class RunState(BaseModel):
    run_id: str
    status: Literal["running", "awaiting_approval", "cancelling", "cancelled", "complete", "failed"]
    stage: int
    prompt: str
    budget: float
    taskType: Literal["classification", "regression", "fine-tuning"]
    dataPath: str | None = None
    costSpent: float
    metrics: list[MetricPoint]
    iterations: list[IterationView]
    logs: list[LogEntryView]
    stages: list[PipelineStage]
    artifacts: RunArtifactsView | None = None
    provenance: RunProvenanceView = Field(default_factory=RunProvenanceView)
    result: dict[str, Any] | None = None
    error: str | None = None
    dataPreview: DataPreviewView | None = None
