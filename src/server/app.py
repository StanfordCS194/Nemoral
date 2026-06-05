"""FastAPI bridge between the Vite frontend and the Manager graph.

The server deliberately keeps the v1 contract small: start a run, poll its
state, and surface the final Manager result. Detailed live log streaming can be
added later once observability emits run-scoped events.
"""

from __future__ import annotations

import io
import json
import math
import os
import threading
import time
import uuid
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from src.data_sources import looks_like_local_data_path, normalize_hf_dataset_source
from src.manager.manager import invoke_manager_graph
from src.runtime_context import (
    RunCancelled,
    cancellation_context,
    output_root,
    raise_if_cancelled,
)
from src.server.schemas import (
    ArtifactView,
    CostDetailsView,
    DataPreviewView,
    IterationView,
    LogEntryView,
    MetricPoint,
    MetricRunView,
    PipelineStage,
    RunArtifactsView,
    RunProvenanceView,
    RunCreated,
    RunInferenceRequest,
    RunInferenceResponse,
    RunRequest,
    RunState,
    TrainingProgressView,
)
from src.tinker_api.tinker_api import (
    TinkerAPIError,
    cancel_job,
    create_sampling_client,
    create_service_client,
    get_cumulative_spend,
    sample_text,
)


STAGE_LABELS = [
    "Manager Init",
    "Data Discovery",
    "Model Selection",
    "Training",
    "AutoResearch",
    "Finalization",
]
RUN_OUTPUT_ROOT = Path(os.getenv("MANAGER_RUN_OUTPUT_ROOT", "outputs/api-runs"))
ARTIFACT_DEFINITIONS = {
    "manifest": ("Manifest", "manifest.json", "application/json"),
    "metrics": ("Metrics", "metrics.json", "application/json"),
    "metrics_log": ("Metrics Log", "metrics.jsonl", "application/x-ndjson"),
    "sample": ("Sample", "sample.json", "application/json"),
    "diary": ("Research Diary", None, "application/x-ndjson"),
}
DATA_GENERATOR_ARTIFACT_DEFINITIONS = {
    "data_manifest": (
        "Data Manifest",
        "manifest",
        "artifact_manifest.json",
        "application/json",
    ),
    "data_handoff": (
        "Data Handoff",
        "handoff_payload",
        "raw_handoff_data.json",
        "application/json",
    ),
    "data_curation_report": (
        "Data Curation Report",
        "curation_human_readable",
        "human_readable.md",
        "text/markdown",
    ),
    "data_debug_context": (
        "Data Debug Context",
        "debug_context",
        "debug_context.json",
        "application/json",
    ),
    "data_source_report": (
        "Data Source Report",
        "source_human_readable",
        "source_human_readable.md",
        "text/markdown",
    ),
}
DATA_CURATION_ARTIFACT_DEFINITIONS = {
    "curation_manifest": (
        "Curation Manifest",
        "manifest",
        "manifest.json",
        "application/json",
    ),
    "curation_human_readable": (
        "Curation Summary",
        "human_readable",
        "human_readable.md",
        "text/markdown",
    ),
    "curation_result": (
        "Curation Result",
        "result",
        "result.json",
        "application/json",
    ),
    "curation_train": (
        "Curated Train Split",
        "train",
        "train.jsonl",
        "application/x-ndjson",
    ),
    "curation_val": (
        "Curated Val Split",
        "val",
        "val.jsonl",
        "application/x-ndjson",
    ),
    "curation_test": (
        "Curated Test Split",
        "test",
        "test.jsonl",
        "application/x-ndjson",
    ),
    "curation_summary": (
        "Curation Metrics Summary",
        "summary",
        "summary.json",
        "application/json",
    ),
}
ARTIFACT_BUNDLE_PATHS = {
    "manifest": "training/manifest.json",
    "metrics": "training/metrics.json",
    "metrics_log": "training/metrics.jsonl",
    "sample": "training/sample.json",
    "diary": "training/research_diary.jsonl",
    "data_manifest": "data/provenance/datagen_manifest.json",
    "data_handoff": "data/provenance/raw_handoff_data.json",
    "data_curation_report": "data/provenance/datagen_curation_report.md",
    "data_debug_context": "debug/debug_context.json",
    "data_source_report": "data/provenance/source_report.md",
    "curation_manifest": "data/finalized/manifest.json",
    "curation_human_readable": "data/finalized/human_readable.md",
    "curation_result": "data/finalized/result.json",
    "curation_train": "data/finalized/train.jsonl",
    "curation_val": "data/finalized/val.jsonl",
    "curation_test": "data/finalized/test.jsonl",
    "curation_summary": "data/finalized/summary.json",
}
LOCAL_DEV_ORIGIN_REGEX = r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$"


def _cors_origins_from_env() -> list[str]:
    origins = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]
    extra_origins = os.getenv("MANAGER_API_CORS_ORIGINS", "")
    for origin in extra_origins.split(","):
        normalized = origin.strip().rstrip("/")
        if normalized and normalized not in origins:
            origins.append(normalized)
    return origins


app = FastAPI(title="Nemoral ML Agent API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins_from_env(),
    allow_origin_regex=LOCAL_DEV_ORIGIN_REGEX,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

_STATIC_DIR = Path(__file__).parent.parent.parent / "static"


@dataclass
class _RunRecord:
    run_id: str
    request: RunRequest
    output_dir: Path
    status: str = "running"
    stage: int = 0
    cost_spent: float = 0.0
    metrics: list[MetricPoint] = field(default_factory=list)
    metric_runs: list[MetricRunView] = field(default_factory=list)
    iterations: list[IterationView] = field(default_factory=list)
    logs: list[LogEntryView] = field(default_factory=list)
    result: dict[str, Any] | None = None
    artifacts: RunArtifactsView | None = None
    artifact_paths: dict[str, Path] = field(default_factory=dict)
    artifact_content_types: dict[str, str] = field(default_factory=dict)
    error: str | None = None
    stages: list[PipelineStage] = field(default_factory=list)
    cancel_event: threading.Event = field(default_factory=threading.Event)
    approval_event: threading.Event = field(default_factory=threading.Event)
    data_preview: DataPreviewView | None = None
    active_tinker_jobs: set[str] = field(default_factory=set)
    last_progress_log_step: int = 0
    last_cost_log_bucket: int = -1
    worker_thread: threading.Thread | None = None


@dataclass(frozen=True)
class _InferenceContext:
    run_id: str
    sampler_path: str
    model_name: str | None
    prompt_used: str
    labels: list[str]
    task_type: str | None
    max_tokens: int
    temperature: float


_RUNS: dict[str, _RunRecord] = {}
_LOCK = threading.RLock()


def _initial_stages() -> list[PipelineStage]:
    return [
        PipelineStage(id=index, label=label, status="pending")
        for index, label in enumerate(STAGE_LABELS)
    ]


def _local_now() -> datetime:
    return datetime.now().astimezone()


def _time_label(moment: datetime | None = None) -> str:
    return (moment or _local_now()).strftime("%H:%M:%S")


def _append_log(record: _RunRecord, component: str, message: str, kind: str = "default") -> None:
    moment = _local_now()
    record.logs.append(
        LogEntryView(
            time=_time_label(moment),
            timestamp=moment.isoformat(),
            component=component,
            message=message,
            type=kind,
        ),
    )
    record.logs = record.logs[-100:]


def _compact_log_text(value: Any, limit: int = 120) -> str:
    text = " ".join(str(value).split())
    if len(text) <= limit:
        return text
    return f"{text[:limit - 1]}…"


def _is_terminal(record: _RunRecord) -> bool:
    return record.status in {"cancelled", "complete", "failed"}


def _mark_cancelled(record: _RunRecord, message: str = "Run cancelled") -> None:
    record.status = "cancelled"
    record.error = None
    _mark_current_stage_terminal(record, "cancelled")
    _append_log(record, "Manager", message, "warning")


def _request_cancel(record: _RunRecord) -> None:
    if _is_terminal(record):
        return
    record.cancel_event.set()
    for job_id in list(record.active_tinker_jobs):
        cancel_job(job_id)
    if record.status != "cancelling":
        record.status = "cancelling"
        _append_log(record, "Manager", "Cancellation requested", "warning")


def _copy_request_with_data_path(request: RunRequest, data_path: str | None) -> RunRequest:
    if hasattr(request, "model_copy"):
        return request.model_copy(update={"data_path": data_path})
    return request.copy(update={"data_path": data_path})


def _normalize_data_path_for_run(data_path: str | None) -> str | None:
    if data_path is None:
        return None

    value = data_path.strip()
    if not value:
        return None

    local_path = Path(value).expanduser()
    if local_path.exists():
        return str(local_path.resolve())

    if looks_like_local_data_path(value):
        raise HTTPException(
            status_code=400,
            detail="data_path must be an existing local path or Hugging Face source",
        )

    hf_source = normalize_hf_dataset_source(value)
    if hf_source:
        return hf_source

    raise HTTPException(
        status_code=400,
        detail="data_path must be an existing local path or Hugging Face source",
    )


def _archived_output_dir(run_id: str) -> Path | None:
    if not run_id or "/" in run_id or "\\" in run_id:
        return None
    output_dir = RUN_OUTPUT_ROOT / run_id
    if not output_dir.is_dir():
        return None
    try:
        output_dir.resolve().relative_to(RUN_OUTPUT_ROOT.resolve())
    except ValueError:
        return None
    return output_dir


def _request_from_archived_files(run_id: str, output_dir: Path) -> RunRequest:
    prompt = f"Archived training run {run_id}"
    budget = 50.0
    task_type = "fine-tuning"

    for row in _jsonl_rows(output_dir / "decisions.jsonl"):
        snapshot = row.get("config_snapshot")
        if not isinstance(snapshot, dict):
            continue
        if isinstance(snapshot.get("prompt"), str) and snapshot["prompt"].strip():
            prompt = snapshot["prompt"].strip()
        try:
            budget = float(snapshot.get("compute_budget") or budget)
        except (TypeError, ValueError):
            pass
        procedure = snapshot.get("training_procedure")
        if isinstance(procedure, dict):
            raw_task_type = str(procedure.get("task_type") or "").strip().lower()
            if raw_task_type in {"classification", "regression"}:
                task_type = raw_task_type
            else:
                task_type = "fine-tuning"
        break

    data_path = None
    data_debug = _read_json_if_exists(
        output_dir / "data_generator" / "artifacts" / "debug_context.json"
    )
    source_metadata = data_debug.get("source_metadata") if isinstance(data_debug, dict) else None
    if isinstance(source_metadata, dict) and isinstance(source_metadata.get("data_path"), str):
        data_path = source_metadata["data_path"]

    budget = min(500.0, max(0.01, budget))
    if len(prompt) > 2000:
        prompt = prompt[:2000]
    if len(prompt) < 10:
        prompt = f"Archived training run {run_id}"
    return RunRequest(
        prompt=prompt,
        budget=budget,
        task_type=task_type,  # type: ignore[arg-type]
        data_path=data_path,
    )


def _archived_status_from_files(output_dir: Path) -> str:
    latest = None
    experiment_root = output_dir / "experiments"
    if experiment_root.is_dir():
        dirs = sorted(
            [path for path in experiment_root.iterdir() if path.is_dir()],
            key=lambda path: path.stat().st_mtime,
        )
        latest = dirs[-1] if dirs else None
    manifest = _read_json_if_exists(latest / "manifest.json") if latest else None
    status = str((manifest or {}).get("status") or "").strip().upper()
    if status == "FAILED":
        return "failed"
    if status == "CANCELLED":
        return "cancelled"
    return "complete"


def _load_archived_record(run_id: str) -> _RunRecord | None:
    output_dir = _archived_output_dir(run_id)
    if output_dir is None:
        return None

    status = _archived_status_from_files(output_dir)
    record = _RunRecord(
        run_id=run_id,
        request=_request_from_archived_files(run_id, output_dir),
        output_dir=output_dir,
        status=status,
        stage=4 if status in {"cancelled", "failed"} else len(STAGE_LABELS) - 1,
        stages=_initial_stages(),
    )
    if status == "complete":
        _complete_all_stages(record)
    else:
        _mark_current_stage_terminal(record, status)
    _refresh_record_from_files(record)
    return record


def _record_for_read(run_id: str) -> _RunRecord | None:
    record = _RUNS.get(run_id)
    if record is not None:
        return record
    record = _load_archived_record(run_id)
    if record is not None:
        _RUNS[run_id] = record
    return record


def _mark_stage(record: _RunRecord, stage: int, status: str = "in-progress") -> None:
    record.stage = stage
    updated = []
    for item in record.stages:
        if item.id < stage:
            updated.append(PipelineStage(id=item.id, label=item.label, status="complete"))
        elif item.id == stage:
            updated.append(PipelineStage(id=item.id, label=item.label, status=status))
        else:
            updated.append(PipelineStage(id=item.id, label=item.label, status="pending"))
    record.stages = updated


def _complete_all_stages(record: _RunRecord) -> None:
    record.stage = len(STAGE_LABELS) - 1
    record.stages = [
        PipelineStage(id=item.id, label=item.label, status="complete")
        for item in record.stages
    ]


def _mark_current_stage_terminal(record: _RunRecord, status: str) -> None:
    def stage_status(item: PipelineStage) -> str:
        if item.id < record.stage:
            return "complete"
        if item.id == record.stage:
            return status
        return "pending"

    record.stages = [
        PipelineStage(id=item.id, label=item.label, status=stage_status(item))
        for item in record.stages
    ]


def _fail_current_stage(record: _RunRecord, message: str) -> None:
    record.status = "failed"
    record.error = message
    _mark_current_stage_terminal(record, "failed")
    _append_log(record, "Manager", message, "error")


def _primary_metric_value_and_label(
    metrics: dict[str, Any],
    *,
    scalar: Any = None,
) -> tuple[float | None, str]:
    for key, label in (
        ("accuracy", "Accuracy"),
        ("f1", "F1"),
        ("primary_metric", "Validation Score (CE/token)"),
    ):
        value = metrics.get(key)
        if value is None:
            continue
        try:
            score = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(score):
            return score, label

    if scalar is not None:
        try:
            score = float(scalar)
        except (TypeError, ValueError):
            score = math.nan
        if math.isfinite(score):
            return score, "Primary Score"
    return None, "Validation Score (CE/token)"


def _metric_from_result(result: dict[str, Any]) -> MetricPoint | None:
    score = result.get("metrics") or {}
    metrics = score.get("metrics") or {}
    primary_metric, primary_metric_label = _primary_metric_value_and_label(
        metrics,
        scalar=score.get("scalar"),
    )

    loss = metrics.get("val_loss")
    if loss is None:
        loss = metrics.get("train_loss")
    if loss is None:
        loss = max(0.0, 1.0 - primary_metric) if primary_metric is not None else 0.0

    return MetricPoint(
        loss=float(loss),
        accuracy=primary_metric if primary_metric is not None else 0.0,
        primaryMetric=primary_metric,
        primaryMetricLabel=primary_metric_label,
        iteration=1,
    )


def _iterations_from_diary(path: str | None) -> list[IterationView]:
    if not path:
        return []

    diary_path = Path(path)
    if not diary_path.exists():
        return []

    iterations: list[IterationView] = []
    for line in diary_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue

        if _is_budget_preflight_skip(row):
            continue

        metrics = row.get("metrics") or {}
        iteration = int(row.get("iteration") or len(iterations) + 1)
        decision = row.get("decision") or "PENDING"
        if decision not in {"KEPT", "REVERTED", "PENDING"}:
            decision = "PENDING"
        primary_metric, primary_metric_label = _primary_metric_value_and_label(metrics)

        iterations.append(
            IterationView(
                id=f"iter-{iteration}",
                experiment=str(row.get("hypothesis") or "AutoResearch iteration"),
                diff=row.get("patch"),
                loss=float(metrics.get("val_loss") or metrics.get("train_loss") or 0.0),
                f1=primary_metric if primary_metric is not None else 0.0,
                primaryMetric=primary_metric,
                primaryMetricLabel=primary_metric_label,
                status=decision,
            )
        )
    return list(reversed(iterations))


def _jsonl_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []

    rows: list[dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    for line in lines:
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def _coerce_log_datetime(timestamp: Any) -> datetime:
    if isinstance(timestamp, str) and timestamp.strip():
        value = timestamp.strip()
        if value.endswith("Z"):
            value = f"{value[:-1]}+00:00"
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError:
            parsed = None
        if parsed is not None:
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return parsed.astimezone()
    return _local_now()


def _log_sort_key(entry: LogEntryView) -> datetime:
    return _coerce_log_datetime(entry.timestamp or entry.time)


def _log_kind(level: Any) -> str:
    if level == "ERROR":
        return "error"
    if level == "WARN":
        return "warning"
    return "default"


def _logs_from_observability(record: _RunRecord) -> list[LogEntryView]:
    rows = _jsonl_rows(record.output_dir / "logs" / "run.jsonl")
    logs: list[LogEntryView] = []
    for row in rows[-100:]:
        if not row.get("message"):
            continue
        moment = _coerce_log_datetime(row.get("timestamp"))
        logs.append(
            LogEntryView(
                time=_time_label(moment),
                timestamp=moment.isoformat(),
                component=str(row.get("agent") or "System"),
                message=str(row.get("message") or ""),
                type=_log_kind(row.get("level")),
            )
        )
    return sorted(logs, key=_log_sort_key)


def _merge_logs(record: _RunRecord, file_logs: list[LogEntryView]) -> None:
    if not file_logs:
        return
    seen: set[tuple[str, str, str]] = set()
    merged: list[LogEntryView] = []
    for item in [*record.logs, *file_logs]:
        key = (item.component, item.message, item.type)
        if key in seen:
            continue
        seen.add(key)
        merged.append(item)
    record.logs = sorted(merged, key=_log_sort_key)[-100:]


def _cost_from_diary(path: Path) -> float:
    return sum(float(row.get("cost_usd") or 0.0) for row in _jsonl_rows(path))


def _manifest_cost_ledger(manifest: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(manifest, dict):
        return None
    ledger = manifest.get("cost_ledger")
    return ledger if isinstance(ledger, dict) else None


def _manifest_live_token_ledger_cost(manifest: dict[str, Any] | None) -> float | None:
    if not isinstance(manifest, dict):
        return None
    ledger = _manifest_cost_ledger(manifest)
    values = [
        ledger.get("total_live_token_ledger_cost_usd") if ledger else None,
        manifest.get("live_token_ledger_cost_usd"),
    ]
    for value in values:
        try:
            cost = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(cost):
            return cost
    return None


def _manifest_cost_unavailable_reason(manifest: dict[str, Any] | None) -> str | None:
    ledger = _manifest_cost_ledger(manifest)
    if not ledger:
        return None
    reason = ledger.get("unavailable_reason")
    return str(reason) if isinstance(reason, str) and reason.strip() else None


def _is_budget_preflight_skip(row: dict[str, Any] | None) -> bool:
    if not row:
        return False
    if row.get("budget_preflight_skipped") is True:
        return True
    note = str(row.get("notes") or row.get("reason") or "").lower()
    return "budget preflight" in note and "skipped" in note


def _experiment_dirs(record: _RunRecord) -> list[Path]:
    root = record.output_dir / "experiments"
    if not root.is_dir():
        return []
    return sorted(
        [path for path in root.iterdir() if path.is_dir()],
        key=lambda path: path.stat().st_mtime,
    )


def _latest_experiment_dir(record: _RunRecord) -> Path | None:
    dirs = _experiment_dirs(record)
    return dirs[-1] if dirs else None


def _has_complete_experiment_artifacts(run_dir: Path) -> bool:
    return all(
        (run_dir / filename).is_file()
        for name, (_, filename, _) in ARTIFACT_DEFINITIONS.items()
        if name != "diary" and filename is not None
    )


def _experiment_manifest(run_dir: Path) -> dict[str, Any] | None:
    return _read_json_if_exists(run_dir / "manifest.json")


def _has_usable_checkpoint_artifacts(run_dir: Path) -> bool:
    if not _has_complete_experiment_artifacts(run_dir):
        return False
    manifest = _experiment_manifest(run_dir)
    if not isinstance(manifest, dict):
        return False
    status = str(manifest.get("status") or "").strip().upper()
    if status in {"CANCELLED", "FAILED"}:
        return False
    checkpoints = manifest.get("checkpoints")
    if not isinstance(checkpoints, dict):
        return False
    return any(
        isinstance(checkpoints.get(key), str) and checkpoints[key].strip()
        for key in (
            "sampler_path",
            "state_path",
            "best_sampler_path",
            "best_checkpoint_path",
            "best_state_path",
        )
    )


def _latest_artifact_experiment_dir(record: _RunRecord) -> Path | None:
    for run_dir in reversed(_experiment_dirs(record)):
        if _has_complete_experiment_artifacts(run_dir):
            return run_dir
    return None


def _best_usable_artifact_experiment_dir(record: _RunRecord) -> Path | None:
    runs = record.metric_runs or _metric_runs_from_experiments(record)
    candidates: list[tuple[float, int, Path]] = []

    for run in runs:
        if not run.artifactPath:
            continue
        run_dir = Path(run.artifactPath)
        if not _has_usable_checkpoint_artifacts(run_dir):
            continue
        status = str(run.status or "").upper()
        if status in {"REVERTED", "RUNNING", "PENDING", "FAILED", "CANCELLED"}:
            continue
        score = run.bestValidationScore
        if score is None:
            score = run.finalPrimaryMetric
        if score is None:
            best_point = _best_primary_metric_point(run.metrics)
            score = best_point.primaryMetric if best_point else None
        try:
            score_value = float(score)
        except (TypeError, ValueError):
            score_value = -math.inf
        if not math.isfinite(score_value):
            score_value = -math.inf
        candidates.append((score_value, run.runIndex, run_dir))

    if candidates:
        return max(candidates, key=lambda item: (item[0], item[1]))[2]

    for run_dir in reversed(_experiment_dirs(record)):
        if _has_usable_checkpoint_artifacts(run_dir):
            return run_dir
    return None


def _selected_artifact_experiment_dir(record: _RunRecord) -> Path | None:
    if record.status in {"cancelled", "failed", "complete"}:
        return _best_usable_artifact_experiment_dir(record) or _latest_artifact_experiment_dir(record)
    return _latest_artifact_experiment_dir(record)


def _metric_point(row: dict[str, Any], iteration: int) -> MetricPoint | None:
    loss = row.get("train_loss", row.get("val_loss"))
    primary_metric, primary_metric_label = _primary_metric_value_and_label(row)
    step = row.get("step", iteration)
    try:
        step_value = int(step)
    except (TypeError, ValueError):
        step_value = iteration
    try:
        loss_value = float(loss)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(loss_value):
        return None
    return MetricPoint(
        loss=loss_value,
        accuracy=primary_metric if primary_metric is not None else 0.0,
        primaryMetric=primary_metric,
        primaryMetricLabel=primary_metric_label,
        iteration=step_value,
    )


def _metric_rows_from_experiment(run_dir: Path) -> list[dict[str, Any]]:
    rows = _jsonl_rows(run_dir / "metrics.jsonl")
    if rows:
        return rows
    metrics = _read_json_if_exists(run_dir / "metrics.json")
    return [metrics] if metrics else []


def _run_index_from_experiment_dir(run_dir: Path, fallback: int) -> tuple[int, str]:
    name = run_dir.name
    if "baseline" in name:
        return 0, "baseline"
    marker = "autoresearch-iteration-"
    if name.startswith(marker):
        token = name[len(marker):].split("-", 1)[0]
        try:
            return int(token) + 1, "candidate"
        except ValueError:
            pass
    return fallback, "training"


def _diary_rows_by_iteration(path: Path) -> dict[int, dict[str, Any]]:
    rows: dict[int, dict[str, Any]] = {}
    for row in _jsonl_rows(path):
        if _is_budget_preflight_skip(row):
            continue
        try:
            iteration = int(row.get("iteration"))
        except (TypeError, ValueError):
            continue
        rows[iteration] = row
    return rows


def _best_primary_metric_point(points: list[MetricPoint]) -> MetricPoint | None:
    best: MetricPoint | None = None
    for point in points:
        value = point.primaryMetric
        if value is None or not math.isfinite(value):
            continue
        if best is None or value > (best.primaryMetric if best.primaryMetric is not None else -math.inf):
            best = point
    return best


def _checkpoint_value(checkpoints: dict[str, Any], *keys: str) -> str | None:
    for key in keys:
        value = checkpoints.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


def _manifest_int(manifest: dict[str, Any], *keys: str) -> int | None:
    for key in keys:
        try:
            value = int(manifest.get(key))
        except (TypeError, ValueError):
            continue
        if value >= 0:
            return value
    return None


def _manifest_runtime_seconds(manifest: dict[str, Any]) -> float | None:
    for key in ("runtime_seconds", "runtimeSeconds", "duration_seconds", "elapsed_seconds"):
        try:
            value = float(manifest.get(key))
        except (TypeError, ValueError):
            continue
        if math.isfinite(value) and value >= 0:
            return value

    started = manifest.get("started_at") or manifest.get("startedAt")
    completed = manifest.get("completed_at") or manifest.get("completedAt")
    if not isinstance(started, str) or not isinstance(completed, str):
        return None
    try:
        start_time = datetime.fromisoformat(started.replace("Z", "+00:00"))
        completed_time = datetime.fromisoformat(completed.replace("Z", "+00:00"))
    except ValueError:
        return None
    seconds = (completed_time - start_time).total_seconds()
    return seconds if math.isfinite(seconds) and seconds >= 0 else None


def _manifest_run_metadata(manifest: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(manifest, dict):
        return {}
    metadata = manifest.get("run_metadata")
    return metadata if isinstance(metadata, dict) else {}


def _manifest_string(metadata: dict[str, Any], *keys: str) -> str | None:
    for key in keys:
        value = metadata.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _autoresearch_reason(kind: str, status: str | None, diary_row: dict[str, Any] | None) -> str | None:
    if kind == "baseline":
        return "baseline"
    text = ""
    if isinstance(diary_row, dict):
        for key in ("reason", "notes", "error"):
            value = diary_row.get(key)
            if isinstance(value, str) and value.strip():
                text = value.strip()
                break
    lowered = text.lower()
    if "budget" in lowered:
        return "budget stopped"
    if "fail" in lowered or "error" in lowered:
        return "failed"
    if "no improvement" in lowered:
        return "no improvement"
    if "best" in lowered or (status and status.upper() == "KEPT"):
        return "best so far"
    if status and status.upper() == "REVERTED":
        return "no improvement"
    return text or None


def _metric_runs_from_experiments(record: _RunRecord) -> list[MetricRunView]:
    diary_rows = _diary_rows_by_iteration(record.output_dir / "logs" / "research_diary.jsonl")
    runs: list[MetricRunView] = []

    for fallback_index, run_dir in enumerate(_experiment_dirs(record)):
        manifest = _read_json_if_exists(run_dir / "manifest.json")
        if _is_budget_preflight_skip(manifest):
            continue

        run_index, kind = _run_index_from_experiment_dir(run_dir, fallback_index)
        rows = [
            row for row in _metric_rows_from_experiment(run_dir)
            if not _is_budget_preflight_skip(row)
        ]
        points = [
            point for idx, row in enumerate(rows, start=1)
            if (point := _metric_point(row, idx))
        ]
        if not points:
            continue

        diary_row = diary_rows.get(run_index) if kind == "candidate" else None
        run_metadata = _manifest_run_metadata(manifest)
        checkpoints = manifest.get("checkpoints") if isinstance(manifest, dict) else None
        checkpoints = checkpoints if isinstance(checkpoints, dict) else {}
        final = points[-1]
        best_point = _best_primary_metric_point(points)
        best_metric = best_point.primaryMetric if best_point else final.primaryMetric
        status = (
            str(diary_row.get("decision"))
            if isinstance(diary_row, dict) and diary_row.get("decision")
            else ("BASELINE" if kind == "baseline" else None)
        )
        if status is None and kind == "candidate":
            manifest_status = str(manifest.get("status", "")).upper() if isinstance(manifest, dict) else ""
            if manifest_status in {"RUNNING", "PENDING"}:
                status = "RUNNING"
            elif manifest_status in {"CANCELLED", "FAILED"}:
                status = manifest_status
            else:
                status = None
            if status is None:
                status = _manifest_string(run_metadata, "decision")
        label = "Run 0 · Baseline" if kind == "baseline" else f"Run {run_index} · AutoResearch #{run_index}"
        if kind == "training":
            label = f"Run {run_index}"

        cost_usd = None
        if isinstance(diary_row, dict):
            try:
                cost_usd = float(diary_row.get("cost_usd"))
            except (TypeError, ValueError):
                cost_usd = None
        if cost_usd is None and isinstance(manifest, dict):
            ledger_cost = _manifest_live_token_ledger_cost(manifest)
            if ledger_cost is not None:
                cost_usd = ledger_cost
            for key in ("accounted_cost_usd", "cost_usd"):
                if cost_usd is not None:
                    break
                try:
                    value = float(manifest.get(key))
                except (TypeError, ValueError):
                    continue
                if math.isfinite(value):
                    cost_usd = value
                    break

        model_name = None
        runtime_seconds = None
        if isinstance(manifest, dict):
            if isinstance(manifest.get("model_name"), str):
                model_name = manifest["model_name"]
            runtime_seconds = _manifest_runtime_seconds(manifest)

        runs.append(
            MetricRunView(
                id=f"{kind}-{run_index}-{run_dir.name}",
                label=label,
                runId=str(manifest.get("run_id")) if isinstance(manifest, dict) and manifest.get("run_id") else run_dir.name,
                runIndex=run_index,
                kind=kind,  # type: ignore[arg-type]
                status=status,
                experiment=(
                    str(diary_row.get("hypothesis"))
                    if isinstance(diary_row, dict) and diary_row.get("hypothesis")
                    else (
                        _manifest_string(run_metadata, "hypothesis", "experiment")
                        or ("Unmodified baseline training run" if kind == "baseline" else None)
                    )
                ),
                reason=_autoresearch_reason(kind, status, diary_row if isinstance(diary_row, dict) else None),
                diff=(
                    str(diary_row.get("patch"))
                    if isinstance(diary_row, dict) and diary_row.get("patch")
                    else _manifest_string(run_metadata, "patch", "diff")
                ),
                costUsd=cost_usd,
                costUnavailableReason=(
                    _manifest_cost_unavailable_reason(manifest)
                    or (
                        "live token ledger has not recorded tokens yet"
                        if status == "RUNNING" and cost_usd is None
                        else None
                    )
                ),
                runtimeSeconds=runtime_seconds,
                maxSteps=_manifest_int(manifest, "target_steps", "max_steps") if isinstance(manifest, dict) else None,
                completedSteps=(
                    _manifest_int(manifest, "completed_steps")
                    if isinstance(manifest, dict)
                    else len(points)
                ) or len(points),
                modelName=model_name,
                finalLoss=final.loss,
                finalPrimaryMetric=best_metric,
                bestValidationScore=best_metric,
                bestStep=best_point.iteration if best_point else None,
                primaryMetricLabel=(best_point.primaryMetricLabel if best_point else final.primaryMetricLabel),
                artifactPath=str(run_dir),
                initialCheckpointPath=_checkpoint_value(
                    checkpoints,
                    "initial_checkpoint_path",
                    "initial_state_path",
                    "initial_sampler_path",
                    "base_checkpoint_path",
                    "base_sampler_path",
                ),
                bestCheckpointPath=_checkpoint_value(
                    checkpoints,
                    "best_checkpoint_path",
                    "best_state_path",
                ),
                bestSamplerPath=_checkpoint_value(checkpoints, "best_sampler_path"),
                samplerPath=str(checkpoints.get("sampler_path")) if checkpoints.get("sampler_path") else None,
                statePath=str(checkpoints.get("state_path")) if checkpoints.get("state_path") else None,
                metrics=points,
            )
        )

    return sorted(runs, key=lambda run: run.runIndex)


def _flatten_metric_runs(runs: list[MetricRunView]) -> list[MetricPoint]:
    points: list[MetricPoint] = []
    for run in runs:
        points.extend(run.metrics)
    return points[-100:]


def _metrics_from_experiments(record: _RunRecord) -> list[MetricPoint]:
    return _flatten_metric_runs(_metric_runs_from_experiments(record))


def _read_decision_rows(record: _RunRecord) -> list[dict[str, Any]]:
    return _jsonl_rows(record.output_dir / "decisions.jsonl")


def _max_steps_from_decisions(record: _RunRecord) -> int | None:
    for row in reversed(_read_decision_rows(record)):
        config = row.get("config_snapshot")
        if not isinstance(config, dict):
            continue
        training = config.get("training_procedure")
        if not isinstance(training, dict):
            continue
        hyperparams = training.get("hyperparameters")
        if not isinstance(hyperparams, dict):
            continue
        max_steps = hyperparams.get("max_steps")
        try:
            value = int(max_steps)
        except (TypeError, ValueError):
            continue
        if value > 0:
            return value
    return None


def _max_steps_for_record(record: _RunRecord) -> int | None:
    manifest, _ = _latest_tinker_manifest(record)
    if isinstance(manifest, dict):
        max_steps = manifest.get("max_steps")
        try:
            value = int(max_steps)
        except (TypeError, ValueError):
            value = 0
        if value > 0:
            return value
    return _max_steps_from_decisions(record)


def _latest_metrics_mtime(record: _RunRecord) -> str | None:
    latest: float | None = None
    for run_dir in _experiment_dirs(record):
        path = run_dir / "metrics.jsonl"
        if not path.is_file():
            continue
        try:
            mtime = path.stat().st_mtime
        except OSError:
            continue
        latest = mtime if latest is None else max(latest, mtime)
    if latest is None:
        return None
    return datetime.fromtimestamp(latest).astimezone().isoformat()


def _training_progress_for_record(record: _RunRecord) -> TrainingProgressView | None:
    metrics = record.metric_runs[-1].metrics if record.metric_runs else record.metrics
    if not metrics:
        return None
    latest = metrics[-1]
    current_step = max(0, int(latest.iteration or len(metrics)))
    max_steps = _max_steps_for_record(record)
    percent = None
    if max_steps and max_steps > 0:
        percent = min(100.0, (current_step / max_steps) * 100.0)
    return TrainingProgressView(
        currentStep=current_step,
        maxSteps=max_steps,
        percentComplete=percent,
        latestLoss=latest.loss,
        latestPrimaryMetric=latest.primaryMetric,
        latestPrimaryMetricLabel=latest.primaryMetricLabel,
        lastUpdateTime=_latest_metrics_mtime(record),
        metricWindowCount=len(metrics),
        metricTotalCount=sum(len(run.metrics) for run in record.metric_runs) if record.metric_runs else max(current_step, len(metrics)),
    )


def _metric_run_cost_total(record: _RunRecord) -> float:
    metric_runs = record.metric_runs or _metric_runs_from_experiments(record)
    return sum(run.costUsd or 0.0 for run in metric_runs)


def _active_tinker_job_cost(record: _RunRecord) -> float:
    return sum(get_cumulative_spend(job_id) for job_id in record.active_tinker_jobs)


def _diary_cost_total(record: _RunRecord) -> float:
    diary_path = record.output_dir / "logs" / "research_diary.jsonl"
    return _cost_from_diary(diary_path) if diary_path.exists() else 0.0


def _result_cost(record: _RunRecord) -> float | None:
    if not isinstance(record.result, dict):
        return None
    cost = record.result.get("cost")
    if not isinstance(cost, dict):
        return None
    try:
        value = float(cost.get("total_usd"))
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _live_token_ledger_total(record: _RunRecord) -> float:
    metric_cost = _metric_run_cost_total(record)
    diary_cost = _diary_cost_total(record)
    active_cost = _active_tinker_job_cost(record)
    return max(record.cost_spent, metric_cost, diary_cost + active_cost, active_cost)


def _cost_unavailable_reason(record: _RunRecord) -> str | None:
    reasons = [
        run.costUnavailableReason
        for run in record.metric_runs
        if run.costUnavailableReason
    ]
    if reasons:
        return reasons[-1]
    if record.status in {"running", "awaiting_approval", "cancelling"}:
        return "live token ledger has not recorded tokens yet"
    return None


def _cost_details_for_record(record: _RunRecord) -> CostDetailsView:
    live_cost = _live_token_ledger_total(record)
    result_cost = _result_cost(record)
    if live_cost > 0 and record.status in {"running", "awaiting_approval", "cancelling"}:
        mode = "live_token_estimate"
    elif result_cost is not None:
        mode = "accounted_estimate"
    else:
        mode = "reported"
    return CostDetailsView(
        reportedUsd=record.cost_spent,
        liveTokenEstimatedUsd=live_cost if mode == "live_token_estimate" else None,
        accountedEstimatedUsd=result_cost,
        unavailableReason=_cost_unavailable_reason(record) if live_cost <= 0 else None,
        mode=mode,
    )


def _log_tinker_cost_update(record: _RunRecord) -> None:
    if record.status not in {"running", "awaiting_approval", "cancelling"}:
        return
    total_cost = _live_token_ledger_total(record)
    if total_cost <= 0:
        return
    bucket = int(total_cost / 0.25)
    if bucket <= record.last_cost_log_bucket:
        return
    record.last_cost_log_bucket = bucket
    run_cost = record.metric_runs[-1].costUsd if record.metric_runs else None
    if run_cost is None or run_cost <= 0:
        run_cost = _active_tinker_job_cost(record)
    _append_log(
        record,
        "TinkerAPI",
        f"Tinker cost update: run=${run_cost:.2f} total=${total_cost:.2f} budget=${record.request.budget:.2f}",
    )


def _log_training_progress(record: _RunRecord) -> None:
    progress = _training_progress_for_record(record)
    if progress is None or progress.currentStep <= 0:
        return
    max_steps = progress.maxSteps
    interval = 50 if (max_steps or progress.currentStep) >= 200 else 25
    target_step = (progress.currentStep // interval) * interval
    if max_steps and progress.currentStep >= max_steps:
        target_step = max_steps
    if target_step <= 0 or target_step <= record.last_progress_log_step:
        return

    record.last_progress_log_step = target_step
    loss = f"{progress.latestLoss:.4f}" if progress.latestLoss is not None else "unknown"
    score = (
        f"{progress.latestPrimaryMetric:.3f}"
        if progress.latestPrimaryMetric is not None
        else "unknown"
    )
    step_label = f"{target_step}/{max_steps}" if max_steps else str(target_step)
    _append_log(
        record,
        "TinkerAPI",
        f"Training progress: step {step_label}; train_ce_per_token={loss}; validation_score={score}",
    )


def _refresh_stage_from_files(record: _RunRecord, latest_experiment: Path | None) -> None:
    if _is_terminal(record):
        return
    if record.status == "awaiting_approval":
        if record.stage != 2:
            _mark_stage(record, 2)
        return

    stage = record.stage
    if (record.output_dir / "datasets" / "train_data.jsonl").exists():
        stage = max(stage, 2)
    # DataGen artifacts mean source data is ready for review; they do not mean
    # training has started.
    if (record.output_dir / "data_generator" / "latest_run.json").exists():
        stage = max(stage, 2)
    if latest_experiment and (
        (latest_experiment / "metrics.jsonl").exists()
        or (latest_experiment / "metrics.json").exists()
    ):
        stage = max(stage, 4)

    if stage > record.stage:
        _mark_stage(record, stage)


def _refresh_record_from_files(record: _RunRecord) -> None:
    _merge_logs(record, _logs_from_observability(record))

    diary_path = record.output_dir / "logs" / "research_diary.jsonl"
    if diary_path.exists():
        record.iterations = _iterations_from_diary(str(diary_path))
        record.cost_spent = max(record.cost_spent, _cost_from_diary(diary_path))

    metric_runs = _metric_runs_from_experiments(record)
    if metric_runs:
        record.metric_runs = metric_runs
        record.metrics = _flatten_metric_runs(metric_runs)
        record.cost_spent = max(record.cost_spent, _live_token_ledger_total(record))
        _log_training_progress(record)
        _log_tinker_cost_update(record)

    if not metric_runs:
        record.cost_spent = max(record.cost_spent, _live_token_ledger_total(record))
        _log_tinker_cost_update(record)

    latest_experiment = _latest_experiment_dir(record)
    artifact_experiment = _selected_artifact_experiment_dir(record)
    _refresh_stage_from_files(record, latest_experiment)
    if record.result is None:
        has_data_artifacts = bool(_data_generator_artifact_paths(record)) or bool(
            _data_curation_artifact_paths(record)
        )
    else:
        has_data_artifacts = False
    if record.result is None and (artifact_experiment or has_data_artifacts):
        record.artifacts = _artifacts_from_result(
            record,
            {
                "weights_path": str(artifact_experiment) if artifact_experiment else None,
                "research_diary_path": str(diary_path) if diary_path.exists() else None,
            },
        )


def _read_json_if_exists(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _env_flag_enabled(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _demo_stage_delay() -> None:
    try:
        seconds = float(os.getenv("API_DEMO_STAGE_DELAY_SECONDS", "0"))
    except ValueError:
        seconds = 0.0
    seconds = max(0.0, min(seconds, 10.0))
    if seconds > 0:
        time.sleep(seconds)


def _resolve_reported_path(record: _RunRecord, value: Any) -> Path | None:
    if not isinstance(value, str) or not value.strip():
        return None

    raw_path = Path(value).expanduser()
    if raw_path.is_absolute():
        return raw_path

    candidates = [
        raw_path,
        record.output_dir / raw_path,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return raw_path


def _artifact_view(
    *,
    run_id: str,
    name: str,
    label: str,
    path: Path | None,
    content_type: str,
    downloadable: bool,
) -> ArtifactView:
    exists = bool(path and path.is_file())
    return ArtifactView(
        name=name,
        label=label,
        path=str(path) if path else None,
        exists=exists,
        sizeBytes=path.stat().st_size if exists and path is not None else None,
        contentType=content_type,
        downloadPath=f"/api/runs/{run_id}/artifacts/{name}" if downloadable else None,
    )


def _is_run_artifact_path(record: _RunRecord, path: Path | None) -> bool:
    if path is None or not path.is_file():
        return False
    try:
        path.resolve().relative_to(record.output_dir.resolve())
    except ValueError:
        return False
    return True


def _is_run_artifact_dir(record: _RunRecord, path: Path | None) -> bool:
    if path is None or not path.is_dir():
        return False
    try:
        path.resolve().relative_to(record.output_dir.resolve())
    except ValueError:
        return False
    return True


def _path_is_within(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
    except ValueError:
        return False
    return True


def _latest_data_generator_manifest(record: _RunRecord) -> tuple[dict[str, Any] | None, Path | None]:
    latest = _read_json_if_exists(record.output_dir / "data_generator" / "latest_run.json")
    if not latest:
        return None, None

    manifest_path = _resolve_reported_path(record, latest.get("manifest_path"))
    if (
        not _is_run_artifact_path(record, manifest_path)
        or manifest_path is None
        or manifest_path.name != "artifact_manifest.json"
    ):
        return None, None
    return _read_json_if_exists(manifest_path), manifest_path


def _data_generator_artifact_dir(
    record: _RunRecord,
    manifest: dict[str, Any],
    manifest_path: Path,
) -> Path | None:
    artifact_dir = _resolve_reported_path(record, manifest.get("artifact_dir"))
    if not _is_run_artifact_dir(record, artifact_dir):
        artifact_dir = manifest_path.parent
    return artifact_dir if _is_run_artifact_dir(record, artifact_dir) else None


def _data_generator_artifact_paths(record: _RunRecord) -> dict[str, Path]:
    manifest, manifest_path = _latest_data_generator_manifest(record)
    if not manifest or manifest_path is None:
        return {}

    artifact_dir = _data_generator_artifact_dir(record, manifest, manifest_path)
    if artifact_dir is None:
        return {}

    files = manifest.get("files")
    files = files if isinstance(files, dict) else {}
    paths: dict[str, Path] = {"data_manifest": manifest_path}

    for name, (_, manifest_key, filename, _) in DATA_GENERATOR_ARTIFACT_DEFINITIONS.items():
        if name == "data_manifest":
            continue
        reported = files.get(manifest_key)
        path = _resolve_reported_path(record, reported) if reported else artifact_dir / filename
        if (
            _is_run_artifact_path(record, path)
            and path is not None
            and path.name == filename
            and _path_is_within(path, artifact_dir)
        ):
            paths[name] = path

    return paths


def _latest_data_curation_manifest(record: _RunRecord) -> tuple[dict[str, Any] | None, Path | None]:
    latest = _read_json_if_exists(record.output_dir / "data_curation" / "latest_run.json")
    if not latest:
        return None, None

    manifest_path = _resolve_reported_path(record, latest.get("manifest_path"))
    if (
        not _is_run_artifact_path(record, manifest_path)
        or manifest_path is None
        or manifest_path.name != "manifest.json"
    ):
        return None, None
    return _read_json_if_exists(manifest_path), manifest_path


def _data_curation_artifact_dir(
    record: _RunRecord,
    manifest_path: Path,
) -> Path | None:
    artifact_dir = manifest_path.parent
    return artifact_dir if _is_run_artifact_dir(record, artifact_dir) else None


def _data_curation_artifact_paths(record: _RunRecord, result: dict[str, Any] | None = None) -> dict[str, Path]:
    manifest, manifest_path = _latest_data_curation_manifest(record)
    artifact_dir: Path | None = None
    if manifest_path is not None:
        artifact_dir = _data_curation_artifact_dir(record, manifest_path)

    result_paths: dict[str, str] = {}
    if isinstance(result, dict):
        data_curation = result.get("data_curation")
        if isinstance(data_curation, dict):
            artifact_paths = data_curation.get("artifact_paths")
            if isinstance(artifact_paths, dict):
                result_paths = {
                    key: str(value)
                    for key, value in artifact_paths.items()
                    if isinstance(value, str)
                }

    paths: dict[str, Path] = {}
    if manifest_path is not None:
        paths["curation_manifest"] = manifest_path

    for name, (_, manifest_key, filename, _) in DATA_CURATION_ARTIFACT_DEFINITIONS.items():
        if name == "curation_manifest":
            continue
        reported = result_paths.get(manifest_key)
        path = _resolve_reported_path(record, reported) if reported else (
            artifact_dir / filename if artifact_dir else None
        )
        if (
            _is_run_artifact_path(record, path)
            and path is not None
            and path.name == filename
            and (artifact_dir is None or _path_is_within(path, artifact_dir))
        ):
            paths[name] = path

    return paths


def _artifacts_from_result(record: _RunRecord, result: dict[str, Any]) -> RunArtifactsView:
    model_path = _resolve_reported_path(record, result.get("weights_path"))
    diary_path = _resolve_reported_path(record, result.get("research_diary_path"))

    files: list[ArtifactView] = []
    artifact_paths: dict[str, Path] = {}
    artifact_content_types: dict[str, str] = {}

    for name, (label, filename, content_type) in ARTIFACT_DEFINITIONS.items():
        if name == "diary":
            path = diary_path
        else:
            path = model_path / filename if model_path and filename else None
        downloadable = _is_run_artifact_path(record, path)
        view = _artifact_view(
            run_id=record.run_id,
            name=name,
            label=label,
            path=path,
            content_type=content_type,
            downloadable=downloadable,
        )
        files.append(view)
        if downloadable and path is not None:
            artifact_paths[name] = path
            artifact_content_types[name] = content_type

    data_paths = _data_generator_artifact_paths(record)
    if data_paths:
        for name, (label, _, _, content_type) in DATA_GENERATOR_ARTIFACT_DEFINITIONS.items():
            path = data_paths.get(name)
            downloadable = _is_run_artifact_path(record, path)
            view = _artifact_view(
                run_id=record.run_id,
                name=name,
                label=label,
                path=path,
                content_type=content_type,
                downloadable=downloadable,
            )
            files.append(view)
            if downloadable and path is not None:
                artifact_paths[name] = path
                artifact_content_types[name] = content_type

    curation_paths = _data_curation_artifact_paths(record, result)
    if curation_paths:
        for name, (label, _, _, content_type) in DATA_CURATION_ARTIFACT_DEFINITIONS.items():
            path = curation_paths.get(name)
            downloadable = _is_run_artifact_path(record, path)
            view = _artifact_view(
                run_id=record.run_id,
                name=name,
                label=label,
                path=path,
                content_type=content_type,
                downloadable=downloadable,
            )
            files.append(view)
            if downloadable and path is not None:
                artifact_paths[name] = path
                artifact_content_types[name] = content_type

    manifest = _read_json_if_exists(artifact_paths.get("manifest"))
    checkpoints = manifest.get("checkpoints", {}) if manifest else {}
    metadata: dict[str, Any] = {}
    if isinstance(manifest, dict):
        for key in (
            "backend",
            "model_name",
            "renderer_name",
            "train_on_what",
            "training_examples",
            "split_examples",
            "heldout_eval",
            "max_steps",
            "completed_steps",
        ):
            if key in manifest:
                metadata[key] = manifest[key]
    metrics = _read_json_if_exists(artifact_paths.get("metrics"))
    sample = _read_json_if_exists(artifact_paths.get("sample"))

    record.artifact_paths = artifact_paths
    record.artifact_content_types = artifact_content_types
    return RunArtifactsView(
        modelPath=str(model_path) if model_path else None,
        checkpoints=checkpoints if isinstance(checkpoints, dict) else {},
        metadata=metadata,
        metrics=metrics,
        sample=sample,
        files=files,
    )


def _latest_tinker_manifest(record: _RunRecord) -> tuple[dict[str, Any] | None, Path | None]:
    path = record.artifact_paths.get("manifest")
    if path is None:
        run_dir = _selected_artifact_experiment_dir(record) or _latest_experiment_dir(record)
        path = run_dir / "manifest.json" if run_dir else None
    return _read_json_if_exists(path), path


def _latest_data_generator_debug(record: _RunRecord) -> tuple[dict[str, Any] | None, Path | None]:
    debug_path = _data_generator_artifact_paths(record).get("data_debug_context")
    if debug_path is None:
        return None, None
    return _read_json_if_exists(debug_path), debug_path


def _training_backend_from_manifest(manifest: dict[str, Any] | None) -> str | None:
    if not manifest:
        return None
    backend = manifest.get("backend") or manifest.get("training_backend")
    if isinstance(backend, str) and backend.strip():
        return backend.strip()

    checkpoints = manifest.get("checkpoints")
    if isinstance(checkpoints, dict):
        values = [str(value) for value in checkpoints.values() if value]
        if any(value.startswith("dry-run://") for value in values):
            return "dry_run"
        if any(value.startswith("tinker://") for value in values):
            return "tinker"
    return None


def _data_format_meta(debug: dict[str, Any] | None) -> dict[str, Any]:
    if not debug:
        return {}
    raw_data = debug.get("raw_data")
    if not isinstance(raw_data, dict):
        return {}
    format_meta = raw_data.get("format_meta")
    return format_meta if isinstance(format_meta, dict) else {}


def _provenance_for_record(record: _RunRecord) -> RunProvenanceView:
    manifest, manifest_path = _latest_tinker_manifest(record)
    data_debug, data_debug_path = _latest_data_generator_debug(record)

    training_backend = _training_backend_from_manifest(manifest)
    data_mode = None
    mode_c_fallback = None
    if data_debug:
        data_mode = data_debug.get("mode_used")
        mode_c_fallback = data_debug.get("mode_c_fallback")
        source_metadata = data_debug.get("source_metadata")
        if mode_c_fallback is None and isinstance(source_metadata, dict):
            mode_c_fallback = source_metadata.get("mode_c_fallback")

    budget_preflight_skipped = bool(manifest and manifest.get("budget_preflight_skipped"))
    cost = record.result.get("cost") if isinstance(record.result, dict) else None
    manifest_cost = manifest.get("cost") if isinstance(manifest, dict) else None
    budget_skip_reason = None
    if isinstance(manifest_cost, dict):
        budget_skip_reason = manifest_cost.get("termination_reason")
    if not budget_skip_reason and isinstance(cost, dict):
        budget_skip_reason = cost.get("termination_reason")
    if budget_skip_reason != "budget_limit":
        budget_skip_reason = None

    no_spend = _env_flag_enabled("NO_SPEND")
    backend_key = (training_backend or "").replace("-", "_").lower()
    configured_backend = os.getenv("TINKER_BACKEND", "").strip().replace("-", "_").lower()

    live_services: list[str] = []
    if not no_spend and backend_key in {"tinker", "tinker_sft"}:
        live_services.append("Tinker")

    format_meta = _data_format_meta(data_debug)
    if not no_spend and format_meta.get("search_backend"):
        live_services.append(str(format_meta["search_backend"]))
    if not no_spend and format_meta.get("teacher_used"):
        live_services.append("Teacher LLM")

    evidence: list[str] = []
    if _env_flag_enabled("NO_SPEND"):
        evidence.append("env:NO_SPEND=1")
    if configured_backend:
        evidence.append(f"env:TINKER_BACKEND={configured_backend}")
    if manifest_path and manifest_path.is_file():
        evidence.append(str(manifest_path))
    if data_debug_path and data_debug_path.is_file():
        evidence.append(str(data_debug_path))

    if no_spend:
        spend_mode = "no_spend"
    elif budget_preflight_skipped:
        spend_mode = "budget_skipped"
    elif backend_key == "dry_run" or configured_backend == "dry_run":
        spend_mode = "dry_run"
    elif live_services:
        spend_mode = "live"
    else:
        spend_mode = "local"

    return RunProvenanceView(
        spendMode=spend_mode,
        trainingBackend=training_backend,
        dataMode=str(data_mode) if data_mode else None,
        modeCFallback=str(mode_c_fallback) if mode_c_fallback else None,
        budgetPreflightSkipped=budget_preflight_skipped,
        budgetSkipReason=budget_skip_reason,
        liveServices=list(dict.fromkeys(live_services)),
        evidence=evidence,
    )


def _budget_preflight_skip_reason_from_result(
    record: _RunRecord,
    result: dict[str, Any],
) -> str | None:
    cost = result.get("cost") or {}
    if cost.get("termination_reason") != "budget_limit":
        return None

    model_path = _resolve_reported_path(record, result.get("weights_path"))
    manifest = _read_json_if_exists(model_path / "manifest.json") if model_path else None
    if not _is_budget_preflight_skip(manifest):
        return None

    reason = str((manifest or {}).get("budget_skip_reason") or "").strip()
    return reason or "budget preflight skipped the Tinker launch"


def _selected_training_terminal_state(
    record: _RunRecord,
    result: dict[str, Any],
) -> tuple[str | None, str | None]:
    model_path = _resolve_reported_path(record, result.get("weights_path"))
    manifest = _read_json_if_exists(model_path / "manifest.json") if model_path else None
    status = str((manifest or {}).get("status") or "").strip().upper()
    if status not in {"FAILED", "CANCELLED"}:
        return None, None

    reason = str(
        (manifest or {}).get("error")
        or (manifest or {}).get("reason")
        or (manifest or {}).get("status_reason")
        or ""
    ).strip()
    if not reason:
        reason = f"selected training artifact reported status {status}"
    return status.lower(), reason


def _store_manager_result(record: _RunRecord, result: dict[str, Any]) -> None:
    budget_skip_reason = _budget_preflight_skip_reason_from_result(record, result)
    terminal_status, terminal_reason = _selected_training_terminal_state(record, result)
    record.result = result
    result_cost = float((result.get("cost") or {}).get("total_usd") or 0.0)
    # Keep the highest cost seen — don't overwrite live-tracked cost with a zero result
    record.cost_spent = max(record.cost_spent, result_cost)
    metric = _metric_from_result(result)
    metric_runs = _metric_runs_from_experiments(record)
    if metric_runs:
        record.metric_runs = metric_runs
        record.metrics = _flatten_metric_runs(metric_runs)
    elif not budget_skip_reason and not record.metrics:
        record.metrics = [metric] if metric else []
    record.iterations = _iterations_from_diary(result.get("research_diary_path"))
    record.artifacts = _artifacts_from_result(record, result)
    _complete_all_stages(record)
    if budget_skip_reason:
        record.status = "cancelled"
        record.error = budget_skip_reason
        _append_log(
            record,
            "Manager",
            f"Training skipped by budget guard: {budget_skip_reason}",
            "warning",
        )
    elif terminal_status:
        record.status = terminal_status
        record.error = terminal_reason
        _append_log(
            record,
            "Manager",
            f"Training artifact ended with status {terminal_status}: {terminal_reason}",
            "error" if terminal_status == "failed" else "warning",
        )
    else:
        record.status = "complete"
        _append_log(record, "Manager", "Training pipeline complete", "success")


def _run_inference_prompt(
    text: str,
    schema: dict[str, Any] | None,
) -> tuple[str, list[str], str | None]:
    task_type = str((schema or {}).get("task_type") or "").strip() or None
    label_space = (schema or {}).get("label_space")
    labels = [str(label).strip() for label in label_space] if isinstance(label_space, list) else []
    labels = [label for label in labels if label]
    if task_type and "classification" in task_type and labels:
        prompt = (
            "You are a classifier. Respond with only one label from this exact set: "
            f"{', '.join(labels)}.\n\n"
            f"Text:\n{text}\n\n"
            "Label:"
        )
        return prompt, labels, task_type
    prompt = text
    return prompt, labels, task_type


def _normalize_prediction_label(output_text: str, labels: list[str]) -> str | None:
    candidate = output_text.strip()
    if not candidate or not labels:
        return None
    lowered = candidate.lower()
    for label in labels:
        if lowered == label.lower():
            return label
    for label in labels:
        if lowered.startswith(label.lower()):
            return label
    return None


def _prepare_inference_context(
    record: _RunRecord,
    request: RunInferenceRequest,
) -> _InferenceContext:
    manifest, _ = _latest_tinker_manifest(record)
    if not manifest:
        raise HTTPException(status_code=409, detail="training manifest is not available for this run")

    checkpoints = manifest.get("checkpoints")
    sampler_path = checkpoints.get("sampler_path") if isinstance(checkpoints, dict) else None
    if not isinstance(sampler_path, str) or not sampler_path.strip():
        raise HTTPException(status_code=409, detail="sampler checkpoint is not available for this run")
    if sampler_path.startswith("dry-run://"):
        raise HTTPException(
            status_code=409,
            detail="Live inference is unavailable for dry-run checkpoints. Run live Tinker training to test the saved sampler.",
        )

    curation_manifest, _ = _latest_data_curation_manifest(record)
    schema = curation_manifest.get("schema") if isinstance(curation_manifest, dict) else None
    schema = schema if isinstance(schema, dict) else None
    prompt_used, labels, task_type = _run_inference_prompt(request.text, schema)

    return _InferenceContext(
        run_id=record.run_id,
        sampler_path=sampler_path,
        model_name=str(manifest.get("model_name") or "") or None,
        prompt_used=prompt_used,
        labels=labels,
        task_type=task_type,
        max_tokens=request.maxNewTokens,
        temperature=request.temperature,
    )


def _run_inference_context(context: _InferenceContext) -> RunInferenceResponse:
    try:
        service_client = create_service_client()
        sampling_client = create_sampling_client(service_client, context.sampler_path)
        outputs = sample_text(
            sampling_client,
            context.prompt_used,
            num_samples=1,
            max_new_tokens=context.max_tokens,
            temperature=context.temperature,
            job_id=context.run_id,
            model_id=context.model_name,
        )
    except TinkerAPIError:
        raise

    output_text = outputs[0] if outputs else ""
    return RunInferenceResponse(
        run_id=context.run_id,
        modelName=context.model_name,
        samplerPath=context.sampler_path,
        taskType=context.task_type,
        labelSpace=context.labels,
        promptUsed=context.prompt_used,
        outputText=output_text,
        predictedLabel=_normalize_prediction_label(output_text, context.labels),
    )


def _inference_success_message(response: RunInferenceResponse) -> str:
    output = _compact_log_text(response.outputText or "", 120) or "<empty>"
    if response.predictedLabel:
        return f"Inference complete: prediction={response.predictedLabel}; output={output}"
    return f"Inference complete: output={output}"


def _build_data_preview(handoff: dict[str, Any]) -> DataPreviewView:
    """Build a DataPreviewView from a DataGen handoff dict."""
    mode = str(handoff.get("mode_used", "?"))
    curation = handoff.get("curation_payload") or {}
    records = curation.get("records") or []
    record_count = curation.get("record_count") or len(records)
    sample = records[:5] if isinstance(records, list) else []
    schema_info = handoff.get("schema") or curation.get("schema") or {}
    source_summary = (
        handoff.get("curation_human_readable") or
        f"Mode {mode} — {record_count} records"
    )
    if len(source_summary) > 300:
        source_summary = source_summary[:300] + "…"
    return DataPreviewView(
        mode=mode,
        record_count=int(record_count),
        sample_records=sample,
        schema_info=schema_info,
        source_summary=source_summary,
    )


def _run_manager(record: _RunRecord) -> None:
    with _LOCK:
        _mark_stage(record, 0)
        _append_log(record, "Manager", "Run accepted")
        if record.request.data_path:
            _append_log(record, "DataGen", f"Dataset source: {record.request.data_path}")
        _append_log(record, "Manager", "Manager graph is running")
    _demo_stage_delay()

    try:
        with output_root(record.output_dir), cancellation_context(
            record.cancel_event,
            record.active_tinker_jobs,
        ):
            from src.data_generator.graph import invoke_data_generator_graph
            from src.manager.manager import (
                build_orchestration_config,
                reason_about_task,
            )
            from src.hf_dataset_search import search_hf_datasets

            # ── Phase 1: reason + config ──────────────────────────────────
            raise_if_cancelled()
            has_data = bool(record.request.data_path)
            task_hint = record.request.task_type
            reasoning = reason_about_task(
                record.request.prompt,
                record.request.budget,
                has_data,
                task_type_hint=task_hint,
            )
            suggested_hf: list[str] = []
            if not has_data:
                matches = search_hf_datasets(
                    record.request.prompt,
                    task_type=reasoning.get("task_type"),
                    top_k=3,
                )
                suggested_hf = [m["id"] for m in matches]

            config = build_orchestration_config(
                reasoning,
                record.request.prompt,
                record.request.budget,
                has_data,
                suggested_hf_datasets=suggested_hf or None,
            )
            raise_if_cancelled()

            # ── Phase 2: data generation ──────────────────────────────────
            with _LOCK:
                _mark_stage(record, 1)
                _append_log(record, "DataGen", "Generating training data…")
            _demo_stage_delay()

            handoff = invoke_data_generator_graph(config, record.request.data_path)
            raise_if_cancelled()

            # ── Pause for approval ────────────────────────────────────────
            preview = _build_data_preview(handoff)
            with _LOCK:
                record.data_preview = preview
                record.status = "awaiting_approval"
                _mark_stage(record, 2)
                _append_log(
                    record, "Manager",
                    f"Data ready — {preview.record_count} records (Mode {preview.mode}). Awaiting your approval."
                )
            _demo_stage_delay()

            while not record.approval_event.is_set():
                if record.cancel_event.is_set():
                    raise RunCancelled()
                record.approval_event.wait(timeout=1.0)

            raise_if_cancelled()

            with _LOCK:
                record.status = "running"
                _append_log(record, "Manager", "Approved — starting training")
            _demo_stage_delay()

            # ── Phase 3: decision engine + autoresearch ───────────────────
            from src.manager.manager import orchestrate_node
            from src.types import ManagerState

            with _LOCK:
                _mark_stage(record, 3)
            _demo_stage_delay()

            fake_state: ManagerState = {
                "prompt": record.request.prompt,
                "budget": record.request.budget,
                "data_path": record.request.data_path,
                "has_data": has_data,
                "interactive_data_prompt": False,
                "task_type_hint": task_hint,
                "task_reasoning": reasoning,
                "suggested_hf_datasets": suggested_hf,
                "config": config,
                "result": None,
            }
            fake_state["_prefetched_handoff"] = handoff  # type: ignore[typeddict-unknown-key]

            result_dict = orchestrate_node(fake_state)
            result = result_dict.get("result") or {}
            raise_if_cancelled()

    except RunCancelled:
        with _LOCK:
            _refresh_record_from_files(record)
            _mark_cancelled(record)
        return
    except Exception as exc:
        with _LOCK:
            _refresh_record_from_files(record)
            _fail_current_stage(record, str(exc))
        return

    with _LOCK:
        _refresh_record_from_files(record)
        if record.cancel_event.is_set():
            _mark_cancelled(record)
        else:
            _store_manager_result(record, dict(result))


def _to_state(record: _RunRecord) -> RunState:
    return RunState(
        run_id=record.run_id,
        status=record.status,
        stage=record.stage,
        prompt=record.request.prompt,
        budget=record.request.budget,
        taskType=record.request.task_type,
        dataPath=record.request.data_path,
        costSpent=record.cost_spent,
        metrics=record.metrics,
        metricRuns=record.metric_runs,
        iterations=record.iterations,
        logs=record.logs,
        stages=record.stages,
        artifacts=record.artifacts,
        provenance=_provenance_for_record(record),
        costDetails=_cost_details_for_record(record),
        trainingProgress=_training_progress_for_record(record),
        result=record.result,
        error=record.error,
        dataPreview=record.data_preview,
    )


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/runs", response_model=RunCreated)
def create_run(request: RunRequest) -> RunCreated:
    normalized_data_path = _normalize_data_path_for_run(request.data_path)
    request = _copy_request_with_data_path(request, normalized_data_path)

    run_id = str(uuid.uuid4())
    output_dir = RUN_OUTPUT_ROOT / run_id
    record = _RunRecord(
        run_id=run_id,
        request=request,
        output_dir=output_dir,
        stages=_initial_stages(),
    )
    with _LOCK:
        _RUNS[run_id] = record

    thread = threading.Thread(target=_run_manager, args=(record,), daemon=True)
    record.worker_thread = thread
    thread.start()
    return RunCreated(run_id=run_id, status="running")


@app.get("/api/runs/{run_id}", response_model=RunState)
def get_run(run_id: str) -> RunState:
    with _LOCK:
        record = _record_for_read(run_id)
        if record is None:
            raise HTTPException(status_code=404, detail="run not found")
        _refresh_record_from_files(record)
        return _to_state(record)


@app.post("/api/runs/{run_id}/approve", response_model=RunState)
def approve_run(run_id: str) -> RunState:
    with _LOCK:
        record = _RUNS.get(run_id)
        if record is None:
            raise HTTPException(status_code=404, detail="run not found")
        if record.status != "awaiting_approval":
            raise HTTPException(status_code=409, detail="run is not awaiting approval")
        record.status = "running"
        record.approval_event.set()
        _refresh_record_from_files(record)
        return _to_state(record)


@app.post("/api/runs/{run_id}/cancel", response_model=RunState)
def cancel_run(run_id: str) -> RunState:
    with _LOCK:
        record = _RUNS.get(run_id)
        if record is None:
            raise HTTPException(status_code=404, detail="run not found")
        _request_cancel(record)
        _refresh_record_from_files(record)
        return _to_state(record)


@app.post("/api/runs/{run_id}/infer", response_model=RunInferenceResponse)
def infer_run(run_id: str, request: RunInferenceRequest) -> RunInferenceResponse:
    with _LOCK:
        record = _record_for_read(run_id)
        if record is None:
            raise HTTPException(status_code=404, detail="run not found")
        _refresh_record_from_files(record)
        if record.status != "complete":
            raise HTTPException(status_code=409, detail="run must be complete before inference is available")
        try:
            context = _prepare_inference_context(record, request)
        except HTTPException as exc:
            _append_log(
                record,
                "Inference",
                f"Inference unavailable: {_compact_log_text(exc.detail, 160)}",
                "warning" if exc.status_code == 409 else "error",
            )
            raise
        _append_log(
            record,
            "Inference",
            f"Inference request started for {len(request.text)} input character(s)",
        )
        _append_log(
            record,
            "TinkerAPI",
            f"Using sampler checkpoint: {_compact_log_text(context.sampler_path, 160)}",
        )
        _append_log(
            record,
            "Inference",
            f"Requested generation cap: max_tokens={context.max_tokens}, temperature={context.temperature:g}",
        )

    try:
        response = _run_inference_context(context)
    except TinkerAPIError as exc:
        with _LOCK:
            latest = _RUNS.get(run_id)
            if latest is not None:
                _append_log(
                    latest,
                    "Inference",
                    f"Tinker inference failed: {_compact_log_text(exc, 160)}",
                    "error",
                )
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    with _LOCK:
        latest = _RUNS.get(run_id)
        if latest is not None:
            _append_log(latest, "Inference", _inference_success_message(response), "success")
    return response


def _bundle_archive_name(artifact_name: str, path: Path) -> str:
    if artifact_name in ARTIFACT_BUNDLE_PATHS:
        return ARTIFACT_BUNDLE_PATHS[artifact_name]
    suffix = path.suffix or ".artifact"
    return f"artifacts/{artifact_name}{suffix}"


def _unique_archive_name(name: str, used_names: set[str]) -> str:
    if name not in used_names:
        used_names.add(name)
        return name

    stem = Path(name).with_suffix("")
    suffix = Path(name).suffix
    index = 2
    while f"{stem}-{index}{suffix}" in used_names:
        index += 1
    unique = f"{stem}-{index}{suffix}"
    used_names.add(unique)
    return unique


@app.get("/api/runs/{run_id}/artifacts.zip")
def get_run_artifact_bundle(run_id: str) -> Response:
    with _LOCK:
        record = _record_for_read(run_id)
        if record is None:
            raise HTTPException(status_code=404, detail="run not found")
        _refresh_record_from_files(record)
        entries = [
            (name, path)
            for name, path in record.artifact_paths.items()
            if _is_run_artifact_path(record, path) and path.is_file()
        ]
        checkpoints = record.artifacts.checkpoints if record.artifacts else {}
        checkpoint_payload = (
            json.dumps(checkpoints, indent=2, sort_keys=True).encode("utf-8")
            if checkpoints
            else None
        )

    if not entries and checkpoint_payload is None:
        raise HTTPException(status_code=404, detail="artifact bundle not found")

    used_names: set[str] = set()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        if checkpoint_payload is not None:
            bundle.writestr(_unique_archive_name("training/checkpoints.json", used_names), checkpoint_payload)
        for name, path in sorted(entries, key=lambda item: _bundle_archive_name(item[0], item[1])):
            archive_name = _unique_archive_name(_bundle_archive_name(name, path), used_names)
            bundle.write(path, arcname=archive_name)
    return Response(
        content=buffer.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{run_id}-artifacts.zip"'},
    )


@app.get("/api/runs/{run_id}/artifacts/{artifact_name}")
def get_run_artifact(run_id: str, artifact_name: str) -> FileResponse:
    with _LOCK:
        record = _record_for_read(run_id)
        if record is None:
            raise HTTPException(status_code=404, detail="run not found")
        if (
            artifact_name not in ARTIFACT_DEFINITIONS
            and artifact_name not in DATA_GENERATOR_ARTIFACT_DEFINITIONS
            and artifact_name not in DATA_CURATION_ARTIFACT_DEFINITIONS
        ):
            raise HTTPException(status_code=404, detail="artifact not found")
        _refresh_record_from_files(record)
        path = record.artifact_paths.get(artifact_name)
        content_type = record.artifact_content_types.get(artifact_name)

    if path is None or not path.is_file() or content_type is None:
        raise HTTPException(status_code=404, detail="artifact not found")
    return FileResponse(path, media_type=content_type, filename=path.name)


def _reset_runs_for_tests() -> None:
    with _LOCK:
        _RUNS.clear()


# ── Serve built frontend (MUST be registered last so API routes take priority) ──
if _STATIC_DIR.is_dir():
    app.mount("/assets", StaticFiles(directory=str(_STATIC_DIR / "assets")), name="assets")

    @app.get("/", response_class=HTMLResponse)
    @app.get("/{full_path:path}", response_class=HTMLResponse)
    def serve_frontend(full_path: str = "") -> HTMLResponse:
        index = _STATIC_DIR / "index.html"
        return HTMLResponse(content=index.read_text(), status_code=200)
