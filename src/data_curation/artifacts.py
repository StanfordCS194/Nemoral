from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from src.runtime_context import get_output_root


def resolve_output_dir() -> Path:
    root = get_output_root()
    if root is not None:
        return root / "data_curation" / "artifacts"

    configured = os.getenv("DATA_CURATION_ARTIFACT_DIR", "").strip()
    if configured:
        return Path(configured)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return Path("artifacts") / "data_curation" / "runs" / f"{stamp}_{uuid4().hex[:8]}"


def write_run_manifest(
    output_dir: Path,
    *,
    handoff: dict[str, Any],
    schema: dict[str, Any],
    dataset: dict[str, Any],
    validation_report: dict[str, Any],
    artifact_paths: dict[str, str],
) -> str:
    manifest_path = output_dir / "manifest.json"
    payload = {
        "target_subagent": handoff.get("target_subagent"),
        "mode_used": handoff.get("mode_used"),
        "schema": schema,
        "dataset": dataset,
        "validation_report": validation_report,
        "artifacts": artifact_paths,
    }
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return str(manifest_path)


def write_human_readable_summary(
    output_dir: Path,
    *,
    handoff: dict[str, Any],
    schema: dict[str, Any],
    dataset: dict[str, Any],
    validation_report: dict[str, Any],
    artifact_paths: dict[str, str],
) -> str:
    summary_path = output_dir / "human_readable.md"
    lines = [
        "# Data Curation Run",
        "",
        f"- Target sub-agent: `{handoff.get('target_subagent')}`",
        f"- Mode used: `{handoff.get('mode_used')}`",
        f"- Task type: `{schema.get('task_type')}`",
        f"- Input fields: `{schema.get('input_fields')}`",
        f"- Output fields: `{schema.get('output_fields')}`",
        "",
        "## Dataset",
        "",
        f"- Format: `{dataset.get('format')}`",
        f"- Training format: `{dataset.get('training_format', 'jsonl')}`",
        f"- Path: `{dataset.get('path')}`",
        f"- Train rows: `{dataset.get('train_size')}`",
        f"- Val rows: `{dataset.get('val_size')}`",
        f"- Test rows: `{dataset.get('test_size')}`",
    ]
    record_schema = dataset.get("record_schema")
    if isinstance(record_schema, dict):
        lines.extend(
            [
                f"- Training input field: `{record_schema.get('input_field', 'input')}`",
                f"- Training output field: `{record_schema.get('output_field', 'output')}`",
            ]
        )
    lines.extend(
        [
            "",
            "## Validation",
            "",
            f"- Passed: `{validation_report.get('passed')}`",
            f"- Sample accuracy estimate: `{validation_report.get('sample_accuracy_estimate')}`",
        ]
    )
    issues = validation_report.get("issues", [])
    if issues:
        lines.extend(["", "## Issues", ""])
        for issue in issues:
            lines.append(f"- {issue}")

    lines.extend(
        [
            "",
            "## Artifacts",
            "",
            f"- Manifest: `{artifact_paths.get('manifest', output_dir / 'manifest.json')}`",
            f"- Train split: `{artifact_paths.get('train')}`",
            f"- Val split: `{artifact_paths.get('val')}`",
            f"- Test split: `{artifact_paths.get('test')}`",
            f"- Summary: `{artifact_paths.get('summary')}`",
        ]
    )
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(summary_path)


def write_result_bundle(output_dir: Path, result: dict[str, Any]) -> str:
    result_path = output_dir / "result.json"
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return str(result_path)


def update_latest_pointer(output_dir: Path, artifact_paths: dict[str, str]) -> str:
    root = get_output_root()
    if root is not None:
        latest_dir = root / "data_curation"
    else:
        latest_dir = output_dir.parent.parent if output_dir.parent.name == "runs" else output_dir.parent
    latest_dir.mkdir(parents=True, exist_ok=True)
    latest_path = latest_dir / "latest_run.json"
    latest_path.write_text(
        json.dumps(
            {
                "artifact_dir": str(output_dir),
                "manifest_path": artifact_paths.get("manifest"),
                "human_readable_path": artifact_paths.get("human_readable"),
                "result_path": artifact_paths.get("result"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return str(latest_path)
