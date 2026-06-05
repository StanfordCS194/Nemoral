from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def derive_extraction_schema(handoff: dict[str, Any]) -> dict[str, Any]:
    config = handoff.get("config", {}) if isinstance(handoff.get("config"), dict) else {}
    explicit_schema = config.get("data_schema") or handoff.get("target_schema")
    if isinstance(explicit_schema, dict):
        return _normalize_explicit_schema(explicit_schema)

    training = config.get("training_procedure", {}) if isinstance(config.get("training_procedure"), dict) else {}
    task_type = str(training.get("task_type") or "text_classification")
    task_key = task_type.replace("-", "_")

    label_space = _derive_label_space(handoff)
    if "classification" in task_key:
        return {
            "schema_version": "extraction_schema.v1",
            "task_type": task_type,
            "example_unit": "one labeled text example",
            "input_fields": ["text"],
            "output_fields": ["label"],
            "label_space": label_space,
        }
    if task_key in {"qa", "question_answering"}:
        return {
            "schema_version": "extraction_schema.v1",
            "task_type": task_type,
            "example_unit": "one question answering example",
            "input_fields": ["question"],
            "output_fields": ["answer"],
            "label_space": [],
        }
    return {
        "schema_version": "extraction_schema.v1",
        "task_type": task_type,
        "example_unit": "one input output training example",
        "input_fields": ["input"],
        "output_fields": ["output"],
        "label_space": [],
    }


def merge_and_validate_examples(
    examples: list[dict[str, Any]],
    rejected_examples: list[dict[str, Any]],
    schema: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
    valid: list[dict[str, Any]] = []
    issues: list[str] = []
    seen: set[str] = set()
    label_space = {str(label) for label in schema.get("label_space", []) if str(label).strip()}

    for example in examples:
        if not isinstance(example, dict):
            continue
        if not _has_required_fields(example, schema):
            rejected_examples.append({"reason": "missing_required_fields", "raw": example})
            continue
        if label_space:
            output_field = schema["output_fields"][0]
            label_value = str(example["output"].get(output_field, "")).strip()
            if label_value and label_value not in label_space:
                rejected_examples.append({"reason": "label_outside_label_space", "raw": example})
                continue

        key = _dedupe_key(example)
        if key in seen:
            continue
        seen.add(key)
        valid.append(example)

    if not valid:
        issues.append("No valid structured examples were produced.")
    if rejected_examples:
        issues.append(f"Rejected {len(rejected_examples)} candidate examples during structuring.")

    total_considered = len(valid) + len(rejected_examples)
    accuracy_estimate = 0.0 if total_considered == 0 else len(valid) / float(total_considered)
    report = {
        "passed": bool(valid),
        "issues": issues,
        "sample_accuracy_estimate": round(accuracy_estimate, 4),
    }

    quality_notes = (
        f"Structured {len(valid)} examples from aggregated raw corpus. "
        f"Rejected {len(rejected_examples)} examples after schema validation."
    )
    return valid, report, quality_notes


def write_standard_dataset(
    examples: list[dict[str, Any]],
    output_dir: Path,
) -> tuple[dict[str, Any], dict[str, str]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train.jsonl"
    val_path = output_dir / "val.jsonl"
    test_path = output_dir / "test.jsonl"
    summary_path = output_dir / "summary.json"

    splits = {"train": [], "val": [], "test": []}
    for example in examples:
        split = _stable_split(example)
        splits[split].append(example)

    _write_jsonl(train_path, [_training_record(row) for row in splits["train"]])
    _write_jsonl(val_path, [_training_record(row) for row in splits["val"]])
    _write_jsonl(test_path, [_training_record(row) for row in splits["test"]])

    summary = {
        "train_size": len(splits["train"]),
        "val_size": len(splits["val"]),
        "test_size": len(splits["test"]),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    dataset = {
        "path": str(output_dir),
        "format": "jsonl",
        "training_format": "tinker_sft_input_output_jsonl",
        "record_schema": {
            "input_field": "input",
            "output_field": "output",
            "metadata_field": "metadata",
        },
        "train_size": len(splits["train"]),
        "val_size": len(splits["val"]),
        "test_size": len(splits["test"]),
    }
    artifacts = {
        "train": str(train_path),
        "val": str(val_path),
        "test": str(test_path),
        "summary": str(summary_path),
    }
    return dataset, artifacts


def _normalize_explicit_schema(explicit_schema: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": str(explicit_schema.get("schema_version") or "extraction_schema.v1"),
        "task_type": str(explicit_schema.get("task_type") or "custom"),
        "example_unit": str(explicit_schema.get("example_unit") or "one training example"),
        "input_fields": list(explicit_schema.get("input_fields") or ["input"]),
        "output_fields": list(explicit_schema.get("output_fields") or ["output"]),
        "label_space": list(explicit_schema.get("label_space") or []),
    }


def _derive_label_space(handoff: dict[str, Any]) -> list[str]:
    records = handoff.get("curation_payload", {}).get("records", [])
    candidates: list[str] = []
    seen: set[str] = set()
    for record in records:
        if not isinstance(record, dict):
            continue
        output_value = str(record.get("output") or "").strip()
        if not output_value or output_value in seen:
            continue
        seen.add(output_value)
        candidates.append(output_value)
        if len(candidates) >= 24:
            break
    return candidates


def _has_required_fields(example: dict[str, Any], schema: dict[str, Any]) -> bool:
    input_payload = example.get("input")
    output_payload = example.get("output")
    if not isinstance(input_payload, dict) or not isinstance(output_payload, dict):
        return False

    for field in schema["input_fields"]:
        if not str(input_payload.get(field, "")).strip():
            return False
    for field in schema["output_fields"]:
        if not str(output_payload.get(field, "")).strip():
            return False
    return True


def _dedupe_key(example: dict[str, Any]) -> str:
    canonical = json.dumps(
        {
            "input": example.get("input"),
            "output": example.get("output"),
        },
        sort_keys=True,
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _stable_split(example: dict[str, Any]) -> str:
    source_split = _source_split(example)
    if source_split is not None:
        return source_split

    canonical = _dedupe_key(example)
    bucket = int(canonical[:8], 16) % 100
    if bucket < 80:
        return "train"
    if bucket < 90:
        return "val"
    return "test"


def _source_split(example: dict[str, Any]) -> str | None:
    metadata = example.get("metadata")
    split = None
    if isinstance(metadata, dict):
        split = metadata.get("split")
        document_metadata = metadata.get("document_metadata")
        if split is None and isinstance(document_metadata, dict):
            split = document_metadata.get("split")

    if split is None:
        split = example.get("split")
    if split is None:
        return None

    normalized = str(split).strip().lower()
    if normalized in {"train", "training"}:
        return "train"
    if normalized in {"validation", "valid", "val", "dev", "eval"}:
        return "val"
    if normalized in {"test", "testing"}:
        return "test"
    return None


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    lines = [json.dumps(row, ensure_ascii=True) for row in rows]
    payload = "\n".join(lines)
    if payload:
        payload += "\n"
    path.write_text(payload, encoding="utf-8")


def _training_record(example: dict[str, Any]) -> dict[str, Any]:
    messages = example.get("messages")
    if isinstance(messages, list):
        return {"messages": messages}

    record = {
        "input": _payload_text(example.get("input")),
        "output": _payload_text(example.get("output")),
    }
    metadata = example.get("metadata")
    if isinstance(metadata, dict) and metadata:
        record["metadata"] = metadata
    for key in ("source_locator", "source_kind", "source_chunk_id", "source_doc_ids"):
        value = example.get(key)
        if value:
            record[key] = value
    return record


def _payload_text(payload: Any) -> str:
    if isinstance(payload, dict):
        values = [str(value).strip() for value in payload.values() if str(value).strip()]
        if len(values) == 1:
            return values[0]
        return json.dumps(payload, sort_keys=True, ensure_ascii=True)
    if payload is None:
        return ""
    return str(payload).strip()
