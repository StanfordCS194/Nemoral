from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from src.data_curation.artifacts import (
    resolve_output_dir,
    update_latest_pointer,
    write_human_readable_summary,
    write_result_bundle,
    write_run_manifest,
)
from src.data_curation.chunking import aggregate_raw_documents, chunk_documents
from src.data_curation import extractor
from src.data_curation.validators import (
    derive_extraction_schema,
    merge_and_validate_examples,
    write_standard_dataset,
)
from src.types import DataCurationState

_STRUCTURED_FAST_PATH_ENV = "DATA_CURATION_STRUCTURED_LOCAL_FAST_PATH"
_INPUT_KEYS = ("input", "prompt", "question", "content", "text", "utterance")
_TARGET_KEYS = ("output", "answer", "label", "target", "label_text", "intent")


def ingest_handoff_node(state: DataCurationState) -> dict[str, Any]:
    handoff = _load_handoff_payload(state.get("handoff"))
    config = handoff.get("config", {}) if isinstance(handoff.get("config"), dict) else {}
    print(
        "[data_curation] loaded handoff "
        f"mode={handoff.get('mode_used')} "
        f"records={len(handoff.get('curation_payload', {}).get('records', []))}"
    )
    return {
        "handoff": handoff,
        "config": config,
        "mode_used": handoff.get("mode_used"),
    }


def aggregate_raw_corpus_node(state: DataCurationState) -> dict[str, Any]:
    handoff = state["handoff"]
    raw_documents = aggregate_raw_documents(handoff)
    print(f"[data_curation] aggregated raw corpus docs={len(raw_documents)}")
    return {"raw_documents": raw_documents}


def derive_extraction_schema_node(state: DataCurationState) -> dict[str, Any]:
    schema = derive_extraction_schema(state["handoff"])
    print(
        "[data_curation] derived schema "
        f"task_type={schema.get('task_type')} "
        f"inputs={schema.get('input_fields')} "
        f"outputs={schema.get('output_fields')}"
    )
    return {"extraction_schema": schema}


def chunk_corpus_node(state: DataCurationState) -> dict[str, Any]:
    chunks = chunk_documents(state.get("raw_documents", []))
    max_chunks = _max_chunks_limit()
    if max_chunks is not None:
        original_count = len(chunks)
        chunks = chunks[:max_chunks]
        print(
            "[data_curation] applying chunk limit "
            f"requested={max_chunks} "
            f"using={len(chunks)} "
            f"original={original_count}"
        )
    print(f"[data_curation] chunked corpus chunks={len(chunks)}")
    return {"chunks": chunks}


def extract_structured_examples_node(state: DataCurationState) -> dict[str, Any]:
    schema = state["extraction_schema"]
    examples: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    chunks = state.get("chunks", [])

    print(f"[data_curation] extracting structured examples from {len(chunks)} chunks")

    for index, chunk in enumerate(chunks, start=1):
        print(
            "[data_curation] extracting "
            f"chunk={index}/{len(chunks)} "
            f"id={chunk.get('chunk_id')} "
            f"docs={len(chunk.get('documents', []))}"
        )
        try:
            extracted = extractor.extract_examples_from_chunk(chunk, schema)
        except Exception as exc:
            if not _continue_on_chunk_error():
                raise
            print(
                "[data_curation] chunk error "
                f"chunk={chunk.get('chunk_id')} "
                f"error={exc}"
            )
            rejected.append(
                {
                    "reason": "chunk_extraction_error",
                    "chunk_id": chunk.get("chunk_id"),
                    "error": str(exc),
                }
            )
            continue
        examples.extend(extracted.get("examples", []))
        rejected.extend(extracted.get("rejected", []))
        print(
            "[data_curation] extracted "
            f"chunk={chunk.get('chunk_id')} "
            f"examples={len(extracted.get('examples', []))} "
            f"rejected={len(extracted.get('rejected', []))}"
        )

    return {
        "extracted_examples": examples,
        "rejected_examples": rejected,
    }


def merge_and_validate_node(state: DataCurationState) -> dict[str, Any]:
    valid, report, quality_notes = merge_and_validate_examples(
        state.get("extracted_examples", []),
        list(state.get("rejected_examples", [])),
        state["extraction_schema"],
    )
    print(
        "[data_curation] validation "
        f"passed={report.get('passed')} "
        f"valid_examples={len(valid)} "
        f"issues={len(report.get('issues', []))}"
    )
    return {
        "extracted_examples": valid,
        "validation_report": report,
        "quality_notes": quality_notes,
    }


def write_dataset_node(state: DataCurationState) -> dict[str, Any]:
    output_dir = resolve_output_dir()
    dataset, artifact_paths = write_standard_dataset(state.get("extracted_examples", []), output_dir)
    manifest_path = write_run_manifest(
        output_dir,
        handoff=state["handoff"],
        schema=state["extraction_schema"],
        dataset=dataset,
        validation_report=state["validation_report"],
        artifact_paths=artifact_paths,
    )
    artifact_paths["manifest"] = manifest_path
    human_readable_path = write_human_readable_summary(
        output_dir,
        handoff=state["handoff"],
        schema=state["extraction_schema"],
        dataset=dataset,
        validation_report=state["validation_report"],
        artifact_paths=artifact_paths,
    )
    artifact_paths["human_readable"] = human_readable_path
    print(
        "[data_curation] wrote dataset "
        f"path={dataset.get('path')} "
        f"train={dataset.get('train_size')} "
        f"val={dataset.get('val_size')} "
        f"test={dataset.get('test_size')}"
    )
    return {
        "dataset": dataset,
        "artifact_paths": artifact_paths,
    }


def build_result_node(state: DataCurationState) -> dict[str, Any]:
    result = {
        "dataset": state["dataset"],
        "mode_used": str(state.get("mode_used") or "unknown"),
        "quality_notes": state.get("quality_notes", ""),
        "validation_report": state["validation_report"],
        "schema": state["extraction_schema"],
        "artifact_paths": state.get("artifact_paths", {}),
    }
    artifact_paths = dict(state.get("artifact_paths", {}))
    result_path = write_result_bundle(Path(state["dataset"]["path"]), result)
    artifact_paths["result"] = result_path
    latest_pointer = update_latest_pointer(Path(state["dataset"]["path"]), artifact_paths)
    artifact_paths["latest_run"] = latest_pointer
    result["artifact_paths"] = artifact_paths
    return {"artifact_paths": artifact_paths, "result": result}


def structured_local_handoff_result(raw_handoff: Any) -> dict[str, Any] | None:
    """Curate already-structured Mode A records without calling the live extractor."""
    if not _structured_fast_path_enabled():
        return None

    handoff = _load_handoff_payload(raw_handoff)
    if str(handoff.get("mode_used") or "").upper() != "A":
        return None

    schema = derive_extraction_schema(handoff)
    examples, rejected = _examples_from_structured_records(handoff, schema)
    if not examples:
        return None

    valid, report, quality_notes = merge_and_validate_examples(
        examples,
        rejected,
        schema,
    )
    output_dir = resolve_output_dir()
    dataset, artifact_paths = write_standard_dataset(valid, output_dir)
    manifest_path = write_run_manifest(
        output_dir,
        handoff=handoff,
        schema=schema,
        dataset=dataset,
        validation_report=report,
        artifact_paths=artifact_paths,
    )
    artifact_paths["manifest"] = manifest_path
    human_readable_path = write_human_readable_summary(
        output_dir,
        handoff=handoff,
        schema=schema,
        dataset=dataset,
        validation_report=report,
        artifact_paths=artifact_paths,
    )
    artifact_paths["human_readable"] = human_readable_path

    result = {
        "dataset": dataset,
        "mode_used": str(handoff.get("mode_used") or "unknown"),
        "quality_notes": f"{quality_notes} Curated by deterministic structured local fast path.",
        "validation_report": report,
        "schema": schema,
        "artifact_paths": artifact_paths,
    }
    result_path = write_result_bundle(Path(dataset["path"]), result)
    artifact_paths["result"] = result_path
    latest_pointer = update_latest_pointer(Path(dataset["path"]), artifact_paths)
    artifact_paths["latest_run"] = latest_pointer
    result["artifact_paths"] = artifact_paths
    print(
        "[data_curation] structured local fast path "
        f"records={len(examples)} "
        f"valid={len(valid)} "
        f"train={dataset.get('train_size')} "
        f"val={dataset.get('val_size')} "
        f"test={dataset.get('test_size')}"
    )
    return result


def _load_handoff_payload(raw_handoff: Any) -> dict[str, Any]:
    if isinstance(raw_handoff, dict):
        return raw_handoff

    if isinstance(raw_handoff, (str, Path)):
        path = Path(raw_handoff)
        return json.loads(path.read_text(encoding="utf-8"))

    raise TypeError("Data curation requires a handoff dict or path to a handoff JSON file.")


def _structured_fast_path_enabled() -> bool:
    raw_value = os.getenv(_STRUCTURED_FAST_PATH_ENV, "1").strip().lower()
    return raw_value not in {"0", "false", "no", "off", "disabled"}


def _examples_from_structured_records(
    handoff: dict[str, Any],
    schema: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    records = handoff.get("curation_payload", {}).get("records", [])
    if not isinstance(records, list):
        return [], [{"reason": "curation_payload_records_not_list"}]

    examples: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    input_field = str((schema.get("input_fields") or ["input"])[0])
    output_field = str((schema.get("output_fields") or ["output"])[0])
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            rejected.append({"reason": "record_not_object", "row": index})
            continue
        example = _structured_example_from_record(
            record,
            input_field=input_field,
            output_field=output_field,
        )
        if example is None:
            rejected.append(
                {
                    "reason": "missing_structured_input_or_output",
                    "record_id": record.get("record_id"),
                    "row": index,
                }
            )
            continue
        examples.append(example)
    return examples, rejected


def _structured_example_from_record(
    record: dict[str, Any],
    *,
    input_field: str,
    output_field: str,
) -> dict[str, Any] | None:
    user_text = _first_text(record, _INPUT_KEYS)
    target_text = _first_text(record, _TARGET_KEYS)
    if not user_text or not target_text:
        return None

    return {
        "input": {input_field: user_text},
        "output": {output_field: target_text},
        "evidence_span": user_text[:500],
        "confidence": 1.0,
        "source_chunk_id": record.get("record_id"),
        "source_doc_ids": [record.get("record_id")] if record.get("record_id") else [],
        "source_locator": record.get("source_locator"),
        "source_kind": record.get("source_kind") or "local",
        "metadata": {
            "extraction_method": "structured_local_fast_path",
            "document_metadata": record.get("metadata", {}),
        },
    }


def _first_text(record: dict[str, Any], keys: tuple[str, ...]) -> str:
    for key in keys:
        value = record.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def _max_chunks_limit() -> int | None:
    raw_value = os.getenv("DATA_CURATION_MAX_CHUNKS", "").strip()
    if not raw_value:
        return None
    try:
        parsed = int(raw_value)
    except ValueError:
        return None
    if parsed <= 0:
        return None
    return parsed


def _continue_on_chunk_error() -> bool:
    raw_value = os.getenv("DATA_CURATION_CONTINUE_ON_CHUNK_ERROR", "").strip().lower()
    return raw_value in {"1", "true", "yes", "on"}
