"""Teacher-backed structuring for Mode C web-acquired sources."""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from src.data_generator.mode_c.offline import mode_c_offline, mode_c_offline_reason
from src.data_generator.mode_c.synthetic import (
    DEFAULT_TEACHER_MODEL,
    determine_data_schema,
    morph_to_standard,
    _schema_labels,
    synthetic_quality_to_validation_report,
)
from src.data_generator.mode_c.task_hints import expected_label_instruction
from src.types import DataSchema, OrchestrationConfig, RawData, ValidationReport

DEFAULT_WEB_STRUCTURING_RECORDS = 120
DEFAULT_WEB_STRUCTURING_BATCH_SIZE = 8


@dataclass(frozen=True)
class WebStructuringResult:
    schema: DataSchema
    raw_data: RawData
    validation_report: ValidationReport
    teacher_used: bool


def structure_web_sources_for_sft(
    config: OrchestrationConfig | Mapping[str, Any],
    pages: Sequence[Mapping[str, Any]],
    *,
    teacher_client: Any = None,
    teacher_model: str = DEFAULT_TEACHER_MODEL,
    max_records: int | None = None,
) -> WebStructuringResult:
    """Turn raw web pages into trainable chat/SFT records when a teacher exists.

    Raw crawled pages are source material, not supervised data. This stage asks a
    teacher model to emit concrete input/output examples grounded in the source
    excerpts. If no teacher is available, the result is intentionally invalid so
    downstream curation will not train on targetless web records.
    """
    schema = determine_data_schema(
        config,
        teacher_client=teacher_client,
        teacher_model=teacher_model,
    )
    source_pages = [page for page in pages if _page_excerpt(page)]
    if not source_pages:
        return _unstructured_result(schema, pages, "No usable web page excerpts to structure.")

    if mode_c_offline():
        return _unstructured_result(
            schema,
            pages,
            f"Mode C web structuring disabled by {mode_c_offline_reason()}.",
        )

    client = teacher_client or _optional_anthropic_client()
    if client is None:
        return _unstructured_result(
            schema,
            pages,
            "Mode C web structuring requires a teacher client or ANTHROPIC_API_KEY.",
        )

    target_records = _target_web_structuring_records(config, max_records)
    try:
        records, repair_used = _request_teacher_records_batched(
            client,
            config,
            schema,
            source_pages,
            teacher_model,
            target_records,
        )
    except Exception as exc:
        if os.getenv("DATA_GENERATOR_WEB_STRUCTURING_STRICT") == "1":
            raise
        return _unstructured_result(schema, pages, f"Teacher web structuring failed: {exc}")

    raw = morph_to_standard(
        {
            "records": records,
            "format_meta": {
                "modality": "text",
                "file_type": "web_structured_chat_jsonl",
                "encoding": "utf-8",
                "schema": schema,
                "teacher_model": teacher_model,
                "teacher_used": True,
                "teacher_repair_used": repair_used,
                "source_record_count": len(source_pages),
                "requested_records": target_records,
            },
        },
        schema,
    )
    quality = raw["format_meta"]["quality_report"]
    validation = synthetic_quality_to_validation_report(quality)
    return WebStructuringResult(
        schema=schema,
        raw_data=raw,
        validation_report=validation,
        teacher_used=True,
    )


def _target_web_structuring_records(
    config: Mapping[str, Any],
    explicit_max_records: int | None,
) -> int:
    if explicit_max_records is not None:
        return _positive_int(explicit_max_records, DEFAULT_WEB_STRUCTURING_RECORDS)

    for env_name in (
        "DATA_GENERATOR_WEB_STRUCTURING_MAX_RECORDS",
        "DATA_GENERATOR_SYNTHETIC_EXAMPLES",
    ):
        value = os.getenv(env_name)
        if value:
            return _positive_int(value, DEFAULT_WEB_STRUCTURING_RECORDS)

    procedure = config.get("training_procedure", {})
    if isinstance(procedure, Mapping):
        hyperparams = procedure.get("hyperparameters", {})
        if isinstance(hyperparams, Mapping):
            for key in (
                "web_structuring_examples",
                "synthetic_examples",
                "n_examples",
                "num_examples",
            ):
                value = hyperparams.get(key)
                if value is not None:
                    return _positive_int(value, DEFAULT_WEB_STRUCTURING_RECORDS)

    return DEFAULT_WEB_STRUCTURING_RECORDS


def _web_structuring_batch_size() -> int:
    value = os.getenv("DATA_GENERATOR_WEB_STRUCTURING_BATCH_SIZE", "").strip()
    if not value:
        return DEFAULT_WEB_STRUCTURING_BATCH_SIZE
    return _positive_int(value, DEFAULT_WEB_STRUCTURING_BATCH_SIZE)


def _request_teacher_records(
    client: Any,
    config: Mapping[str, Any],
    schema: DataSchema,
    source_pages: Sequence[Mapping[str, Any]],
    teacher_model: str,
    target_records: int,
) -> tuple[list[dict[str, Any]], bool]:
    source_lookup = _build_source_lookup(source_pages)
    max_tokens = max(1600, min(target_records, len(source_pages) * 3) * 320)
    message = client.messages.create(
        model=teacher_model,
        max_tokens=max_tokens,
        temperature=0.4,
        system=(
            "You convert acquired public web source excerpts into supervised "
            "fine-tuning examples. Return only valid JSON arrays."
        ),
        messages=[
            {
                "role": "user",
                "content": _structuring_prompt(
                    config,
                    schema,
                    source_pages,
                    target_records,
                ),
            }
        ],
    )
    text = _message_text(message)
    try:
        return _coerce_teacher_records(_parse_json_array(text), source_lookup), False
    except Exception as parse_exc:
        repaired = client.messages.create(
            model=teacher_model,
            max_tokens=max_tokens,
            temperature=0,
            system=(
                "You repair JSON for a supervised fine-tuning data pipeline. "
                "Return only a valid JSON array and no prose."
            ),
            messages=[
                {
                    "role": "user",
                    "content": _repair_prompt(text, parse_exc, target_records),
                }
            ],
        )
        try:
            return _coerce_teacher_records(
                _parse_json_array(_message_text(repaired)),
                source_lookup,
            ), True
        except Exception as repair_exc:
            raise ValueError(
                "teacher response was not valid JSON and repair failed: "
                f"{parse_exc}; repair error: {repair_exc}"
            ) from repair_exc


def _request_teacher_records_batched(
    client: Any,
    config: Mapping[str, Any],
    schema: DataSchema,
    source_pages: Sequence[Mapping[str, Any]],
    teacher_model: str,
    target_records: int,
) -> tuple[list[dict[str, Any]], bool]:
    batch_size = _web_structuring_batch_size()
    batches = [
        list(source_pages[index:index + batch_size])
        for index in range(0, len(source_pages), batch_size)
    ]
    if not batches:
        return [], False

    combined: list[dict[str, Any]] = []
    repair_used = False

    for batch in batches:
        proportional_target = math.ceil(target_records * len(batch) / max(1, len(source_pages)))
        batch_target = min(target_records, max(6, proportional_target))
        batch_records, batch_repair_used = _request_teacher_records(
            client,
            config,
            schema,
            batch,
            teacher_model,
            batch_target,
        )
        repair_used = repair_used or batch_repair_used
        combined.extend(batch_records)
        if len(combined) >= target_records:
            break

    return _dedupe_teacher_records(combined)[:target_records], repair_used


def _positive_int(value: Any, default: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed > 0 else default


def _unstructured_result(
    schema: DataSchema,
    pages: Sequence[Mapping[str, Any]],
    issue: str,
) -> WebStructuringResult:
    return WebStructuringResult(
        schema=schema,
        raw_data={
            "records": [],
            "format_meta": {
                "modality": "text",
                "file_type": "web_structured_chat_jsonl",
                "encoding": "utf-8",
                "schema": schema,
                "teacher_used": False,
                "source_record_count": len(pages),
                "quality_report": {
                    "passed": False,
                    "issues": [issue],
                    "total_records": 0,
                    "valid_records": 0,
                    "duplicate_records": 0,
                    "label_counts": {},
                },
            },
        },
        validation_report={
            "passed": False,
            "issues": [issue],
            "sample_accuracy_estimate": 0.0,
        },
        teacher_used=False,
    )


def _structuring_prompt(
    config: Mapping[str, Any],
    schema: DataSchema,
    pages: Sequence[Mapping[str, Any]],
    max_records: int,
) -> str:
    sources = []
    for index, page in enumerate(pages[:8], start=1):
        sources.append(
            {
                "source_id": f"source_{index}",
                "url": str(page.get("url") or ""),
                "title": str(page.get("title") or ""),
                "domain": str(page.get("domain") or ""),
                "source_type": str(page.get("source_type") or "html"),
                "query": str(page.get("query") or ""),
                "excerpt": _page_excerpt(page)[:1800],
            }
        )

    labels = _schema_labels(schema)
    label_rule = expected_label_instruction(labels)
    coverage_rule = (
        f"Include examples covering each of these labels if the sources support them: {labels}."
        if len(labels) >= 2
        else ""
    )

    return f"""Structure acquired web sources into supervised fine-tuning data.

Task:
{_task_prompt(config)}

Target schema:
{json.dumps(schema, indent=2)}

Source excerpts:
{json.dumps(sources, indent=2)}

Rules:
- Return a JSON array of at most {max_records} objects.
- Each object must include "input", "output", and "messages".
- "messages" must contain a user message and an assistant message.
- The assistant target must satisfy the target schema exactly.
- {label_rule if label_rule else "Follow the target schema labels exactly."}
- {coverage_rule if coverage_rule else "Prefer diverse, source-grounded examples."}
- Use only information supported by the provided source excerpts.
- Every example must include the "source_id" for the primary supporting source.
- Include "source_url" when a source URL supports the example.
- If the sources are not useful for the task, return [].

Example object:
{{
  "input": "task input grounded in a source excerpt",
  "output": "schema-compatible answer or label",
  "messages": [
    {{"role": "user", "content": "task input grounded in a source excerpt"}},
    {{"role": "assistant", "content": "schema-compatible answer or label"}}
  ],
  "source_id": "source_1",
  "source_url": "https://example.com/source"
}}"""


def _build_source_lookup(source_pages: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    lookup: dict[str, dict[str, Any]] = {}
    for index, page in enumerate(source_pages[:8], start=1):
        source_id = f"source_{index}"
        normalized = {
            "source": str(page.get("source") or "web_page"),
            "source_type": str(page.get("source_type") or "html"),
            "url": str(page.get("url") or "").strip(),
            "domain": str(page.get("domain") or "").strip(),
            "title": str(page.get("title") or "").strip(),
            "query": str(page.get("query") or "").strip(),
            "snippet": str(page.get("snippet") or "").strip(),
            "metadata": dict(page.get("metadata") or {}),
        }
        lookup[source_id] = normalized
        url = normalized["url"]
        if url:
            lookup[url] = normalized
    return lookup


def _coerce_teacher_records(
    records: Sequence[Any],
    source_lookup: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    coerced: list[dict[str, Any]] = []
    for item in records:
        if not isinstance(item, Mapping):
            continue
        record = dict(item)
        source_id = str(record.get("source_id") or "").strip()
        source_url = str(record.get("source_url") or record.get("url") or "").strip()
        source_ref = source_lookup.get(source_id) or source_lookup.get(source_url) or {}
        metadata = record.get("metadata") if isinstance(record.get("metadata"), Mapping) else {}
        metadata = dict(metadata)
        if source_id:
            metadata["source_id"] = source_id
            record["source_id"] = source_id
        if source_url:
            metadata["source_url"] = source_url
            record["url"] = source_url
        elif source_ref.get("url"):
            metadata["source_url"] = str(source_ref.get("url"))
            record["url"] = str(source_ref.get("url"))
        for key in ("source_type", "domain", "title", "query"):
            if not str(record.get(key) or "").strip() and str(source_ref.get(key) or "").strip():
                record[key] = str(source_ref.get(key))
        if source_ref.get("metadata"):
            metadata.setdefault("source_page_metadata", dict(source_ref.get("metadata") or {}))
            provider = source_ref.get("metadata", {}).get("provider")
            provider_score = source_ref.get("metadata", {}).get("provider_score")
            if provider:
                metadata["source_provider"] = str(provider)
            if provider_score is not None:
                metadata["source_provider_score"] = provider_score
        record["source"] = str(source_ref.get("source") or "mode_c_web_structuring")
        record["synthetic"] = False
        record["metadata"] = metadata
        coerced.append(record)
    return coerced


def _dedupe_teacher_records(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    deduped: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in records:
        try:
            key = json.dumps(
                {
                    "input": item.get("input"),
                    "output": item.get("output"),
                },
                sort_keys=True,
                ensure_ascii=True,
            )
        except Exception:
            continue
        if key in seen:
            continue
        seen.add(key)
        deduped.append(dict(item))
    return deduped


def _optional_anthropic_client() -> Any | None:
    if mode_c_offline():
        return None
    if not _web_structuring_requires_live_teacher():
        return None
    if not os.getenv("ANTHROPIC_API_KEY"):
        return None
    try:
        import anthropic
    except Exception:
        return None
    return anthropic.Anthropic()


def _web_structuring_requires_live_teacher() -> bool:
    raw = os.getenv("DATA_GENERATOR_WEB_STRUCTURING", "auto").strip().lower()
    return raw in {"1", "true", "yes", "on", "required"}


def _parse_json_array(text: str) -> list[Any]:
    stripped = _strip_fences(text)
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        parsed = json.loads(_extract_first_json_array(stripped))
    if not isinstance(parsed, list):
        raise ValueError("teacher response must be a JSON array")
    return parsed


def _extract_first_json_array(text: str) -> str:
    start: int | None = None
    depth = 0
    in_string = False
    escaped = False
    for index, char in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
        elif char == "[":
            if depth == 0:
                start = index
            depth += 1
        elif char == "]" and depth:
            depth -= 1
            if depth == 0 and start is not None:
                return text[start:index + 1]

    return text


def _repair_prompt(text: str, parse_error: Exception, max_records: int) -> str:
    clipped = text[:20000]
    return f"""Repair this teacher response into valid JSON.

Original parse error:
{parse_error}

Requirements:
- Return only a JSON array of at most {max_records} objects.
- Every object must include "input", "output", and "messages".
- "messages" must include at least one user message and one assistant message.
- Use double-quoted JSON property names and string values.
- Do not add markdown fences or explanation.

Invalid response:
{clipped}"""


def _strip_fences(text: str) -> str:
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped
    lines = [
        line for line in stripped.splitlines()
        if not line.strip().startswith("```")
    ]
    return "\n".join(lines).strip()


def _message_text(message: Any) -> str:
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence):
        parts: list[str] = []
        for item in content:
            text = getattr(item, "text", None)
            if text is not None:
                parts.append(str(text))
        return "\n".join(parts)
    return str(content)


def _page_excerpt(page: Mapping[str, Any]) -> str:
    for key in ("content", "snippet", "title"):
        value = page.get(key)
        if value is not None and str(value).strip():
            return " ".join(str(value).split())
    return ""


def _task_prompt(config: Mapping[str, Any]) -> str:
    return " ".join(str(config.get("prompt") or "the requested ML task").split())
