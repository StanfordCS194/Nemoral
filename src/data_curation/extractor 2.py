from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import requests


def extract_examples_from_chunk(
    chunk: dict[str, Any],
    schema: dict[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    return _require_llm_extraction(chunk, schema)


def _require_llm_extraction(
    chunk: dict[str, Any],
    schema: dict[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    settings = _load_settings()
    provider = settings.get("DATA_CURATION_LLM_PROVIDER", "").strip().lower()
    if not provider:
        raise RuntimeError(
            "Data curation requires an LLM provider. Set DATA_CURATION_LLM_PROVIDER in .env."
        )

    api_key = _provider_api_key(provider, settings)
    model = settings.get("DATA_CURATION_LLM_MODEL", "").strip()
    if not api_key or not model:
        raise RuntimeError(
            "Data curation requires both DATA_CURATION_LLM_MODEL and a matching provider API key."
        )

    print(
        "[data_curation] llm request "
        f"provider={provider} "
        f"model={model} "
        f"chunk={chunk.get('chunk_id')}"
    )
    prompt = _build_extraction_prompt(chunk, schema)
    llm_response = _dispatch_llm_call(
        provider=provider,
        prompt=prompt,
        model=model,
        api_key=api_key,
        settings=settings,
    )

    try:
        parsed = _parse_json_payload(llm_response["text"])
    except Exception as exc:
        repaired = _try_repair_json_payload(
            provider=provider,
            model=model,
            api_key=api_key,
            settings=settings,
            raw_text=llm_response["text"],
        )
        if repaired is None:
            raise RuntimeError("Data curation LLM returned malformed JSON output.") from exc
        parsed = repaired

    examples = parsed.get("examples", [])
    normalized: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for example in examples:
        if not isinstance(example, dict):
            continue
        structured = _normalize_extracted_example(
            example,
            chunk,
            schema,
            provider=provider,
            requested_model=model,
            resolved_model=llm_response.get("resolved_model"),
        )
        if structured is None:
            rejected.append({"reason": "malformed_llm_example", "raw": example})
            continue
        normalized.append(structured)

    print(
        "[data_curation] llm response "
        f"chunk={chunk.get('chunk_id')} "
        f"resolved_model={llm_response.get('resolved_model')} "
        f"examples={len(normalized)} "
        f"rejected={len(rejected)}"
    )
    return {"examples": normalized, "rejected": rejected}


def _build_extraction_prompt(chunk: dict[str, Any], schema: dict[str, Any]) -> str:
    documents = chunk.get("documents", [])
    doc_summaries = []
    for doc in documents:
        doc_summaries.append(
            {
                "doc_id": doc.get("doc_id"),
                "source_kind": doc.get("source_kind"),
                "source_locator": doc.get("source_locator"),
                "metadata": doc.get("metadata", {}),
            }
        )

    payload = {
        "task": "Extract schema-aligned training examples from raw source material.",
        "target_schema": schema,
        "chunk_id": chunk.get("chunk_id"),
        "documents": doc_summaries,
        "chunk_text": chunk.get("text", ""),
        "instructions": [
            "Return JSON only.",
            "Use only evidence supported by the chunk text.",
            "If no valid examples exist, return {\"examples\": []}.",
            "Each example must contain input, output, evidence_span, and confidence.",
        ],
    }
    return json.dumps(payload, ensure_ascii=True, indent=2)


def _request_timeout_sec(settings: dict[str, str]) -> int:
    raw_value = settings.get("DATA_CURATION_LLM_TIMEOUT_SEC", "").strip()
    if not raw_value:
        return 60
    try:
        parsed = int(raw_value)
    except ValueError:
        return 60
    return max(parsed, 1)


def _max_completion_tokens(settings: dict[str, str]) -> int:
    raw_value = settings.get("DATA_CURATION_LLM_MAX_TOKENS", "").strip()
    if not raw_value:
        return 256
    try:
        parsed = int(raw_value)
    except ValueError:
        return 256
    return max(parsed, 32)


def _call_openrouter(prompt: str, model: str, api_key: str) -> dict[str, str]:
    settings = _load_settings()
    timeout_sec = _request_timeout_sec(settings)
    max_tokens = _max_completion_tokens(settings)
    response = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        },
        timeout=timeout_sec,
    )
    if response.status_code >= 400:
        details = response.text.strip()
        raise RuntimeError(
            f"OpenRouter request failed with status {response.status_code} for model '{model}'. "
            f"Response: {details}"
        )
    data = response.json()
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise RuntimeError(
            f"OpenRouter returned a success status but no choices for model '{model}'. "
            f"Response: {json.dumps(data, ensure_ascii=True)[:4000]}"
        )
    message = choices[0].get("message", {}) if isinstance(choices[0], dict) else {}
    content = message.get("content") if isinstance(message, dict) else None
    if content is None:
        raise RuntimeError(
            f"OpenRouter returned a choice without message content for model '{model}'. "
            f"Response: {json.dumps(data, ensure_ascii=True)[:4000]}"
        )
    return {
        "text": str(content),
        "resolved_model": str(data.get("model") or model),
    }


def _call_openai(prompt: str, model: str, api_key: str) -> dict[str, str]:
    return _call_openai_compatible(
        prompt=prompt,
        model=model,
        api_key=api_key,
        base_url="https://api.openai.com/v1",
        provider_name="OpenAI",
    )


def _call_openai_compatible(
    prompt: str,
    model: str,
    api_key: str,
    base_url: str,
    provider_name: str = "OpenAI-compatible provider",
) -> dict[str, str]:
    settings = _load_settings()
    timeout_sec = _request_timeout_sec(settings)
    max_tokens = _max_completion_tokens(settings)
    normalized_base_url = base_url.rstrip("/")
    response = requests.post(
        f"{normalized_base_url}/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        },
        timeout=timeout_sec,
    )
    if response.status_code >= 400:
        details = response.text.strip()
        raise RuntimeError(
            f"{provider_name} request failed with status {response.status_code} for model '{model}'. "
            f"Response: {details}"
        )
    data = response.json()
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise RuntimeError(
            f"{provider_name} returned a success status but no choices for model '{model}'. "
            f"Response: {json.dumps(data, ensure_ascii=True)[:4000]}"
        )
    message = choices[0].get("message", {}) if isinstance(choices[0], dict) else {}
    content = message.get("content") if isinstance(message, dict) else None
    if content is None:
        raise RuntimeError(
            f"{provider_name} returned a choice without message content for model '{model}'. "
            f"Response: {json.dumps(data, ensure_ascii=True)[:4000]}"
        )
    return {
        "text": str(content),
        "resolved_model": str(data.get("model") or model),
    }


def _dispatch_llm_call(
    *,
    provider: str,
    prompt: str,
    model: str,
    api_key: str,
    settings: dict[str, str],
) -> dict[str, str]:
    if provider == "openrouter":
        return _call_openrouter(prompt, model, api_key)
    if provider == "openai":
        return _call_openai(prompt, model, api_key)
    if provider in {"openai_compatible", "vllm"}:
        base_url = settings.get("DATA_CURATION_LLM_BASE_URL", "").strip()
        if not base_url:
            raise RuntimeError(
                "Data curation requires DATA_CURATION_LLM_BASE_URL for provider "
                f"'{provider}'."
            )
        return _call_openai_compatible(prompt, model, api_key, base_url)
    if provider == "anthropic":
        return _call_anthropic(prompt, model, api_key)
    raise RuntimeError(
        f"Unsupported DATA_CURATION_LLM_PROVIDER '{provider}'. "
        "Supported values: openrouter, openai, openai_compatible, vllm, anthropic."
    )


def _call_anthropic(prompt: str, model: str, api_key: str) -> dict[str, str]:
    settings = _load_settings()
    timeout_sec = _request_timeout_sec(settings)
    max_tokens = _max_completion_tokens(settings)
    response = requests.post(
        "https://api.anthropic.com/v1/messages",
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        json={
            "model": model,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        },
        timeout=timeout_sec,
    )
    response.raise_for_status()
    data = response.json()
    content = data.get("content", [])
    if not content:
        return {"text": "{}", "resolved_model": model}
    return {
        "text": str(content[0].get("text", "{}")),
        "resolved_model": str(data.get("model") or model),
    }


def _normalize_extracted_example(
    example: dict[str, Any],
    chunk: dict[str, Any],
    schema: dict[str, Any],
    *,
    provider: str,
    requested_model: str,
    resolved_model: str | None,
) -> dict[str, Any] | None:
    input_payload = _coerce_payload(
        payload=example.get("input"),
        example=example,
        fields=schema["input_fields"],
        fallback_keys=("text", "input", "prompt", "question"),
    )
    output_payload = _coerce_payload(
        payload=example.get("output"),
        example=example,
        fields=schema["output_fields"],
        fallback_keys=("label", "answer", "response", "output"),
    )
    if input_payload is None or output_payload is None:
        return None

    missing_inputs = [field for field in schema["input_fields"] if not str(input_payload.get(field, "")).strip()]
    missing_outputs = [field for field in schema["output_fields"] if not str(output_payload.get(field, "")).strip()]
    if missing_inputs or missing_outputs:
        return None

    primary_doc = chunk.get("documents", [{}])[0]
    return {
        "input": input_payload,
        "output": output_payload,
        "evidence_span": str(example.get("evidence_span") or example.get("evidence") or ""),
        "confidence": float(example.get("confidence") or 0.0),
        "source_chunk_id": chunk.get("chunk_id"),
        "source_doc_ids": [doc.get("doc_id") for doc in chunk.get("documents", [])],
        "source_locator": primary_doc.get("source_locator"),
        "source_kind": primary_doc.get("source_kind"),
        "metadata": {
            "extraction_method": "llm",
            "document_metadata": primary_doc.get("metadata", {}),
            "llm_provider": provider,
            "llm_requested_model": requested_model,
            "llm_resolved_model": resolved_model or requested_model,
        },
    }


def _coerce_payload(
    *,
    payload: Any,
    example: dict[str, Any],
    fields: list[str],
    fallback_keys: tuple[str, ...],
) -> dict[str, Any] | None:
    if isinstance(payload, dict):
        return payload

    if len(fields) == 1:
        field = fields[0]
        if isinstance(payload, str) and payload.strip():
            return {field: payload}

        direct_value = example.get(field)
        if isinstance(direct_value, str) and direct_value.strip():
            return {field: direct_value}

        for key in fallback_keys:
            fallback_value = example.get(key)
            if isinstance(fallback_value, str) and fallback_value.strip():
                return {field: fallback_value}

    return None


def _provider_api_key(provider: str, settings: dict[str, str]) -> str:
    if provider == "openrouter":
        return settings.get("OPENROUTER_API_KEY", "")
    if provider == "openai":
        return settings.get("OPENAI_API_KEY", "")
    if provider in {"openai_compatible", "vllm"}:
        return settings.get("DATA_CURATION_LLM_API_KEY", "")
    if provider == "anthropic":
        return settings.get("ANTHROPIC_API_KEY", "")
    return ""


def _load_settings() -> dict[str, str]:
    settings = dict(os.environ)
    env_path = Path(".env")
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            key, value = stripped.split("=", 1)
            key = key.strip()
            if key and key not in settings:
                settings[key] = value.strip().strip("\"'")
    return settings


def _parse_json_payload(raw_text: str) -> dict[str, Any]:
    raw_text = raw_text.strip()
    if raw_text.startswith("```"):
        raw_text = _strip_code_fences(raw_text)
    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        start = raw_text.find("{")
        end = raw_text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise
        return json.loads(raw_text[start : end + 1])


def _try_repair_json_payload(
    *,
    provider: str,
    model: str,
    api_key: str,
    settings: dict[str, str],
    raw_text: str,
) -> dict[str, Any] | None:
    repair_prompt = json.dumps(
        {
            "task": "Repair malformed JSON.",
            "instructions": [
                "Return valid JSON only.",
                "Do not add commentary.",
                "Preserve the original structure and content as much as possible.",
                "If repair is impossible, return {\"examples\": []}.",
            ],
            "malformed_json": raw_text,
        },
        ensure_ascii=True,
        indent=2,
    )
    try:
        repaired_response = _dispatch_llm_call(
            provider=provider,
            prompt=repair_prompt,
            model=model,
            api_key=api_key,
            settings=settings,
        )
        return _parse_json_payload(repaired_response["text"])
    except Exception:
        return None


def _strip_code_fences(raw_text: str) -> str:
    lines = raw_text.splitlines()
    if len(lines) >= 2 and lines[0].startswith("```") and lines[-1].startswith("```"):
        return "\n".join(lines[1:-1]).strip()
    return raw_text
