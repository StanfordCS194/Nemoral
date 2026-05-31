from __future__ import annotations

import re
from typing import Mapping


def derive_expected_labels(config: Mapping[str, object] | None) -> list[str]:
    prompt = _task_prompt(config).lower()
    explicit = _extract_explicit_labels(prompt)
    if explicit:
        return explicit

    if any(term in prompt for term in ("sentiment", "movie review", "movie reviews", "imdb", "review sentiment")):
        return ["positive", "negative"]
    if "spam" in prompt and "ham" in prompt:
        return ["spam", "ham"]
    if any(term in prompt for term in ("toxic", "toxicity")):
        return ["toxic", "non_toxic"]
    if any(term in prompt for term in ("entailment", "contradiction", "neutral")):
        return ["entailment", "contradiction", "neutral"]
    return []


def classification_task(config: Mapping[str, object] | None) -> bool:
    task_type = _task_type(config)
    return "classification" in task_type


def expected_label_instruction(labels: list[str]) -> str:
    if not labels:
        return ""
    if len(labels) == 1:
        return f"Use the exact label `{labels[0]}`."
    joined = ", ".join(f"`{label}`" for label in labels)
    return (
        f"Use only these exact labels: {joined}. "
        "Do not invent substitute labels such as `relevant` or `not_relevant`."
    )


def label_search_queries(config: Mapping[str, object] | None) -> list[str]:
    labels = derive_expected_labels(config)
    if len(labels) < 2:
        return []

    prompt = _task_prompt(config)
    base = re.sub(r"\s+", " ", prompt).strip()
    if not base:
        return []

    queries = [
        f"{base} {' '.join(labels)} labeled examples",
        f"{base} dataset labels {' '.join(labels)}",
    ]

    if labels == ["positive", "negative"]:
        queries.extend(
            [
                f"{base} positive reviews negative reviews dataset",
                f"{base} positive negative sentiment examples",
            ]
        )

    return _dedupe(queries)


def _extract_explicit_labels(prompt: str) -> list[str]:
    brace_match = re.search(r"\{([^{}]+)\}", prompt)
    if brace_match:
        labels = _split_labels(brace_match.group(1))
        if len(labels) >= 2:
            return labels

    one_of_match = re.search(r"one of:\s*([a-z0-9_, /|-]+)", prompt)
    if one_of_match:
        labels = _split_labels(one_of_match.group(1))
        if len(labels) >= 2:
            return labels

    pair_match = re.search(
        r"labels?\s+(?:in|of)?\s*([a-z0-9_ -]+)\s+(?:and|vs\.?|versus)\s+([a-z0-9_ -]+)",
        prompt,
    )
    if pair_match:
        labels = [pair_match.group(1).strip().replace(" ", "_"), pair_match.group(2).strip().replace(" ", "_")]
        if all(labels):
            return labels

    return []


def _split_labels(text: str) -> list[str]:
    parts = [part.strip().lower().replace(" ", "_") for part in re.split(r"[,/|]", text)]
    return [part for part in parts if part]


def _task_prompt(config: Mapping[str, object] | None) -> str:
    if not config:
        return ""
    return " ".join(str(config.get("prompt", "")).split()).strip()


def _task_type(config: Mapping[str, object] | None) -> str:
    if not config:
        return ""
    procedure = config.get("training_procedure", {})
    if isinstance(procedure, Mapping):
        return str(procedure.get("task_type") or "").lower()
    return ""


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        normalized = item.strip()
        if normalized and normalized not in seen:
            seen.add(normalized)
            out.append(normalized)
    return out
