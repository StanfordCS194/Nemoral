"""
HuggingFace Dataset Search Agent
---------------------------------
Given a free-text task prompt, searches the HuggingFace Hub for relevant
public datasets and returns a ranked list of dataset IDs.

Called by the Manager between query_data_node and reason_node so that
DataGen's Mode B can be triggered automatically — no need for the user to
supply a dataset ID manually.

Usage:
    from src.hf_dataset_search.hf_dataset_search import search_hf_datasets
    results = search_hf_datasets("classify sentiment in movie reviews")
    # [{"id": "stanfordnlp/imdb", "downloads": 268648, "likes": 375, ...}, ...]
"""

from __future__ import annotations

import os
import re
from typing import TypedDict


# ── Types ─────────────────────────────────────────────────────────────────────

class HFDatasetMatch(TypedDict):
    id: str
    downloads: int
    likes: int
    tags: list[str]
    score: float          # combined relevance + popularity score (higher = better)


# ── Public API ────────────────────────────────────────────────────────────────

def search_hf_datasets(
    prompt: str,
    *,
    task_type: str | None = None,
    top_k: int = 3,
    min_downloads: int = 10,
) -> list[HFDatasetMatch]:
    """Search the HuggingFace Hub for datasets matching *prompt*.

    Args:
        prompt:        Free-text task description (e.g. "classify sentiment in movie reviews").
        task_type:     Optional task category hint (e.g. "text-classification").
                       If supplied, also runs a task-filtered search pass.
        top_k:         Maximum number of results to return.
        min_downloads: Datasets with fewer downloads are filtered out unless
                       there are no better results.

    Returns:
        List of HFDatasetMatch dicts ranked by combined relevance + popularity.
        Returns an empty list on any error so the pipeline degrades gracefully.
    """
    try:
        return _search(prompt, task_type=task_type, top_k=top_k, min_downloads=min_downloads)
    except Exception:
        return []


def best_hf_dataset_id(
    prompt: str,
    *,
    task_type: str | None = None,
) -> str | None:
    """Convenience wrapper — returns the single best dataset ID or None."""
    results = search_hf_datasets(prompt, task_type=task_type, top_k=1)
    return results[0]["id"] if results else None


# ── Implementation ────────────────────────────────────────────────────────────

def _search(
    prompt: str,
    *,
    task_type: str | None = None,
    top_k: int,
    min_downloads: int,
) -> list[HFDatasetMatch]:
    from huggingface_hub import list_datasets

    queries = _build_queries(prompt)
    alias_queries = _alias_queries(prompt)
    hf_task = _map_to_hf_task_category(task_type or prompt)

    seen: dict[str, HFDatasetMatch] = {}

    for query in queries + alias_queries:
        # Pass 1: broad keyword search
        for ds in list_datasets(search=query, limit=20, sort="downloads"):
            _add_if_better(seen, ds, query)

        # Pass 2: task-category filtered search (finds well-tagged datasets)
        if hf_task:
            for ds in list_datasets(search=query, task_categories=hf_task, limit=10, sort="downloads"):
                _add_if_better(seen, ds, query)

    candidates = list(seen.values())

    # Filter obvious non-matches and very low-traffic datasets
    candidates = [c for c in candidates if _is_plausible(c, prompt)]
    good = [c for c in candidates if c["downloads"] >= min_downloads]
    if not good:
        good = candidates  # relax filter if nothing passes

    good.sort(key=lambda c: c["score"], reverse=True)
    return good[:top_k]


# Maps topic keywords → extra HF search terms that surface well-known benchmarks
_DOMAIN_ALIASES: dict[str, list[str]] = {
    "sentiment": ["imdb", "sst2", "yelp sentiment"],
    "movie": ["imdb"],
    "review": ["imdb", "yelp"],
    "spam": ["spam ham", "enron spam"],
    "news": ["ag news", "bbc news"],
    "toxic": ["jigsaw toxic", "hate speech"],
    "entail": ["snli", "mnli"],
    "nli": ["snli", "mnli"],
    "question": ["squad", "triviaqa"],
    "summariz": ["cnn dailymail", "xsum"],
    "translat": ["opus", "wmt"],
    "ner": ["conll2003", "ontonotes"],
    "named entity": ["conll2003"],
}


def _alias_queries(prompt: str) -> list[str]:
    """Return extra benchmark-name queries based on topic keywords in prompt."""
    extras: list[str] = []
    seen: set[str] = set()
    prompt_lower = prompt.lower()
    for keyword, aliases in _DOMAIN_ALIASES.items():
        if keyword in prompt_lower:
            for alias in aliases:
                if alias not in seen:
                    seen.add(alias)
                    extras.append(alias)
    return extras


def _build_queries(prompt: str) -> list[str]:
    """Extract 1-2 focused search queries from a task prompt.

    HF Hub's search is keyword-based and fails on full task-description
    phrases like "classify sentiment in movie reviews" — it needs the
    subject-domain keywords only (e.g. "sentiment movie reviews").
    """
    # Task action verbs that add noise to HF search
    task_verbs = {
        "classify", "classification", "detect", "detection", "predict",
        "prediction", "analyze", "analysis", "identify", "identification",
        "generate", "generation", "translate", "translation", "summarize",
        "summarization", "extract", "extraction", "label", "labeling",
        "annotate", "annotation", "fine-tune", "finetune", "train",
        "training", "build", "create", "make", "learn", "model",
        "perform", "do", "run", "using", "use", "with", "on",
    }
    stopwords = {
        "a", "an", "the", "in", "on", "for", "to", "of", "and", "or",
        "with", "using", "that", "is", "are", "from", "by", "into",
        "about", "over", "under", "based", "given", "each",
    }

    words = re.findall(r"[a-zA-Z]+", prompt.lower())
    subject_words = [w for w in words if w not in task_verbs and w not in stopwords]

    queries: list[str] = []

    # Primary: top 5 subject-domain keywords
    primary = " ".join(subject_words[:5])
    if primary:
        queries.append(primary)

    # Secondary: if we have enough words, also try top 3 (more focused)
    secondary = " ".join(subject_words[:3])
    if secondary and secondary != primary:
        queries.append(secondary)

    # Fallback: use the full prompt if we couldn't extract anything
    if not queries:
        queries.append(prompt)

    return queries


def _map_to_hf_task_category(hint: str) -> str | None:
    """Map a loose task description to a HuggingFace task category tag."""
    h = hint.lower()
    if any(w in h for w in ["sentiment", "classif", "categor", "spam", "toxic", "intent", "topic"]):
        return "text-classification"
    if any(w in h for w in ["summar", "abstractive", "extractive"]):
        return "summarization"
    if any(w in h for w in ["translat"]):
        return "translation"
    if any(w in h for w in ["question answer", "qa", "reading comprehension"]):
        return "question-answering"
    if any(w in h for w in ["ner", "named entity", "token classif", "pos tagging"]):
        return "token-classification"
    if any(w in h for w in ["generat", "completion", "language model", "causal"]):
        return "text-generation"
    if any(w in h for w in ["entail", "nli", "natural language inference"]):
        return "text-classification"
    return None


def _add_if_better(
    seen: dict[str, HFDatasetMatch],
    ds: object,
    query: str,
) -> None:
    """Add or update a dataset entry if the new score is higher."""
    ds_id: str = getattr(ds, "id", None) or ""
    if not ds_id or getattr(ds, "private", False):
        return

    downloads: int = int(getattr(ds, "downloads", 0) or 0)
    likes: int = int(getattr(ds, "likes", 0) or 0)
    tags: list[str] = list(getattr(ds, "tags", []) or [])

    score = _compute_score(ds_id, downloads, likes, tags, query)

    existing = seen.get(ds_id)
    if existing is None or score > existing["score"]:
        seen[ds_id] = HFDatasetMatch(
            id=ds_id,
            downloads=downloads,
            likes=likes,
            tags=tags,
            score=score,
        )


def _compute_score(
    ds_id: str,
    downloads: int,
    likes: int,
    tags: list[str],
    query: str,
) -> float:
    """Combine popularity signal with lightweight text relevance."""
    import math

    # Popularity: log scale so a dataset with 1M downloads isn't 1000x better
    pop = math.log1p(downloads) + math.log1p(likes * 5)

    # Relevance: keyword overlap between query tokens and dataset id + tags
    query_tokens = set(re.findall(r"[a-z]+", query.lower()))
    id_tokens = set(re.findall(r"[a-z]+", ds_id.lower()))
    tag_text = " ".join(tags).lower()
    tag_tokens = set(re.findall(r"[a-z]+", tag_text))

    overlap_id = len(query_tokens & id_tokens)
    overlap_tags = len(query_tokens & tag_tokens)
    relevance = overlap_id * 3 + overlap_tags * 1

    return pop + relevance * 2


def _is_plausible(match: HFDatasetMatch, prompt: str) -> bool:
    """Rough sanity check — discard clearly unrelated datasets."""
    prompt_tokens = set(re.findall(r"[a-z]+", prompt.lower()))
    id_tokens = set(re.findall(r"[a-z]+", match["id"].lower()))
    tag_text = " ".join(match["tags"]).lower()

    # Accept if there's any token overlap with the id
    if prompt_tokens & id_tokens:
        return True
    # Accept if it has a task_categories tag (well-labeled benchmark datasets)
    if any(t.startswith("task_categories:") for t in match["tags"]):
        return True
    # Accept if any prompt word appears in tag text
    if any(tok in tag_text for tok in prompt_tokens if len(tok) > 3):
        return True
    # Accept high-popularity datasets found via alias queries — they're probably
    # the canonical benchmarks (e.g. stanfordnlp/imdb for sentiment)
    if match["downloads"] >= 1000 or match["likes"] >= 10:
        return True
    return False
