"""Tests for the HuggingFace Dataset Search Agent."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.hf_dataset_search.hf_dataset_search import (
    HFDatasetMatch,
    _build_queries,
    _alias_queries,
    _map_to_hf_task_category,
    _is_plausible,
    search_hf_datasets,
    best_hf_dataset_id,
)


# ── Unit tests ────────────────────────────────────────────────────────────────

class TestBuildQueries:
    def test_strips_task_verbs(self):
        queries = _build_queries("classify sentiment in movie reviews")
        # "classify" should be stripped; domain words should remain
        for q in queries:
            assert "classify" not in q.split()

    def test_returns_at_least_one_query(self):
        assert len(_build_queries("any task")) >= 1

    def test_short_variant_is_shorter(self):
        queries = _build_queries("classify sentiment in movie reviews about actors")
        assert len(queries) >= 1
        # At least one should be shorter than the full prompt
        assert any(len(q.split()) <= 5 for q in queries)

    def test_empty_prompt_returns_fallback(self):
        # Very short prompts fall through to the full text
        queries = _build_queries("")
        assert isinstance(queries, list)


class TestAliasQueries:
    def test_sentiment_adds_imdb(self):
        aliases = _alias_queries("classify sentiment in reviews")
        assert "imdb" in aliases

    def test_movie_adds_imdb(self):
        aliases = _alias_queries("movie review analysis")
        assert "imdb" in aliases

    def test_spam_adds_enron(self):
        aliases = _alias_queries("detect spam in emails")
        assert any("enron" in a for a in aliases)

    def test_news_adds_ag_news(self):
        aliases = _alias_queries("classify news articles by topic")
        assert any("ag news" in a or "ag_news" in a or "bbc" in a for a in aliases)

    def test_unrelated_prompt_returns_empty(self):
        aliases = _alias_queries("some totally unrelated task xyz")
        assert aliases == []


class TestMapToHfTaskCategory:
    def test_sentiment_maps_to_classification(self):
        assert _map_to_hf_task_category("sentiment analysis") == "text-classification"

    def test_spam_maps_to_classification(self):
        assert _map_to_hf_task_category("spam detection") == "text-classification"

    def test_nli_maps_to_classification(self):
        assert _map_to_hf_task_category("nli task") == "text-classification"

    def test_summarization(self):
        assert _map_to_hf_task_category("summarize documents") == "summarization"

    def test_translation(self):
        assert _map_to_hf_task_category("translate english to french") == "translation"

    def test_unknown_returns_none(self):
        assert _map_to_hf_task_category("some obscure task") is None


class TestIsPlausible:
    def _match(self, ds_id: str, tags: list[str], downloads: int = 100) -> HFDatasetMatch:
        return HFDatasetMatch(id=ds_id, tags=tags, downloads=downloads, likes=0, score=0.0)

    def test_keyword_overlap_in_id_passes(self):
        m = self._match("stanfordnlp/imdb", [])
        assert _is_plausible(m, "movie reviews imdb")

    def test_task_categories_tag_passes(self):
        m = self._match("some/unrelated-id", ["task_categories:text-classification"])
        assert _is_plausible(m, "sentiment analysis")

    def test_high_popularity_passes(self):
        m = self._match("completely/unrelated", [], downloads=50000)
        assert _is_plausible(m, "something unrelated")

    def test_low_popularity_no_overlap_fails(self):
        m = self._match("foo/bar-xyz", [], downloads=1)
        assert not _is_plausible(m, "sentiment movie reviews")


# ── Integration tests (mock HF API) ──────────────────────────────────────────

def _make_fake_ds(ds_id: str, downloads: int, likes: int, tags: list[str]) -> MagicMock:
    ds = MagicMock()
    ds.id = ds_id
    ds.downloads = downloads
    ds.likes = likes
    ds.tags = tags
    ds.private = False
    return ds


FAKE_DATASETS = [
    _make_fake_ds("stanfordnlp/imdb", 268648, 375,
                  ["task_categories:text-classification", "task_ids:sentiment-classification"]),
    _make_fake_ds("jtatman/movie_sentiment_reviews", 26, 0,
                  ["format:parquet", "modality:text"]),
    _make_fake_ds("irrelevant/dataset", 5000, 10, []),
]


def test_search_returns_top_k(monkeypatch):
    monkeypatch.setattr(
        "huggingface_hub.list_datasets",
        lambda **kwargs: iter(FAKE_DATASETS),
    )
    results = search_hf_datasets("classify sentiment in movie reviews", top_k=2)
    assert len(results) <= 2
    assert all(isinstance(r, dict) for r in results)
    assert all("id" in r and "score" in r for r in results)


def test_search_ranks_by_score(monkeypatch):
    monkeypatch.setattr(
        "huggingface_hub.list_datasets",
        lambda **kwargs: iter(FAKE_DATASETS),
    )
    results = search_hf_datasets("classify sentiment in movie reviews", top_k=3)
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True), "Results should be sorted by score descending"


def test_search_returns_empty_on_api_error(monkeypatch):
    def boom(**kwargs):
        raise RuntimeError("network error")

    monkeypatch.setattr("huggingface_hub.list_datasets", boom)
    results = search_hf_datasets("some task")
    assert results == []


def test_best_hf_dataset_id_returns_top(monkeypatch):
    monkeypatch.setattr(
        "huggingface_hub.list_datasets",
        lambda **kwargs: iter(FAKE_DATASETS),
    )
    result = best_hf_dataset_id("classify sentiment in movie reviews")
    assert result is not None
    assert "/" in result  # should be a valid dataset ID


def test_best_hf_dataset_id_returns_none_on_empty(monkeypatch):
    monkeypatch.setattr(
        "huggingface_hub.list_datasets",
        lambda **kwargs: iter([]),
    )
    result = best_hf_dataset_id("some task")
    assert result is None
