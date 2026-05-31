"""
Tests for Mode C data acquisition.

Mode C uses real external calls:
  plan → search (Tavily) → crawl → aggregate → Claude structuring

The offline guard (DATA_GENERATOR_SYNTHETIC_OFFLINE=1) is available for CI
and returns a minimal zero-record stub — it does NOT generate fake training data.

Synthetic utility functions (schema inference, teacher-LLM generation, validation)
are tested here because they're used by the data curation pipeline to structure
REAL data that's already been acquired. They are no longer used as a Mode C fallback.
"""
import json
import re
import sys
import types
from types import SimpleNamespace

import pytest

from src.data_generator.mode_c.synthetic import (
    determine_data_schema,
    generate_synthetic_data,
    infer_schema_without_teacher,
    plan_synthetic_generation,
    scrape_web,
    validate_synthetic_records,
)
from src.data_generator.graph import invoke_data_generator_graph


def _config(**hyperparams):
    return {
        "data": False,
        "prompt": "classify support tickets by urgency",
        "compute_budget": 25.0,
        "training_procedure": {
            "task_type": "text-classification",
            "data_format": "chat jsonl",
            "training_type": "SFT",
            "base_model": None,
            "hyperparameters": hyperparams,
            "notes": "",
        },
    }


class _FakeTeacher:
    def __init__(self):
        self.messages = _FakeMessages()


class _FakeMessages:
    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        prompt = kwargs["messages"][0]["content"]
        if "Infer a supervised fine-tuning data schema" in prompt:
            payload = {
                "input_format": "support ticket chat text",
                "output_format": "one of: urgent, normal",
                "input_description": "A support ticket that may require urgent handling.",
                "output_description": "The urgency label for the ticket.",
                "example_pair": {
                    "input": "The production checkout flow is down.",
                    "output": "urgent",
                },
            }
        else:
            count_match = re.search(r"Generate (\d+) supervised", prompt)
            count = int(count_match.group(1)) if count_match else 1
            bucket_match = re.search(r'"name": "([^"]+)"', prompt)
            bucket = bucket_match.group(1) if bucket_match else "teacher_bucket"
            payload = [
                {
                    "input": f"{bucket} support ticket {index}",
                    "output": "urgent" if index % 2 == 0 else "normal",
                    "messages": [
                        {"role": "user", "content": f"{bucket} support ticket {index}"},
                        {"role": "assistant", "content": "urgent" if index % 2 == 0 else "normal"},
                    ],
                    "difficulty": "medium",
                    "tags": [bucket],
                }
                for index in range(count)
            ]
        return SimpleNamespace(content=[SimpleNamespace(text=json.dumps(payload))])


# ── Schema inference ──────────────────────────────────────────────────────────

def test_infer_schema_without_teacher_builds_classification_contract(monkeypatch):
    monkeypatch.setenv("DATA_GENERATOR_SYNTHETIC_OFFLINE", "1")

    schema = determine_data_schema(_config())

    assert "support tickets" in schema["input_description"]
    assert schema["example_pair"]["input"]
    assert schema["example_pair"]["output"]


def test_generation_plan_covers_requested_examples(monkeypatch):
    monkeypatch.setenv("DATA_GENERATOR_SYNTHETIC_OFFLINE", "1")
    schema = infer_schema_without_teacher(_config())

    plan = plan_synthetic_generation(_config(), schema, 23)

    assert sum(bucket["count"] for bucket in plan) == 23
    assert {bucket["name"] for bucket in plan} == {
        "core_positive",
        "core_negative",
        "boundary_cases",
        "format_variants",
        "hard_edge_cases",
    }
    assert {bucket["difficulty"] for bucket in plan} == {"easy", "medium", "hard"}


def test_generate_synthetic_data_offline_returns_valid_diverse_chat_records(monkeypatch):
    monkeypatch.setenv("DATA_GENERATOR_SYNTHETIC_OFFLINE", "1")
    config = _config(synthetic_examples=25)
    schema = infer_schema_without_teacher(config)

    raw = generate_synthetic_data(schema, 25, config=config)

    assert raw["format_meta"]["file_type"] == "synthetic_chat_jsonl"
    assert raw["format_meta"]["teacher_used"] is False
    assert len(raw["records"]) == 25
    assert raw["format_meta"]["quality_report"]["passed"] is True
    assert not any("TODO" in str(record) for record in raw["records"])
    for record in raw["records"]:
        messages = record["messages"]
        assert any(m["role"] == "user" for m in messages)
        assert any(m["role"] == "assistant" for m in messages)
        assert record["input"]
        assert record["output"]


# ── Teacher LLM path (legitimate: real Claude call structures real content) ──

def test_teacher_path_infers_schema_and_generates_batches(monkeypatch):
    monkeypatch.delenv("DATA_GENERATOR_SYNTHETIC_OFFLINE", raising=False)
    teacher = _FakeTeacher()

    from src.data_generator.mode_c.synthetic import build_mode_c_dataset
    result = build_mode_c_dataset(
        _config(synthetic_examples=12),
        teacher_client=teacher,
        n_examples=12,
    )

    assert result.schema["output_format"] == "one of: urgent, normal"
    assert result.validation_report["passed"] is True
    assert result.raw_data["format_meta"]["teacher_available"] is True
    assert result.raw_data["format_meta"]["teacher_used"] is True
    assert len(result.raw_data["records"]) == 12
    assert len(teacher.messages.calls) == 6
    assert all(call["model"] for call in teacher.messages.calls)


def test_no_spend_disables_synthetic_teacher_even_when_client_supplied(monkeypatch):
    monkeypatch.setenv("NO_SPEND", "1")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "present-but-should-not-be-used")
    teacher = _FakeTeacher()

    from src.data_generator.mode_c.synthetic import build_mode_c_dataset
    result = build_mode_c_dataset(
        _config(synthetic_examples=12),
        teacher_client=teacher,
        n_examples=12,
    )

    assert teacher.messages.calls == []
    assert result.raw_data["format_meta"]["teacher_available"] is False
    assert result.raw_data["format_meta"]["teacher_used"] is False
    assert result.validation_report["passed"] is True


def test_synthetic_auto_does_not_use_anthropic_key(monkeypatch):
    monkeypatch.delenv("DATA_GENERATOR_SYNTHETIC_OFFLINE", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "present-but-not-used")

    from src.data_generator.mode_c import synthetic as mode_c_synthetic

    def fail_client():
        raise AssertionError("synthetic auto mode should not construct Anthropic")

    monkeypatch.setattr(mode_c_synthetic, "_anthropic_client", fail_client)

    from src.data_generator.mode_c.synthetic import build_mode_c_dataset
    result = build_mode_c_dataset(_config(synthetic_examples=12), n_examples=12)

    assert result.raw_data["format_meta"]["teacher_available"] is False
    assert result.raw_data["format_meta"]["teacher_used"] is False
    assert result.validation_report["passed"] is True


# ── Validation ────────────────────────────────────────────────────────────────

def test_validate_synthetic_records_reports_malformed_and_duplicate_rows(monkeypatch):
    monkeypatch.setenv("DATA_GENERATOR_SYNTHETIC_OFFLINE", "1")
    schema = infer_schema_without_teacher(_config())

    quality = validate_synthetic_records(
        [
            {"messages": [{"role": "user", "content": "missing target"}]},
            {"input": "same", "output": "relevant"},
            {"input": "same", "output": "relevant"},
            {"input": "other", "output": "not_relevant"},
        ],
        schema,
        min_examples=3,
    )

    assert quality["passed"] is False
    assert quality["valid_records"] == 2
    assert quality["duplicate_records"] == 1
    assert any("assistant" in issue for issue in quality["issues"])
    assert any("duplicate" in issue for issue in quality["issues"])


def test_validate_synthetic_records_enforces_schema_labels(monkeypatch):
    monkeypatch.setenv("DATA_GENERATOR_SYNTHETIC_OFFLINE", "1")
    schema = {
        **infer_schema_without_teacher(_config()),
        "output_format": "one of: urgent, normal",
    }

    quality = validate_synthetic_records(
        [{"input": "server is down", "output": "not_relevant"}],
        schema,
        min_examples=1,
    )

    assert quality["passed"] is False
    assert any("schema labels" in issue for issue in quality["issues"])


# ── Mode C graph — offline stub behavior ─────────────────────────────────────

def test_mode_c_graph_offline_returns_stub_handoff(monkeypatch):
    """Offline mode returns a well-formed but zero-record handoff — no fake data."""
    monkeypatch.setenv("DATA_GENERATOR_SYNTHETIC_OFFLINE", "1")

    handoff = invoke_data_generator_graph(_config(synthetic_examples=10), data_path=None)

    assert handoff["target_subagent"] == "data_curation"
    assert handoff["mode_used"] == "C"
    # Offline stub has zero records — NOT fake placeholder data
    assert isinstance(handoff["raw_data"]["records"], list)


def test_mode_c_web_backend_fails_loudly_on_search_error(monkeypatch):
    """Mode C with real web backend raises instead of silently generating garbage."""
    monkeypatch.delenv("DATA_GENERATOR_SYNTHETIC_OFFLINE", raising=False)

    from src.data_generator.mode_c import nodes as mode_c_nodes

    def fail_search(_web_plan):
        raise RuntimeError("web unavailable")

    monkeypatch.setattr(mode_c_nodes, "search_web_sources", fail_search)

    with pytest.raises(RuntimeError, match="web unavailable"):
        invoke_data_generator_graph(_config(synthetic_examples=8), data_path=None)


def test_mode_c_offline_guard_prevents_web_calls(monkeypatch):
    """DATA_GENERATOR_SYNTHETIC_OFFLINE=1 prevents any real network call."""
    monkeypatch.setenv("DATA_GENERATOR_SYNTHETIC_OFFLINE", "1")

    from src.data_generator.mode_c import nodes as mode_c_nodes

    def fail_search(_web_plan):
        raise AssertionError("offline mode should not call web search")

    monkeypatch.setattr(mode_c_nodes, "search_web_sources", fail_search)

    # Should complete without calling search
    handoff = invoke_data_generator_graph(_config(synthetic_examples=8), data_path=None)
    assert handoff["mode_used"] == "C"


# ── scrape_web utility (used internally for structuring real web content) ────

def test_scrape_web_fallback_uses_same_standard_contract(monkeypatch):
    monkeypatch.setenv("DATA_GENERATOR_SYNTHETIC_OFFLINE", "1")
    schema = infer_schema_without_teacher(_config())

    raw = scrape_web("support-ticket urgency examples", schema, max_examples=9)

    assert len(raw["records"]) == 9
    assert raw["format_meta"]["quality_report"]["passed"] is True
    assert raw["format_meta"]["generation_plan"]


def test_scrape_web_global_offline_skips_mode_c_web_pipeline(monkeypatch):
    monkeypatch.setenv("DATA_GENERATOR_OFFLINE", "1")
    schema = infer_schema_without_teacher(_config())

    mock_llm = types.ModuleType("src.data_generator.mode_c.mock_llm")
    search = types.ModuleType("src.data_generator.mode_c.search")
    crawler = types.ModuleType("src.data_generator.mode_c.crawler")

    mock_llm.mock_plan_web_acquisition = lambda _config: pytest.fail(
        "offline scrape_web should not plan web acquisition"
    )
    search.search_web_sources = lambda _plan: pytest.fail(
        "offline scrape_web should not search"
    )
    crawler.crawl_and_extract_pages = lambda _results, _plan: pytest.fail(
        "offline scrape_web should not crawl"
    )
    monkeypatch.setitem(sys.modules, "src.data_generator.mode_c.mock_llm", mock_llm)
    monkeypatch.setitem(sys.modules, "src.data_generator.mode_c.search", search)
    monkeypatch.setitem(sys.modules, "src.data_generator.mode_c.crawler", crawler)

    raw = scrape_web("support-ticket urgency examples", schema, max_examples=9)

    assert len(raw["records"]) == 9
    assert raw["format_meta"]["web_acquisition_used"] is False
    assert raw["format_meta"]["web_acquisition_fallback"] == "deterministic_synthetic"


@pytest.mark.parametrize("flag_name", ["DATA_GENERATOR_OFFLINE", "NO_SPEND"])
def test_direct_mode_c_web_helpers_honor_offline_flags(monkeypatch, flag_name):
    from src.data_generator.mode_c import crawler, search

    monkeypatch.setenv(flag_name, "1")
    monkeypatch.setenv("TAVILY_API_KEY", "present-but-not-used")

    def fail_get(*_args, **_kwargs):
        raise AssertionError("offline Mode C helpers should not call requests.get")

    monkeypatch.setattr(crawler.requests, "get", fail_get)

    result = {
        "url": "https://example.com/page",
        "domain": "example.com",
        "title": "Example",
        "query": "support ticket urgency",
        "snippet": "",
    }

    assert search.search_web_sources({"search_queries": ["support ticket urgency"]}) == []
    assert crawler.crawl_and_extract_pages([result], {"max_pages": 1}) == []

    fetched = crawler.fetch_and_extract_one(result)
    assert fetched["content"] == ""
    assert flag_name in fetched["error"]
    assert fetched["metadata"]["extraction_method"] == "offline_guard"


def test_scrape_web_uses_mode_c_web_pipeline_when_available(monkeypatch):
    monkeypatch.delenv("DATA_GENERATOR_SYNTHETIC_OFFLINE", raising=False)
    monkeypatch.setenv("DATA_GENERATOR_MODE_C_BACKEND", "web")
    schema = infer_schema_without_teacher(_config())

    mock_llm = types.ModuleType("src.data_generator.mode_c.mock_llm")
    search = types.ModuleType("src.data_generator.mode_c.search")
    crawler = types.ModuleType("src.data_generator.mode_c.crawler")

    mock_llm.mock_plan_web_acquisition = lambda _config: {
        "search_queries": ["support ticket urgency"],
        "max_pages": 2,
    }
    search.search_web_sources = lambda _plan: [
        {
            "url": "https://example.com/support",
            "title": "Support urgency guide",
            "snippet": "urgent outage escalation",
        }
    ]
    crawler.crawl_and_extract_pages = lambda _results, _plan: [
        {
            "url": "https://example.com/support",
            "title": "Support urgency guide",
            "content": "Urgent tickets include outages, data loss, and security incidents.",
            "metadata": {"extraction_method": "test"},
        }
    ]
    monkeypatch.setitem(sys.modules, "src.data_generator.mode_c.mock_llm", mock_llm)
    monkeypatch.setitem(sys.modules, "src.data_generator.mode_c.search", search)
    monkeypatch.setitem(sys.modules, "src.data_generator.mode_c.crawler", crawler)

    raw = scrape_web("classify support tickets by urgency", schema, max_examples=2)

    assert raw["format_meta"]["web_acquisition_used"] is True
    assert raw["format_meta"]["file_type"] == "web_acquired_chat_jsonl"
    assert len(raw["records"]) == 1
    assert raw["records"][0]["source"] == "mode_c_web_acquisition"
    assert "Urgent tickets" in raw["records"][0]["messages"][0]["content"]
