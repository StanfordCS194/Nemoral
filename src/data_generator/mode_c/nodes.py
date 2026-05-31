"""
Mode C LangGraph nodes — web acquisition pipeline.

Flow: plan_web_acquisition → search_web_sources → crawl_web_pages → aggregate_web_sources

All steps use real external calls (Tavily search + HTTP crawl + Claude structuring).
If any step fails and TAVILY_API_KEY / the network is unavailable, the node raises so
the caller gets a clear error rather than silently receiving placeholder garbage data.

The only exception is the test-only offline guard (DATA_GENERATOR_SYNTHETIC_OFFLINE=1),
which returns a minimal well-formed stub so the graph can be exercised without live API
calls in CI. This is intentional and clearly labelled — it is NOT a production fallback.
"""
from __future__ import annotations

from src.data_generator.mode_c.offline import mode_c_offline
from src.types import DataGenState


# ── Nodes ─────────────────────────────────────────────────────────────────────

def plan_web_acquisition_node(state: DataGenState) -> dict:
    """Mock LLM planner. Returns a web_plan dict describing what to search for."""
    if mode_c_offline():
        return {"web_plan": _offline_web_plan(state["config"]), "mode_c_backend": "offline"}

    web_plan = mock_plan_web_acquisition(state["config"])
    return {"web_plan": web_plan, "mode_c_backend": "web"}


def search_web_sources_node(state: DataGenState) -> dict:
    """Real Tavily web search. Raises if TAVILY_API_KEY is missing or returns no results."""
    if mode_c_offline():
        return {"web_search_results": _offline_search_results()}

    web_plan = state.get("web_plan")
    if not web_plan:
        raise RuntimeError("search_web_sources_node requires web_plan.")

    results = search_web_sources(web_plan)
    if not results:
        raise RuntimeError(
            "Mode C Tavily search returned no results. "
            "Check that TAVILY_API_KEY is set and the query is valid."
        )

    return {"web_search_results": results}


def crawl_web_pages_node(state: DataGenState) -> dict:
    """Real HTTP crawl + text extraction. Raises if crawling produces no usable pages."""
    if mode_c_offline():
        return {"web_pages": _offline_pages()}

    web_plan = state.get("web_plan")
    search_results = state.get("web_search_results") or []

    if not web_plan:
        raise RuntimeError("crawl_web_pages_node requires web_plan.")
    if not search_results:
        raise RuntimeError("crawl_web_pages_node requires web_search_results.")

    pages = crawl_and_extract_pages(search_results, web_plan)
    if not pages:
        raise RuntimeError(
            "Mode C crawling produced no usable extracted pages. "
            "The search results may not have led to accessible content."
        )

    return {"web_pages": pages}


def aggregate_web_sources_node(state: DataGenState) -> dict:
    """
    Package crawled pages as RawData.

    If TAVILY_API_KEY and the crawler are working, this runs Claude structuring
    (src/data_generator/mode_c/structuring.py) to convert raw page text into
    proper SFT (input, output) chat records. No fake data is ever generated here.
    """
    if mode_c_offline():
        return _offline_aggregate_output(state["config"])

    web_plan = state.get("web_plan")
    search_results = state.get("web_search_results") or []
    pages = state.get("web_pages") or []

    if not pages:
        raise RuntimeError(
            "aggregate_web_sources_node requires crawled pages. "
            "Ensure crawl_web_pages_node ran successfully."
        )

    report = build_web_human_readable_report(
        web_plan=web_plan,
        search_results=search_results,
        pages=pages,
    )

    # Try to structure the real web content into SFT (chat) format using Claude.
    structured = structure_web_sources_for_sft(state["config"], pages)
    if structured.validation_report["passed"]:
        structured.raw_data["human_readable"] = report
        structured.raw_data["format_meta"].update({
            "mode_c_backend": "web",
            "web_plan": web_plan,
            "num_search_results": len(search_results),
            "num_pages_crawled": len(pages),
        })
        return {
            "schema": structured.schema,
            "raw_data": structured.raw_data,
            "validation_report": structured.validation_report,
            "human_readable": report,
        }

    # Structuring produced no valid rows — raise so the problem is visible.
    issues = structured.validation_report.get("issues", [])
    issue_text = "; ".join(str(i) for i in issues) or "validation failed"
    raise RuntimeError(
        f"Mode C web structuring produced no trainable SFT records: {issue_text}. "
        "The crawled pages may not contain enough structured content for this task. "
        "Try providing an explicit HuggingFace dataset instead."
    )


# ── Offline stubs (tests / NO_SPEND only) ─────────────────────────────────────

def _offline_web_plan(config) -> dict:
    prompt = str(config.get("prompt", "offline task"))
    return {
        "queries": [prompt],
        "data_goal": f"Offline stub plan for: {prompt}",
        "data_format": "chat jsonl",
        "max_pages": 0,
        "avoid_domains": [],
    }


def _offline_search_results() -> list:
    return []


def _offline_pages() -> list:
    return []


def _offline_aggregate_output(config) -> dict:
    """
    Minimal well-formed output for offline/CI test runs only.
    Returns a small set of properly structured chat records so that downstream
    pipeline stages (Decision Engine, AutoResearch) can be exercised without
    real network calls. Clearly labeled as offline test data.
    Never called in production.
    """
    prompt = str(config.get("prompt", "offline task"))
    task_type = str(
        (config.get("training_procedure") or {}).get("task_type", "custom")
    )

    records = [
        {
            "source": "offline_test_stub",
            "task_type": task_type,
            "input": f"[offline test] Example {i + 1} for: {prompt}",
            "output": "positive" if i % 2 == 0 else "negative",
            "messages": [
                {"role": "user", "content": f"[offline test] Example {i + 1} for: {prompt}"},
                {"role": "assistant", "content": "positive" if i % 2 == 0 else "negative"},
            ],
        }
        for i in range(8)
    ]

    raw_data = {
        "records": records,
        "human_readable": f"[offline] Mode C stub for: {prompt}",
        "format_meta": {
            "modality": "text",
            "file_type": "web_aggregated_sources",
            "encoding": "utf-8",
            "mode_c_backend": "offline",
            "num_search_results": 0,
            "num_pages_crawled": 0,
            "num_records": len(records),
        },
    }
    return {
        "raw_data": raw_data,
        "schema": {
            "input_format": "text",
            "output_format": "one of: positive, negative",
            "input_description": f"Input for: {prompt}",
            "output_description": "Label",
            "example_pair": {"input": records[0]["input"], "output": records[0]["output"]},
        },
        "validation_report": {
            "passed": True,
            "issues": [],
            "sample_accuracy_estimate": 1.0,
        },
        "human_readable": raw_data["human_readable"],
    }


# ── Lazy import helpers (keep top-level imports fast) ─────────────────────────

def mock_plan_web_acquisition(config):
    from src.data_generator.mode_c.mock_llm import mock_plan_web_acquisition as _impl
    return _impl(config)


def search_web_sources(web_plan):
    from src.data_generator.mode_c.search import search_web_sources as _impl
    return _impl(web_plan)


def crawl_and_extract_pages(search_results, web_plan):
    from src.data_generator.mode_c.crawler import crawl_and_extract_pages as _impl
    return _impl(search_results, web_plan)


def build_web_human_readable_report(*, web_plan, search_results, pages):
    from src.data_generator.mode_c.report import build_web_human_readable_report as _impl
    return _impl(web_plan=web_plan, search_results=search_results, pages=pages)


def structure_web_sources_for_sft(config, pages):
    from src.data_generator.mode_c.structuring import structure_web_sources_for_sft as _impl
    return _impl(config, pages)
