"""Mode C acquisition package.

Web acquisition pipeline: plan → search (Tavily) → crawl → aggregate → structure (Claude).

Real data only. No synthetic placeholder generation as a production fallback.
The structuring step (structure_web_sources_for_sft) uses Claude to convert real crawled
web pages into SFT chat records — that's legitimate synthetic *formatting* of real content,
not random placeholder generation.
"""

from __future__ import annotations

from src.data_generator.mode_c.structuring import (
    WebStructuringResult,
    structure_web_sources_for_sft,
)


def plan_web_acquisition_node(*args, **kwargs):
    from src.data_generator.mode_c.nodes import plan_web_acquisition_node as _impl
    return _impl(*args, **kwargs)


def search_web_sources_node(*args, **kwargs):
    from src.data_generator.mode_c.nodes import search_web_sources_node as _impl
    return _impl(*args, **kwargs)


def crawl_web_pages_node(*args, **kwargs):
    from src.data_generator.mode_c.nodes import crawl_web_pages_node as _impl
    return _impl(*args, **kwargs)


def aggregate_web_sources_node(*args, **kwargs):
    from src.data_generator.mode_c.nodes import aggregate_web_sources_node as _impl
    return _impl(*args, **kwargs)


__all__ = [
    "WebStructuringResult",
    "aggregate_web_sources_node",
    "crawl_web_pages_node",
    "plan_web_acquisition_node",
    "search_web_sources_node",
    "structure_web_sources_for_sft",
]
