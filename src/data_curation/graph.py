from __future__ import annotations

from typing import Any

from src.data_curation.nodes import (
    aggregate_raw_corpus_node,
    build_result_node,
    chunk_corpus_node,
    derive_extraction_schema_node,
    extract_structured_examples_node,
    ingest_handoff_node,
    merge_and_validate_node,
    structured_local_handoff_result,
    write_dataset_node,
)
from src.types import DataCurationState

try:
    from langgraph.graph import END, START, StateGraph
except Exception:  # pragma: no cover
    END = START = StateGraph = None


def build_data_curation_graph():
    if StateGraph is None:
        return _FallbackDataCurationGraph()

    graph = StateGraph(DataCurationState)
    graph.add_node("ingest_handoff", ingest_handoff_node)
    graph.add_node("aggregate_raw_corpus", aggregate_raw_corpus_node)
    graph.add_node("derive_extraction_schema", derive_extraction_schema_node)
    graph.add_node("chunk_corpus", chunk_corpus_node)
    graph.add_node("extract_structured_examples", extract_structured_examples_node)
    graph.add_node("merge_and_validate", merge_and_validate_node)
    graph.add_node("write_dataset", write_dataset_node)
    graph.add_node("build_result", build_result_node)

    graph.add_edge(START, "ingest_handoff")
    graph.add_edge("ingest_handoff", "aggregate_raw_corpus")
    graph.add_edge("aggregate_raw_corpus", "derive_extraction_schema")
    graph.add_edge("derive_extraction_schema", "chunk_corpus")
    graph.add_edge("chunk_corpus", "extract_structured_examples")
    graph.add_edge("extract_structured_examples", "merge_and_validate")
    graph.add_edge("merge_and_validate", "write_dataset")
    graph.add_edge("write_dataset", "build_result")
    graph.add_edge("build_result", END)
    return graph.compile()


def invoke_data_curation_graph(handoff: dict[str, Any] | str) -> dict[str, Any]:
    structured_result = structured_local_handoff_result(handoff)
    if structured_result is not None:
        return structured_result

    graph = build_data_curation_graph()
    final_state = graph.invoke({"handoff": handoff})
    result = final_state.get("result")
    if not result:
        raise RuntimeError("Data curation did not produce a DatasetResult.")
    return result


class _FallbackDataCurationGraph:
    def invoke(self, state: DataCurationState) -> DataCurationState:
        mutable_state: DataCurationState = dict(state)
        for node in (
            ingest_handoff_node,
            aggregate_raw_corpus_node,
            derive_extraction_schema_node,
            chunk_corpus_node,
            extract_structured_examples_node,
            merge_and_validate_node,
            write_dataset_node,
            build_result_node,
        ):
            mutable_state.update(node(mutable_state))
        return mutable_state
