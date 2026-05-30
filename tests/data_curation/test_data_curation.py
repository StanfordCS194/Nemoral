from __future__ import annotations

import json
from pathlib import Path

from src.data_curation.graph import invoke_data_curation_graph
from src.data_curation.extractor import extract_examples_from_chunk


def _base_config() -> dict:
    return {
        "data": False,
        "prompt": "Train a banking intent classifier from raw examples.",
        "compute_budget": 8.0,
        "training_procedure": {
            "task_type": "text_classification",
            "data_format": "jsonl",
            "training_type": "SFT",
            "base_model": None,
            "hyperparameters": {},
            "notes": "data curation test",
        },
    }


def test_data_curation_structures_examples_from_handoff_dict(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("DATA_CURATION_ARTIFACT_DIR", str(tmp_path / "artifacts"))
    from src.data_curation import extractor

    def fake_extract(chunk, schema):
        text_field = schema["input_fields"][0]
        label_field = schema["output_fields"][0]
        first_doc = chunk["documents"][0]
        return {
            "examples": [
                {
                    "input": {text_field: "my card was declined"},
                    "output": {label_field: "card_declined"},
                    "evidence_span": "my card was declined",
                    "confidence": 0.97,
                    "source_chunk_id": chunk["chunk_id"],
                    "source_doc_ids": [first_doc["doc_id"]],
                    "source_locator": first_doc["source_locator"],
                    "source_kind": first_doc["source_kind"],
                    "metadata": {"extraction_method": "fake_llm"},
                },
                {
                    "input": {text_field: "I still have not received my refund"},
                    "output": {label_field: "refund_not_received"},
                    "evidence_span": "I still have not received my refund",
                    "confidence": 0.96,
                    "source_chunk_id": chunk["chunk_id"],
                    "source_doc_ids": [first_doc["doc_id"]],
                    "source_locator": first_doc["source_locator"],
                    "source_kind": first_doc["source_kind"],
                    "metadata": {"extraction_method": "fake_llm"},
                },
            ],
            "rejected": [],
        }

    monkeypatch.setattr(extractor, "extract_examples_from_chunk", fake_extract)

    handoff = {
        "target_subagent": "data_curation",
        "mode_used": "B",
        "curation_payload": {
            "records": [
                {
                    "record_id": "b_000001",
                    "input": "my card was declined",
                    "output": "card_declined",
                    "content": "my card was declined",
                    "source_locator": "hf://banking77/train/1",
                    "source_kind": "hf_dataset",
                    "metadata": {"container_file_type": "parquet"},
                },
                {
                    "record_id": "b_000002",
                    "input": "I still have not received my refund",
                    "output": "refund_not_received",
                    "content": "I still have not received my refund",
                    "source_locator": "hf://banking77/train/2",
                    "source_kind": "hf_dataset",
                    "metadata": {"container_file_type": "parquet"},
                },
            ]
        },
        "config": _base_config(),
    }

    result = invoke_data_curation_graph(handoff)

    assert result["mode_used"] == "B"
    assert result["dataset"]["format"] == "jsonl"
    assert result["dataset"]["train_size"] + result["dataset"]["val_size"] + result["dataset"]["test_size"] == 2
    assert result["validation_report"]["passed"] is True
    assert result["schema"]["task_type"] == "text_classification"
    assert Path(result["artifact_paths"]["human_readable"]).exists()
    assert Path(result["artifact_paths"]["result"]).exists()


def test_data_curation_raises_without_llm_configuration(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("DATA_CURATION_ARTIFACT_DIR", str(tmp_path / "artifacts"))
    from src.data_curation import extractor

    monkeypatch.setattr(extractor, "_load_settings", lambda: {})

    handoff = {
        "target_subagent": "data_curation",
        "mode_used": "C",
        "curation_payload": {
            "records": [
                {
                    "record_id": "c_000001",
                    "content": "Raw scraped content",
                    "source_locator": "https://example.com/page",
                    "source_kind": "web_page",
                    "metadata": {"domain": "example.com"},
                }
            ]
        },
        "config": _base_config(),
    }

    try:
        invoke_data_curation_graph(handoff)
    except RuntimeError as exc:
        assert "requires an LLM provider" in str(exc)
    else:
        raise AssertionError("Expected data curation to fail without LLM configuration.")


def test_data_curation_can_load_handoff_file_and_use_extractor(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("DATA_CURATION_ARTIFACT_DIR", str(tmp_path / "artifacts"))

    from src.data_curation import extractor

    def fake_extract(chunk, schema):
        text_field = schema["input_fields"][0]
        label_field = schema["output_fields"][0]
        return {
            "examples": [
                {
                    "input": {text_field: "my card was declined at checkout"},
                    "output": {label_field: "card_declined"},
                    "evidence_span": "my card was declined at checkout",
                    "confidence": 0.98,
                    "source_chunk_id": chunk["chunk_id"],
                    "source_doc_ids": [doc["doc_id"] for doc in chunk["documents"]],
                    "source_locator": chunk["documents"][0]["source_locator"],
                    "source_kind": chunk["documents"][0]["source_kind"],
                    "metadata": {"extraction_method": "fake_llm"},
                }
            ],
            "rejected": [],
        }

    monkeypatch.setattr(extractor, "extract_examples_from_chunk", fake_extract)

    handoff = {
        "target_subagent": "data_curation",
        "mode_used": "C",
        "curation_payload": {
            "records": [
                {
                    "record_id": "c_000001",
                    "input": "example.com",
                    "output": "",
                    "content": 'Customer complaints included: "my card was declined at checkout".',
                    "source_locator": "https://example.com/page",
                    "source_kind": "web_page",
                    "metadata": {"domain": "example.com", "container_file_type": "html"},
                }
            ]
        },
        "config": _base_config(),
    }
    handoff_path = tmp_path / "handoff.json"
    handoff_path.write_text(json.dumps(handoff, indent=2), encoding="utf-8")

    result = invoke_data_curation_graph(str(handoff_path))

    assert result["mode_used"] == "C"
    assert result["validation_report"]["passed"] is True
    train_path = Path(result["dataset"]["path"]) / "train.jsonl"
    assert Path(result["artifact_paths"]["human_readable"]).exists()
    all_paths = list(Path(result["dataset"]["path"]).glob("*.jsonl"))
    assert all_paths
    assert train_path.exists() or any(path.name in {"val.jsonl", "test.jsonl"} for path in all_paths)


def test_extractor_records_resolved_model_metadata(monkeypatch):
    monkeypatch.setenv("DATA_CURATION_LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("DATA_CURATION_LLM_MODEL", "openrouter/free")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")

    from src.data_curation import extractor

    def fake_openrouter(_prompt, model, _api_key):
        assert model == "openrouter/free"
        return {
            "text": json.dumps(
                {
                    "examples": [
                        {
                            "input": {"text": "my card was declined"},
                            "output": {"label": "card_declined"},
                            "evidence_span": "my card was declined",
                            "confidence": 0.91,
                        }
                    ]
                }
            ),
            "resolved_model": "meta-llama/llama-3.2-3b-instruct:free",
        }

    monkeypatch.setattr(extractor, "_call_openrouter", fake_openrouter)

    result = extract_examples_from_chunk(
        chunk={
            "chunk_id": "chunk_001",
            "text": "my card was declined",
            "documents": [
                {
                    "doc_id": "doc_001",
                    "source_locator": "https://example.com",
                    "source_kind": "web_page",
                    "metadata": {"domain": "example.com"},
                }
            ],
        },
        schema={
            "input_fields": ["text"],
            "output_fields": ["label"],
            "label_space": ["card_declined"],
            "task_type": "text_classification",
        },
    )

    example = result["examples"][0]
    assert example["metadata"]["llm_provider"] == "openrouter"
    assert example["metadata"]["llm_requested_model"] == "openrouter/free"
    assert example["metadata"]["llm_resolved_model"] == "meta-llama/llama-3.2-3b-instruct:free"


def test_extractor_supports_openai_provider(monkeypatch):
    monkeypatch.setenv("DATA_CURATION_LLM_PROVIDER", "openai")
    monkeypatch.setenv("DATA_CURATION_LLM_MODEL", "gpt-4o-mini")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    from src.data_curation import extractor

    def fake_openai(_prompt, model, _api_key):
        assert model == "gpt-4o-mini"
        return {
            "text": json.dumps(
                {
                    "examples": [
                        {
                            "input": {"text": "I never received my refund"},
                            "output": {"label": "refund_not_received"},
                            "evidence_span": "I never received my refund",
                            "confidence": 0.94,
                        }
                    ]
                }
            ),
            "resolved_model": "gpt-4o-mini-2024-07-18",
        }

    monkeypatch.setattr(extractor, "_call_openai", fake_openai)

    result = extract_examples_from_chunk(
        chunk={
            "chunk_id": "chunk_002",
            "text": "I never received my refund",
            "documents": [
                {
                    "doc_id": "doc_002",
                    "source_locator": "https://example.com/refunds",
                    "source_kind": "web_page",
                    "metadata": {"domain": "example.com"},
                }
            ],
        },
        schema={
            "input_fields": ["text"],
            "output_fields": ["label"],
            "label_space": ["refund_not_received"],
            "task_type": "text_classification",
        },
    )

    example = result["examples"][0]
    assert example["metadata"]["llm_provider"] == "openai"
    assert example["metadata"]["llm_requested_model"] == "gpt-4o-mini"
    assert example["metadata"]["llm_resolved_model"] == "gpt-4o-mini-2024-07-18"


def test_extractor_supports_openai_compatible_provider(monkeypatch):
    monkeypatch.setenv("DATA_CURATION_LLM_PROVIDER", "openai_compatible")
    monkeypatch.setenv("DATA_CURATION_LLM_MODEL", "Qwen/Qwen2.5-7B-Instruct")
    monkeypatch.setenv("DATA_CURATION_LLM_BASE_URL", "http://localhost:8000/v1")
    monkeypatch.setenv("DATA_CURATION_LLM_API_KEY", "token-abc123")

    from src.data_curation import extractor

    def fake_openai_compatible(_prompt, model, api_key, base_url, provider_name="OpenAI-compatible provider"):
        assert model == "Qwen/Qwen2.5-7B-Instruct"
        assert api_key == "token-abc123"
        assert base_url == "http://localhost:8000/v1"
        assert provider_name == "OpenAI-compatible provider"
        return {
            "text": json.dumps(
                {
                    "examples": [
                        {
                            "input": {"text": "food image shows pizza"},
                            "output": {"label": "pizza"},
                            "evidence_span": "food image shows pizza",
                            "confidence": 0.88,
                        }
                    ]
                }
            ),
            "resolved_model": "Qwen/Qwen2.5-7B-Instruct",
        }

    monkeypatch.setattr(extractor, "_call_openai_compatible", fake_openai_compatible)

    result = extract_examples_from_chunk(
        chunk={
            "chunk_id": "chunk_003",
            "text": "food image shows pizza",
            "documents": [
                {
                    "doc_id": "doc_003",
                    "source_locator": "https://example.com/pizza",
                    "source_kind": "web_page",
                    "metadata": {"domain": "example.com"},
                }
            ],
        },
        schema={
            "input_fields": ["text"],
            "output_fields": ["label"],
            "label_space": ["pizza"],
            "task_type": "image_classification",
        },
    )

    example = result["examples"][0]
    assert example["metadata"]["llm_provider"] == "openai_compatible"
    assert example["metadata"]["llm_requested_model"] == "Qwen/Qwen2.5-7B-Instruct"
    assert example["metadata"]["llm_resolved_model"] == "Qwen/Qwen2.5-7B-Instruct"
