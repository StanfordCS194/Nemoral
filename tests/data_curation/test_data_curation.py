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


def _qa_config() -> dict:
    config = _base_config()
    config["training_procedure"] = {
        **config["training_procedure"],
        "task_type": "question-answering",
    }
    return config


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


def test_mode_a_structured_handoff_bypasses_live_extractor(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("DATA_CURATION_ARTIFACT_DIR", str(tmp_path / "artifacts"))
    monkeypatch.delenv("DATA_CURATION_LLM_PROVIDER", raising=False)
    monkeypatch.delenv("DATA_CURATION_LLM_MODEL", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    from src.data_curation import extractor

    def fail_extract(_chunk, _schema):
        raise AssertionError("Mode A structured rows should not call live extraction")

    monkeypatch.setattr(extractor, "extract_examples_from_chunk", fail_extract)

    handoff = {
        "target_subagent": "data_curation",
        "mode_used": "A",
        "curation_payload": {
            "records": [
                {
                    "record_id": "a_000001",
                    "input": "Classify this target keyword: alpha",
                    "output": "alpha",
                    "content": "Classify this target keyword: alpha",
                    "source_locator": "/tmp/train.jsonl",
                    "source_kind": "local",
                    "metadata": {"container_file_type": "jsonl"},
                },
                {
                    "record_id": "a_000002",
                    "input": "Classify this target keyword: beta",
                    "output": "beta",
                    "content": "Classify this target keyword: beta",
                    "source_locator": "/tmp/train.jsonl",
                    "source_kind": "local",
                    "metadata": {"container_file_type": "jsonl"},
                },
            ]
        },
        "config": _base_config(),
    }

    result = invoke_data_curation_graph(handoff)

    assert result["mode_used"] == "A"
    assert result["validation_report"]["passed"] is True
    assert "structured local fast path" in result["quality_notes"]
    assert result["schema"]["label_space"] == ["alpha", "beta"]
    assert result["dataset"]["training_format"] == "tinker_sft_input_output_jsonl"
    assert result["dataset"]["record_schema"] == {
        "input_field": "input",
        "output_field": "output",
        "metadata_field": "metadata",
    }
    assert Path(result["artifact_paths"]["manifest"]).exists()
    assert Path(result["artifact_paths"]["result"]).exists()
    dataset_dir = Path(result["dataset"]["path"])
    rows = []
    for path in (dataset_dir / "train.jsonl", dataset_dir / "val.jsonl", dataset_dir / "test.jsonl"):
        rows.extend(json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line)
    assert {row["output"] for row in rows} == {"alpha", "beta"}
    assert all(isinstance(row["input"], str) for row in rows)


def test_mode_a_structured_handoff_preserves_source_splits(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("DATA_CURATION_ARTIFACT_DIR", str(tmp_path / "artifacts"))

    handoff = {
        "target_subagent": "data_curation",
        "mode_used": "A",
        "curation_payload": {
            "records": [
                {
                    "record_id": "a_train_000001",
                    "input": "Question from train split",
                    "output": "Train answer",
                    "content": "Question from train split",
                    "source_locator": "/tmp/train.jsonl",
                    "source_kind": "local",
                    "metadata": {"split": "train", "container_file_type": "jsonl"},
                },
                {
                    "record_id": "a_val_000001",
                    "input": "Question from validation split",
                    "output": "Validation answer",
                    "content": "Question from validation split",
                    "source_locator": "/tmp/val.jsonl",
                    "source_kind": "local",
                    "metadata": {"split": "validation", "container_file_type": "jsonl"},
                },
                {
                    "record_id": "a_test_000001",
                    "input": "Question from test split",
                    "output": "Test answer",
                    "content": "Question from test split",
                    "source_locator": "/tmp/test.jsonl",
                    "source_kind": "local",
                    "metadata": {"split": "test", "container_file_type": "jsonl"},
                },
            ]
        },
        "config": _base_config(),
    }

    result = invoke_data_curation_graph(handoff)

    assert result["dataset"]["train_size"] == 1
    assert result["dataset"]["val_size"] == 1
    assert result["dataset"]["test_size"] == 1
    dataset_dir = Path(result["dataset"]["path"])
    train_rows = [
        json.loads(line)
        for line in (dataset_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    val_rows = [
        json.loads(line)
        for line in (dataset_dir / "val.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    test_rows = [
        json.loads(line)
        for line in (dataset_dir / "test.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    assert [row["input"] for row in train_rows] == ["Question from train split"]
    assert [row["input"] for row in val_rows] == ["Question from validation split"]
    assert [row["input"] for row in test_rows] == ["Question from test split"]


def test_mode_a_open_ended_qa_does_not_derive_label_space(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("DATA_CURATION_ARTIFACT_DIR", str(tmp_path / "artifacts"))

    records = [
        {
            "record_id": f"a_train_{idx:05d}",
            "input": f"GSM8K-style question {idx}",
            "output": f"Distinct worked answer {idx}",
            "content": f"GSM8K-style question {idx}",
            "source_locator": "/tmp/gsm8k.jsonl",
            "source_kind": "local",
            "metadata": {"split": "train", "container_file_type": "jsonl"},
        }
        for idx in range(30)
    ]
    handoff = {
        "target_subagent": "data_curation",
        "mode_used": "A",
        "curation_payload": {"records": records},
        "config": _qa_config(),
    }

    result = invoke_data_curation_graph(handoff)

    assert result["schema"]["task_type"] == "question-answering"
    assert result["schema"]["label_space"] == []
    assert result["dataset"]["train_size"] == 30
    assert result["validation_report"]["passed"] is True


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
