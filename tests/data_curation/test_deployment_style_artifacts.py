from __future__ import annotations

import json
from pathlib import Path

from src.data_curation.graph import invoke_data_curation_graph


def _artifact_dir(test_name: str) -> Path:
    return Path("artifacts") / "data_curation" / test_name


def _mode_c_handoff_path() -> Path:
    return Path("artifacts") / "data_generator" / "test_mode_c_web_robust" / "raw_handoff_data.json"


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _assert_dataset_artifacts(out_dir: Path) -> dict:
    manifest_path = out_dir / "manifest.json"
    human_readable_path = out_dir / "human_readable.md"
    result_path = out_dir / "result.json"
    assert manifest_path.exists(), f"Missing manifest: {manifest_path}"
    assert human_readable_path.exists(), f"Missing human-readable summary: {human_readable_path}"
    assert result_path.exists(), f"Missing result bundle: {result_path}"
    manifest = _load_json(manifest_path)

    train_path = Path(str(manifest["artifacts"]["train"]))
    val_path = Path(str(manifest["artifacts"]["val"]))
    test_path = Path(str(manifest["artifacts"]["test"]))
    summary_path = Path(str(manifest["artifacts"]["summary"]))

    assert train_path.exists(), f"Missing train split: {train_path}"
    assert val_path.exists(), f"Missing val split: {val_path}"
    assert test_path.exists(), f"Missing test split: {test_path}"
    assert summary_path.exists(), f"Missing summary: {summary_path}"

    summary = _load_json(summary_path)
    dataset = manifest["dataset"]
    assert summary["train_size"] == dataset["train_size"]
    assert summary["val_size"] == dataset["val_size"]
    assert summary["test_size"] == dataset["test_size"]
    return manifest


def test_data_curation_saves_deployment_style_artifacts(monkeypatch):
    artifact_dir = _artifact_dir("test_data_curation_saves_deployment_style_artifacts")
    monkeypatch.setenv("DATA_CURATION_ARTIFACT_DIR", str(artifact_dir))
    handoff_path = _mode_c_handoff_path()
    assert handoff_path.exists(), f"Missing Mode C handoff artifact: {handoff_path}"

    from src.data_curation import extractor

    def fake_extract(chunk, schema):
        text_field = schema["input_fields"][0]
        label_field = schema["output_fields"][0]
        examples = []
        for doc in chunk["documents"]:
            raw = doc.get("raw_record", {})
            text_value = str(raw.get("input") or doc.get("content") or "").strip()
            if not text_value:
                continue
            label_value = _infer_demo_label(text_value)
            examples.append(
                {
                    "input": {text_field: text_value[:600]},
                    "output": {label_field: label_value},
                    "evidence_span": text_value[:240],
                    "confidence": 0.95,
                    "source_chunk_id": chunk["chunk_id"],
                    "source_doc_ids": [doc["doc_id"]],
                    "source_locator": doc["source_locator"],
                    "source_kind": doc["source_kind"],
                    "metadata": {
                        "extraction_method": "fake_llm",
                        "llm_provider": "test",
                        "llm_requested_model": "test-model",
                        "llm_resolved_model": "test-model",
                    },
                }
            )
        return {"examples": examples, "rejected": []}

    monkeypatch.setattr(extractor, "extract_examples_from_chunk", fake_extract)
    result = invoke_data_curation_graph(str(handoff_path))

    assert result["mode_used"] == "C"
    assert result["validation_report"]["passed"] is True
    assert "Structured" in result["quality_notes"]

    manifest = _assert_dataset_artifacts(artifact_dir)
    assert manifest["target_subagent"] == "data_curation"
    assert manifest["mode_used"] == "C"
    assert manifest["schema"]["task_type"]
    assert manifest["dataset"]["path"] == str(artifact_dir)
    assert result["artifact_paths"]["human_readable"] == str(artifact_dir / "human_readable.md")
    assert result["artifact_paths"]["result"] == str(artifact_dir / "result.json")

    train_rows = [
        json.loads(line)
        for line in Path(str(manifest["artifacts"]["train"])).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    val_rows = [
        json.loads(line)
        for line in Path(str(manifest["artifacts"]["val"])).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    test_rows = [
        json.loads(line)
        for line in Path(str(manifest["artifacts"]["test"])).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    all_rows = train_rows + val_rows + test_rows
    assert len(all_rows) >= 3
    source_kinds = {row["source_kind"] for row in all_rows}
    assert "web_page" in source_kinds
    assert any("kaggle" in row["source_locator"].lower() or "github" in row["source_locator"].lower() for row in all_rows)
    assert all(row["metadata"]["llm_requested_model"] == "test-model" for row in all_rows)


def _infer_demo_label(text: str) -> str:
    lowered = text.lower()
    if "sentiment" in lowered:
        return "sentiment_dataset"
    if "image" in lowered:
        return "image_dataset"
    if "review" in lowered:
        return "review_dataset"
    return "other"
