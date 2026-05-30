from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from src.data_curation import extractor
from src.data_curation.graph import invoke_data_curation_graph


def _handoff_path() -> Path:
    return Path("artifacts") / "data_generator" / "test_mode_c_web_robust" / "raw_handoff_data.json"


def _artifact_dir() -> Path:
    return Path("artifacts") / "data_curation" / "test_live_mode_c_handoff"


def _provider_ready() -> bool:
    settings = extractor._load_settings()
    provider = settings.get("DATA_CURATION_LLM_PROVIDER", "").strip().lower()
    if not provider:
        return False
    if provider == "openrouter":
        return bool(settings.get("OPENROUTER_API_KEY", "").strip())
    if provider == "openai":
        return bool(settings.get("OPENAI_API_KEY", "").strip())
    if provider in {"openai_compatible", "vllm"}:
        return bool(
            settings.get("DATA_CURATION_LLM_BASE_URL", "").strip()
            and settings.get("DATA_CURATION_LLM_API_KEY", "").strip()
        )
    if provider == "anthropic":
        return bool(settings.get("ANTHROPIC_API_KEY", "").strip())
    return False


@pytest.mark.skipif(
    os.getenv("DATA_CURATION_RUN_LIVE", "").strip() != "1",
    reason="Set DATA_CURATION_RUN_LIVE=1 to run the live deployment-style curation test.",
)
@pytest.mark.skipif(
    not _provider_ready(),
    reason="Requires configured DATA_CURATION_LLM_PROVIDER plus matching API key.",
)
def test_live_mode_c_handoff_real_llm(monkeypatch):
    handoff_path = _handoff_path()
    assert handoff_path.exists(), f"Missing Mode C handoff artifact: {handoff_path}"

    out_dir = _artifact_dir()
    monkeypatch.setenv("DATA_CURATION_ARTIFACT_DIR", str(out_dir))

    result = invoke_data_curation_graph(str(handoff_path))

    assert result["mode_used"] == "C"
    assert result["dataset"]["format"] == "jsonl"
    assert result["validation_report"]["passed"] is True

    manifest_path = out_dir / "manifest.json"
    assert manifest_path.exists(), f"Missing manifest: {manifest_path}"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    train_path = Path(str(manifest["artifacts"]["train"]))
    val_path = Path(str(manifest["artifacts"]["val"]))
    test_path = Path(str(manifest["artifacts"]["test"]))
    summary_path = Path(str(manifest["artifacts"]["summary"]))

    assert train_path.exists()
    assert val_path.exists()
    assert test_path.exists()
    assert summary_path.exists()

    all_rows: list[dict] = []
    for split_path in (train_path, val_path, test_path):
        for line in split_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            all_rows.append(json.loads(line))

    assert all_rows, "Live curation run produced zero rows."
    assert any(row.get("source_kind") == "web_page" for row in all_rows)

    provider = extractor._load_settings().get("DATA_CURATION_LLM_PROVIDER", "").strip().lower()
    assert all(row.get("metadata", {}).get("llm_provider") == provider for row in all_rows)
    assert all(row.get("metadata", {}).get("llm_requested_model") for row in all_rows)

    print("")
    print("[live] Data curation completed from real Mode C handoff.")
    print(f"[live] Handoff:   {handoff_path}")
    print(f"[live] Manifest:  {manifest_path}")
    print(f"[live] Train:     {train_path}")
    print(f"[live] Val:       {val_path}")
    print(f"[live] Test:      {test_path}")
    print(f"[live] Rows:      {len(all_rows)}")
    print(f"[live] Provider:  {provider}")
    print("")
