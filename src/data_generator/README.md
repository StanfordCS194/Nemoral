# Data Generator Test Guide

This README explains how to activate the Python environment, run the Data Generator tests, and find any saved artifact outputs.

## Activate The Environment

From the repository root:

```bash
source .venv/bin/activate
```

If your virtual environment uses a different folder name, replace `.venv` with that name.

## Why `PYTHONPATH=.` Is Needed

The tests import modules using the repo-root package path, for example:

```python
from src.data_generator.mode_a import load_raw_data
```

Running tests with `PYTHONPATH=.` tells Python to treat the repository root as an import root.

## Run The Main Mode A Local-Loading Test

From the repository root:

```bash
source .venv/bin/activate
PYTHONPATH=. pytest -q tests/data_generator/test_mode_a_local_data.py
```

This test checks local file and directory loading for Mode A. It verifies behavior for CSV, TSV, JSON, JSONL, text, image files, and generic directories.

## Run The Artifact-Writing Tests

To run the deployment-style artifact tests:

```bash
source .venv/bin/activate
PYTHONPATH=. pytest -q tests/data_generator/test_deployment_style_handoff_artifacts.py
```

To run only the richer persistent fake-user-data Mode A test:

```bash
source .venv/bin/activate
PYTHONPATH=. pytest -q tests/data_generator/test_deployment_style_handoff_artifacts.py -k test_mode_a_fake_user_data
```

## Where The Fake User Data Lives

The persistent deployment-style fake local input used by the richer Mode A artifact test is stored here:

- [`artifacts/fake_user_data/mode_a_rich_input`](</Users/ronpolonsky/Desktop/CS194W/spr26-Team-26/artifacts/fake_user_data/mode_a_rich_input>)

This directory contains mixed local inputs including:

- `reviews.csv`
- `support.jsonl`
- `eval.tsv`
- `examples.json`
- `notes.txt`
- `image_caption_seed.json`
- `reference.png`

## Where To Find Test Results

There are two kinds of results:

1. Pytest pass/fail output

This appears directly in the terminal after the test finishes.

Example:

```text
8 passed, 5 warnings in 2.22s
```

2. Persistent artifact outputs

Only some tests write saved artifacts to disk. Those outputs are written under:

- [`artifacts/data_generator`](</Users/ronpolonsky/Desktop/CS194W/spr26-Team-26/artifacts/data_generator>)

Useful output directories include:

- [`artifacts/data_generator/test_mode_a_fake_user_data`](</Users/ronpolonsky/Desktop/CS194W/spr26-Team-26/artifacts/data_generator/test_mode_a_fake_user_data>)
- [`artifacts/data_generator/test_mode_c_web_robust`](</Users/ronpolonsky/Desktop/CS194W/spr26-Team-26/artifacts/data_generator/test_mode_c_web_robust>)

## Which Files To Open Inside An Artifact Directory

The most useful files are:

- `artifact_manifest.json`: summary of what was saved
- `raw_handoff_data.json`: normalized handoff payload for sub-agent 2
- `debug_context.json`: richer debug context including the original handoff data
- `human_readable.md`: curation-facing human-readable summary
- `source_human_readable.md`: source acquisition report from the original mode

## Sub-Agent 2 Handoff

The main handoff file from sub-agent 1 into sub-agent 2 is:

- `raw_handoff_data.json`

For the real Mode C web acquisition flow, the most important handoff artifact is:

- [`artifacts/data_generator/test_mode_c_web_robust/raw_handoff_data.json`](</Users/ronpolonsky/Desktop/CS194W/spr26-Team-26/artifacts/data_generator/test_mode_c_web_robust/raw_handoff_data.json>)

This file is what the data curation sub-agent reads for:

- real corpus aggregation
- real chunking
- real structured-example extraction
- interpretable dataset artifact writing

## Live LLM Setup For Sub-Agent 2

The current live setup uses an open-weight model served on Modal:

- provider: `openai_compatible`
- model: `Qwen/Qwen2.5-7B-Instruct`
- serving stack: `vLLM`
- endpoint shape: OpenAI-compatible `/v1/chat/completions`

Even though the provider name is `openai_compatible`, the model is still Qwen. The name only refers to the HTTP API format.

Use these environment variables before running live curation:

```bash
export DATA_CURATION_LLM_PROVIDER=openai_compatible
export DATA_CURATION_LLM_MODEL=Qwen/Qwen2.5-7B-Instruct
export DATA_CURATION_LLM_BASE_URL=https://ronpo--data-curation-qwen-vllm-serve.modal.run/v1
export DATA_CURATION_LLM_API_KEY=token-abc123
export DATA_CURATION_LLM_TIMEOUT_SEC=300
export DATA_CURATION_LLM_MAX_TOKENS=256
```

Useful controls:

- `DATA_CURATION_MAX_CHUNKS`: limit how many chunks are processed for smoke tests
- `DATA_CURATION_ARTIFACT_DIR`: override the output directory

Example smoke-test configuration:

```bash
export DATA_CURATION_MAX_CHUNKS=3
```

## Run Real Handoff + Real Chunking + Real LLM Calls

To run the real first-sub-agent handoff through the live data-curation pipeline and save interpretable artifacts:

```bash
source .venv/bin/activate
export DATA_CURATION_LLM_PROVIDER=openai_compatible
export DATA_CURATION_LLM_MODEL=Qwen/Qwen2.5-7B-Instruct
export DATA_CURATION_LLM_BASE_URL=https://ronpo--data-curation-qwen-vllm-serve.modal.run/v1
export DATA_CURATION_LLM_API_KEY=token-abc123
export DATA_CURATION_LLM_TIMEOUT_SEC=300
export DATA_CURATION_LLM_MAX_TOKENS=256
export DATA_CURATION_MAX_CHUNKS=3
PYTHONPATH=. python3 scripts/run_data_curation_live.py
```

This uses:

- the real handoff from `artifacts/data_generator/test_mode_c_web_robust/raw_handoff_data.json`
- real chunking in sub-agent 2
- real Qwen/vLLM inference
- the same interpretable saved format used so far

The default live output directory is:

- [`artifacts/data_curation/live_mode_c_qwen_run`](</Users/ronpolonsky/Desktop/CS194W/spr26-Team-26/artifacts/data_curation/live_mode_c_qwen_run>)

Inside that directory, open:

- `manifest.json`
- `train.jsonl`
- `val.jsonl`
- `test.jsonl`
- `summary.json`

The row format is intentionally interpretable and includes:

- `input`
- `output`
- `evidence_span`
- `confidence`
- `source_chunk_id`
- `source_doc_ids`
- `source_locator`
- `source_kind`
- `metadata`

## Quick Interpretation Tip

One source file can produce many `record_id` values in the final handoff payload.

Examples:

- one CSV file -> one normalized record per row
- one JSONL file -> one normalized record per line/object
- one text file -> one normalized record per non-empty line
- one image file -> usually one normalized record
