# Data Curation Test Guide

This README explains how to run the sub-agent 2 tests and where to inspect the saved dataset artifacts.

## Activate The Environment

From the repository root:

```bash
source .venv/bin/activate
```

If your virtual environment uses a different folder name, replace `.venv` with that name.

## Why `PYTHONPATH=.` Is Needed

The tests import modules from the repo root, for example:

```python
from src.data_curation.graph import invoke_data_curation_graph
```

Running tests with `PYTHONPATH=.` tells Python to treat the repository root as an import root.

## Run The Main Data Curation Tests

From the repository root:

```bash
source .venv/bin/activate
PYTHONPATH=. pytest -q tests/data_curation/test_data_curation.py
```

This covers:

- handoff dict ingestion
- handoff file ingestion
- provider metadata recording
- required-LLM failure path

## Run The Deployment-Style Artifact Test

To run the richer artifact-writing test:

```bash
source .venv/bin/activate
PYTHONPATH=. pytest -q tests/data_curation/test_deployment_style_artifacts.py
```

This test uses the real Mode C handoff artifact from:

- [`artifacts/data_generator/test_mode_c_web_robust`](</Users/ronpolonsky/Desktop/CS194W/spr26-Team-26/artifacts/data_generator/test_mode_c_web_robust>)

but it replaces the LLM call with a deterministic fake extractor so it stays fast.

## Run The Live Deployment-Style Test

To simulate deployment with a real LLM call on the real Mode C handoff artifact:

```bash
source .venv/bin/activate
export DATA_CURATION_RUN_LIVE=1
PYTHONPATH=. pytest -q tests/data_curation/test_live_mode_c_handoff.py -s
```

This test:

- reads the actual first-sub-agent handoff file at `artifacts/data_generator/test_mode_c_web_robust/raw_handoff_data.json`
- uses your real `.env` provider settings
- makes real LLM calls
- writes the resulting dataset artifacts under `artifacts/data_curation/test_live_mode_c_handoff`

It is intentionally slower than the mocked tests and may fail on:

- invalid provider config
- model availability
- API quota / rate limits
- malformed live model output

## Where To Find The Saved Results

The deployment-style test writes persistent outputs under:

- [`artifacts/data_curation/test_data_curation_saves_deployment_style_artifacts`](</Users/ronpolonsky/Desktop/CS194W/spr26-Team-26/artifacts/data_curation/test_data_curation_saves_deployment_style_artifacts>)

The live test writes persistent outputs under:

- [`artifacts/data_curation/test_live_mode_c_handoff`](</Users/ronpolonsky/Desktop/CS194W/spr26-Team-26/artifacts/data_curation/test_live_mode_c_handoff>)

Useful files inside that directory are:

- `train.jsonl`
- `val.jsonl`
- `test.jsonl`
- `summary.json`
- `manifest.json`
- `human_readable.md`
- `result.json`

## Run The Live Production-Style Runner

If you want the real first-sub-agent handoff, real chunking, real LLM calls, and saved interpretable artifacts without going through pytest assertions, use:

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

By default this writes to:

- [`artifacts/data_curation/live_mode_c_qwen_run`](</Users/ronpolonsky/Desktop/CS194W/spr26-Team-26/artifacts/data_curation/live_mode_c_qwen_run>)

You can override the destination with `DATA_CURATION_ARTIFACT_DIR`.

## What To Inspect

Open `manifest.json` first. It tells you:

- the mode used
- the derived extraction schema
- the saved dataset sizes
- the exact artifact file paths

Then inspect the JSONL split files to see the structured examples produced by sub-agent 2.
Open `human_readable.md` when you want the same run summarized in a more interpretable form.
