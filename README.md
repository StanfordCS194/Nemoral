# Nemoral: An Autonomous Self-Improving ML Training Agent

## Demo

Give Nemoral a goal and a budget. In this demo, it prepares a movie review dataset, fine-tunes a sentiment classifier, and compares experiments under a $50 cap.

**[Download the full demo (MP4, 1:57, 19.5 MB)](https://github.com/StanfordCS194/Nemoral/raw/refs/heads/main/Team%2026%20Demo.mp4)**

[![Preview of Nemoral moving from a training objective through dataset review, model selection, and experiment results](docs/nemoral-demo.gif)](https://github.com/StanfordCS194/Nemoral/raw/refs/heads/main/Team%2026%20Demo.mp4)

## How it works

Nemoral is a multi-agent training pipeline for chat-style supervised fine-tuning. The current V1 path is:

1. Manager interprets the prompt, budget, and optional dataset source.
2. DataGen retrieves or creates raw source material and a curation handoff.
3. DataCuration aggregates, chunks, structures, validates, and writes finalized dataset splits.
4. DecisionEngine emits a Tinker SFT plan.
5. AutoResearch runs bounded baseline and candidate LoRA experiments.
6. The SDK-native Tinker runner writes metrics, manifests, and final checkpoint references.

The main implementation target is local JSONL chat/SFT data with records in either `messages` form or `input`/`output`-style pairs. Image classification, RL/GRPO, and full pre-training are outside the current V1 execution path.

---

## Current Entry Points

- Manager API: `src/server/app.py`
- Manager graph: `src/manager/manager.py`
- Data generation and curation: `src/data_generator/`
- Data curation graph: `src/data_curation/`
- AutoResearch graph: `src/autoresearch/autoresearch.py`
- Tinker SFT runner: `src/tinker_api/sft_runner.py`
- Frontend dashboard: `ml-agent-frontend/`
- Spec site: `spec-site/`

## Full App Flow

The frontend-backed run path is now:

1. `Manager`
2. `DataGen`
3. `DataCuration`
4. `DecisionEngine`
5. `Training`
6. `AutoResearch`

For Mode C web acquisition, the current setup uses Tavily-backed search/crawl plus teacher-backed web structuring. The resulting finalized dataset is then what trains the model.

## How To Run The Full App

### Docker

The easiest way to run the full stack is:

```bash
docker compose up --build
```

Then open:

- `http://localhost:8000`

This serves the built frontend and the FastAPI Manager API together.

To stop it:

```bash
docker compose down
```

### Local Backend + Frontend Dev

If you want to run the backend and frontend separately:

```bash
uvicorn src.server.app:app --reload --port 8000
```

In a second terminal:

```bash
cd ml-agent-frontend
npm install
npm run dev
```

Then open:

- `http://localhost:5173`

## What Artifacts Get Produced

Each run writes artifacts under:

- `outputs/api-runs/<run-id>/`

The most important subdirectories are:

- `data_generator/artifacts/`
- `data_curation/artifacts/`
- `experiments/<experiment-id>/`
- `logs/`

### Data Generator Artifacts

These explain where the source data came from before curation:

- `artifact_manifest.json`
- `raw_handoff_data.json`
- `human_readable.md`
- `source_human_readable.md`
- `debug_context.json`

For Mode C web runs, `source_human_readable.md` is the clearest provenance report. It shows:

- search queries
- Tavily/web result counts
- crawled page counts
- source URLs
- domains
- titles
- query strings
- content previews

### Data Curation Artifacts

These are the finalized training artifacts that were actually used by training:

- `manifest.json`
- `human_readable.md`
- `result.json`
- `train.jsonl`
- `val.jsonl`
- `test.jsonl`
- `summary.json`

Each finalized row can include:

- `input`
- `output`
- `evidence_span`
- `confidence`
- `source_chunk_id`
- `source_doc_ids`
- `source_locator`
- `source_kind`
- `metadata`

The goal is for finalized rows to preserve provenance like source URL, title, domain, query, and source type when available.

## How To Inspect What Data Was Actually Used

Open the curated split files:

- `outputs/api-runs/<run-id>/data_curation/artifacts/train.jsonl`
- `outputs/api-runs/<run-id>/data_curation/artifacts/val.jsonl`
- `outputs/api-runs/<run-id>/data_curation/artifacts/test.jsonl`

Quick terminal inspection:

```bash
sed -n '1,5p' outputs/api-runs/<run-id>/data_curation/artifacts/train.jsonl
wc -l outputs/api-runs/<run-id>/data_curation/artifacts/*.jsonl
```

## How Live Inference Works

The `Live Inference` panel in the frontend does not call the data-curation model. It uses the final fine-tuned Tinker checkpoint from that training run.

The path is:

1. frontend calls `POST /api/runs/{run_id}/infer`
2. backend loads the run manifest
3. backend reads `checkpoints.sampler_path`
4. backend restores a Tinker sampling client from that checkpoint
5. backend runs a real forward generation pass against the saved sampler

Important details:

- The base model used for recent runs is typically `Qwen/Qwen3.5-9B`
- The saved checkpoint is referenced by a `tinker://...` sampler path
- The actual weights are stored in Tinker’s system; the repo stores the manifest and checkpoint references

For classification runs, the backend adds a small label-only instruction at inference time so the fine-tuned generative model returns one exact label from the finalized label space instead of prose.

## What The Frontend Now Shows

After curation finishes, the frontend can show finalized data before training completes:

- total finalized rows
- train / val / test counts
- sampled finalized examples
- source report link

After the run completes, the frontend also shows:

- artifact links
- final sampler checkpoint path
- training state checkpoint path
- base model name
- exact inference prompt used
- raw final-model output

## Local Validation

```bash
python -m compileall src
python -m pytest tests -q --ignore=tests/integration/test_tinker_live_smoke.py
```

Live Tinker validation is opt-in and requires credentials:

```bash
RUN_LIVE_TINKER=1 TINKER_API_KEY=... TINKER_SMOKE_MODEL="Qwen/Qwen3.5-9B" TINKER_SMOKE_STEPS=5 \
  python -m pytest tests/integration/test_tinker_live_smoke.py -q -s
```

## Project Docs

- [Wiki Home](https://github.com/StanfordCS194/spr26-Team-26/wiki)
- [Spec Site](./spec-site)
- [Frontend README](./ml-agent-frontend/README.md)
