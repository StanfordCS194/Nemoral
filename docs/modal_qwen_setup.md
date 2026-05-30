# Modal Qwen Setup

This guide deploys an open-weight `Qwen/Qwen2.5-7B-Instruct` server on Modal and points sub-agent 2 at it.

## 1. Install Modal Locally

From your laptop:

```bash
source .venv/bin/activate
pip install modal
modal setup
```

`modal setup` will open a browser so you can authenticate your local CLI with your Modal account.

## 2. Deploy The Server

From the repo root:

```bash
modal deploy scripts/modal_qwen_server.py
```

That deploys a GPU-backed web server exposing an OpenAI-compatible API via `vllm serve`.

## 3. Get The Endpoint URL

After deploy, Modal will print a public URL for the web endpoint.

It will look roughly like:

```text
https://your-workspace--data-curation-qwen-vllm-serve.modal.run
```

The repo expects an OpenAI-style `/v1` base URL, so your `.env` should use:

```env
DATA_CURATION_LLM_PROVIDER=openai_compatible
DATA_CURATION_LLM_MODEL=Qwen/Qwen2.5-7B-Instruct
DATA_CURATION_LLM_BASE_URL=https://your-workspace--data-curation-qwen-vllm-serve.modal.run/v1
DATA_CURATION_LLM_API_KEY=token-abc123
```

## 4. Run The Live Curation Test

```bash
source .venv/bin/activate
export DATA_CURATION_RUN_LIVE=1
PYTHONPATH=. pytest -q tests/data_curation/test_live_mode_c_handoff.py -s
```

This will:

- load the real Mode C handoff from `artifacts/data_generator/test_mode_c_web_robust/raw_handoff_data.json`
- send chunk extraction requests to your Modal-hosted Qwen server
- save outputs under `artifacts/data_curation/test_live_mode_c_handoff`

## Notes

- The script currently requests `gpu="L40S"` because it is a good default for a 7B instruct model. If your credits or availability make another GPU easier, change that string in `scripts/modal_qwen_server.py`.
- The API key in the script is just a placeholder shared secret between this repo and your Modal endpoint. Change it if you want.
- The first request may be slower because the model has to cold start.
