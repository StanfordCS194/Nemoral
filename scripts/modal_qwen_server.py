from __future__ import annotations

import modal


APP_NAME = "data-curation-qwen-vllm"
MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
API_KEY = "token-abc123"


image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "vllm>=0.10.0",
        "transformers>=4.53.0",
        "tokenizers>=0.21.0",
        "accelerate>=1.8.0",
        "fastapi[standard]",
    )
)

app = modal.App(APP_NAME, image=image)


@app.function(
    gpu="L40S",
    scaledown_window=300,
    timeout=60 * 60,
)
@modal.web_server(8000, startup_timeout=600)
def serve() -> None:
    import os
    import subprocess

    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    os.environ["VLLM_ATTENTION_BACKEND"] = "FLASH_ATTN"

    subprocess.Popen(
        [
            "vllm",
            "serve",
            MODEL_NAME,
            "--host",
            "0.0.0.0",
            "--port",
            "8000",
            "--dtype",
            "auto",
            "--trust-remote-code",
            "--api-key",
            API_KEY,
        ]
    )
