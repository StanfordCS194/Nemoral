"""
Tinker SDK Wrapper
Owner: Sid Potti

Thin wrapper around Thinking Machines Lab's Tinker training SDK.
Exposes helpers for creating clients, running training steps, saving
checkpoints, and tracking token-based billing.

Auth: set TINKER_API_KEY env var — read automatically by tinker.ServiceClient.
Pricing: published Tinker per-million token rates by operation category.

Reference: https://tinker-docs.thinkingmachines.ai/tinker/models/
"""

from __future__ import annotations

import importlib
import json
import os
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

tinker: Any | None = None
tinker_types: Any | None = None
_TINKER_AVAILABLE: bool | None = None

# ── Pricing constant ───────────────────────────────────────────────────────────
PRICING_SOURCE_URL = "https://tinker-docs.thinkingmachines.ai/tinker/models/"
PRICING_TABLE_VERSION = "tinker-docs models.json, checked 2026-06-04"
DEFAULT_PRICING_MODEL = "Qwen/Qwen3.5-9B"

TRAIN_FORWARD_BACKWARD = "train_forward_backward"
VALIDATION_FORWARD = "validation_forward"
SAMPLING_PROMPT = "sampling_prompt"
SAMPLING_GENERATED = "sampling_generated"
TOKEN_CATEGORIES = (
    TRAIN_FORWARD_BACKWARD,
    VALIDATION_FORWARD,
    SAMPLING_PROMPT,
    SAMPLING_GENERATED,
)
_CATEGORY_PRICE_KIND = {
    TRAIN_FORWARD_BACKWARD: "train",
    VALIDATION_FORWARD: "prefill",
    SAMPLING_PROMPT: "prefill",
    SAMPLING_GENERATED: "sample",
}

# USD per million tokens, copied from the official Tinker Models & Pricing table.
_TINKER_PRICE_PER_MILLION = {
    "Qwen/Qwen3.5-4B": {"prefill": 0.22, "sample": 0.67, "train": 0.67},
    "Qwen/Qwen3-4B-Instruct-2507": {"prefill": 0.07, "sample": 0.22, "train": 0.22},
    "Qwen/Qwen3.5-9B": {"prefill": 0.44, "sample": 1.33, "train": 1.33},
    "Qwen/Qwen3-8B": {"prefill": 0.13, "sample": 0.40, "train": 0.40},
    "Qwen/Qwen3-30B-A3B-Instruct-2507": {"prefill": 0.12, "sample": 0.30, "train": 0.36},
    "Qwen/Qwen3-30B-A3B": {"prefill": 0.12, "sample": 0.30, "train": 0.36},
    "Qwen/Qwen3-30B-A3B-Base": {"prefill": 0.12, "sample": 0.30, "train": 0.36},
    "Qwen/Qwen3-32B": {"prefill": 0.49, "sample": 1.47, "train": 1.47},
    "openai/gpt-oss-20b": {"prefill": 0.12, "sample": 0.30, "train": 0.36},
    "openai/gpt-oss-120b": {"prefill": 0.18, "sample": 0.44, "train": 0.52},
    "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16": {
        "prefill": 0.13,
        "sample": 0.33,
        "train": 0.40,
    },
    "meta-llama/Llama-3.1-8B": {"prefill": 0.13, "sample": 0.40, "train": 0.40},
    "meta-llama/Llama-3.1-8B-Instruct": {"prefill": 0.13, "sample": 0.40, "train": 0.40},
    "meta-llama/Llama-3.2-1B": {"prefill": 0.03, "sample": 0.09, "train": 0.09},
    "meta-llama/Llama-3.2-3B": {"prefill": 0.06, "sample": 0.18, "train": 0.18},
}

# ── Module-level state (per-process) ──────────────────────────────────────────
# job_id → cumulative tokens seen in run_training_step calls
_token_ledger: dict[str, int] = {}

# job_id → detailed categorized token ledger for live cost estimates
_cost_ledgers: dict[str, dict[str, Any]] = {}

# job_id → True when cancel_job() has been called
_cancel_signals: dict[str, bool] = {}


# ── Error class ────────────────────────────────────────────────────────────────

class TinkerAPIError(Exception):
    """Raised when a Tinker SDK call fails or the package is not installed."""

    def __init__(self, message: str, status_code: int = 0):
        super().__init__(f"Tinker error: {message}")
        self.status_code = status_code


def _require_tinker() -> None:
    global tinker, tinker_types, _TINKER_AVAILABLE
    if _TINKER_AVAILABLE is True:
        return
    if _TINKER_AVAILABLE is False:
        raise TinkerAPIError(
            "tinker package not installed — run: pip install tinker",
            status_code=0,
        )
    try:
        tinker = importlib.import_module("tinker")
        tinker_types = importlib.import_module("tinker.types")
        _TINKER_AVAILABLE = True
    except ImportError as exc:           # graceful degradation in test / CI envs
        tinker = None
        tinker_types = None
        _TINKER_AVAILABLE = False
        raise TinkerAPIError(
            "tinker package not installed — run: pip install tinker",
            status_code=0,
        ) from exc


def _env_flag_enabled(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _live_tinker_block_reason() -> str | None:
    if _env_flag_enabled("NO_SPEND"):
        return "NO_SPEND=1"
    if os.getenv("TINKER_BACKEND", "").strip().lower().replace("-", "_") == "dry_run":
        return "TINKER_BACKEND=dry_run"
    return None


def _require_live_tinker_allowed(operation: str) -> None:
    reason = _live_tinker_block_reason()
    if reason:
        raise TinkerAPIError(
            f"{operation} is blocked because live Tinker API calls are disabled by {reason}",
            status_code=0,
        )


# ── Client creation ────────────────────────────────────────────────────────────

def create_service_client() -> Any:
    """Creates and returns an authenticated Tinker ServiceClient.

    Reads TINKER_API_KEY from the environment automatically.
    """
    _require_live_tinker_allowed("create_service_client")
    _require_tinker()
    try:
        return tinker.ServiceClient()
    except Exception as exc:
        raise TinkerAPIError(str(exc)) from exc


def create_lora_training_client(
    service_client: Any,
    base_model: str,
    rank: int = 32,
) -> Any:
    """Creates a LoRA training client for the given HuggingFace base model.

    Returns a client with forward_backward / optim_step / save_weights methods.
    """
    _require_live_tinker_allowed("create_lora_training_client")
    _require_tinker()
    try:
        return service_client.create_lora_training_client(
            base_model=base_model,
            rank=rank,
        )
    except Exception as exc:
        raise TinkerAPIError(str(exc)) from exc


def create_sampling_client(
    service_client: Any,
    model_path: str,
) -> Any:
    """Creates a SamplingClient from a saved sampler checkpoint path."""
    _require_live_tinker_allowed("create_sampling_client")
    _require_tinker()
    try:
        return service_client.create_sampling_client(model_path=model_path)
    except Exception as exc:
        raise TinkerAPIError(str(exc)) from exc


# ── Tokenisation helpers ───────────────────────────────────────────────────────

def get_tokenizer(training_client: Any) -> Any:
    """Returns the tokeniser for the training client's base model."""
    _require_live_tinker_allowed("get_tokenizer")
    return training_client.get_tokenizer()


def make_datum(
    input_tokens: list[int],
    target_tokens: list[int] | None = None,
    weights: list[float] | None = None,
) -> Any:
    """Wraps token lists in a tinker.types.Datum for the training loop.

    If target_tokens is None a standard causal-LM shift is applied:
    input  = input_tokens[:-1]
    target = input_tokens[1:]
    """
    _require_live_tinker_allowed("make_datum")
    _require_tinker()
    if target_tokens is None:
        target_tokens = input_tokens[1:]
        input_tokens = input_tokens[:-1]
    if weights is None:
        weights = [1.0] * len(target_tokens)
    return tinker_types.Datum(
        model_input=tinker_types.ModelInput.from_ints(input_tokens),
        loss_fn_inputs={"weights": weights, "target_tokens": target_tokens},
    )


# ── Training loop primitives ───────────────────────────────────────────────────

def run_training_step(
    training_client: Any,
    batch: list[Any],
    learning_rate: float = 2e-5,
    job_id: str | None = None,
) -> dict:
    """Runs one forward/backward pass + AdamW optimizer step on a batch of Datums.

    Optionally records token usage to the ledger under *job_id*.
    Returns ``{"tokens_processed": int, "loss": float | None}``.
    """
    _require_live_tinker_allowed("run_training_step")
    _require_tinker()
    try:
        fwdbwd_result = training_client.forward_backward(
            batch, loss_fn="cross_entropy"
        ).result()
        training_client.optim_step(
            tinker_types.AdamParams(learning_rate=learning_rate)
        ).result()
    except Exception as exc:
        raise TinkerAPIError(str(exc)) from exc

    n_tokens = sum(len(d.model_input.tokens) for d in batch)
    if job_id:
        record_tokens(job_id, n_tokens)

    loss = getattr(fwdbwd_result, "loss", None)
    return {
        "tokens_processed": n_tokens,
        "loss": float(loss) if loss is not None else None,
    }


def run_training_loop(
    training_client: Any,
    batches: list[list[Any]],
    learning_rate: float = 2e-5,
    job_id: str | None = None,
    checkpoint_name: str = "final",
) -> dict:
    """Runs a full training loop over *batches*.

    Checks for cancellation between steps (via :func:`cancel_job`).
    Saves a final checkpoint when done or cancelled.
    Returns ``{"steps": int, "tokens": int, "cancelled": bool}``.
    """
    _require_live_tinker_allowed("run_training_loop")
    steps = 0
    total_tokens = 0
    cancelled = False

    for batch in batches:
        if job_id and is_cancelled(job_id):
            cancelled = True
            break
        result = run_training_step(
            training_client, batch,
            learning_rate=learning_rate,
            job_id=job_id,
        )
        steps += 1
        total_tokens += result["tokens_processed"]

    try:
        save_weights(training_client, checkpoint_name)
    except TinkerAPIError:
        pass  # best-effort checkpoint on error

    return {"steps": steps, "tokens": total_tokens, "cancelled": cancelled}


# ── Checkpointing & inference ──────────────────────────────────────────────────

def save_checkpoint(training_client: Any, name: str) -> Any:
    """Saves weights and returns a SamplingClient for inference against this checkpoint."""
    _require_live_tinker_allowed("save_checkpoint")
    _require_tinker()
    try:
        return training_client.save_weights_and_get_sampling_client(name=name)
    except Exception as exc:
        raise TinkerAPIError(str(exc)) from exc


def save_weights(training_client: Any, name: str) -> None:
    """Saves weights without returning a sampling client (fire-and-forget)."""
    _require_live_tinker_allowed("save_weights")
    _require_tinker()
    try:
        training_client.save_weights_for_sampler(name=name)
    except Exception as exc:
        raise TinkerAPIError(str(exc)) from exc


def sample(
    sampling_client: Any,
    prompt_tokens: list[int],
    num_samples: int = 1,
    max_new_tokens: int = 128,
    temperature: float = 1.0,
    job_id: str | None = None,
    model_id: str | None = None,
    ledger_path: str | os.PathLike[str] | None = None,
) -> list[list[int]]:
    """Runs inference using a saved checkpoint's SamplingClient.

    Returns a list of token-id lists (one per sample).
    """
    _require_live_tinker_allowed("sample")
    _require_tinker()
    try:
        model_input = tinker_types.ModelInput.from_ints(prompt_tokens)
        sampling_params = tinker_types.SamplingParams(
            max_tokens=max_new_tokens,
            temperature=temperature,
        )
        result = sampling_client.sample(
            prompt=model_input,
            num_samples=num_samples,
            sampling_params=sampling_params,
        )
        if hasattr(result, "result") and callable(result.result):
            result = result.result()
        sequences = getattr(result, "sequences", None) or getattr(result, "samples", None) or []
        outputs = [list(getattr(sequence, "tokens", [])) for sequence in sequences]
        if job_id:
            record_token_usage(
                job_id,
                SAMPLING_PROMPT,
                len(prompt_tokens),
                model_id=model_id,
                ledger_path=ledger_path,
            )
            record_token_usage(
                job_id,
                SAMPLING_GENERATED,
                sum(len(tokens) for tokens in outputs),
                model_id=model_id,
                ledger_path=ledger_path,
            )
        return outputs
    except Exception as exc:
        raise TinkerAPIError(str(exc)) from exc


def sample_text(
    sampling_client: Any,
    prompt_text: str,
    *,
    num_samples: int = 1,
    max_new_tokens: int = 128,
    temperature: float = 1.0,
    job_id: str | None = None,
    model_id: str | None = None,
    ledger_path: str | os.PathLike[str] | None = None,
) -> list[str]:
    """Runs inference directly from text using the sampling client's tokenizer."""
    _require_live_tinker_allowed("sample_text")
    try:
        tokenizer = sampling_client.get_tokenizer()
        prompt_tokens = tokenizer.encode(prompt_text)
        outputs = sample(
            sampling_client,
            prompt_tokens=list(prompt_tokens),
            num_samples=num_samples,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            job_id=job_id,
            model_id=model_id,
            ledger_path=ledger_path,
        )
        return [tokenizer.decode(tokens).strip() for tokens in outputs]
    except Exception as exc:
        if isinstance(exc, TinkerAPIError):
            raise
        raise TinkerAPIError(str(exc)) from exc


# ── Cost tracking ──────────────────────────────────────────────────────────────

def record_tokens(
    job_id: str,
    n_tokens: int,
    *,
    model_id: str | None = None,
    ledger_path: str | os.PathLike[str] | None = None,
) -> None:
    """Accumulates train forward/backward tokens in the ledger for *job_id*.

    This compatibility wrapper keeps older callers on the train-token path.
    Live SFT code passes the selected model id so pricing is model-specific.
    """
    record_token_usage(
        job_id,
        TRAIN_FORWARD_BACKWARD,
        n_tokens,
        model_id=model_id,
        ledger_path=ledger_path,
    )


def record_token_usage(
    job_id: str,
    category: str,
    n_tokens: int,
    *,
    model_id: str | None = None,
    ledger_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Records categorized Tinker token usage and returns the ledger snapshot."""
    if category not in TOKEN_CATEGORIES:
        raise ValueError(f"unknown Tinker token category: {category}")

    tokens = max(0, int(n_tokens))
    if category == TRAIN_FORWARD_BACKWARD:
        _token_ledger[job_id] = _token_ledger.get(job_id, 0) + tokens

    ledger = _cost_ledgers.get(job_id)
    if ledger is None:
        ledger = _new_cost_ledger(job_id, model_id)
        _cost_ledgers[job_id] = ledger
    elif model_id and ledger.get("model_id") != model_id:
        ledger["model_id"] = model_id

    counts = ledger.setdefault(
        "token_counts_by_category",
        {name: 0 for name in TOKEN_CATEGORIES},
    )
    counts[category] = int(counts.get(category, 0)) + tokens
    ledger["last_update_timestamp"] = _utc_now_iso()
    _recalculate_cost_ledger(ledger)

    snapshot = get_cost_ledger_snapshot(job_id)
    if ledger_path is not None:
        _write_cost_ledger(ledger_path, snapshot)
    return snapshot


def set_token_ledger_model(
    job_id: str,
    model_id: str,
    *,
    ledger_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Sets or corrects the selected model for an existing token ledger."""
    ledger = _cost_ledgers.get(job_id)
    if ledger is None:
        ledger = _new_cost_ledger(job_id, model_id)
        _cost_ledgers[job_id] = ledger
    else:
        ledger["model_id"] = model_id
        ledger["last_update_timestamp"] = _utc_now_iso()
        _recalculate_cost_ledger(ledger)
    snapshot = get_cost_ledger_snapshot(job_id)
    if ledger_path is not None:
        _write_cost_ledger(ledger_path, snapshot)
    return snapshot


def get_cost_ledger_snapshot(job_id: str) -> dict[str, Any]:
    """Returns a JSON-safe copy of the categorized published-price token ledger."""
    ledger = _cost_ledgers.get(job_id)
    if ledger is None:
        ledger = _new_cost_ledger(job_id, None)
    snapshot = deepcopy(ledger)
    snapshot["total_live_token_ledger_cost_usd"] = round(
        float(snapshot.get("total_live_token_ledger_cost_usd") or 0.0),
        6,
    )
    costs = snapshot.get("cost_by_category")
    if isinstance(costs, dict):
        snapshot["cost_by_category"] = {
            key: round(float(value or 0.0), 6)
            for key, value in costs.items()
        }
    return snapshot


def get_cumulative_spend(job_id: str) -> float:
    """Returns deterministic published-price token-ledger spend for *job_id*."""
    ledger = get_cost_ledger_snapshot(job_id)
    return round(float(ledger.get("total_live_token_ledger_cost_usd") or 0.0), 6)


def _new_cost_ledger(job_id: str, model_id: str | None) -> dict[str, Any]:
    ledger: dict[str, Any] = {
        "job_id": job_id,
        "model_id": model_id,
        "pricing_source": PRICING_SOURCE_URL,
        "pricing_table": PRICING_TABLE_VERSION,
        "token_counts_by_category": {name: 0 for name in TOKEN_CATEGORIES},
        "price_per_million_by_category": {},
        "cost_by_category": {name: 0.0 for name in TOKEN_CATEGORIES},
        "total_live_token_ledger_cost_usd": 0.0,
        "last_update_timestamp": _utc_now_iso(),
    }
    _recalculate_cost_ledger(ledger)
    return ledger


def _recalculate_cost_ledger(ledger: dict[str, Any]) -> None:
    model_id = ledger.get("model_id")
    prices = _TINKER_PRICE_PER_MILLION.get(model_id) if isinstance(model_id, str) else None
    counts = ledger.setdefault(
        "token_counts_by_category",
        {name: 0 for name in TOKEN_CATEGORIES},
    )
    price_by_category: dict[str, float] = {}
    cost_by_category: dict[str, float] = {}
    total = 0.0
    unavailable_reason = None

    if prices is None:
        if model_id:
            unavailable_reason = f"published Tinker pricing is not configured for model {model_id}"
        else:
            unavailable_reason = "model id is unavailable for published-price token ledger"

    for category in TOKEN_CATEGORIES:
        tokens = int(counts.get(category, 0))
        price_kind = _CATEGORY_PRICE_KIND[category]
        price = float(prices[price_kind]) if prices is not None else None
        if price is not None:
            price_by_category[category] = price
            cost = tokens / 1_000_000 * price
        else:
            cost = 0.0
        cost_by_category[category] = cost
        total += cost

    ledger["price_per_million_by_category"] = price_by_category
    ledger["cost_by_category"] = cost_by_category
    ledger["total_live_token_ledger_cost_usd"] = total
    if unavailable_reason:
        ledger["unavailable_reason"] = unavailable_reason
    else:
        ledger.pop("unavailable_reason", None)


def _write_cost_ledger(path: str | os.PathLike[str], payload: dict[str, Any]) -> None:
    ledger_path = Path(path)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with open(ledger_path, "w") as fh:
        json.dump(payload, fh, indent=2, allow_nan=False)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ── Job lifecycle helpers (cost_manager compatibility) ────────────────────────

def cancel_job(job_id: str) -> None:
    """Signals the training loop for *job_id* to stop at the next step boundary.

    Because Tinker training runs in-process (no remote job queue), cancellation
    is implemented as a module-level flag that :func:`run_training_loop` checks
    between batches.
    """
    _cancel_signals[job_id] = True


def is_cancelled(job_id: str) -> bool:
    """Returns True if :func:`cancel_job` has been called for *job_id*."""
    return _cancel_signals.get(job_id, False)
