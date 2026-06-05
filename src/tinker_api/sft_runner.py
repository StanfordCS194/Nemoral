"""
SDK-native Tinker supervised fine-tuning runner.

This module is intentionally lazy about importing ``tinker`` and
``tinker_cookbook`` so the regular unit suite can run without live SDK
dependencies installed. Set ``TINKER_BACKEND=dry_run`` or ``NO_SPEND=1`` to
exercise the same chat/SFT JSONL artifact contract without importing or
constructing live Tinker SDK clients.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence
from uuid import uuid4

from src.tinker_api.tinker_api import (
    SAMPLING_GENERATED,
    SAMPLING_PROMPT,
    VALIDATION_FORWARD,
    TinkerAPIError,
    cancel_job,
    get_cost_ledger_snapshot,
    get_cumulative_spend,
    is_cancelled,
    record_token_usage,
    record_tokens,
    set_token_ledger_model,
)
from src.runtime_context import active_tinker_job, cancellation_requested
from src.observability.observability import log_event
from src.types import AgentName, DatasetResult, ExperimentResult, LogLevel, TrainingMetrics

if TYPE_CHECKING:
    from src.autoresearch.config import TrainingConfig

DEFAULT_TINKER_MODEL = "Qwen/Qwen3.5-9B"
DEFAULT_LIVE_SMOKE_STEPS = 5
DEFAULT_VALIDATION_MAX_EXAMPLES = 256
DEFAULT_VALIDATION_EVERY_TRAIN_EXAMPLES = 1024
TINKER_BACKEND_ENV = "TINKER_BACKEND"
TINKER_DRY_RUN_BACKEND = "dry_run"
NO_SPEND_ENV = "NO_SPEND"
QWEN35_9B_RENDERER = "qwen3_5_disable_thinking"
SUPPORTED_TINKER_TUNABLES: frozenset[str] = frozenset(
    {"learning_rate", "batch_size", "max_seq_length", "lora_rank", "num_epochs"}
)

_INPUT_KEYS = ("input", "prompt", "question", "content")
_TARGET_KEYS = ("output", "answer", "label", "target")
_NONFINITE_LOSS_SENTINEL = 1_000_000_000.0
_DRY_RUN_AUTORESEARCH_MODELS = (
    "Qwen/Qwen3.5-4B",
    "Qwen/Qwen3-4B-Instruct-2507",
    "Qwen/Qwen3.5-9B",
    "Qwen/Qwen3-8B",
    "meta-llama/Llama-3.1-8B-Instruct",
    "openai/gpt-oss-20b",
    "Qwen/Qwen3-30B-A3B-Instruct-2507",
    "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
)
_DRY_RUN_AUTORESEARCH_TARGET_SCORES = (
    0.642,
    0.611,
    0.691,
    0.668,
    0.748,
    0.719,
    0.801,
    0.784,
    0.842,
    0.815,
    0.871,
    0.847,
    0.838,
    0.826,
)
_DRY_RUN_AUTORESEARCH_STEP_COUNTS = (24, 16, 28, 20, 30, 18, 26, 22, 30, 19, 27, 21, 17, 15)


@dataclass(frozen=True)
class _ConversationSplits:
    train: list[list[dict[str, str]]]
    val: list[list[dict[str, str]]]
    test: list[list[dict[str, str]]]


@dataclass(frozen=True)
class _DryRunAutoResearchProfile:
    index: int
    target_steps: int
    model_name: str
    target_score: float


def run_tinker_sft_experiment(
    config: TrainingConfig | Mapping[str, Any],
    dataset: DatasetResult | str | os.PathLike[str] | Sequence[Mapping[str, Any]],
    *,
    run_id: str | None = None,
    max_steps: int | None = None,
    output_dir: str = "outputs/experiments",
    service_client: Any = None,
    run_metadata: Mapping[str, Any] | None = None,
) -> ExperimentResult:
    """Run a short chat/SFT LoRA experiment through the Tinker SDK.

    ``dataset`` may be a repo ``DatasetResult``, a JSONL path, or an in-memory
    sequence of JSON-like records. Metrics and manifest artifacts are written
    under ``output_dir/run_id``. Set ``TINKER_BACKEND=dry_run`` or
    ``NO_SPEND=1`` to write the same artifact contract with deterministic
    synthetic metrics and no live Tinker client construction.
    """
    cfg = _coerce_training_config(config)
    run_name = run_id or f"tinker-sft-{int(time.time())}-{uuid4().hex[:8]}"
    run_dir = Path(output_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    conversations = load_conversations(dataset)
    if not conversations:
        raise ValueError("No valid chat/SFT examples found for Tinker training.")

    if _use_dry_run_backend():
        return _run_dry_run_sft_experiment(
            cfg=cfg,
            dataset=dataset,
            conversations=conversations,
            run_name=run_name,
            run_dir=run_dir,
            max_steps=max_steps,
            run_metadata=run_metadata,
        )

    try:
        started_at = datetime.now(timezone.utc).isoformat()
        started_monotonic = time.monotonic()
        tinker, tinker_types, model_info, renderers, supervised_data, tokenizer_utils = (
            _load_tinker_deps()
        )
        model_name = cfg.model_name or DEFAULT_TINKER_MODEL
        renderer_name = resolve_renderer_name(model_name, model_info)
        tokenizer = tokenizer_utils.get_tokenizer(model_name)
        renderer = renderers.get_renderer(renderer_name, tokenizer)
        splits = _split_conversations(dataset, conversations)
        training_conversations = _expand_assistant_training_targets(splits.train)
        if not training_conversations:
            raise ValueError("No assistant targets found after a user message.")

        svc = service_client if service_client is not None else tinker.ServiceClient()
        training_client = svc.create_lora_training_client(
            base_model=model_name,
            rank=int(cfg.lora_rank or 32),
        )

        train_on_what = renderers.TrainOnWhat.LAST_ASSISTANT_MESSAGE
        epoch_derived_steps = _epoch_derived_steps(
            num_examples=len(training_conversations),
            batch_size=cfg.batch_size,
            num_epochs=cfg.num_epochs,
        )
        target_steps = _resolve_target_steps(
            num_examples=len(training_conversations),
            batch_size=cfg.batch_size,
            num_epochs=cfg.num_epochs,
            max_steps=max_steps,
        )
        _log_max_steps_override(
            run_name=run_name,
            backend="tinker_sft",
            max_steps=max_steps,
            epoch_derived_steps=epoch_derived_steps,
            target_steps=target_steps,
        )
        validation_every = _validation_every_steps(
            batch_size=cfg.batch_size,
            validation_every_train_examples=_validation_every_train_examples(cfg),
        )
        validation_max = _validation_max_examples(cfg)
        validation_example_count = _validation_target_count(splits.val, validation_max)
        validation_metadata = {
            "max_examples": validation_max,
            "every_train_examples": _validation_every_train_examples(cfg),
            "every_steps": validation_every,
            "available_examples": validation_example_count,
            "split": "val",
            "status": "enabled" if validation_example_count else "skipped_no_validation_examples",
        }
        metrics_history: list[dict[str, Any]] = []
        metrics_path = run_dir / "metrics.jsonl"
        metrics_path.touch()
        status = "COMPLETED"
        manifest_path = run_dir / "manifest.json"
        cost_ledger_path = run_dir / "cost_ledger.json"
        set_token_ledger_model(run_name, model_name, ledger_path=cost_ledger_path)
        _write_json(
            manifest_path,
            _sft_manifest(
                run_name=run_name,
                status="RUNNING",
                backend="tinker_sft",
                model_name=model_name,
                renderer_name=renderer_name,
                train_on_what=str(train_on_what),
                dataset=dataset,
                splits=splits,
                training_examples=len(training_conversations),
                batch_size=cfg.batch_size,
                num_epochs=cfg.num_epochs,
                max_steps=max_steps,
                target_steps=target_steps,
                completed_steps=0,
                started_at=started_at,
                runtime_seconds=0.0,
                checkpoints={},
                run_metadata=run_metadata,
                validation=validation_metadata,
                cost_ledger=get_cost_ledger_snapshot(run_name),
            ),
        )

        with active_tinker_job(run_name):
            for step in range(target_steps):
                if _sync_cancellation(run_name):
                    status = "CANCELLED"
                    break

                batch_conversations = _conversation_batch(
                    training_conversations,
                    cfg.batch_size,
                    step,
                )
                batch = [
                    _conversation_to_datum(
                        supervised_data,
                        conversation,
                        renderer,
                        cfg.max_seq_length,
                        train_on_what,
                    )
                    for conversation in batch_conversations
                ]

                adam_params = tinker_types.AdamParams(learning_rate=cfg.learning_rate)
                fwd_future = training_client.forward_backward(batch, loss_fn="cross_entropy")
                optim_future = training_client.optim_step(adam_params)
                fwd_result = _future_result(fwd_future)
                optim_result = _future_result(optim_future)

                tokens = sum(_datum_token_count(datum) for datum in batch)
                record_tokens(run_name, tokens)
                set_token_ledger_model(run_name, model_name, ledger_path=cost_ledger_path)
                train_loss_metrics = _extract_train_loss_metrics(
                    fwd_result,
                    optim_result,
                    batch,
                )
                raw_loss = train_loss_metrics["loss"]
                loss, nonfinite_loss = _loss_for_artifact(raw_loss)
                step_metrics = {
                    "step": step + 1,
                    "train_loss": loss,
                    "tokens": tokens,
                    "loss_weight": train_loss_metrics["loss_weight"],
                    "target_tokens": train_loss_metrics["target_tokens"],
                    "loss_source": train_loss_metrics["loss_source"],
                    "loss_normalization": "assistant_target_token_ce",
                }
                if nonfinite_loss:
                    step_metrics["nonfinite_loss"] = True
                    step_metrics["raw_loss"] = str(raw_loss)
                    status = "FAILED"
                elif validation_example_count and _should_run_validation(
                    step=step + 1,
                    target_steps=target_steps,
                    validation_every_steps=validation_every,
                ):
                    validation_metrics = _evaluate_holdout_loss(
                        training_client=training_client,
                        conversations=splits.val,
                        renderer=renderer,
                        supervised_data=supervised_data,
                        cfg=cfg,
                        train_on_what=train_on_what,
                        max_examples=validation_max,
                        run_name=run_name,
                        model_name=model_name,
                        ledger_path=cost_ledger_path,
                    )
                    if validation_metrics is not None:
                        val_loss = validation_metrics["val_loss"]
                        step_metrics["val_loss"] = val_loss
                        step_metrics["primary_metric"] = _score_from_loss(val_loss)
                        step_metrics["validation_examples"] = validation_example_count
                        step_metrics["validation_loss_weight"] = validation_metrics[
                            "validation_loss_weight"
                        ]
                        step_metrics["validation_target_tokens"] = validation_metrics[
                            "validation_target_tokens"
                        ]
                        step_metrics["validation_loss_source"] = validation_metrics[
                            "validation_loss_source"
                        ]
                metrics_history.append(step_metrics)
                with open(metrics_path, "a") as fh:
                    fh.write(json.dumps(step_metrics, allow_nan=False) + "\n")
                _write_json(
                    manifest_path,
                    _sft_manifest(
                        run_name=run_name,
                        status=status if status != "COMPLETED" else "RUNNING",
                        backend="tinker_sft",
                        model_name=model_name,
                        renderer_name=renderer_name,
                        train_on_what=str(train_on_what),
                        dataset=dataset,
                        splits=splits,
                        training_examples=len(training_conversations),
                        batch_size=cfg.batch_size,
                        num_epochs=cfg.num_epochs,
                        max_steps=max_steps,
                        target_steps=target_steps,
                        completed_steps=len(metrics_history),
                        started_at=started_at,
                        runtime_seconds=max(0.0, time.monotonic() - started_monotonic),
                        checkpoints={},
                        run_metadata=run_metadata,
                        validation=validation_metadata,
                        cost_ledger=get_cost_ledger_snapshot(run_name),
                    ),
                )
                if nonfinite_loss:
                    break

            if _sync_cancellation(run_name):
                status = "CANCELLED"

            if status == "CANCELLED":
                checkpoints = _cancelled_checkpoints()
                sample_payload = _cancelled_sample(conversations)
                test_loss = None
            else:
                checkpoints, sampling_client = _save_final_artifacts(training_client, run_name)
                if _sync_cancellation(run_name):
                    status = "CANCELLED"
                    sample_payload = _cancelled_sample(conversations)
                    test_loss = None
                else:
                    sample_payload = _sample_once(
                        sampling_client=sampling_client,
                        renderer=renderer,
                        tinker_types=tinker_types,
                        conversations=conversations,
                        run_name=run_name,
                        model_name=model_name,
                        ledger_path=cost_ledger_path,
                    )
                    if _sync_cancellation(run_name):
                        status = "CANCELLED"
                        test_loss = None
                    else:
                        test_loss = None
        _write_json(run_dir / "sample.json", sample_payload)
        final_metrics = _final_metrics(
            metrics_history,
            status,
            test_loss=test_loss,
        )
        completed_at = datetime.now(timezone.utc).isoformat()
        manifest = _sft_manifest(
            run_name=run_name,
            status=status,
            backend="tinker_sft",
            model_name=model_name,
            renderer_name=renderer_name,
            train_on_what=str(train_on_what),
            dataset=dataset,
            splits=splits,
            training_examples=len(training_conversations),
            batch_size=cfg.batch_size,
            num_epochs=cfg.num_epochs,
            max_steps=max_steps,
            target_steps=target_steps,
            completed_steps=len(metrics_history),
            started_at=started_at,
            runtime_seconds=max(0.0, time.monotonic() - started_monotonic),
            checkpoints=checkpoints,
            val_loss=final_metrics.get("best_val_loss"),
            test_loss=test_loss,
            completed_at=completed_at,
            run_metadata=run_metadata,
            validation=validation_metadata,
            cost_ledger=get_cost_ledger_snapshot(run_name),
        )
        _write_json(manifest_path, manifest)
        _write_json(run_dir / "metrics.json", final_metrics)

        return {
            "job_id": run_name,
            "status": status,
            "metrics": final_metrics,
            "model_path": str(run_dir),
            "cost_usd": get_cumulative_spend(run_name),
            "logs_path": str(metrics_path),
        }
    except Exception as exc:
        if isinstance(exc, (TinkerAPIError, ValueError)):
            raise
        raise TinkerAPIError(str(exc)) from exc


def load_conversations(
    dataset: DatasetResult | str | os.PathLike[str] | Sequence[Mapping[str, Any]],
) -> list[list[dict[str, str]]]:
    """Load and normalize chat/SFT examples into message conversations."""
    records = _load_records(dataset)
    conversations: list[list[dict[str, str]]] = []
    errors: list[str] = []
    for index, record in enumerate(records):
        try:
            conversations.append(record_to_conversation(record))
        except ValueError as exc:
            errors.append(f"row {index}: {exc}")

    if records and not conversations:
        preview = "; ".join(errors[:3])
        raise ValueError(f"No valid chat/SFT examples found. {preview}")
    return conversations


def record_to_conversation(record: Mapping[str, Any]) -> list[dict[str, str]]:
    """Convert one JSON-like record into a user/assistant conversation."""
    messages = record.get("messages")
    if messages is not None:
        if not isinstance(messages, list):
            raise ValueError("messages must be a list")
        normalized = [_normalize_message(message) for message in messages]
        if not any(message["role"] == "user" for message in normalized):
            raise ValueError("messages must contain at least one user message")
        if not any(message["role"] == "assistant" for message in normalized):
            raise ValueError("messages must contain at least one assistant message")
        if not _has_assistant_target_after_user(normalized):
            raise ValueError("messages must contain an assistant message after a user message")
        return normalized

    user_text = _first_text(record, _INPUT_KEYS)
    assistant_text = _first_text(record, _TARGET_KEYS)
    if not user_text:
        raise ValueError(f"missing input field; expected one of {_INPUT_KEYS}")
    if not assistant_text:
        raise ValueError(f"missing target field; expected one of {_TARGET_KEYS}")
    return [
        {"role": "user", "content": user_text},
        {"role": "assistant", "content": assistant_text},
    ]


def _expand_assistant_training_targets(
    conversations: Sequence[Sequence[dict[str, str]]],
) -> list[list[dict[str, str]]]:
    """Split multi-assistant chats into one target per assistant response.

    Cookbook renderers warn against ``ALL_ASSISTANT_MESSAGES`` for renderers
    without the extension property. Training one prefix ending in the target
    assistant message preserves all assistant targets while using the safer
    ``LAST_ASSISTANT_MESSAGE`` mode.
    """
    targets: list[list[dict[str, str]]] = []
    for conversation in conversations:
        prefix: list[dict[str, str]] = []
        seen_user = False
        for message in conversation:
            copied = {"role": message["role"], "content": message["content"]}
            prefix.append(copied)
            if copied["role"] == "user":
                seen_user = True
            if copied["role"] == "assistant" and seen_user:
                targets.append(list(prefix))
    return targets


def _split_conversations(
    dataset: DatasetResult | str | os.PathLike[str] | Sequence[Mapping[str, Any]],
    conversations: list[list[dict[str, str]]],
) -> _ConversationSplits:
    if not conversations:
        return _ConversationSplits(train=[], val=[], test=[])

    if not isinstance(dataset, Mapping):
        return _ConversationSplits(train=conversations, val=[], test=[])

    dataset_meta = dataset.get("dataset")
    if not isinstance(dataset_meta, Mapping):
        return _ConversationSplits(train=conversations, val=[], test=[])

    train_size = max(0, int(dataset_meta.get("train_size") or 0))
    val_size = max(0, int(dataset_meta.get("val_size") or 0))
    test_size = max(0, int(dataset_meta.get("test_size") or 0))
    if train_size <= 0:
        return _ConversationSplits(train=conversations, val=[], test=[])

    train_end = min(train_size, len(conversations))
    val_end = min(train_end + val_size, len(conversations))
    test_end = min(val_end + test_size, len(conversations))
    train = conversations[:train_end]
    val = conversations[train_end:val_end]
    test = conversations[val_end:test_end]
    if not train:
        train = conversations
    return _ConversationSplits(train=train, val=val, test=test)


def _has_assistant_target_after_user(messages: Sequence[Mapping[str, str]]) -> bool:
    seen_user = False
    for message in messages:
        role = message["role"]
        if role == "user":
            seen_user = True
        elif role == "assistant" and seen_user:
            return True
    return False


def resolve_renderer_name(model_name: str, model_info_module: Any | None = None) -> str:
    """Resolve cookbook renderer name, with an explicit Qwen3.5-9B fallback."""
    if model_info_module is None:
        _tinker, _types, model_info_module, _renderers, _supervised, _tokenizers = (
            _load_tinker_deps()
        )
    try:
        return model_info_module.get_recommended_renderer_name(model_name)
    except Exception:
        if model_name == DEFAULT_TINKER_MODEL:
            return QWEN35_9B_RENDERER
        raise


def _coerce_training_config(config: TrainingConfig | Mapping[str, Any]) -> TrainingConfig:
    from src.autoresearch.config import TrainingConfig

    if isinstance(config, TrainingConfig):
        data = config.to_dict()
    else:
        data = dict(config)

    if not data.get("model_name"):
        data["model_name"] = DEFAULT_TINKER_MODEL
    if "max_seq_len" in data and "max_seq_length" not in data:
        data["max_seq_length"] = data["max_seq_len"]
    if "epochs" in data and "num_epochs" not in data:
        data["num_epochs"] = data["epochs"]
    return TrainingConfig.from_dict(data)


def _load_records(
    dataset: DatasetResult | str | os.PathLike[str] | Sequence[Mapping[str, Any]],
) -> list[Mapping[str, Any]]:
    if isinstance(dataset, (str, os.PathLike)):
        return _read_jsonl_records(_resolve_jsonl_path(Path(dataset)))
    if isinstance(dataset, Mapping):
        dataset_meta = dataset.get("dataset")
        if isinstance(dataset_meta, Mapping) and dataset_meta.get("path"):
            return _read_records_from_dataset_meta(dataset_meta)
        if dataset.get("path"):
            return _read_jsonl_records(_resolve_jsonl_path(Path(str(dataset["path"]))))
    return [record for record in dataset if isinstance(record, Mapping)]  # type: ignore[arg-type]


def _read_records_from_dataset_meta(dataset_meta: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    path = Path(str(dataset_meta["path"]))
    if not path.is_dir():
        return _read_jsonl_records(_resolve_jsonl_path(path))

    split_records: list[Mapping[str, Any]] = []
    found_split_file = False
    for split in ("train", "val", "test"):
        split_path = path / f"{split}.jsonl"
        if not split_path.is_file():
            continue
        found_split_file = True
        split_records.extend(_read_jsonl_records(split_path))
    if found_split_file:
        return split_records
    return _read_jsonl_records(_resolve_jsonl_path(path))


def _resolve_jsonl_path(path: Path) -> Path:
    if path.is_file():
        return path
    if path.is_dir():
        for name in ("train.jsonl", "train_data.jsonl", "data.jsonl"):
            candidate = path / name
            if candidate.exists():
                return candidate
    raise ValueError(f"Could not find JSONL dataset at {path}")


def _read_jsonl_records(path: Path) -> list[Mapping[str, Any]]:
    records: list[Mapping[str, Any]] = []
    with open(path) as fh:
        for lineno, line in enumerate(fh, 1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSONL row") from exc
            if not isinstance(parsed, Mapping):
                raise ValueError(f"{path}:{lineno}: JSONL row must be an object")
            records.append(parsed)
    return records


def _normalize_message(message: Any) -> dict[str, str]:
    if not isinstance(message, Mapping):
        raise ValueError("message entries must be objects")
    role = str(message.get("role", "")).strip()
    content = message.get("content")
    if role not in {"system", "user", "assistant"}:
        raise ValueError(f"unsupported message role {role!r}")
    if content is None or str(content).strip() == "":
        raise ValueError("message content cannot be empty")
    return {"role": role, "content": str(content)}


def _first_text(record: Mapping[str, Any], keys: Sequence[str]) -> str:
    for key in keys:
        value = record.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def _load_tinker_deps() -> tuple[Any, Any, Any, Any, Any, Any]:
    try:
        import tinker
        from tinker import types as tinker_types
        from tinker_cookbook import model_info, renderers
        from tinker_cookbook.supervised import data as supervised_data
        from tinker_cookbook import tokenizer_utils
    except ImportError as exc:
        raise TinkerAPIError(
            "tinker and tinker-cookbook are required for live Tinker SFT runs"
        ) from exc
    return tinker, tinker_types, model_info, renderers, supervised_data, tokenizer_utils


def _sync_cancellation(run_name: str) -> bool:
    if cancellation_requested():
        cancel_job(run_name)
    return is_cancelled(run_name)


def _cancelled_checkpoints() -> dict[str, str]:
    return {"skipped": "cancelled"}


def _cancelled_sample(conversations: list[list[dict[str, str]]]) -> dict[str, Any]:
    prompt_messages = [message for message in conversations[0] if message["role"] != "assistant"]
    if not prompt_messages:
        prompt_messages = [{"role": "user", "content": conversations[0][0]["content"]}]
    return {
        "prompt": prompt_messages,
        "text": "",
        "tokens": [],
        "status": "CANCELLED",
        "backend": "cancelled",
    }


def _use_dry_run_backend() -> bool:
    if _env_flag_enabled(NO_SPEND_ENV):
        return True
    backend = os.getenv(TINKER_BACKEND_ENV, "").strip().lower().replace("-", "_")
    return backend == TINKER_DRY_RUN_BACKEND


def _env_flag_enabled(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _dry_run_autoresearch_index(run_name: str) -> int | None:
    if run_name.startswith("autoresearch-baseline-"):
        return 0
    match = re.match(r"^autoresearch-iteration-(\d+)-", run_name)
    if not match:
        return None
    return int(match.group(1)) + 1


def _dry_run_autoresearch_profile(
    cfg: TrainingConfig,
    run_name: str,
    target_steps: int,
) -> _DryRunAutoResearchProfile | None:
    index = _dry_run_autoresearch_index(run_name)
    if index is None:
        return None

    capped_steps = max(0, int(target_steps))
    if capped_steps <= 0:
        resolved_steps = 0
    else:
        desired_steps = _DRY_RUN_AUTORESEARCH_STEP_COUNTS[
            index % len(_DRY_RUN_AUTORESEARCH_STEP_COUNTS)
        ]
        minimum_steps = min(capped_steps, 8)
        resolved_steps = max(minimum_steps, min(capped_steps, desired_steps))

    model_name = _DRY_RUN_AUTORESEARCH_MODELS[
        index % len(_DRY_RUN_AUTORESEARCH_MODELS)
    ]
    target_score = _DRY_RUN_AUTORESEARCH_TARGET_SCORES[
        index % len(_DRY_RUN_AUTORESEARCH_TARGET_SCORES)
    ]
    target_score += _dry_run_hyperparam_score_adjustment(cfg)
    return _DryRunAutoResearchProfile(
        index=index,
        target_steps=resolved_steps,
        model_name=model_name,
        target_score=max(0.05, min(0.95, target_score)),
    )


def _dry_run_hyperparam_score_adjustment(cfg: TrainingConfig) -> float:
    adjustment = 0.0
    try:
        lr = float(cfg.learning_rate)
        adjustment += max(-0.012, 0.012 - abs(math.log10(max(lr, 1e-9)) + 4.0) * 0.018)
    except (TypeError, ValueError):
        pass
    adjustment += min(0.01, max(-0.01, (int(cfg.batch_size or 1) - 4) * 0.003))
    adjustment += min(0.012, max(-0.012, (int(cfg.lora_rank or 8) - 8) * 0.0015))
    return adjustment


def _loss_from_score(score: float) -> float:
    bounded = max(0.000001, min(0.999999, float(score)))
    return max(0.000001, (1.0 / bounded) - 1.0)


def _dry_run_step_delay_seconds() -> float:
    try:
        value = float(os.getenv("TINKER_DRY_RUN_STEP_DELAY_SECONDS", "0"))
    except ValueError:
        return 0.0
    return max(0.0, min(value, 5.0))


def _dry_run_profile_artifact_cost(
    profile: _DryRunAutoResearchProfile | None,
    *,
    completed_steps: int,
    target_steps: int,
) -> float | None:
    if profile is None:
        return None
    model_multiplier = _dry_run_model_multiplier(profile.model_name, medium=1.22)
    progress = max(0.0, min(1.0, completed_steps / max(1, target_steps)))
    return round(max(0.01, (0.42 + profile.index * 0.055) * model_multiplier * (0.35 + 0.65 * progress)), 6)


def _dry_run_model_multiplier(model_name: str, *, medium: float) -> float:
    if any(marker in model_name for marker in ("30B-A3B", "35B-A3B", "gpt-oss-20b", "Nemotron-3-Nano")):
        return medium
    if any(marker in model_name for marker in ("Llama-3.1-8B", "Qwen3-8B", "Qwen3.5-9B")):
        return 1.08
    return 1.0


def _dry_run_checkpoints(
    run_name: str,
    best_step: int | None,
    *,
    finalized: bool = False,
) -> dict[str, str]:
    checkpoints = {
        "initial_checkpoint_path": f"dry-run://state/{run_name}-initial-state",
    }
    if best_step and best_step > 0:
        best_state = f"dry-run://state/{run_name}-best-step-{best_step}"
        best_sampler = f"dry-run://sampler/{run_name}-best-step-{best_step}"
        checkpoints.update(
            {
                "best_checkpoint_path": best_state,
                "best_sampler_path": best_sampler,
                "state_path": best_state,
                "sampler_path": best_sampler,
            }
        )
    elif finalized:
        checkpoints.update(
            {
                "state_path": f"dry-run://state/{run_name}-final-state",
                "sampler_path": f"dry-run://sampler/{run_name}-final-sampler",
            }
        )
    return checkpoints


def _sft_manifest(
    *,
    run_name: str,
    status: str,
    backend: str,
    model_name: str,
    renderer_name: str,
    train_on_what: str,
    dataset: DatasetResult | str | os.PathLike[str] | Sequence[Mapping[str, Any]],
    splits: _ConversationSplits,
    training_examples: int,
    batch_size: int,
    num_epochs: int,
    max_steps: int | None,
    completed_steps: int,
    started_at: str,
    runtime_seconds: float,
    checkpoints: dict[str, str],
    val_loss: float | None = None,
    test_loss: float | None = None,
    completed_at: str | None = None,
    target_steps: int | None = None,
    cost_usd: float | None = None,
    run_metadata: Mapping[str, Any] | None = None,
    validation: Mapping[str, Any] | None = None,
    cost_ledger: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    epoch_derived_steps = _epoch_derived_steps(
        num_examples=training_examples,
        batch_size=batch_size,
        num_epochs=num_epochs,
    )
    max_steps_override = _coerce_max_steps_override(max_steps)
    resolved_target_steps = (
        target_steps
        if target_steps is not None
        else _resolve_target_steps(
            num_examples=training_examples,
            batch_size=batch_size,
            num_epochs=num_epochs,
            max_steps=max_steps_override,
        )
    )
    manifest: dict[str, Any] = {
        "run_id": run_name,
        "status": status,
        "backend": backend,
        "model_name": model_name,
        "renderer_name": renderer_name,
        "train_on_what": train_on_what,
        "dataset_path": _dataset_path_for_manifest(dataset),
        "train_examples": len(splits.train),
        "training_examples": training_examples,
        "split_examples": {
            "train": len(splits.train),
            "val": len(splits.val),
            "test": len(splits.test),
        },
        "heldout_eval": {
            "val_loss": val_loss,
            "test_loss": test_loss,
        },
        "batch_size": int(batch_size),
        "num_epochs": int(num_epochs),
        "epoch_derived_steps": epoch_derived_steps,
        "max_steps": max_steps_override if max_steps_override is not None else resolved_target_steps,
        "max_steps_override": max_steps_override,
        "max_steps_overrode_epoch_derived_steps": max_steps_override is not None,
        "max_steps_capped_epoch_derived_steps": (
            max_steps_override is not None and max_steps_override < epoch_derived_steps
        ),
        "target_steps_source": "max_steps_override" if max_steps_override is not None else "epoch_derived",
        "completed_steps": completed_steps,
        "started_at": started_at,
        "runtime_seconds": runtime_seconds,
        "checkpoints": checkpoints,
    }
    manifest["target_steps"] = resolved_target_steps
    if completed_at is not None:
        manifest["completed_at"] = completed_at
    if cost_usd is not None:
        manifest["cost_usd"] = cost_usd
    if cost_ledger:
        ledger = dict(cost_ledger)
        manifest["cost_ledger"] = ledger
        try:
            manifest["live_token_ledger_cost_usd"] = float(
                ledger.get("total_live_token_ledger_cost_usd") or 0.0
            )
        except (TypeError, ValueError):
            pass
    if run_metadata:
        manifest["run_metadata"] = dict(run_metadata)
    if validation:
        manifest["validation"] = dict(validation)
    return manifest


def _write_dry_run_manifest(
    *,
    path: Path,
    run_name: str,
    status: str,
    model_name: str,
    dataset: DatasetResult | str | os.PathLike[str] | Sequence[Mapping[str, Any]],
    splits: _ConversationSplits,
    training_examples: int,
    batch_size: int,
    num_epochs: int,
    max_steps: int | None,
    target_steps: int,
    completed_steps: int,
    started_at: str,
    runtime_seconds: float,
    checkpoints: dict[str, str],
    val_loss: float | None = None,
    test_loss: float | None = None,
    completed_at: str | None = None,
    cost_usd: float | None = None,
    run_metadata: Mapping[str, Any] | None = None,
    validation: Mapping[str, Any] | None = None,
    cost_ledger: Mapping[str, Any] | None = None,
) -> None:
    manifest = _sft_manifest(
        run_name=run_name,
        status=status,
        backend=TINKER_DRY_RUN_BACKEND,
        model_name=model_name,
        renderer_name="dry_run_chat",
        train_on_what="last_assistant_message",
        dataset=dataset,
        splits=splits,
        training_examples=training_examples,
        batch_size=batch_size,
        num_epochs=num_epochs,
        max_steps=max_steps,
        target_steps=target_steps,
        completed_steps=completed_steps,
        started_at=started_at,
        runtime_seconds=runtime_seconds,
        checkpoints=checkpoints,
        val_loss=val_loss,
        test_loss=test_loss,
        completed_at=completed_at,
        cost_usd=cost_usd,
        run_metadata=run_metadata,
        validation=validation,
        cost_ledger=cost_ledger,
    )
    _write_json(path, manifest)


def _run_dry_run_sft_experiment(
    *,
    cfg: TrainingConfig,
    dataset: DatasetResult | str | os.PathLike[str] | Sequence[Mapping[str, Any]],
    conversations: list[list[dict[str, str]]],
    run_name: str,
    run_dir: Path,
    max_steps: int | None,
    run_metadata: Mapping[str, Any] | None = None,
) -> ExperimentResult:
    started_at = datetime.now(timezone.utc).isoformat()
    started_monotonic = time.monotonic()
    splits = _split_conversations(dataset, conversations)
    training_conversations = _expand_assistant_training_targets(splits.train)
    if not training_conversations:
        raise ValueError("No assistant targets found after a user message.")

    metrics_history: list[dict[str, Any]] = []
    metrics_path = run_dir / "metrics.jsonl"
    metrics_path.touch()
    status = "COMPLETED"
    epoch_derived_steps = _epoch_derived_steps(
        num_examples=len(training_conversations),
        batch_size=cfg.batch_size,
        num_epochs=cfg.num_epochs,
    )
    target_steps = _resolve_target_steps(
        num_examples=len(training_conversations),
        batch_size=cfg.batch_size,
        num_epochs=cfg.num_epochs,
        max_steps=max_steps,
    )
    _log_max_steps_override(
        run_name=run_name,
        backend=TINKER_DRY_RUN_BACKEND,
        max_steps=max_steps,
        epoch_derived_steps=epoch_derived_steps,
        target_steps=target_steps,
    )
    demo_profile = _dry_run_autoresearch_profile(cfg, run_name, target_steps)
    if demo_profile is not None:
        target_steps = demo_profile.target_steps
    validation_every = _validation_every_steps(
        batch_size=cfg.batch_size,
        validation_every_train_examples=_validation_every_train_examples(cfg),
    )
    validation_max = _validation_max_examples(cfg)
    validation_example_count = _validation_target_count(splits.val, validation_max)
    validation_metadata = {
        "max_examples": validation_max,
        "every_train_examples": _validation_every_train_examples(cfg),
        "every_steps": validation_every,
        "available_examples": validation_example_count,
        "split": "val",
        "status": "enabled" if validation_example_count else "skipped_no_validation_examples",
    }
    model_name = (
        demo_profile.model_name
        if demo_profile is not None
        else (cfg.model_name or DEFAULT_TINKER_MODEL)
    )
    manifest_path = run_dir / "manifest.json"
    step_delay = _dry_run_step_delay_seconds()
    _write_dry_run_manifest(
        path=manifest_path,
        run_name=run_name,
        status="RUNNING",
        model_name=model_name,
        dataset=dataset,
        splits=splits,
        training_examples=len(training_conversations),
        batch_size=cfg.batch_size,
        num_epochs=cfg.num_epochs,
        max_steps=max_steps,
        target_steps=target_steps,
        completed_steps=0,
        started_at=started_at,
        runtime_seconds=0.0,
        checkpoints=_dry_run_checkpoints(run_name, None),
        cost_usd=_dry_run_profile_artifact_cost(
            demo_profile,
            completed_steps=0,
            target_steps=target_steps,
        ),
        run_metadata=run_metadata,
        validation=validation_metadata,
    )

    with active_tinker_job(run_name):
        for step in range(target_steps):
            if _sync_cancellation(run_name):
                status = "CANCELLED"
                break

            batch_conversations = _conversation_batch(
                training_conversations,
                cfg.batch_size,
                step,
            )
            tokens = sum(_dry_run_token_count(conversation) for conversation in batch_conversations)
            target_tokens = _dry_run_target_token_count(batch_conversations)
            record_tokens(run_name, tokens)
            train_loss, val_step_loss, step_score = _dry_run_step_metrics(
                batch_conversations,
                step=step,
                target_steps=target_steps,
                profile=demo_profile,
            )
            step_metrics = {
                "step": step + 1,
                "train_loss": train_loss,
                "tokens": tokens,
                "loss_weight": float(target_tokens),
                "target_tokens": target_tokens,
                "loss_source": TINKER_DRY_RUN_BACKEND,
                "loss_normalization": "assistant_target_token_ce",
            }
            if validation_example_count and _should_run_validation(
                step=step + 1,
                target_steps=target_steps,
                validation_every_steps=validation_every,
            ):
                step_metrics["val_loss"] = val_step_loss
                step_metrics["primary_metric"] = step_score
                step_metrics["validation_examples"] = validation_example_count
                validation_target_tokens = _dry_run_target_token_count(
                    _expand_assistant_training_targets(splits.val)[:validation_example_count]
                )
                step_metrics["validation_loss_weight"] = float(validation_target_tokens)
                step_metrics["validation_target_tokens"] = validation_target_tokens
                step_metrics["validation_loss_source"] = TINKER_DRY_RUN_BACKEND
            metrics_history.append(step_metrics)
            with open(metrics_path, "a") as fh:
                fh.write(json.dumps(step_metrics, allow_nan=False) + "\n")
            best_row_so_far = _best_validation_row(metrics_history)
            best_step_so_far = int(best_row_so_far["step"]) if best_row_so_far else None
            runtime_so_far = (
                _dry_run_profile_runtime_seconds(demo_profile, len(metrics_history))
                if demo_profile is not None
                else max(0.0, time.monotonic() - started_monotonic)
            )
            _write_dry_run_manifest(
                path=manifest_path,
                run_name=run_name,
                status="RUNNING",
                model_name=model_name,
                dataset=dataset,
                splits=splits,
                training_examples=len(training_conversations),
                batch_size=cfg.batch_size,
                num_epochs=cfg.num_epochs,
                max_steps=max_steps,
                target_steps=target_steps,
                completed_steps=len(metrics_history),
                started_at=started_at,
                runtime_seconds=runtime_so_far,
                checkpoints=_dry_run_checkpoints(run_name, best_step_so_far),
                val_loss=(float(best_row_so_far["val_loss"]) if best_row_so_far else None),
                test_loss=None,
                cost_usd=_dry_run_profile_artifact_cost(
                    demo_profile,
                    completed_steps=len(metrics_history),
                    target_steps=target_steps,
                ),
                run_metadata=run_metadata,
                validation=validation_metadata,
            )
            if step_delay > 0:
                time.sleep(step_delay)

        if _sync_cancellation(run_name):
            status = "CANCELLED"

        best_row = _best_validation_row(metrics_history)
        val_loss = float(best_row["val_loss"]) if best_row else None
        test_loss = None
        best_step = int(best_row["step"]) if best_row else None
        final_metrics = _final_metrics(
            metrics_history,
            status,
            test_loss=test_loss,
        )
        completed_at = datetime.now(timezone.utc).isoformat()
        runtime_seconds = (
            _dry_run_profile_runtime_seconds(demo_profile, len(metrics_history))
            if demo_profile is not None
            else max(0.0, time.monotonic() - started_monotonic)
        )
        checkpoints = (
            _cancelled_checkpoints()
            if status == "CANCELLED"
            else _dry_run_checkpoints(run_name, best_step, finalized=True)
        )
        final_cost = _dry_run_profile_artifact_cost(
            demo_profile,
            completed_steps=len(metrics_history),
            target_steps=target_steps,
        )
        _write_json(run_dir / "sample.json", _dry_run_sample(conversations))
        _write_dry_run_manifest(
            path=manifest_path,
            run_name=run_name,
            status=status,
            model_name=model_name,
            dataset=dataset,
            splits=splits,
            training_examples=len(training_conversations),
            batch_size=cfg.batch_size,
            num_epochs=cfg.num_epochs,
            max_steps=max_steps,
            target_steps=target_steps,
            completed_steps=len(metrics_history),
            started_at=started_at,
            runtime_seconds=runtime_seconds,
            checkpoints=checkpoints,
            val_loss=val_loss,
            test_loss=test_loss,
            completed_at=completed_at,
            cost_usd=final_cost,
            run_metadata=run_metadata,
            validation=validation_metadata,
        )
        _write_json(run_dir / "metrics.json", final_metrics)

    return {
        "job_id": run_name,
        "status": status,
        "metrics": final_metrics,
        "model_path": str(run_dir),
        "cost_usd": get_cumulative_spend(run_name),
        "logs_path": str(metrics_path),
    }


def _dry_run_step_metrics(
    conversations: Sequence[Sequence[dict[str, str]]],
    *,
    step: int,
    target_steps: int,
    profile: _DryRunAutoResearchProfile | None,
) -> tuple[float, float, float]:
    if profile is None:
        loss = _dry_run_batch_loss(conversations, step)
        return loss, loss, _score_from_loss(loss)

    total_steps = max(1, int(target_steps))
    progress = (step + 1) / total_steps
    start_score = max(0.08, profile.target_score - 0.22 - (profile.index % 3) * 0.018)
    ease = (1.0 - math.exp(-3.2 * progress)) / (1.0 - math.exp(-3.2))
    wobble = (
        math.sin((step + 1) * (profile.index + 2) * 1.37) * 0.011
        + math.cos((step + 3) * (profile.index + 1) * 0.73) * 0.006
    )
    validation_score = start_score + (profile.target_score - start_score) * ease + wobble
    validation_score = max(0.03, min(0.97, validation_score))
    validation_loss = _loss_from_score(validation_score)

    base_loss = _dry_run_batch_loss(conversations, step)
    train_wobble = math.sin((step + 2) * 1.9 + profile.index) * 0.025
    train_loss = max(
        0.000001,
        (validation_loss * (1.15 - 0.35 * progress)) + (base_loss * 0.08) + train_wobble,
    )
    return train_loss, validation_loss, validation_score


def _dry_run_profile_runtime_seconds(
    profile: _DryRunAutoResearchProfile,
    completed_steps: int,
) -> float:
    model_multiplier = _dry_run_model_multiplier(profile.model_name, medium=1.32)
    return round(max(1, completed_steps) * (1.7 + (profile.index % 5) * 0.18) * model_multiplier, 1)


def _dry_run_batch_loss(
    conversations: Sequence[Sequence[dict[str, str]]],
    step: int,
) -> float:
    if not conversations:
        return 0.0
    base_loss = sum(_dry_run_conversation_loss(conversation) for conversation in conversations)
    mean_loss = base_loss / len(conversations)
    return max(0.000001, mean_loss / math.sqrt(step + 1))


def _dry_run_holdout_loss(conversations: Sequence[Sequence[dict[str, str]]]) -> float | None:
    targets = _expand_assistant_training_targets(conversations)
    if not targets:
        return None
    return sum(_dry_run_conversation_loss(conversation) for conversation in targets) / len(targets)


def _dry_run_conversation_loss(conversation: Sequence[dict[str, str]]) -> float:
    assistant_chars = sum(
        len(message["content"]) for message in conversation if message["role"] == "assistant"
    )
    context_chars = sum(
        len(message["content"]) for message in conversation if message["role"] != "assistant"
    )
    turns = max(1, len(conversation))
    loss = 0.35 + (assistant_chars % 101) / 200.0 + (context_chars % 67) / 335.0
    loss += turns / 1000.0
    return float(loss)


def _dry_run_token_count(conversation: Sequence[dict[str, str]]) -> int:
    total = 0
    for message in conversation:
        total += max(1, len(message["content"].split()))
    return total


def _dry_run_target_token_count(conversations: Sequence[Sequence[dict[str, str]]]) -> int:
    total = 0
    for conversation in conversations:
        for message in conversation:
            if message["role"] == "assistant":
                total += max(1, len(message["content"].split()))
    return total if total > 0 else len(conversations)


def _dry_run_sample(conversations: list[list[dict[str, str]]]) -> dict[str, Any]:
    prompt_messages = [message for message in conversations[0] if message["role"] != "assistant"]
    if not prompt_messages:
        prompt_messages = [{"role": "user", "content": conversations[0][0]["content"]}]

    first_answer = next(
        (
            message["content"]
            for message in conversations[0]
            if message["role"] == "assistant"
        ),
        "",
    )
    return {
        "prompt": prompt_messages,
        "text": first_answer,
        "tokens": [len(first_answer)],
        "backend": TINKER_DRY_RUN_BACKEND,
    }


def _resolve_target_steps(
    *,
    num_examples: int,
    batch_size: int,
    num_epochs: int,
    max_steps: int | None,
) -> int:
    max_steps_override = _coerce_max_steps_override(max_steps)
    if max_steps_override is not None:
        return max_steps_override
    return _epoch_derived_steps(
        num_examples=num_examples,
        batch_size=batch_size,
        num_epochs=num_epochs,
    )


def _epoch_derived_steps(
    *,
    num_examples: int,
    batch_size: int,
    num_epochs: int,
) -> int:
    batches_per_epoch = max(1, math.ceil(max(0, int(num_examples)) / max(1, int(batch_size))))
    return max(1, batches_per_epoch * max(1, int(num_epochs)))


def _coerce_max_steps_override(max_steps: int | None) -> int | None:
    if max_steps is None:
        return None
    return max(0, int(max_steps))


def _log_max_steps_override(
    *,
    run_name: str,
    backend: str,
    max_steps: int | None,
    epoch_derived_steps: int,
    target_steps: int,
) -> None:
    max_steps_override = _coerce_max_steps_override(max_steps)
    if max_steps_override is None:
        return
    log_event(
        AgentName.TINKER_API,
        LogLevel.INFO,
        "Tinker max_steps override active",
        metadata={
            "run_id": run_name,
            "backend": backend,
            "max_steps_override": max_steps_override,
            "epoch_derived_steps": epoch_derived_steps,
            "target_steps": target_steps,
            "capped_epoch_derived_steps": max_steps_override < epoch_derived_steps,
        },
    )


def _validation_every_steps(
    *,
    batch_size: int,
    validation_every_train_examples: int = DEFAULT_VALIDATION_EVERY_TRAIN_EXAMPLES,
) -> int:
    return max(1, math.ceil(max(1, int(validation_every_train_examples)) / max(1, int(batch_size))))


def _should_run_validation(
    *,
    step: int,
    target_steps: int,
    validation_every_steps: int,
) -> bool:
    if step <= 0:
        return False
    return step % max(1, validation_every_steps) == 0 or step == max(0, int(target_steps))


def _validation_max_examples(cfg: TrainingConfig) -> int:
    return max(0, int(getattr(cfg, "validation_max_examples", DEFAULT_VALIDATION_MAX_EXAMPLES)))


def _validation_every_train_examples(cfg: TrainingConfig) -> int:
    return max(1, int(getattr(cfg, "validation_every_train_examples", DEFAULT_VALIDATION_EVERY_TRAIN_EXAMPLES)))


def _validation_target_count(
    conversations: Sequence[Sequence[dict[str, str]]],
    max_examples: int,
) -> int:
    if max_examples <= 0:
        return 0
    return len(_expand_assistant_training_targets(conversations)[:max_examples])


def _conversation_batch(
    conversations: list[list[dict[str, str]]],
    batch_size: int,
    step: int,
) -> list[list[dict[str, str]]]:
    size = max(1, int(batch_size))
    start = step * size
    return [conversations[(start + offset) % len(conversations)] for offset in range(size)]


def _evaluate_holdout_loss(
    *,
    training_client: Any,
    conversations: list[list[dict[str, str]]],
    renderer: Any,
    supervised_data: Any,
    cfg: TrainingConfig,
    train_on_what: Any,
    max_examples: int | None = None,
    run_name: str | None = None,
    model_name: str | None = None,
    ledger_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any] | None:
    holdout_targets = _expand_assistant_training_targets(conversations)
    if max_examples is not None:
        holdout_targets = holdout_targets[: max(0, int(max_examples))]
    if not holdout_targets:
        return None

    forward = getattr(training_client, "forward", None)
    if not callable(forward):
        return None

    batch_size = max(1, int(cfg.batch_size))
    weighted_loss = 0.0
    total_weight = 0.0
    total_target_tokens = 0
    loss_sources: set[str] = set()
    for start in range(0, len(holdout_targets), batch_size):
        batch_targets = holdout_targets[start : start + batch_size]
        batch = [
            _conversation_to_datum(
                supervised_data,
                conversation,
                renderer,
                cfg.max_seq_length,
                train_on_what,
            )
            for conversation in batch_targets
        ]
        if run_name:
            record_token_usage(
                run_name,
                VALIDATION_FORWARD,
                sum(_datum_token_count(datum) for datum in batch),
                model_id=model_name,
                ledger_path=ledger_path,
            )
        result = _future_result(forward(batch, loss_fn="cross_entropy"))
        batch_loss = _extract_eval_loss_metrics(result, batch)
        loss, _nonfinite_loss = _loss_for_artifact(batch_loss["loss"])
        weight = float(batch_loss["loss_weight"])
        weighted_loss += loss * weight
        total_weight += weight
        total_target_tokens += int(batch_loss["target_tokens"])
        loss_sources.add(str(batch_loss["loss_source"]))

    if total_weight <= 0:
        return None
    return {
        "val_loss": weighted_loss / total_weight,
        "validation_loss_weight": total_weight,
        "validation_target_tokens": total_target_tokens,
        "validation_loss_source": _combined_loss_source(loss_sources),
    }


def _conversation_to_datum(
    supervised_data: Any,
    conversation: Sequence[dict[str, str]],
    renderer: Any,
    max_length: int,
    train_on_what: Any,
) -> Any:
    """Build a Tinker datum with raw assistant-token loss weights when supported."""
    converter = supervised_data.conversation_to_datum
    try:
        return converter(
            conversation,
            renderer,
            max_length,
            train_on_what,
            reduction="none",
        )
    except TypeError:
        return converter(conversation, renderer, max_length, train_on_what)


def _future_result(value: Any) -> Any:
    result = getattr(value, "result", None)
    if callable(result):
        return result()
    return value


def _datum_token_count(datum: Any) -> int:
    model_input = getattr(datum, "model_input", None)
    if model_input is None:
        return 0
    length = getattr(model_input, "length", None)
    if isinstance(length, int):
        return length
    tokens = getattr(model_input, "tokens", None)
    if tokens is not None:
        return len(tokens)
    to_ints = getattr(model_input, "to_ints", None)
    if callable(to_ints):
        return len(to_ints())
    return 0


def _extract_train_loss_metrics(
    fwd_result: Any,
    optim_result: Any,
    datums: Sequence[Any],
) -> dict[str, Any]:
    weighted = _weighted_nll_from_loss_outputs(fwd_result, datums)
    if weighted is not None:
        return weighted

    loss = _extract_loss(fwd_result, optim_result)
    return _scalar_loss_metrics(loss, datums)


def _extract_eval_loss_metrics(result: Any, datums: Sequence[Any]) -> dict[str, Any]:
    weighted = _weighted_nll_from_loss_outputs(result, datums)
    if weighted is not None:
        return weighted

    direct_loss = _loss_from_result_fields(result)
    if direct_loss is None:
        raise TinkerAPIError("Tinker forward result did not include loss_fn_outputs")
    return _scalar_loss_metrics(direct_loss, datums)


def _scalar_loss_metrics(loss: float, datums: Sequence[Any]) -> dict[str, Any]:
    # Compatibility fallback for mocked/older clients. The installed Tinker SDK
    # exposes loss_fn_outputs, which the live path prefers for auditable CE/token.
    return {
        "loss": float(loss),
        "loss_weight": _batch_loss_weight(datums),
        "target_tokens": _batch_target_token_count(datums),
        "loss_source": "tinker_scalar_cross_entropy",
    }


def _extract_loss(*results: Any) -> float:
    for result in results:
        loss = _loss_from_result_fields(result)
        if loss is not None:
            return loss
    metric_keys = [
        sorted(result.metrics.keys())
        for result in results
        if result is not None and isinstance(getattr(result, "metrics", None), Mapping)
    ]
    raise TinkerAPIError(
        f"Tinker forward/backward result did not include a recognized loss metric: {metric_keys}"
    )


def _extract_forward_loss(result: Any, datums: Sequence[Any]) -> float:
    weighted = _weighted_nll_from_loss_outputs(result, datums)
    if weighted is not None:
        return float(weighted["loss"])

    direct_loss = _loss_from_result_fields(result)
    if direct_loss is not None:
        return direct_loss
    raise TinkerAPIError("Tinker forward result did not include loss_fn_outputs")


def _weighted_nll_from_loss_outputs(
    result: Any,
    datums: Sequence[Any],
) -> dict[str, Any] | None:
    outputs = _mapping_or_attr(result, "loss_fn_outputs")
    if not outputs:
        return None

    total_nll = 0.0
    total_weight = 0.0
    total_target_tokens = 0
    for datum, output in zip(datums, outputs):
        logprobs = _to_float_sequence(_mapping_or_attr(output, "logprobs"))
        weights = _to_float_sequence(_datum_loss_weights(datum))
        if logprobs is None or weights is None:
            continue
        for logprob, weight in zip(logprobs, weights):
            positive_weight = max(0.0, weight)
            total_nll += -logprob * positive_weight
            total_weight += positive_weight
            if positive_weight > 0:
                total_target_tokens += 1

    if total_weight <= 0:
        raise TinkerAPIError("Tinker forward result did not include weighted logprobs")
    return {
        "loss": total_nll / total_weight,
        "loss_weight": total_weight,
        "target_tokens": total_target_tokens,
        "loss_source": "loss_fn_outputs",
    }


def _loss_from_result_fields(result: Any) -> float | None:
    if result is None:
        return None
    loss = _mapping_or_attr(result, "loss")
    if isinstance(loss, (int, float)):
        return float(loss)
    metrics = _mapping_or_attr(result, "metrics")
    if isinstance(metrics, Mapping):
        for key in (
            "loss",
            "loss:mean",
            "mean_loss",
            "train_loss",
            "val_loss",
            "test_loss",
            "loss:sum",
            "nll",
        ):
            value = metrics.get(key)
            if isinstance(value, (int, float)):
                return float(value)
    return None


def _mapping_or_attr(value: Any, key: str) -> Any:
    if isinstance(value, Mapping):
        return value.get(key)
    return getattr(value, key, None)


def _to_float_sequence(value: Any) -> list[float] | None:
    if value is None:
        return None
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        value = tolist()
    else:
        to_torch = getattr(value, "to_torch", None)
        if callable(to_torch):
            tensor = to_torch()
            tensor_tolist = getattr(tensor, "tolist", None)
            value = tensor_tolist() if callable(tensor_tolist) else tensor
        elif hasattr(value, "data"):
            value = getattr(value, "data")

    if isinstance(value, (int, float)):
        return [float(value)]
    try:
        return [float(item) for item in value]
    except TypeError:
        return None


def _datum_loss_weights(datum: Any) -> Any:
    inputs = getattr(datum, "loss_fn_inputs", None)
    if isinstance(inputs, Mapping):
        return inputs.get("weights")
    if isinstance(datum, Mapping):
        loss_inputs = datum.get("loss_fn_inputs")
        if isinstance(loss_inputs, Mapping):
            return loss_inputs.get("weights")
    return None


def _batch_loss_weight(datums: Sequence[Any]) -> float:
    total = 0.0
    for datum in datums:
        weights = _to_float_sequence(_datum_loss_weights(datum))
        if weights is not None:
            total += sum(max(0.0, weight) for weight in weights)
    return total if total > 0 else float(len(datums))


def _batch_target_token_count(datums: Sequence[Any]) -> int:
    total = 0
    for datum in datums:
        weights = _to_float_sequence(_datum_loss_weights(datum))
        if weights is not None:
            total += sum(1 for weight in weights if weight > 0)
            continue
        target_tokens = _to_float_sequence(_datum_target_tokens(datum))
        if target_tokens is not None:
            total += len(target_tokens)
    return total if total > 0 else len(datums)


def _datum_target_tokens(datum: Any) -> Any:
    inputs = getattr(datum, "loss_fn_inputs", None)
    if isinstance(inputs, Mapping):
        return inputs.get("target_tokens")
    if isinstance(datum, Mapping):
        loss_inputs = datum.get("loss_fn_inputs")
        if isinstance(loss_inputs, Mapping):
            return loss_inputs.get("target_tokens")
    return None


def _combined_loss_source(loss_sources: set[str]) -> str:
    if not loss_sources:
        return "unknown"
    if len(loss_sources) == 1:
        return next(iter(loss_sources))
    return "+".join(sorted(loss_sources))


def _score_from_loss(loss: float | None) -> float:
    if loss is None or not math.isfinite(loss) or loss < 0:
        return 0.0
    return 1.0 / (1.0 + loss)


def _loss_for_artifact(loss: float | None) -> tuple[float, bool]:
    if loss is None:
        return _NONFINITE_LOSS_SENTINEL, True
    loss = float(loss)
    if not math.isfinite(loss):
        return _NONFINITE_LOSS_SENTINEL, True
    return loss, False


def _save_final_artifacts(training_client: Any, run_id: str) -> tuple[dict[str, str], Any]:
    checkpoints: dict[str, str] = {}
    state_result = _call_optional_checkpoint(training_client, "save_state", f"{run_id}-final-state")
    if state_result:
        checkpoints["state_path"] = state_result
    sampler_result = _call_optional_checkpoint(
        training_client,
        "save_weights_for_sampler",
        f"{run_id}-final-sampler",
    )
    if sampler_result:
        checkpoints["sampler_path"] = sampler_result

    get_sampling = getattr(training_client, "save_weights_and_get_sampling_client", None)
    if not callable(get_sampling):
        return checkpoints, None
    try:
        sampling_client = _future_result(get_sampling())
    except TypeError:
        sampling_client = _future_result(get_sampling(name=f"{run_id}-final-sampling-client"))
    return checkpoints, sampling_client


def _call_optional_checkpoint(training_client: Any, method_name: str, name: str) -> str | None:
    method = getattr(training_client, method_name, None)
    if not callable(method):
        return None
    result = _future_result(method(name=name))
    path = getattr(result, "path", None)
    if path is not None:
        return str(path)
    if isinstance(result, str):
        return result
    return None


def _sample_once(
    *,
    sampling_client: Any,
    renderer: Any,
    tinker_types: Any,
    conversations: list[list[dict[str, str]]],
    run_name: str | None = None,
    model_name: str | None = None,
    ledger_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    prompt_messages = [message for message in conversations[0] if message["role"] != "assistant"]
    if not prompt_messages:
        prompt_messages = [{"role": "user", "content": conversations[0][0]["content"]}]

    if sampling_client is None:
        return {"prompt": prompt_messages, "text": "", "tokens": [], "error": "no sampling client"}

    model_input = renderer.build_generation_prompt(prompt_messages)
    if run_name:
        record_token_usage(
            run_name,
            SAMPLING_PROMPT,
            _model_input_token_count(model_input),
            model_id=model_name,
            ledger_path=ledger_path,
        )
    sampling_params = tinker_types.SamplingParams(
        max_tokens=64,
        stop=renderer.get_stop_sequences(),
    )
    response = _future_result(
        sampling_client.sample(
            prompt=model_input,
            num_samples=1,
            sampling_params=sampling_params,
        )
    )
    sequences = getattr(response, "sequences", None) or getattr(response, "samples", None) or []
    if not sequences:
        return {"prompt": prompt_messages, "text": "", "tokens": []}
    tokens = list(getattr(sequences[0], "tokens", []))
    if run_name:
        record_token_usage(
            run_name,
            SAMPLING_GENERATED,
            len(tokens),
            model_id=model_name,
            ledger_path=ledger_path,
        )
    try:
        parsed, _termination = renderer.parse_response(tokens)
        content = parsed.get("content", "") if isinstance(parsed, Mapping) else str(parsed)
    except Exception:
        content = ""
    return {"prompt": prompt_messages, "text": content, "tokens": tokens}


def _model_input_token_count(model_input: Any) -> int:
    length = getattr(model_input, "length", None)
    if isinstance(length, int):
        return length
    tokens = getattr(model_input, "tokens", None)
    if tokens is not None:
        return len(tokens)
    to_ints = getattr(model_input, "to_ints", None)
    if callable(to_ints):
        return len(to_ints())
    return 0


def _final_metrics(
    metrics_history: list[dict[str, Any]],
    status: str,
    *,
    val_loss: float | None = None,
    test_loss: float | None = None,
) -> TrainingMetrics:
    if not metrics_history:
        loss = _NONFINITE_LOSS_SENTINEL if status == "FAILED" else 0.0
        metrics: TrainingMetrics = {
            "train_loss": loss,
        }
        if val_loss is not None:
            resolved_val_loss, _ = _loss_for_artifact(val_loss)
            metrics["val_loss"] = resolved_val_loss
            metrics["best_val_loss"] = resolved_val_loss
            metrics["primary_metric"] = _score_from_loss(resolved_val_loss)
            metrics["best_validation_score"] = metrics["primary_metric"]
        if test_loss is not None:
            resolved_test_loss, _ = _loss_for_artifact(test_loss)
            metrics["test_loss"] = resolved_test_loss
        return metrics

    train_loss, _ = _loss_for_artifact(
        _weighted_mean_metric(metrics_history, "train_loss", "loss_weight")
    )
    train_loss_weight = _sum_metric(metrics_history, "loss_weight")
    train_target_tokens = int(_sum_metric(metrics_history, "target_tokens"))
    metrics: TrainingMetrics = {
        "train_loss": train_loss,
    }
    if train_loss_weight > 0:
        metrics["train_loss_weight"] = train_loss_weight
    if train_target_tokens > 0:
        metrics["train_target_tokens"] = train_target_tokens
    best_row = _best_validation_row(metrics_history)
    if best_row is not None:
        best_val_loss, _ = _loss_for_artifact(best_row["val_loss"])
        best_score = float(best_row["primary_metric"])
        metrics["val_loss"] = best_val_loss
        metrics["best_val_loss"] = best_val_loss
        metrics["primary_metric"] = best_score
        metrics["best_validation_score"] = best_score
        metrics["best_validation_step"] = int(best_row["step"])
        if best_row.get("validation_loss_weight") is not None:
            metrics["best_validation_loss_weight"] = float(best_row["validation_loss_weight"])
        if best_row.get("validation_target_tokens") is not None:
            metrics["best_validation_target_tokens"] = int(best_row["validation_target_tokens"])
        if best_row.get("validation_examples") is not None:
            metrics["best_validation_examples"] = int(best_row["validation_examples"])
    elif val_loss is not None:
        resolved_val_loss, _ = _loss_for_artifact(val_loss)
        metrics["val_loss"] = resolved_val_loss
        metrics["best_val_loss"] = resolved_val_loss
        metrics["primary_metric"] = _score_from_loss(resolved_val_loss)
        metrics["best_validation_score"] = metrics["primary_metric"]

    if test_loss is not None:
        resolved_test_loss, _ = _loss_for_artifact(test_loss)
        metrics["test_loss"] = resolved_test_loss
    return metrics


def _best_validation_row(metrics_history: list[dict[str, Any]]) -> dict[str, Any] | None:
    best: dict[str, Any] | None = None
    best_score = -math.inf
    for row in metrics_history:
        if row.get("val_loss") is None or row.get("primary_metric") is None:
            continue
        try:
            score = float(row["primary_metric"])
            val_loss = float(row["val_loss"])
            step = int(row["step"])
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(score) and math.isfinite(val_loss) and step > 0):
            continue
        if score > best_score:
            best_score = score
            best = {**row, "primary_metric": score, "val_loss": val_loss, "step": step}
    return best


def _mean_metric(metrics_history: list[dict[str, Any]], key: str) -> float:
    values = [float(step[key]) for step in metrics_history]
    return sum(values) / len(values)


def _weighted_mean_metric(
    metrics_history: list[dict[str, Any]],
    value_key: str,
    weight_key: str,
) -> float:
    total = 0.0
    total_weight = 0.0
    for step in metrics_history:
        try:
            value = float(step[value_key])
            weight = float(step.get(weight_key, 0.0))
        except (TypeError, ValueError, KeyError):
            continue
        if not (math.isfinite(value) and math.isfinite(weight)) or weight <= 0:
            continue
        total += value * weight
        total_weight += weight
    if total_weight > 0:
        return total / total_weight
    return _mean_metric(metrics_history, value_key)


def _sum_metric(metrics_history: list[dict[str, Any]], key: str) -> float:
    total = 0.0
    for step in metrics_history:
        try:
            value = float(step[key])
        except (TypeError, ValueError, KeyError):
            continue
        if math.isfinite(value):
            total += value
    return total


def _dataset_path_for_manifest(
    dataset: DatasetResult | str | os.PathLike[str] | Sequence[Mapping[str, Any]],
) -> str | None:
    if isinstance(dataset, (str, os.PathLike)):
        return str(dataset)
    if isinstance(dataset, Mapping):
        dataset_meta = dataset.get("dataset")
        if isinstance(dataset_meta, Mapping) and dataset_meta.get("path"):
            return str(dataset_meta["path"])
        if dataset.get("path"):
            return str(dataset["path"])
    return None


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2, allow_nan=False)
