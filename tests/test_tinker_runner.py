from __future__ import annotations

import importlib
import json
import math
import sys
import threading
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.autoresearch.config import TrainingConfig


def _strict_json(text: str):
    return json.loads(
        text,
        parse_constant=lambda value: pytest.fail(f"non-standard JSON constant: {value}"),
    )


def _assert_strict_json_file(path: Path):
    text = path.read_text()
    assert "NaN" not in text
    assert "Infinity" not in text
    return _strict_json(text)


def test_record_to_conversation_accepts_messages():
    from src.tinker_api.sft_runner import record_to_conversation

    messages = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi"},
    ]
    assert record_to_conversation({"messages": messages}) == messages


def test_record_to_conversation_converts_input_output():
    from src.tinker_api.sft_runner import record_to_conversation

    assert record_to_conversation({"input": "Classify this", "output": "positive"}) == [
        {"role": "user", "content": "Classify this"},
        {"role": "assistant", "content": "positive"},
    ]


def test_record_to_conversation_converts_input_label():
    from src.tinker_api.sft_runner import record_to_conversation

    assert record_to_conversation({"input": "Classify this", "label": 1})[-1] == {
        "role": "assistant",
        "content": "1",
    }


def test_record_to_conversation_rejects_malformed_record():
    from src.tinker_api.sft_runner import record_to_conversation

    with pytest.raises(ValueError, match="missing target"):
        record_to_conversation({"input": "No answer"})


def test_record_to_conversation_requires_assistant_after_user():
    from src.tinker_api.sft_runner import record_to_conversation

    with pytest.raises(ValueError, match="assistant message after a user"):
        record_to_conversation(
            {
                "messages": [
                    {"role": "assistant", "content": "A"},
                    {"role": "user", "content": "Q"},
                ]
            }
        )


def test_load_conversations_returns_empty_for_empty_jsonl(tmp_path):
    from src.tinker_api.sft_runner import load_conversations

    path = tmp_path / "train.jsonl"
    path.write_text("")
    assert load_conversations(path) == []


def test_resolve_renderer_fallback_for_qwen35_9b():
    from src.tinker_api.sft_runner import DEFAULT_TINKER_MODEL, resolve_renderer_name

    model_info = MagicMock()
    model_info.get_recommended_renderer_name.side_effect = KeyError(DEFAULT_TINKER_MODEL)

    assert resolve_renderer_name(DEFAULT_TINKER_MODEL, model_info) == "qwen3_5_disable_thinking"


def test_tinker_search_space_can_be_restricted_to_supported_tunables():
    from src.autoresearch.proposer import SearchSpace
    from src.tinker_api.sft_runner import SUPPORTED_TINKER_TUNABLES

    assert set(SearchSpace.tunable_params("tinker_sft")) == set(SUPPORTED_TINKER_TUNABLES)
    assert "dropout" not in SearchSpace.tunable_params("tinker_sft")
    assert "warmup_steps" not in SearchSpace.tunable_params("tinker_sft")


def test_validation_cadence_is_sample_based():
    from src.tinker_api.sft_runner import _validation_every_steps

    assert _validation_every_steps(batch_size=32, validation_every_train_examples=1024) == 32
    assert _validation_every_steps(batch_size=256, validation_every_train_examples=1024) == 4
    assert _validation_every_steps(batch_size=300, validation_every_train_examples=1024) == 4


def test_resolve_target_steps_uses_epoch_derived_steps_without_max_steps():
    from src.tinker_api.sft_runner import _resolve_target_steps

    assert _resolve_target_steps(
        num_examples=7473,
        batch_size=256,
        num_epochs=1,
        max_steps=None,
    ) == 30
    assert _resolve_target_steps(
        num_examples=7473,
        batch_size=239,
        num_epochs=1,
        max_steps=None,
    ) == 32


def test_resolve_target_steps_max_steps_is_hard_override():
    from src.tinker_api.sft_runner import _resolve_target_steps

    assert _resolve_target_steps(
        num_examples=7473,
        batch_size=256,
        num_epochs=1,
        max_steps=30,
    ) == 30
    assert _resolve_target_steps(
        num_examples=7473,
        batch_size=239,
        num_epochs=1,
        max_steps=30,
    ) == 30


def test_manifest_records_epoch_steps_and_max_steps_override(tmp_path, monkeypatch):
    import src.tinker_api.sft_runner as sft_runner

    monkeypatch.setenv("TINKER_BACKEND", "dry_run")
    events = []
    monkeypatch.setattr(
        sft_runner,
        "log_event",
        lambda agent, level, message, metadata=None, **kwargs: events.append(
            {"agent": agent, "level": level, "message": message, "metadata": metadata or {}}
        ),
    )
    rows = [
        {"input": f"question {idx}", "output": f"answer {idx}"}
        for idx in range(7473)
    ]

    sft_runner.run_tinker_sft_experiment(
        TrainingConfig(model_name="Qwen/Qwen3.5-9B", batch_size=239, num_epochs=1),
        rows,
        run_id="gsm8k-capped",
        max_steps=30,
        output_dir=str(tmp_path / "experiments"),
    )

    manifest = _assert_strict_json_file(tmp_path / "experiments" / "gsm8k-capped" / "manifest.json")

    assert manifest["train_examples"] == 7473
    assert manifest["batch_size"] == 239
    assert manifest["num_epochs"] == 1
    assert manifest["epoch_derived_steps"] == 32
    assert manifest["max_steps_override"] == 30
    assert manifest["target_steps"] == 30
    assert manifest["max_steps_overrode_epoch_derived_steps"] is True
    assert manifest["max_steps_capped_epoch_derived_steps"] is True
    assert manifest["target_steps_source"] == "max_steps_override"
    assert any(event["message"] == "Tinker max_steps override active" for event in events)
    override_event = [event for event in events if event["message"] == "Tinker max_steps override active"][0]
    assert override_event["metadata"]["epoch_derived_steps"] == 32
    assert override_event["metadata"]["target_steps"] == 30


def test_final_metrics_use_best_real_validation_row():
    from src.tinker_api.sft_runner import _final_metrics

    metrics = _final_metrics(
        [
            {"step": 1, "train_loss": 0.9, "tokens": 10},
            {"step": 2, "train_loss": 0.8, "val_loss": 0.5, "primary_metric": 1 / 1.5, "tokens": 10},
            {"step": 3, "train_loss": 0.7, "tokens": 10},
            {"step": 4, "train_loss": 0.6, "val_loss": 0.25, "primary_metric": 0.8, "tokens": 10},
        ],
        "COMPLETED",
    )

    assert metrics["train_loss"] == pytest.approx(0.75)
    assert metrics["val_loss"] == pytest.approx(0.25)
    assert metrics["best_val_loss"] == pytest.approx(0.25)
    assert metrics["primary_metric"] == pytest.approx(0.8)
    assert metrics["best_validation_score"] == pytest.approx(0.8)
    assert metrics["best_validation_step"] == 4
    assert "test_loss" not in metrics


def test_final_metrics_train_loss_is_weighted_by_loss_weight():
    from src.tinker_api.sft_runner import _final_metrics

    metrics = _final_metrics(
        [
            {"step": 1, "train_loss": 1.0, "loss_weight": 2, "target_tokens": 2, "tokens": 20},
            {"step": 2, "train_loss": 3.0, "loss_weight": 10, "target_tokens": 10, "tokens": 40},
        ],
        "COMPLETED",
    )

    assert metrics["train_loss"] == pytest.approx((1.0 * 2 + 3.0 * 10) / 12)
    assert metrics["train_loss"] != pytest.approx(2.0)
    assert metrics["train_loss_weight"] == pytest.approx(12)
    assert metrics["train_target_tokens"] == 12


def test_run_tinker_sft_experiment_writes_sparse_real_validation_rows(
    tmp_path,
    monkeypatch,
):
    _install_fake_tinker_stack(
        monkeypatch,
        losses=[0.9, 0.8, 0.7],
        forward_losses=[0.4],
    )
    from src.tinker_api.sft_runner import run_tinker_sft_experiment

    data_path = _write_jsonl(
        tmp_path / "train.jsonl",
        [
            {"input": "train one", "output": "a"},
            {"input": "train two", "output": "b"},
            {"input": "validation", "output": "c"},
        ],
    )
    dataset_result = {
        "dataset": {
            "path": str(data_path),
            "train_size": 2,
            "val_size": 1,
            "test_size": 0,
        }
    }

    result = run_tinker_sft_experiment(
        TrainingConfig(
            model_name="Qwen/Qwen3.5-9B",
            batch_size=1,
            validation_every_train_examples=1024,
            validation_max_examples=1,
        ),
        dataset_result,
        run_id="sparse-validation-run",
        max_steps=3,
        output_dir=str(tmp_path / "experiments"),
    )

    run_dir = tmp_path / "experiments" / "sparse-validation-run"
    rows = [
        _strict_json(line)
        for line in (run_dir / "metrics.jsonl").read_text().splitlines()
        if line.strip()
    ]
    metrics = _assert_strict_json_file(run_dir / "metrics.json")
    manifest = _assert_strict_json_file(run_dir / "manifest.json")

    assert result["status"] == "COMPLETED"
    assert [row["step"] for row in rows] == [1, 2, 3]
    assert all(set(("step", "train_loss", "tokens")).issubset(row) for row in rows)
    assert all(row["loss_weight"] == pytest.approx(row["target_tokens"]) for row in rows)
    assert all(row["loss_normalization"] == "assistant_target_token_ce" for row in rows)
    assert all(row["loss_source"] == "tinker_scalar_cross_entropy" for row in rows)
    assert all("val_loss" not in row and "primary_metric" not in row for row in rows[:2])
    assert rows[2]["val_loss"] == pytest.approx(0.4)
    assert rows[2]["primary_metric"] == pytest.approx(1 / 1.4)
    assert rows[2]["validation_loss_weight"] == pytest.approx(rows[2]["validation_target_tokens"])
    assert rows[2]["validation_loss_source"] == "tinker_scalar_cross_entropy"
    assert metrics["best_validation_score"] == pytest.approx(1 / 1.4)
    assert metrics["best_validation_step"] == 3
    assert metrics["best_validation_loss_weight"] == pytest.approx(rows[2]["validation_loss_weight"])
    assert metrics["best_validation_target_tokens"] == rows[2]["validation_target_tokens"]
    assert "test_loss" not in metrics
    assert manifest["validation"] == {
        "max_examples": 1,
        "every_train_examples": 1024,
        "every_steps": 1024,
        "available_examples": 1,
        "split": "val",
        "status": "enabled",
    }


def test_live_train_rows_use_loss_outputs_and_weighted_final_loss(
    tmp_path,
    monkeypatch,
):
    _install_fake_tinker_stack(
        monkeypatch,
        losses=[
            {"loss_fn_outputs": [{"logprobs": [-1.0, -3.0]}]},
            {"loss_fn_outputs": [{"logprobs": [-3.0, -3.0, -3.0]}]},
        ],
    )
    from src.tinker_api.sft_runner import run_tinker_sft_experiment

    data_path = _write_jsonl(
        tmp_path / "train.jsonl",
        [
            {"input": "train one", "output": "one two"},
            {"input": "train two", "output": "one two three"},
        ],
    )
    dataset_result = {
        "dataset": {
            "path": str(data_path),
            "train_size": 2,
            "val_size": 0,
            "test_size": 0,
        }
    }

    result = run_tinker_sft_experiment(
        TrainingConfig(model_name="Qwen/Qwen3.5-9B", batch_size=1),
        dataset_result,
        run_id="weighted-train-run",
        max_steps=2,
        output_dir=str(tmp_path / "experiments"),
    )

    run_dir = tmp_path / "experiments" / "weighted-train-run"
    rows = [
        _strict_json(line)
        for line in (run_dir / "metrics.jsonl").read_text().splitlines()
        if line.strip()
    ]
    metrics = _assert_strict_json_file(run_dir / "metrics.json")

    assert [row["train_loss"] for row in rows] == pytest.approx([2.0, 3.0])
    assert [row["loss_weight"] for row in rows] == pytest.approx([2.0, 3.0])
    assert [row["target_tokens"] for row in rows] == [2, 3]
    assert [row["loss_source"] for row in rows] == ["loss_fn_outputs", "loss_fn_outputs"]
    assert metrics["train_loss"] == pytest.approx((2.0 * 2 + 3.0 * 3) / 5)
    assert metrics["train_loss"] != pytest.approx(2.5)
    assert metrics["train_loss_weight"] == pytest.approx(5)
    assert metrics["train_target_tokens"] == 5
    assert result["metrics"]["train_loss"] == pytest.approx(metrics["train_loss"])


def test_run_tinker_sft_experiment_writes_artifacts(tmp_path, monkeypatch):
    state = _install_fake_tinker_stack(monkeypatch, losses=[0.5, 0.25])
    from src.tinker_api.sft_runner import run_tinker_sft_experiment

    data_path = _write_jsonl(
        tmp_path / "train.jsonl",
        [
            {"input": "Say hello", "output": "hello"},
            {
                "messages": [
                    {"role": "user", "content": "2+2"},
                    {"role": "assistant", "content": "4"},
                ]
            },
        ],
    )

    result = run_tinker_sft_experiment(
        TrainingConfig(model_name="Qwen/Qwen3.5-9B", batch_size=1),
        str(data_path),
        run_id="unit-run",
        max_steps=2,
        output_dir=str(tmp_path / "experiments"),
    )

    run_dir = tmp_path / "experiments" / "unit-run"
    assert result["status"] == "COMPLETED"
    assert result["model_path"] == str(run_dir)
    metrics = json.loads((run_dir / "metrics.json").read_text())
    rows = [
        _strict_json(line)
        for line in (run_dir / "metrics.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert metrics["train_loss"] == pytest.approx(0.375)
    assert "val_loss" not in metrics
    assert "primary_metric" not in metrics
    assert len(rows) == 2
    assert all("val_loss" not in row and "primary_metric" not in row for row in rows)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["checkpoints"]["state_path"].startswith("tinker://state/")
    assert manifest["checkpoints"]["sampler_path"].startswith("tinker://sampler/")
    assert manifest["train_on_what"] == "last_assistant_message"
    assert manifest["training_examples"] == 2
    assert json.loads((run_dir / "sample.json").read_text())["text"] == "sample text"
    assert state.training_client.forward_backward_calls == 2
    assert state.training_client.optim_step_calls == 2
    assert {call["train_on_what"] for call in state.conversions} == {
        "last_assistant_message"
    }


def test_run_tinker_sft_experiment_dry_run_uses_real_dataset_without_sdk(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("TINKER_BACKEND", "dry_run")
    from src.tinker_api import sft_runner
    from src.tinker_api.sft_runner import run_tinker_sft_experiment

    def fail_load_tinker_deps():
        raise AssertionError("dry_run should not import Tinker SDK dependencies")

    class FailingServiceClient:
        def create_lora_training_client(self, *args, **kwargs):
            raise AssertionError("dry_run should not construct live training clients")

    monkeypatch.setattr(sft_runner, "_load_tinker_deps", fail_load_tinker_deps)
    data_path = _write_jsonl(
        tmp_path / "train.jsonl",
        [
            {"input": "train one", "output": "alpha"},
            {
                "messages": [
                    {"role": "user", "content": "train two"},
                    {"role": "assistant", "content": "beta"},
                ]
            },
            {"input": "validation", "output": "gamma"},
            {"input": "test", "output": "delta"},
        ],
    )
    dataset_result = {
        "dataset": {
            "path": str(data_path),
            "train_size": 2,
            "val_size": 1,
            "test_size": 1,
        },
        "next_agent": "decision_engine",
    }

    result = run_tinker_sft_experiment(
        TrainingConfig(model_name="Qwen/Qwen3.5-9B", batch_size=2),
        dataset_result,
        run_id="dry-run",
        max_steps=3,
        output_dir=str(tmp_path / "experiments"),
        service_client=FailingServiceClient(),
    )

    run_dir = tmp_path / "experiments" / "dry-run"
    metrics = _assert_strict_json_file(run_dir / "metrics.json")
    manifest = _assert_strict_json_file(run_dir / "manifest.json")
    sample = _assert_strict_json_file(run_dir / "sample.json")
    rows = [
        _strict_json(line)
        for line in (run_dir / "metrics.jsonl").read_text().splitlines()
        if line.strip()
    ]

    assert result["status"] == "COMPLETED"
    assert manifest["backend"] == "dry_run"
    assert manifest["split_examples"] == {"train": 2, "val": 1, "test": 1}
    assert manifest["training_examples"] == 2
    assert manifest["completed_steps"] == 3
    assert manifest["checkpoints"]["state_path"].startswith("dry-run://state/")
    assert manifest["heldout_eval"]["val_loss"] is not None
    assert manifest["heldout_eval"]["test_loss"] is None
    assert manifest["validation"]["available_examples"] == 1
    assert manifest["validation"]["every_steps"] == 512
    assert len(rows) == 3
    assert [row["step"] for row in rows] == [1, 2, 3]
    assert all("val_loss" not in row and "primary_metric" not in row for row in rows[:2])
    assert rows[2]["val_loss"] == pytest.approx(manifest["heldout_eval"]["val_loss"])
    assert rows[2]["primary_metric"] == pytest.approx(metrics["best_validation_score"])
    assert all(math.isfinite(row["train_loss"]) for row in rows)
    assert all(math.isfinite(metrics[key]) for key in metrics)
    assert sample["text"] == "alpha"
    assert sample["backend"] == "dry_run"


def test_autoresearch_dry_run_profile_varies_demo_artifacts(tmp_path, monkeypatch):
    monkeypatch.setenv("TINKER_BACKEND", "dry_run")
    from src.tinker_api.sft_runner import run_tinker_sft_experiment

    data_path = _write_jsonl(
        tmp_path / "train.jsonl",
        [
            {"input": f"row {index}", "output": "alpha" if index % 2 else "beta"}
            for index in range(24)
        ],
    )

    base_config = TrainingConfig(model_name="Qwen/Qwen3.5-9B", batch_size=2)
    baseline = run_tinker_sft_experiment(
        base_config,
        {
            "dataset": {
                "path": str(data_path),
                "train_size": 18,
                "val_size": 4,
                "test_size": 2,
            }
        },
        run_id="autoresearch-baseline-0-demo",
        max_steps=30,
        output_dir=str(tmp_path / "experiments"),
    )
    candidate = run_tinker_sft_experiment(
        TrainingConfig(model_name="Qwen/Qwen3.5-9B", batch_size=5, lora_rank=16),
        {
            "dataset": {
                "path": str(data_path),
                "train_size": 18,
                "val_size": 4,
                "test_size": 2,
            }
        },
        run_id="autoresearch-iteration-1-demo",
        max_steps=30,
        output_dir=str(tmp_path / "experiments"),
        run_metadata={
            "autoresearch_iteration": 2,
            "decision": "PENDING",
            "hypothesis": "Increase batch size to test smoother validation progress.",
            "patch": "- batch_size: 4\n+ batch_size: 5",
        },
    )

    baseline_dir = Path(baseline["model_path"])
    candidate_dir = Path(candidate["model_path"])
    baseline_manifest = _assert_strict_json_file(baseline_dir / "manifest.json")
    candidate_manifest = _assert_strict_json_file(candidate_dir / "manifest.json")
    candidate_metrics = _assert_strict_json_file(candidate_dir / "metrics.json")
    candidate_rows = [
        _strict_json(line)
        for line in (candidate_dir / "metrics.jsonl").read_text().splitlines()
        if line.strip()
    ]

    assert baseline_manifest["completed_steps"] != candidate_manifest["completed_steps"]
    assert candidate_manifest["model_name"] != baseline_manifest["model_name"]
    assert candidate_manifest["target_steps"] == candidate_manifest["completed_steps"]
    assert candidate_manifest["cost_usd"] > 0
    assert candidate_manifest["run_metadata"] == {
        "autoresearch_iteration": 2,
        "decision": "PENDING",
        "hypothesis": "Increase batch size to test smoother validation progress.",
        "patch": "- batch_size: 4\n+ batch_size: 5",
    }
    assert candidate_manifest["checkpoints"]["initial_checkpoint_path"].startswith("dry-run://state/")
    assert "-best-step-" in candidate_manifest["checkpoints"]["best_checkpoint_path"]
    assert candidate_manifest["checkpoints"]["sampler_path"] == candidate_manifest["checkpoints"]["best_sampler_path"]
    validation_rows = [row for row in candidate_rows if "primary_metric" in row]
    best_row = max(validation_rows, key=lambda row: row["primary_metric"])
    assert candidate_metrics["primary_metric"] == pytest.approx(best_row["primary_metric"])
    assert candidate_metrics["val_loss"] == pytest.approx(1 / best_row["primary_metric"] - 1)
    assert all("primary_metric" not in row for row in candidate_rows if row["step"] < candidate_manifest["target_steps"])


def test_autoresearch_dry_run_models_are_current_tinker_small_medium_ids():
    from src.tinker_api.sft_runner import _DRY_RUN_AUTORESEARCH_MODELS

    current_small_medium_tinker_ids = {
        "Qwen/Qwen3.5-4B",
        "Qwen/Qwen3-4B-Instruct-2507",
        "Qwen/Qwen3.5-9B",
        "Qwen/Qwen3-8B",
        "meta-llama/Llama-3.1-8B-Instruct",
        "openai/gpt-oss-20b",
        "Qwen/Qwen3-30B-A3B-Instruct-2507",
        "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
    }

    assert set(_DRY_RUN_AUTORESEARCH_MODELS) == current_small_medium_tinker_ids


def test_run_tinker_sft_experiment_loads_directory_splits(tmp_path, monkeypatch):
    monkeypatch.setenv("TINKER_BACKEND", "dry_run")
    from src.tinker_api.sft_runner import run_tinker_sft_experiment

    dataset_dir = tmp_path / "curated"
    dataset_dir.mkdir()
    _write_jsonl(
        dataset_dir / "train.jsonl",
        [
            {"input": "train alpha", "output": "alpha"},
            {"input": "train beta", "output": "beta"},
        ],
    )
    _write_jsonl(dataset_dir / "val.jsonl", [{"input": "val gamma", "output": "gamma"}])
    _write_jsonl(dataset_dir / "test.jsonl", [{"input": "test delta", "output": "delta"}])
    dataset_result = {
        "dataset": {
            "path": str(dataset_dir),
            "train_size": 2,
            "val_size": 1,
            "test_size": 1,
        }
    }

    result = run_tinker_sft_experiment(
        TrainingConfig(model_name="Qwen/Qwen3.5-9B", batch_size=1),
        dataset_result,
        run_id="directory-splits",
        max_steps=2,
        output_dir=str(tmp_path / "experiments"),
    )

    run_dir = tmp_path / "experiments" / "directory-splits"
    manifest = _assert_strict_json_file(run_dir / "manifest.json")
    assert result["status"] == "COMPLETED"
    assert manifest["split_examples"] == {"train": 2, "val": 1, "test": 1}
    assert manifest["training_examples"] == 2
    assert manifest["heldout_eval"]["val_loss"] is not None
    assert manifest["heldout_eval"]["test_loss"] is None


def test_run_tinker_sft_experiment_no_spend_uses_dry_run_without_sdk(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("NO_SPEND", "1")
    monkeypatch.delenv("TINKER_BACKEND", raising=False)
    from src.tinker_api import sft_runner
    from src.tinker_api.sft_runner import run_tinker_sft_experiment

    class FailingServiceClient:
        def create_lora_training_client(self, *args, **kwargs):
            raise AssertionError("NO_SPEND should not construct live training clients")

    monkeypatch.setattr(
        sft_runner,
        "_load_tinker_deps",
        lambda: pytest.fail("NO_SPEND should not load Tinker SDK dependencies"),
    )
    data_path = _write_jsonl(
        tmp_path / "train.jsonl",
        [{"input": "Question", "output": "Answer"}],
    )

    result = run_tinker_sft_experiment(
        TrainingConfig(model_name="Qwen/Qwen3.5-9B", batch_size=1),
        str(data_path),
        run_id="no-spend-dry-run",
        max_steps=1,
        output_dir=str(tmp_path / "experiments"),
        service_client=FailingServiceClient(),
    )

    run_dir = tmp_path / "experiments" / "no-spend-dry-run"
    manifest = _assert_strict_json_file(run_dir / "manifest.json")
    sample = _assert_strict_json_file(run_dir / "sample.json")

    assert result["status"] == "COMPLETED"
    assert manifest["backend"] == "dry_run"
    assert manifest["completed_steps"] == 1
    assert sample["backend"] == "dry_run"


def test_run_tinker_sft_experiment_dry_run_cancels_before_steps(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("TINKER_BACKEND", "dry_run")
    from src.tinker_api import sft_runner, tinker_api
    from src.tinker_api.sft_runner import run_tinker_sft_experiment

    monkeypatch.setattr(
        sft_runner,
        "_load_tinker_deps",
        lambda: pytest.fail("dry_run should not load Tinker SDK dependencies"),
    )
    data_path = _write_jsonl(
        tmp_path / "train.jsonl",
        [{"input": "Question", "output": "Answer"}],
    )
    tinker_api.cancel_job("dry-cancel-before-run")

    result = run_tinker_sft_experiment(
        TrainingConfig(model_name="Qwen/Qwen3.5-9B", batch_size=1),
        str(data_path),
        run_id="dry-cancel-before-run",
        max_steps=2,
        output_dir=str(tmp_path / "experiments"),
    )

    run_dir = tmp_path / "experiments" / "dry-cancel-before-run"
    metrics = _assert_strict_json_file(run_dir / "metrics.json")
    manifest = _assert_strict_json_file(run_dir / "manifest.json")

    assert result["status"] == "CANCELLED"
    assert manifest["status"] == "CANCELLED"
    assert manifest["completed_steps"] == 0
    assert (run_dir / "metrics.jsonl").exists()
    assert (run_dir / "metrics.jsonl").read_text() == ""
    assert (run_dir / "sample.json").exists()
    assert all(math.isfinite(metrics[key]) for key in metrics)


def test_run_tinker_sft_experiment_dry_run_cancels_between_steps(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("TINKER_BACKEND", "dry_run")
    from src.tinker_api import sft_runner, tinker_api
    from src.tinker_api.sft_runner import run_tinker_sft_experiment

    original_record_tokens = tinker_api.record_tokens

    def cancel_after_first_step(job_id: str, n_tokens: int) -> None:
        original_record_tokens(job_id, n_tokens)
        tinker_api.cancel_job(job_id)

    monkeypatch.setattr(sft_runner, "record_tokens", cancel_after_first_step)
    data_path = _write_jsonl(
        tmp_path / "train.jsonl",
        [{"input": "Question", "output": "Answer"}],
    )

    result = run_tinker_sft_experiment(
        TrainingConfig(model_name="Qwen/Qwen3.5-9B", batch_size=1),
        str(data_path),
        run_id="dry-cancel-between-steps",
        max_steps=3,
        output_dir=str(tmp_path / "experiments"),
    )

    run_dir = tmp_path / "experiments" / "dry-cancel-between-steps"
    manifest = _assert_strict_json_file(run_dir / "manifest.json")
    rows = [
        _strict_json(line)
        for line in (run_dir / "metrics.jsonl").read_text().splitlines()
        if line.strip()
    ]

    assert result["status"] == "CANCELLED"
    assert manifest["status"] == "CANCELLED"
    assert manifest["completed_steps"] == 1
    assert len(rows) == 1


def test_run_tinker_sft_experiment_dry_run_honors_runtime_cancellation(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("TINKER_BACKEND", "dry_run")
    from src.runtime_context import cancellation_context
    from src.tinker_api import sft_runner, tinker_api
    from src.tinker_api.sft_runner import run_tinker_sft_experiment

    cancel_event = threading.Event()
    active_jobs: set[str] = set()
    original_record_tokens = tinker_api.record_tokens

    def request_cancel_after_first_step(job_id: str, n_tokens: int) -> None:
        original_record_tokens(job_id, n_tokens)
        assert job_id in active_jobs
        cancel_event.set()

    monkeypatch.setattr(sft_runner, "record_tokens", request_cancel_after_first_step)
    data_path = _write_jsonl(
        tmp_path / "train.jsonl",
        [{"input": "Question", "output": "Answer"}],
    )

    with cancellation_context(cancel_event, active_jobs):
        result = run_tinker_sft_experiment(
            TrainingConfig(model_name="Qwen/Qwen3.5-9B", batch_size=1),
            str(data_path),
            run_id="runtime-dry-cancel",
            max_steps=3,
            output_dir=str(tmp_path / "experiments"),
        )

    run_dir = tmp_path / "experiments" / "runtime-dry-cancel"
    manifest = _assert_strict_json_file(run_dir / "manifest.json")

    assert result["status"] == "CANCELLED"
    assert manifest["completed_steps"] == 1
    assert tinker_api.is_cancelled("runtime-dry-cancel")
    assert active_jobs == set()


def test_run_tinker_sft_experiment_writes_strict_json_for_nonfinite_training_loss(
    tmp_path,
    monkeypatch,
):
    _install_fake_tinker_stack(monkeypatch, losses=[float("nan"), 0.25])
    from src.tinker_api.sft_runner import run_tinker_sft_experiment

    data_path = _write_jsonl(
        tmp_path / "train.jsonl",
        [{"input": "Question", "output": "Answer"}],
    )

    result = run_tinker_sft_experiment(
        TrainingConfig(model_name="Qwen/Qwen3.5-9B", batch_size=1),
        str(data_path),
        run_id="nonfinite-training-run",
        max_steps=2,
        output_dir=str(tmp_path / "experiments"),
    )

    run_dir = tmp_path / "experiments" / "nonfinite-training-run"
    metrics = _assert_strict_json_file(run_dir / "metrics.json")
    manifest = _assert_strict_json_file(run_dir / "manifest.json")
    rows = [
        _strict_json(line)
        for line in (run_dir / "metrics.jsonl").read_text().splitlines()
        if line.strip()
    ]

    assert result["status"] == "FAILED"
    assert manifest["status"] == "FAILED"
    assert rows[0]["nonfinite_loss"] is True
    assert rows[0]["train_loss"] == 1_000_000_000.0
    assert math.isfinite(metrics["train_loss"])
    assert "val_loss" not in metrics
    assert "test_loss" not in metrics
    assert "primary_metric" not in metrics
    assert math.isfinite(result["metrics"]["train_loss"])


def test_run_tinker_sft_experiment_writes_strict_json_for_nonfinite_holdout_loss(
    tmp_path,
    monkeypatch,
):
    _install_fake_tinker_stack(
        monkeypatch,
        losses=[0.5],
        forward_losses=[float("inf"), float("nan")],
    )
    from src.tinker_api.sft_runner import run_tinker_sft_experiment

    data_path = _write_jsonl(
        tmp_path / "train.jsonl",
        [
            {"input": "train", "output": "a"},
            {"input": "validation", "output": "b"},
            {"input": "test", "output": "c"},
        ],
    )
    dataset_result = {
        "dataset": {
            "path": str(data_path),
            "train_size": 1,
            "val_size": 1,
            "test_size": 1,
        },
        "next_agent": "decision_engine",
    }

    result = run_tinker_sft_experiment(
        TrainingConfig(model_name="Qwen/Qwen3.5-9B", batch_size=1),
        dataset_result,
        run_id="nonfinite-holdout-run",
        max_steps=1,
        output_dir=str(tmp_path / "experiments"),
    )

    run_dir = tmp_path / "experiments" / "nonfinite-holdout-run"
    metrics = _assert_strict_json_file(run_dir / "metrics.json")
    manifest = _assert_strict_json_file(run_dir / "manifest.json")

    assert result["status"] == "COMPLETED"
    assert metrics["val_loss"] == 1_000_000_000.0
    assert "test_loss" not in metrics
    assert manifest["heldout_eval"] == {
        "val_loss": 1_000_000_000.0,
        "test_loss": None,
    }
    assert all(
        math.isfinite(result["metrics"][key])
        for key in ("train_loss", "val_loss", "primary_metric")
    )


def test_run_tinker_sft_experiment_splits_multi_assistant_conversations(
    tmp_path,
    monkeypatch,
):
    state = _install_fake_tinker_stack(monkeypatch, losses=[0.5])
    from src.tinker_api.sft_runner import run_tinker_sft_experiment

    data_path = _write_jsonl(
        tmp_path / "train.jsonl",
        [
            {
                "messages": [
                    {"role": "system", "content": "Be brief."},
                    {"role": "user", "content": "First"},
                    {"role": "assistant", "content": "One"},
                    {"role": "user", "content": "Second"},
                    {"role": "assistant", "content": "Two"},
                ]
            },
        ],
    )

    result = run_tinker_sft_experiment(
        TrainingConfig(model_name="Qwen/Qwen3.5-9B", batch_size=4),
        str(data_path),
        run_id="multi-assistant-run",
        max_steps=1,
        output_dir=str(tmp_path / "experiments"),
    )

    run_dir = tmp_path / "experiments" / "multi-assistant-run"
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert result["status"] == "COMPLETED"
    assert manifest["training_examples"] == 2
    assert len(state.conversions) == 4
    converted_targets = {
        call["conversation"][-1]["content"]
        for call in state.conversions
    }
    assert converted_targets == {"One", "Two"}
    assert {call["train_on_what"] for call in state.conversions} == {
        "last_assistant_message"
    }


def test_run_tinker_sft_experiment_reads_tinker_loss_sum_metric(
    tmp_path,
    monkeypatch,
):
    _install_fake_tinker_stack(
        monkeypatch,
        losses=[{"loss:sum": 3.5}, {"loss:sum": 2.25}],
    )
    from src.tinker_api.sft_runner import run_tinker_sft_experiment

    data_path = _write_jsonl(
        tmp_path / "train.jsonl",
        [{"input": "Question", "output": "Answer"}],
    )

    result = run_tinker_sft_experiment(
        TrainingConfig(model_name="Qwen/Qwen3.5-9B", batch_size=1),
        str(data_path),
        run_id="loss-sum-run",
        max_steps=2,
        output_dir=str(tmp_path / "experiments"),
    )

    run_dir = tmp_path / "experiments" / "loss-sum-run"
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert result["metrics"]["train_loss"] == pytest.approx(2.875)
    assert "primary_metric" not in metrics


def test_run_tinker_sft_experiment_scores_dataset_result_holdouts(
    tmp_path,
    monkeypatch,
):
    state = _install_fake_tinker_stack(
        monkeypatch,
        losses=[0.5, 0.25],
        forward_losses=[0.8, 1.2],
    )
    from src.tinker_api.sft_runner import run_tinker_sft_experiment

    data_path = _write_jsonl(
        tmp_path / "train.jsonl",
        [
            {"input": "train one", "output": "a"},
            {"input": "train two", "output": "b"},
            {"input": "validation", "output": "c"},
            {"input": "test", "output": "d"},
        ],
    )
    dataset_result = {
        "dataset": {
            "path": str(data_path),
            "train_size": 2,
            "val_size": 1,
            "test_size": 1,
        },
        "next_agent": "decision_engine",
    }

    result = run_tinker_sft_experiment(
        TrainingConfig(model_name="Qwen/Qwen3.5-9B", batch_size=1),
        dataset_result,
        run_id="split-run",
        max_steps=2,
        output_dir=str(tmp_path / "experiments"),
    )

    run_dir = tmp_path / "experiments" / "split-run"
    metrics = json.loads((run_dir / "metrics.json").read_text())
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert result["metrics"]["train_loss"] == pytest.approx(0.375)
    assert metrics["val_loss"] == pytest.approx(0.8)
    assert metrics["primary_metric"] == pytest.approx(1 / 1.8)
    assert metrics["best_validation_score"] == pytest.approx(1 / 1.8)
    assert metrics["best_validation_step"] == 2
    assert "test_loss" not in metrics
    assert manifest["split_examples"] == {"train": 2, "val": 1, "test": 1}
    assert manifest["heldout_eval"] == {"val_loss": 0.8, "test_loss": None}
    assert state.training_client.forward_backward_calls == 2
    assert state.training_client.forward_calls == 1
    trained_prompts = [
        batch[0].conversation[0]["content"]
        for batch in state.training_client.batches
    ]
    assert trained_prompts == ["train one", "train two"]
    heldout_prompts = [
        batch[0].conversation[0]["content"]
        for batch in state.training_client.forward_batches
    ]
    assert heldout_prompts == ["validation"]


def test_run_tinker_sft_experiment_batches_holdout_forward_passes(
    tmp_path,
    monkeypatch,
):
    state = _install_fake_tinker_stack(
        monkeypatch,
        losses=[0.5],
        forward_losses=[1.0, 3.0],
    )
    from src.tinker_api.sft_runner import run_tinker_sft_experiment

    data_path = _write_jsonl(
        tmp_path / "train.jsonl",
        [
            {"input": "train", "output": "a"},
            {"input": "validation one", "output": "two token"},
            {"input": "validation two", "output": "three token target"},
            {"input": "validation three", "output": "single"},
        ],
    )
    dataset_result = {
        "dataset": {
            "path": str(data_path),
            "train_size": 1,
            "val_size": 3,
            "test_size": 0,
        },
        "next_agent": "decision_engine",
    }

    result = run_tinker_sft_experiment(
        TrainingConfig(model_name="Qwen/Qwen3.5-9B", batch_size=2),
        dataset_result,
        run_id="batched-holdout-run",
        max_steps=1,
        output_dir=str(tmp_path / "experiments"),
    )

    metrics = result["metrics"]
    assert metrics["val_loss"] == pytest.approx((1.0 * 5 + 3.0 * 1) / 6)
    assert metrics["best_validation_loss_weight"] == pytest.approx(6)
    assert metrics["best_validation_target_tokens"] == 6
    assert state.training_client.forward_calls == 2
    assert [len(batch) for batch in state.training_client.forward_batches] == [2, 1]


def test_run_tinker_sft_experiment_persists_category_cost_ledger(
    tmp_path,
    monkeypatch,
):
    state = _install_fake_tinker_stack(
        monkeypatch,
        losses=[0.5, 0.25],
        forward_losses=[0.8],
    )
    from src.tinker_api import tinker_api
    from src.tinker_api.sft_runner import run_tinker_sft_experiment

    data_path = _write_jsonl(
        tmp_path / "train.jsonl",
        [
            {"input": "train one", "output": "answer one"},
            {"input": "train two", "output": "answer two"},
            {"input": "validation", "output": "heldout answer"},
        ],
    )
    dataset_result = {
        "dataset": {
            "path": str(data_path),
            "train_size": 2,
            "val_size": 1,
            "test_size": 0,
        }
    }

    result = run_tinker_sft_experiment(
        TrainingConfig(
            model_name="Qwen/Qwen3.5-9B",
            batch_size=1,
            validation_max_examples=1,
            validation_every_train_examples=1024,
        ),
        dataset_result,
        run_id="priced-live-run",
        max_steps=2,
        output_dir=str(tmp_path / "experiments"),
    )

    run_dir = tmp_path / "experiments" / "priced-live-run"
    manifest = _assert_strict_json_file(run_dir / "manifest.json")
    ledger = _assert_strict_json_file(run_dir / "cost_ledger.json")

    train_tokens = sum(
        datum.model_input.length
        for batch in state.training_client.batches
        for datum in batch
    )
    validation_tokens = sum(
        datum.model_input.length
        for batch in state.training_client.forward_batches
        for datum in batch
    )
    sample_prompt_tokens = 2
    sample_generated_tokens = 3
    expected_total = (
        train_tokens / 1_000_000 * 1.33
        + validation_tokens / 1_000_000 * 0.44
        + sample_prompt_tokens / 1_000_000 * 0.44
        + sample_generated_tokens / 1_000_000 * 1.33
    )

    assert ledger["model_id"] == "Qwen/Qwen3.5-9B"
    assert ledger["token_counts_by_category"] == {
        tinker_api.TRAIN_FORWARD_BACKWARD: train_tokens,
        tinker_api.VALIDATION_FORWARD: validation_tokens,
        tinker_api.SAMPLING_PROMPT: sample_prompt_tokens,
        tinker_api.SAMPLING_GENERATED: sample_generated_tokens,
    }
    assert ledger["price_per_million_by_category"] == {
        tinker_api.TRAIN_FORWARD_BACKWARD: 1.33,
        tinker_api.VALIDATION_FORWARD: 0.44,
        tinker_api.SAMPLING_PROMPT: 0.44,
        tinker_api.SAMPLING_GENERATED: 1.33,
    }
    assert ledger["total_live_token_ledger_cost_usd"] == pytest.approx(round(expected_total, 6))
    assert manifest["cost_ledger"]["token_counts_by_category"] == ledger["token_counts_by_category"]
    assert manifest["live_token_ledger_cost_usd"] == pytest.approx(round(expected_total, 6))
    assert result["cost_usd"] == pytest.approx(round(expected_total, 6))


def test_extract_forward_loss_uses_weighted_logprobs():
    from src.tinker_api.sft_runner import _extract_forward_loss

    class TensorLike:
        def __init__(self, values):
            self._values = values

        def tolist(self):
            return self._values

    datums = [
        types.SimpleNamespace(loss_fn_inputs={"weights": TensorLike([0, 1, 1])}),
        types.SimpleNamespace(loss_fn_inputs={"weights": TensorLike([1, 0])}),
    ]
    result = {
        "loss_fn_outputs": [
            {"logprobs": TensorLike([-10.0, -2.0, -4.0])},
            {"logprobs": TensorLike([-8.0, -100.0])},
        ]
    }

    assert _extract_forward_loss(result, datums) == pytest.approx((2 + 4 + 8) / 3)


def test_run_tinker_sft_experiment_stops_on_cancel_and_writes_artifacts(tmp_path, monkeypatch):
    state = _install_fake_tinker_stack(monkeypatch, losses=[0.5, 0.25, 0.1])
    from src.tinker_api import tinker_api
    from src.tinker_api.sft_runner import run_tinker_sft_experiment

    original_record_tokens = tinker_api.record_tokens

    def cancel_after_first_step(job_id: str, n_tokens: int) -> None:
        original_record_tokens(job_id, n_tokens)
        tinker_api.cancel_job(job_id)

    monkeypatch.setattr("src.tinker_api.sft_runner.record_tokens", cancel_after_first_step)
    data_path = _write_jsonl(
        tmp_path / "train.jsonl",
        [{"input": "Question", "output": "Answer"}],
    )

    result = run_tinker_sft_experiment(
        TrainingConfig(model_name="Qwen/Qwen3.5-9B", batch_size=1),
        data_path,
        run_id="cancel-run",
        max_steps=3,
        output_dir=str(tmp_path / "experiments"),
    )

    run_dir = tmp_path / "experiments" / "cancel-run"
    manifest = _assert_strict_json_file(run_dir / "manifest.json")
    sample = _assert_strict_json_file(run_dir / "sample.json")

    assert result["status"] == "CANCELLED"
    assert manifest["checkpoints"] == {"skipped": "cancelled"}
    assert sample["status"] == "CANCELLED"
    assert (run_dir / "metrics.jsonl").read_text().count("\n") == 1
    assert state.training_client.save_state_calls == 0
    assert state.training_client.save_weights_calls == 0
    assert state.training_client.sample_calls == 0
    assert state.training_client.forward_calls == 0


def test_run_evals_scores_tinker_metrics(tmp_path):
    from src.autoresearch.autoresearch import run_evals

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "metrics.json").write_text(
        json.dumps({"train_loss": 0.5, "val_loss": 1.0, "test_loss": 1.2})
    )

    score = run_evals(
        str(run_dir),
        {
            "primary_metric": "primary_metric",
            "metrics": [],
            "test_split_path": "",
            "use_llm_grading": False,
        },
    )

    assert score["scalar"] == pytest.approx(0.5)
    assert score["metrics"]["primary_metric"] == pytest.approx(0.5)


def test_autoresearch_run_node_calls_tinker_runner(monkeypatch, tmp_path):
    import src.autoresearch.autoresearch as ar

    data_path = _write_jsonl(tmp_path / "train.jsonl", [{"input": "x", "output": "y"}])
    captured = {}

    def fake_runner(config, dataset, *, max_steps=None, **kwargs):
        captured["config"] = config
        captured["dataset"] = dataset
        captured["max_steps"] = max_steps
        captured["run_id"] = kwargs.get("run_id")
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        (run_dir / "metrics.json").write_text(
            json.dumps({"train_loss": 0.5, "val_loss": 0.5, "test_loss": 0.5})
        )
        return {
            "job_id": "fake-run",
            "status": "COMPLETED",
            "metrics": {
                "train_loss": 0.5,
                "val_loss": 0.5,
                "test_loss": 0.5,
                "primary_metric": 2 / 3,
            },
            "model_path": str(run_dir),
            "cost_usd": 0.01,
            "logs_path": str(run_dir / "metrics.jsonl"),
        }

    monkeypatch.setattr(ar, "run_tinker_sft_experiment", fake_runner)
    state = _autoresearch_state(str(data_path))

    result = ar.run_node(state)

    assert result["last_result"]["job_id"] == "fake-run"
    assert captured["max_steps"] is None
    assert captured["run_id"].startswith("autoresearch-iteration-")
    assert captured["dataset"]["dataset"]["path"] == str(data_path)
    assert captured["config"].model_name == "Qwen/Qwen3.5-9B"


def test_autoresearch_run_node_uses_pending_proposal_patch(monkeypatch, tmp_path):
    import src.autoresearch.autoresearch as ar

    data_path = _write_jsonl(tmp_path / "train.jsonl", [{"input": "x", "output": "y"}])
    captured = {}

    def fake_runner(config, dataset, *, max_steps=None, **kwargs):
        captured["config"] = config
        run_dir = tmp_path / "run-patched"
        run_dir.mkdir()
        (run_dir / "metrics.json").write_text(
            json.dumps({"train_loss": 0.5, "val_loss": 0.5, "test_loss": 0.5})
        )
        return {
            "job_id": "fake-run",
            "status": "COMPLETED",
            "metrics": {
                "train_loss": 0.5,
                "val_loss": 0.5,
                "test_loss": 0.5,
                "primary_metric": 2 / 3,
            },
            "model_path": str(run_dir),
            "cost_usd": 0.01,
            "logs_path": str(run_dir / "metrics.jsonl"),
        }

    monkeypatch.setattr(ar, "run_tinker_sft_experiment", fake_runner)
    state = _autoresearch_state(str(data_path))
    state["current_config"] = {"learning_rate": 1e-4, "batch_size": 4}
    state["current_patch"] = json.dumps({"learning_rate": 2e-4})

    ar.run_node(state)

    assert captured["config"].learning_rate == pytest.approx(2e-4)
    assert captured["config"].batch_size == 4


def test_autoresearch_uncapped_batch_size_candidate_recomputes_target_steps(
    monkeypatch,
    tmp_path,
):
    import src.autoresearch.autoresearch as ar
    from src.tinker_api.sft_runner import _resolve_target_steps

    data_path = _write_jsonl(tmp_path / "train.jsonl", [{"input": "x", "output": "y"}])
    captured = {}

    def fake_runner(config, dataset, *, max_steps=None, **kwargs):
        captured["max_steps"] = max_steps
        captured["batch_size"] = config.batch_size
        captured["target_steps"] = _resolve_target_steps(
            num_examples=dataset["dataset"]["train_size"],
            batch_size=config.batch_size,
            num_epochs=config.num_epochs,
            max_steps=max_steps,
        )
        run_dir = tmp_path / "run-batch"
        run_dir.mkdir()
        (run_dir / "metrics.json").write_text(
            json.dumps({"train_loss": 0.5, "val_loss": 0.5, "test_loss": 0.5})
        )
        return {
            "job_id": "fake-run",
            "status": "COMPLETED",
            "metrics": {
                "train_loss": 0.5,
                "val_loss": 0.5,
                "test_loss": 0.5,
                "primary_metric": 2 / 3,
            },
            "model_path": str(run_dir),
            "cost_usd": 0.01,
            "logs_path": str(run_dir / "metrics.jsonl"),
        }

    monkeypatch.setattr(ar, "run_tinker_sft_experiment", fake_runner)
    state = _autoresearch_state(str(data_path))
    state["plan"]["dataset"] = {
        "path": str(data_path),
        "format": "jsonl",
        "train_size": 7473,
        "val_size": 0,
        "test_size": 0,
    }
    state["current_config"] = {"learning_rate": 1e-4, "batch_size": 256, "num_epochs": 1}
    state["config"]["training_procedure"]["hyperparameters"] = dict(state["current_config"])
    state["current_patch"] = json.dumps({"batch_size": 512})

    ar.run_node(state)

    assert captured["max_steps"] is None
    assert captured["batch_size"] == 512
    assert captured["target_steps"] == 15


def test_autoresearch_run_node_rejects_invalid_pending_patch(monkeypatch, tmp_path):
    import src.autoresearch.autoresearch as ar

    data_path = _write_jsonl(tmp_path / "train.jsonl", [{"input": "x", "output": "y"}])

    def fail_runner(*_args, **_kwargs):
        raise AssertionError("invalid patches should be rejected before Tinker runs")

    monkeypatch.setattr(ar, "run_tinker_sft_experiment", fail_runner)
    state = _autoresearch_state(str(data_path))
    state["current_config"] = {"learning_rate": 1e-4, "batch_size": 4}
    state["current_patch"] = json.dumps({"lora_rank": 3})

    with pytest.raises(ValueError, match="candidates"):
        ar.run_node(state)


def test_autoresearch_propose_then_run_uses_proposed_config(monkeypatch, tmp_path):
    import src.autoresearch.autoresearch as ar
    from src.autoresearch.config import TrainingConfig

    data_path = _write_jsonl(tmp_path / "train.jsonl", [{"input": "x", "output": "y"}])
    config_path = tmp_path / "current.json"
    TrainingConfig(
        model_name="Qwen/Qwen3.5-9B",
        learning_rate=1e-4,
        batch_size=4,
    ).save(config_path)
    monkeypatch.setattr(ar, "_CONFIG_PATH", config_path)
    monkeypatch.setenv("AUTORESEARCH_PROPOSER", "claude")
    monkeypatch.setattr(
        ar,
        "propose_hypothesis",
        lambda *args, **kwargs: {
            "description": "Increase learning rate for a bounded candidate run.",
            "patch": json.dumps({"learning_rate": 2e-4}),
            "expected_effect": "Lower validation loss.",
            "search_strategy": "local",
        },
    )
    captured = {}

    def fake_runner(config, dataset, *, max_steps=None, **kwargs):
        captured["config"] = config
        run_dir = tmp_path / "run-proposed"
        run_dir.mkdir()
        (run_dir / "metrics.json").write_text(
            json.dumps({"train_loss": 0.4, "val_loss": 0.4, "test_loss": 0.4})
        )
        return {
            "job_id": "fake-run",
            "status": "COMPLETED",
            "metrics": {
                "train_loss": 0.4,
                "val_loss": 0.4,
                "test_loss": 0.4,
                "primary_metric": 1 / 1.4,
            },
            "model_path": str(run_dir),
            "cost_usd": 0.01,
            "logs_path": str(run_dir / "metrics.jsonl"),
        }

    monkeypatch.setattr(ar, "run_tinker_sft_experiment", fake_runner)
    state = _autoresearch_state(str(data_path))
    state["current_config"] = {"learning_rate": 1e-4, "batch_size": 4}
    state["config"]["training_procedure"]["hyperparameters"] = dict(state["current_config"])

    proposed = ar.propose_node(state)
    ar.run_node({**state, **proposed})

    assert captured["config"].learning_rate == pytest.approx(2e-4)
    assert TrainingConfig.load(config_path).learning_rate == pytest.approx(2e-4)


def test_autoresearch_init_node_seeds_current_config_json(monkeypatch, tmp_path):
    import src.autoresearch.autoresearch as ar
    from src.autoresearch.config import TrainingConfig

    config_path = tmp_path / "configs" / "current.json"
    monkeypatch.setattr(ar, "_CONFIG_PATH", config_path)
    state = _autoresearch_state(str(tmp_path / "train.jsonl"))
    state["current_config"] = {"learning_rate": 1e-4, "batch_size": 4}
    state["config"]["training_procedure"]["hyperparameters"] = dict(state["current_config"])

    ar.init_node(state)

    seeded = TrainingConfig.load(config_path)
    assert seeded.model_name == "Qwen/Qwen3.5-9B"
    assert seeded.learning_rate == pytest.approx(1e-4)
    assert seeded.batch_size == 4


def test_autoresearch_run_node_wraps_tinker_runner_with_cost_manager(monkeypatch, tmp_path):
    import src.autoresearch.autoresearch as ar

    data_path = _write_jsonl(tmp_path / "train.jsonl", [{"input": "x", "output": "y"}])
    cost_manager = _FakeCostManager()
    captured = {}

    def fake_runner(config, dataset, *, run_id=None, max_steps=None, **kwargs):
        captured["run_id"] = run_id
        run_dir = tmp_path / "run-cost"
        run_dir.mkdir()
        (run_dir / "metrics.json").write_text(
            json.dumps({"train_loss": 0.4, "val_loss": 0.4, "test_loss": 0.4})
        )
        return {
            "job_id": run_id,
            "status": "COMPLETED",
            "metrics": {
                "train_loss": 0.4,
                "val_loss": 0.4,
                "test_loss": 0.4,
                "primary_metric": 1 / 1.4,
            },
            "model_path": str(run_dir),
            "cost_usd": 0.01,
            "logs_path": str(run_dir / "metrics.jsonl"),
        }

    monkeypatch.setattr(ar, "run_tinker_sft_experiment", fake_runner)
    state = _autoresearch_state(str(data_path))
    state["cost_manager"] = cost_manager

    result = ar.run_node(state)

    assert result["last_result"]["job_id"] == captured["run_id"]
    assert cost_manager.started == [captured["run_id"]]
    assert cost_manager.stopped == 1
    assert cost_manager.recorded == [(0.01, "training")]


def test_autoresearch_baseline_node_records_cost_and_budget_stop(monkeypatch, tmp_path):
    import src.autoresearch.autoresearch as ar
    from src.cost_manager.cost_manager import CostManager

    data_path = _write_jsonl(tmp_path / "train.jsonl", [{"input": "x", "output": "y"}])

    def fake_runner(config, dataset, *, run_id=None, max_steps=None, **kwargs):
        run_dir = tmp_path / "baseline-cost"
        run_dir.mkdir()
        (run_dir / "metrics.json").write_text(
            json.dumps({"train_loss": 0.3, "val_loss": 0.3, "test_loss": 0.3})
        )
        return {
            "job_id": run_id,
            "status": "COMPLETED",
            "metrics": {
                "train_loss": 0.3,
                "val_loss": 0.3,
                "test_loss": 0.3,
                "primary_metric": 1 / 1.3,
            },
            "model_path": str(run_dir),
            "cost_usd": 0.02,
            "logs_path": str(run_dir / "metrics.jsonl"),
        }

    monkeypatch.setattr(ar, "run_tinker_sft_experiment", fake_runner)
    state = _autoresearch_state(str(data_path))
    state["config"]["compute_budget"] = 0.01
    state["cost_manager"] = CostManager(0.01)
    state["plan"]["estimated_cost"] = 0.0

    result = ar.baseline_node(state)

    assert result["baseline_result"]["cost_usd"] == 0.02
    assert result["should_stop"] is True
    assert state["cost_manager"].spent_usd == 0.02
    assert ar.continue_edge({**state, **result}) == "__end__"


def test_autoresearch_baseline_preflight_skips_unaffordable_run(monkeypatch, tmp_path):
    import src.autoresearch.autoresearch as ar
    from src.cost_manager.cost_manager import CostManager

    data_path = _write_jsonl(tmp_path / "train.jsonl", [{"input": "x", "output": "y"}])

    def fail_runner(*args, **kwargs):
        raise AssertionError("Tinker runner should not start when preflight rejects")

    monkeypatch.setattr(ar, "run_tinker_sft_experiment", fail_runner)
    monkeypatch.chdir(tmp_path)
    state = _autoresearch_state(str(data_path))
    state["config"]["compute_budget"] = 0.01
    state["cost_manager"] = CostManager(0.01)
    state["plan"]["estimated_run_cost_usd"] = 1.0

    result = ar.baseline_node(state)
    run_dir = Path(result["baseline_result"]["model_path"])

    assert result["baseline_result"]["status"] == "CANCELLED"
    assert result["baseline_result"]["cost_usd"] == 0.0
    assert result["baseline_score"]["scalar"] < 1e-8
    assert result["should_stop"] is True
    assert state["cost_manager"].spent_usd == 0.0
    assert (run_dir / "metrics.json").exists()
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["budget_preflight_skipped"] is True
    assert "estimated run cost" in manifest["budget_skip_reason"]


def test_autoresearch_records_estimated_cost_floor(monkeypatch, tmp_path):
    import src.autoresearch.autoresearch as ar
    from src.cost_manager.cost_manager import CostManager

    data_path = _write_jsonl(tmp_path / "train.jsonl", [{"input": "x", "output": "y"}])

    def fake_runner(config, dataset, *, run_id=None, max_steps=None, **kwargs):
        run_dir = tmp_path / "estimated-floor"
        run_dir.mkdir()
        (run_dir / "metrics.json").write_text(
            json.dumps({"train_loss": 0.3, "val_loss": 0.3, "test_loss": 0.3})
        )
        return {
            "job_id": run_id,
            "status": "COMPLETED",
            "metrics": {
                "train_loss": 0.3,
                "val_loss": 0.3,
                "test_loss": 0.3,
                "primary_metric": 1 / 1.3,
            },
            "model_path": str(run_dir),
            "cost_usd": 0.01,
            "logs_path": str(run_dir / "metrics.jsonl"),
        }

    monkeypatch.setattr(ar, "run_tinker_sft_experiment", fake_runner)
    state = _autoresearch_state(str(data_path))
    state["config"]["compute_budget"] = 2.0
    state["cost_manager"] = CostManager(2.0)
    state["plan"]["estimated_run_cost_usd"] = 1.0

    result = ar.baseline_node(state)

    assert result["baseline_result"]["cost_usd"] == 1.0
    assert state["cost_manager"].spent_usd == 1.0
    assert result["should_stop"] is False

def test_autoresearch_graph_uses_dry_run_tinker_backend_without_sdk(
    monkeypatch,
    tmp_path,
):
    pytest.importorskip("langgraph", reason="langgraph not installed")

    import src.autoresearch.autoresearch as ar
    import src.tinker_api.sft_runner as sft_runner

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TINKER_BACKEND", "dry_run")
    monkeypatch.setenv("AUTORESEARCH_PROPOSER", "claude")
    monkeypatch.delenv("TINKER_API_KEY", raising=False)

    data_path = _write_jsonl(
        tmp_path / "train.jsonl",
        [
            {"input": "question one", "output": "answer one"},
            {"input": "question two", "output": "answer two"},
        ],
    )
    config_path = tmp_path / "configs" / "current.json"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(
        json.dumps(
            {
                "model_name": "Qwen/Qwen3.5-9B",
                "learning_rate": 1e-4,
                "batch_size": 1,
                "max_steps": 1,
            }
        )
    )

    monkeypatch.setattr(ar, "_CONFIG_PATH", config_path)
    monkeypatch.setattr(
        ar,
        "_DIARY_PATH",
        tmp_path / "outputs" / "logs" / "diary.jsonl",
    )
    monkeypatch.setattr(ar, "_MAX_ITERATIONS", 1)

    def fail_if_live_sdk_loads():
        raise AssertionError("dry-run graph should not load Tinker SDK dependencies")

    monkeypatch.setattr(sft_runner, "_load_tinker_deps", fail_if_live_sdk_loads)

    proposed_allowed_params = []

    def fake_propose_hypothesis(current_config, diary, task, allowed_params=None):
        proposed_allowed_params.append(allowed_params)
        return {
            "description": "Nudge learning_rate upward for a dry-run graph smoke.",
            "patch": json.dumps({"learning_rate": 2e-4}),
            "expected_effect": "Dry-run loss should remain finite.",
            "search_strategy": "local",
        }

    monkeypatch.setattr(ar, "propose_hypothesis", fake_propose_hypothesis)
    plan = _autoresearch_state(str(data_path))["plan"]
    plan["dataset"] = {
        "path": str(data_path),
        "format": "jsonl",
        "train_size": 1,
        "val_size": 1,
        "test_size": 0,
    }
    config = _autoresearch_state(str(data_path))["config"]
    config["compute_budget"] = 10.0
    config["training_procedure"]["hyperparameters"] = {
        "learning_rate": 1e-4,
        "batch_size": 1,
        "max_steps": 1,
    }

    trained_model = ar.invoke_autoresearch_graph(plan, config, cost_manager=None)

    experiment_dirs = sorted((tmp_path / "outputs" / "experiments").iterdir())
    manifests = [
        _assert_strict_json_file(experiment_dir / "manifest.json")
        for experiment_dir in experiment_dirs
    ]
    diary_path = tmp_path / "outputs" / "logs" / "diary.jsonl"
    diary_rows = [
        _strict_json(line)
        for line in diary_path.read_text().splitlines()
        if line.strip()
    ]

    assert len(experiment_dirs) == 2
    assert {manifest["backend"] for manifest in manifests} == {"dry_run"}
    assert all(manifest["completed_steps"] == 1 for manifest in manifests)
    assert all(
        (experiment_dir / "metrics.json").exists()
        for experiment_dir in experiment_dirs
    )
    assert all(
        (experiment_dir / "sample.json").exists()
        for experiment_dir in experiment_dirs
    )
    assert len(diary_rows) == 1
    assert trained_model["n_iterations"] == 1
    assert trained_model["metrics"]["scalar"] > 0
    assert proposed_allowed_params == [sorted(sft_runner.SUPPORTED_TINKER_TUNABLES)]


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def _autoresearch_state(dataset_path: str) -> dict:
    return {
        "plan": {
            "strategy": "fine-tune",
            "base_model": "Qwen/Qwen3.5-9B",
            "lora_config": {"rank": 8, "alpha": 16, "dropout": 0.05, "target_modules": []},
            "estimated_cost": 1.0,
            "estimated_time_min": 5,
            "training_script_path": "outputs/scripts/train.py",
            "eval_metric": "primary_metric",
            "backend": "tinker_sft",
            "dataset_path": dataset_path,
        },
        "config": {
            "data": False,
            "prompt": "test",
            "compute_budget": 10.0,
            "training_procedure": {
                "task_type": "text-classification",
                "data_format": "jsonl",
                "training_type": "SFT",
                "base_model": "Qwen/Qwen3.5-9B",
                "hyperparameters": {"learning_rate": 1e-4, "batch_size": 1},
                "notes": "",
            },
        },
        "eval_suite": {
            "primary_metric": "primary_metric",
            "metrics": ["primary_metric"],
            "test_split_path": "",
            "use_llm_grading": False,
        },
        "current_script": "outputs/scripts/train.py",
        "current_config": {"learning_rate": 1e-4, "batch_size": 1},
        "current_patch": None,
        "last_description": None,
        "original_content": None,
        "diary": [],
        "baseline_score": None,
        "best_score": None,
        "best_script": "outputs/scripts/train.py",
        "last_result": None,
        "last_score": None,
        "last_delta": None,
        "iteration": 0,
        "no_improve_streak": 0,
        "should_stop": False,
        "cost_manager": None,
    }


class _FakeCostManager:
    def __init__(self):
        self.started = []
        self.stopped = 0
        self.recorded = []

    def start(self, job_id):
        self.started.append(job_id)

    def stop(self):
        self.stopped += 1

    def record_spend(self, amount, category="training"):
        self.recorded.append((amount, category))
        return "OK"


class _FakeFuture:
    def __init__(self, value):
        self._value = value

    def result(self):
        return self._value


class _FakeModelInput:
    def __init__(self, length: int):
        self.length = length


class _FakeDatum:
    def __init__(self, length: int, conversation=None):
        self.model_input = _FakeModelInput(length)
        self.conversation = conversation
        target_tokens = _fake_target_tokens(conversation)
        self.loss_fn_inputs = {
            "weights": [1.0 for _ in target_tokens],
            "target_tokens": target_tokens,
        }


class _FakeRenderer:
    def build_generation_prompt(self, messages):
        return _FakeModelInput(len(messages) + 1)

    def get_stop_sequences(self):
        return [0]

    def parse_response(self, tokens):
        return {"role": "assistant", "content": "sample text"}, "stop"


class _FakeTrainingClient:
    def __init__(self, losses, forward_losses=None):
        self.losses = list(losses)
        self.forward_losses = list(forward_losses or [])
        self.forward_backward_calls = 0
        self.forward_calls = 0
        self.optim_step_calls = 0
        self.save_state_calls = 0
        self.save_weights_calls = 0
        self.sample_calls = 0
        self.batches = []
        self.forward_batches = []
        self.sampling_client = _FakeSamplingClient()
        self.sampling_client.training_client = self

    def forward_backward(self, batch, loss_fn):
        self.forward_backward_calls += 1
        self.batches.append(batch)
        loss = self.losses[min(self.forward_backward_calls - 1, len(self.losses) - 1)]
        if isinstance(loss, dict) and "loss_fn_outputs" in loss:
            return _FakeFuture(types.SimpleNamespace(**loss))
        if isinstance(loss, dict):
            return _FakeFuture(types.SimpleNamespace(metrics=loss))
        return _FakeFuture(types.SimpleNamespace(loss=loss))

    def forward(self, batch, loss_fn):
        self.forward_calls += 1
        self.forward_batches.append(batch)
        loss = self.forward_losses[min(self.forward_calls - 1, len(self.forward_losses) - 1)]
        if isinstance(loss, dict) and "loss_fn_outputs" in loss:
            return _FakeFuture(types.SimpleNamespace(**loss))
        if isinstance(loss, dict):
            return _FakeFuture(types.SimpleNamespace(metrics=loss))
        return _FakeFuture(types.SimpleNamespace(loss=loss))

    def optim_step(self, adam_params):
        self.optim_step_calls += 1
        return _FakeFuture(types.SimpleNamespace(metrics={}))

    def save_state(self, name):
        self.save_state_calls += 1
        return _FakeFuture(types.SimpleNamespace(path=f"tinker://state/{name}"))

    def save_weights_for_sampler(self, name):
        self.save_weights_calls += 1
        return _FakeFuture(types.SimpleNamespace(path=f"tinker://sampler/{name}"))

    def save_weights_and_get_sampling_client(self, name=None):
        return self.sampling_client


class _FakeSamplingClient:
    def sample(self, prompt, num_samples, sampling_params):
        self.training_client.sample_calls += 1
        sequence = types.SimpleNamespace(tokens=[10, 11, 12])
        return _FakeFuture(types.SimpleNamespace(sequences=[sequence]))


class _FakeServiceClient:
    def __init__(self, training_client):
        self.training_client = training_client

    def create_lora_training_client(self, base_model, rank):
        self.base_model = base_model
        self.rank = rank
        return self.training_client


def _install_fake_tinker_stack(monkeypatch, losses, forward_losses=None):
    training_client = _FakeTrainingClient(losses, forward_losses=forward_losses)
    service_client = _FakeServiceClient(training_client)

    tinker_mod = types.ModuleType("tinker")
    tinker_types_mod = types.ModuleType("tinker.types")

    class AdamParams:
        def __init__(self, learning_rate):
            self.learning_rate = learning_rate

    class SamplingParams:
        def __init__(self, max_tokens, stop):
            self.max_tokens = max_tokens
            self.stop = stop

    tinker_types_mod.AdamParams = AdamParams
    tinker_types_mod.SamplingParams = SamplingParams
    tinker_mod.types = tinker_types_mod
    tinker_mod.ServiceClient = lambda: service_client

    cookbook = types.ModuleType("tinker_cookbook")
    model_info = types.ModuleType("tinker_cookbook.model_info")
    model_info.get_recommended_renderer_name = MagicMock(side_effect=KeyError("missing"))
    renderers = types.ModuleType("tinker_cookbook.renderers")
    renderers.TrainOnWhat = types.SimpleNamespace(
        ALL_ASSISTANT_MESSAGES="all_assistant_messages",
        LAST_ASSISTANT_MESSAGE="last_assistant_message",
    )
    renderers.get_renderer = MagicMock(return_value=_FakeRenderer())
    tokenizer_utils = types.ModuleType("tinker_cookbook.tokenizer_utils")
    tokenizer_utils.get_tokenizer = MagicMock(return_value=object())
    supervised_pkg = types.ModuleType("tinker_cookbook.supervised")
    supervised_data = types.ModuleType("tinker_cookbook.supervised.data")
    conversions = []

    def conversation_to_datum(conversation, renderer, max_length, train_on_what, reduction=None):
        conversions.append(
            {
                "conversation": conversation,
                "max_length": max_length,
                "train_on_what": train_on_what,
                "reduction": reduction,
            }
        )
        return _FakeDatum(length=len(json.dumps(conversation)), conversation=conversation)

    supervised_data.conversation_to_datum = conversation_to_datum
    supervised_pkg.data = supervised_data
    cookbook.model_info = model_info
    cookbook.renderers = renderers
    cookbook.tokenizer_utils = tokenizer_utils

    for name in [
        "tinker",
        "tinker.types",
        "tinker_cookbook",
        "tinker_cookbook.model_info",
        "tinker_cookbook.renderers",
        "tinker_cookbook.tokenizer_utils",
        "tinker_cookbook.supervised",
        "tinker_cookbook.supervised.data",
    ]:
        sys.modules.pop(name, None)

    monkeypatch.setitem(sys.modules, "tinker", tinker_mod)
    monkeypatch.setitem(sys.modules, "tinker.types", tinker_types_mod)
    monkeypatch.setitem(sys.modules, "tinker_cookbook", cookbook)
    monkeypatch.setitem(sys.modules, "tinker_cookbook.model_info", model_info)
    monkeypatch.setitem(sys.modules, "tinker_cookbook.renderers", renderers)
    monkeypatch.setitem(sys.modules, "tinker_cookbook.tokenizer_utils", tokenizer_utils)
    monkeypatch.setitem(sys.modules, "tinker_cookbook.supervised", supervised_pkg)
    monkeypatch.setitem(sys.modules, "tinker_cookbook.supervised.data", supervised_data)

    importlib.reload(importlib.import_module("src.tinker_api.sft_runner"))
    return types.SimpleNamespace(
        training_client=training_client,
        service_client=service_client,
        conversions=conversions,
    )


def _fake_target_tokens(conversation):
    tokens = []
    if conversation:
        for message in conversation:
            if message["role"] == "assistant":
                count = max(1, len(str(message["content"]).split()))
                tokens.extend(range(len(tokens), len(tokens) + count))
    return tokens or [0]
