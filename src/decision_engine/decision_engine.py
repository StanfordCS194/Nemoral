"""
Feature 2 — Decision Engine
Owner: Ron Polonsky, Angel Raychev

Plain Python — no LangGraph. Analyzes task + budget, selects base model,
and estimates cost. Training is handled entirely by the Tinker SDK — no
local training scripts are generated or executed here.
"""

from __future__ import annotations

import math

from src.autoresearch.config import DEFAULT_SFT_BATCH_SIZE, DEFAULT_SFT_NUM_EPOCHS
from src.tinker_api.sft_runner import DEFAULT_TINKER_MODEL
from src.types import (
    CostEstimate,
    DatasetResult,
    LoRAConfig,
    OrchestrationConfig,
    TaskAnalysis,
    TrainingPlan,
)

# Cost per GPU-hour on Tinker (USD) — update when Tinker docs confirm pricing
_TINKER_GPU_COST_PER_HOUR = 2.50

# Rough model-size → GPU-hours-per-epoch lookup (for cost estimation)
_MODEL_COST_PROFILE = {
    DEFAULT_TINKER_MODEL:           {"gpu_hours_per_epoch": 0.15, "strategy": "fine-tune"},
    "bert-base-uncased":        {"gpu_hours_per_epoch": 0.1,  "strategy": "fine-tune"},
    "bert-large-uncased":       {"gpu_hours_per_epoch": 0.3,  "strategy": "fine-tune"},
    "distilbert-base-uncased":  {"gpu_hours_per_epoch": 0.05, "strategy": "fine-tune"},
    "roberta-base":             {"gpu_hours_per_epoch": 0.1,  "strategy": "fine-tune"},
    "t5-small":                 {"gpu_hours_per_epoch": 0.15, "strategy": "fine-tune"},
    "t5-base":                  {"gpu_hours_per_epoch": 0.4,  "strategy": "fine-tune"},
}

_TASK_TO_BASE_MODEL = {
    "text-classification":       DEFAULT_TINKER_MODEL,
    "token-classification":      DEFAULT_TINKER_MODEL,
    "seq2seq":                   DEFAULT_TINKER_MODEL,
    "question-answering":        DEFAULT_TINKER_MODEL,
    "summarization":             DEFAULT_TINKER_MODEL,
    "translation":               DEFAULT_TINKER_MODEL,
    "custom":                    DEFAULT_TINKER_MODEL,
}

_TASK_TO_METRIC = {
    "text-classification": "accuracy",
    "token-classification": "f1",
    "seq2seq": "rouge",
    "question-answering": "f1",
    "summarization": "rouge",
    "translation": "bleu",
}


def run_decision_engine(
    config: OrchestrationConfig,
    dataset: DatasetResult,
) -> TrainingPlan:
    """Top-level dispatcher. Runs task analysis → model selection → cost estimation."""
    task = analyze_task(config)
    budget = config["compute_budget"]
    backend = "tinker_sft"
    model_id = find_base_model(task, budget)
    if backend == "tinker_sft" and model_id is None:
        model_id = _tinker_base_model_for_task(task)
    strategy = "fine-tune" if model_id else "pre-train"
    cost = estimate_training_cost(model_id, dataset, strategy)
    lora = configure_lora(model_id, task) if strategy == "fine-tune" and model_id else None

    return TrainingPlan(
        strategy=strategy,
        base_model=model_id,
        lora_config=lora,
        estimated_cost=cost["estimated_usd"],
        estimated_run_cost_usd=estimate_autoresearch_run_cost(cost, config, dataset),
        estimated_time_min=cost["estimated_time_min"],
        eval_metric="primary_metric" if backend == "tinker_sft" else task["eval_metric"],
        backend=backend,
        dataset_path=dataset["dataset"]["path"],
        dataset=dataset["dataset"],
    )


def _tinker_base_model_for_task(task: TaskAnalysis) -> str:
    """Return the SDK-native Tinker SFT base model for V1 plans."""
    return _TASK_TO_BASE_MODEL.get(task["task_type"], DEFAULT_TINKER_MODEL)


def estimate_autoresearch_run_cost(
    cost: CostEstimate,
    config: OrchestrationConfig,
    dataset: DatasetResult,
) -> float:
    """Estimate one bounded AutoResearch Tinker launch from the full plan cost."""
    total_cost = max(0.0, float(cost["estimated_usd"]))
    if total_cost == 0.0:
        return 0.0

    hp = config["training_procedure"].get("hyperparameters", {})
    max_steps = hp.get("max_steps")
    if max_steps is None:
        return round(total_cost, 4)

    train_size = _positive_int(dataset["dataset"].get("train_size"), default=1)
    batch_size = _positive_int(hp.get("batch_size"), default=DEFAULT_SFT_BATCH_SIZE)
    epochs = _positive_int(
        hp.get("num_epochs", hp.get("epochs")),
        default=DEFAULT_SFT_NUM_EPOCHS,
    )
    full_steps = max(1, math.ceil(train_size / batch_size) * epochs)
    bounded_steps = _positive_int(max_steps, default=full_steps)
    ratio = min(1.0, bounded_steps / full_steps)
    return round(min(total_cost, max(0.01, total_cost * ratio)), 4)


def _positive_int(value, *, default: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed > 0 else default


def analyze_task(config: OrchestrationConfig) -> TaskAnalysis:
    """Classifies the task into a canonical type."""
    task_type = config["training_procedure"]["task_type"]
    has_base = task_type in _TASK_TO_BASE_MODEL
    return TaskAnalysis(
        task_type=task_type,
        modality="text",
        has_pretrained_base=has_base,
        eval_metric=_TASK_TO_METRIC.get(task_type, "accuracy"),
        complexity="medium",
    )


def find_base_model(task: TaskAnalysis, budget: float) -> str | None:
    """Returns a pretrained model ID if one fits the task and budget, else None."""
    if not task["has_pretrained_base"]:
        return None
    model_id = _TASK_TO_BASE_MODEL.get(task["task_type"])
    if model_id is None:
        return None
    profile = _MODEL_COST_PROFILE.get(model_id, {})
    min_cost = profile.get("gpu_hours_per_epoch", 0.5) * _TINKER_GPU_COST_PER_HOUR
    return model_id if min_cost <= budget else None


def estimate_training_cost(
    model_id: str | None,
    dataset: DatasetResult,
    strategy: str,
) -> CostEstimate:
    """Estimates GPU-hours and USD cost based on model size, dataset size, and strategy."""
    epochs = 3
    if model_id and model_id in _MODEL_COST_PROFILE:
        gpu_hours_per_epoch = _MODEL_COST_PROFILE[model_id]["gpu_hours_per_epoch"]
    else:
        n = dataset["dataset"].get("train_size", 10_000)
        gpu_hours_per_epoch = max(0.5, n / 50_000)

    total_gpu_hours = gpu_hours_per_epoch * epochs
    usd = round(total_gpu_hours * _TINKER_GPU_COST_PER_HOUR, 2)
    time_min = int(total_gpu_hours * 60)

    return CostEstimate(
        estimated_usd=usd,
        estimated_gpu_hours=round(total_gpu_hours, 2),
        estimated_time_min=time_min,
        confidence="medium",
    )


def configure_lora(base_model: str, task: TaskAnalysis) -> LoRAConfig:
    """Determines LoRA hyperparameters for the base model and task."""
    rank = 16 if task["complexity"] in ("medium", "high") else 8
    return LoRAConfig(
        rank=rank,
        alpha=rank * 2,
        dropout=0.05,
        target_modules=["query", "value"],
    )
