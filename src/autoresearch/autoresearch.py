"""
Feature 3 — AutoResearch Loop
Owner: Matthew Torre, Hayley Antczak

Cyclic LangGraph StateGraph(AutoResearchState):
  init → baseline → [propose → run → evaluate → decide → log] × N → END

Includes the Evaluator sub-feature (create_eval_suite, run_evals, adapt_eval_suite).
"""

from __future__ import annotations

import inspect
import json
import math
import os
from pathlib import Path
from typing import Any, Literal, Mapping
from uuid import uuid4
from rouge_score import rouge_scorer

import anthropic

from src.autoresearch.config import TrainingConfig
from src.autoresearch.diff_utils import parse_diff_to_patch
from src.autoresearch.proposer import (
    COARSE_TINKER_PROPOSAL_GRID,
    LocalPerturbationProposalStrategy,
    ProposalStrategy,
    ProposalValidationError,
    TinkerPlaybookProposalStrategy,
    validate_tinker_candidate_round,
)
from src.observability.observability import log_event
from src.runtime_context import raise_if_cancelled, resolve_output_path
from src.tinker_api.sft_runner import (
    DEFAULT_LIVE_SMOKE_STEPS,
    DEFAULT_TINKER_MODEL,
    SUPPORTED_TINKER_TUNABLES,
    run_tinker_sft_experiment,
)
from src.types import (
    AgentName,
    AutoResearchState,
    BudgetStatus,
    CostBreakdown,
    DatasetResult,
    EvalScore,
    EvalSuite,
    ExperimentResult,
    Hypothesis,
    IterationRecord,
    JobStatus,
    LogLevel,
    OrchestrationConfig,
    ResearchDiary,
    ScoreDelta,
    TaskAnalysis,
    TrainedModel,
    TrainingMetrics,
    TrainingPlan,
)

_DIARY_PATH = Path("outputs/logs/research_diary.jsonl")
_CONFIG_PATH = Path("configs/current.json")  # the JSON file apply_patch/revert_patch target
_MAX_NO_IMPROVE = 3   # halt after this many consecutive non-improving iterations
_MAX_ITERATIONS = 20  # hard cap on total iterations regardless of improvement
_SCORE_IMPROVEMENT_EPSILON = 1e-12
_BUDGET_SKIPPED_LOSS = 1_000_000_000.0
_EXPERIMENT_CACHE: dict[str, ExperimentResult] = {}
_TINKER_HYPERPARAMETER_ALIASES = {
    "epochs": "num_epochs",
    "max_seq_len": "max_seq_length",
}
_EVAL_ADAPTATION_ENV = "AUTORESEARCH_EVAL_ADAPTATION"
_PROPOSER_ENV = "AUTORESEARCH_PROPOSER"
_NO_SPEND_ENV = "NO_SPEND"


def _env_truthy(name: str) -> bool:
    """Return True for conventional truthy environment flag values."""
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _diary_path() -> Path:
    return resolve_output_path(_DIARY_PATH, "logs", "research_diary.jsonl")


def _config_path() -> Path:
    return resolve_output_path(_CONFIG_PATH, "configs", "current.json")


def _experiments_output_dir() -> Path:
    return resolve_output_path(Path("outputs/experiments"), "experiments")


def _raise_if_no_spend_live_llm(operation: str) -> None:
    if _env_truthy(_NO_SPEND_ENV):
        raise RuntimeError(f"{operation} is disabled when {_NO_SPEND_ENV}=1")


def _patch_to_diff(patch_dict: dict, current_config: dict) -> str:
    """Build a human-readable diff string from a patch dict and the pre-patch config."""
    lines = []
    for key, new_val in patch_dict.items():
        old_val = current_config.get(key, "<unset>")
        lines.append(f"- {key}: {old_val}")
        lines.append(f"+ {key}: {new_val}")
    return "\n".join(lines)


def _canonicalize_tinker_hyperparameters(config: Mapping[str, Any]) -> dict[str, Any]:
    """Return Tinker V1 hyperparameters with legacy Manager aliases removed."""
    canonical = dict(config)
    for legacy_key, canonical_key in _TINKER_HYPERPARAMETER_ALIASES.items():
        if legacy_key in canonical and canonical_key not in canonical:
            canonical[canonical_key] = canonical[legacy_key]
        canonical.pop(legacy_key, None)
    return canonical


def _eval_adaptation_setting() -> Literal["auto", "off", "required"]:
    """Return the configured eval-suite adaptation mode."""
    raw = os.getenv(_EVAL_ADAPTATION_ENV, "auto").strip().lower()
    if raw in {"", "auto"}:
        return "auto"
    if raw in {"0", "false", "no", "off", "disabled"}:
        return "off"
    if raw in {"1", "true", "yes", "on", "required"}:
        return "required"
    raise ValueError(
        f"{_EVAL_ADAPTATION_ENV} must be one of: auto, off, required"
    )


def _eval_adaptation_skip_reason() -> str | None:
    """Return None when LLM eval adaptation may run, otherwise a skip reason."""
    setting = _eval_adaptation_setting()
    if setting == "off":
        return f"{_EVAL_ADAPTATION_ENV}=off"
    if _env_truthy(_NO_SPEND_ENV):
        return f"{_NO_SPEND_ENV}=1"
    if setting == "auto" and not os.getenv("ANTHROPIC_API_KEY"):
        return "ANTHROPIC_API_KEY is not configured"
    return None


def _proposer_setting() -> Literal["auto", "local", "claude"]:
    """Return the configured hypothesis proposer mode."""
    raw = os.getenv(_PROPOSER_ENV, "auto").strip().lower()
    if raw in {"", "auto"}:
        return "auto"
    if raw in {"local", "offline", "deterministic"}:
        return "local"
    if raw in {"claude", "anthropic", "required"}:
        return "claude"
    raise ValueError(
        f"{_PROPOSER_ENV} must be one of: auto, local, claude"
    )


def _use_claude_proposer() -> bool:
    """Return True when propose_node should call the live Claude proposer."""
    setting = _proposer_setting()
    if _env_truthy(_NO_SPEND_ENV):
        return False
    if setting == "claude":
        return True
    if setting == "local":
        return False
    return bool(os.getenv("ANTHROPIC_API_KEY"))


def _current_config_for_plan(
    plan: TrainingPlan,
    config: OrchestrationConfig,
) -> dict[str, Any]:
    current_config = dict(config["training_procedure"]["hyperparameters"])
    if plan.get("backend") == "tinker_sft":
        return _canonicalize_tinker_hyperparameters(current_config)
    return current_config


def _training_config_for_proposal(state: AutoResearchState) -> TrainingConfig:
    """Build a TrainingConfig snapshot from graph state hyperparameters."""
    current_config = dict(state["current_config"])
    if state["plan"].get("backend") == "tinker_sft":
        current_config = _canonicalize_tinker_hyperparameters(current_config)

    current_config.setdefault(
        "model_name",
        state["config"]["training_procedure"].get("base_model")
        or state["plan"].get("base_model")
        or DEFAULT_TINKER_MODEL,
    )
    return TrainingConfig.from_dict(current_config)


def _local_proposal_strategy(state: AutoResearchState) -> ProposalStrategy:
    """Return the deterministic offline proposer used by LangGraph local mode."""
    if state["plan"].get("backend") == "tinker_sft":
        return TinkerPlaybookProposalStrategy(seed=int(state["iteration"]))
    return LocalPerturbationProposalStrategy(
        seed=int(state["iteration"]),
        backend=state["plan"].get("backend"),
    )


def _local_propose_hypothesis(
    state: AutoResearchState,
    task: TaskAnalysis,
) -> Hypothesis:
    """Generate a Hypothesis from ProposalStrategy without constructing Anthropic."""
    proposal = _local_proposal_strategy(state).propose(
        _training_config_for_proposal(state),
        state["diary"],
    )
    param = proposal.metadata.get("param")
    strategy = str(proposal.metadata.get("strategy") or "local")
    if strategy == "tinker_playbook":
        expected_effect = (
            f"Refine {task['eval_metric']} by testing a deterministic coarse-grid "
            f"Tinker candidate for {param or 'one hyperparameter'}."
        )
    else:
        expected_effect = (
            f"Refine {task['eval_metric']} by testing a deterministic local "
            f"perturbation of {param or 'one hyperparameter'}."
        )
    return Hypothesis(
        description=proposal.hypothesis,
        patch=json.dumps(proposal.patch),
        expected_effect=expected_effect,
        search_strategy=strategy,
        proposal_context=proposal.metadata,
    )


def _validate_and_normalize_hypothesis(
    state: AutoResearchState,
    hypothesis: Hypothesis,
) -> Hypothesis:
    """Canonicalize and validate a proposal before mutating the active config."""
    if state["plan"].get("backend") != "tinker_sft":
        return hypothesis

    try:
        raw_patch = json.loads(hypothesis["patch"])
    except (TypeError, json.JSONDecodeError) as exc:
        raise ProposalValidationError("Tinker proposal patch must be valid JSON") from exc
    if not isinstance(raw_patch, Mapping):
        raise ProposalValidationError("Tinker proposal patch must be a JSON object")

    patch = _canonicalize_tinker_hyperparameters(raw_patch)
    current_config = _canonicalize_tinker_hyperparameters(state["current_config"])
    candidates = [{
        "name": "candidate_1",
        "patch": patch,
        "rationale": hypothesis.get("description", ""),
    }]
    estimated_cost = _estimated_run_cost_from_state(state)
    remaining_budget = _remaining_budget_from_state(state)
    try:
        normalized_candidates = validate_tinker_candidate_round(
            candidates,
            current_config,
            estimated_round_cost_usd=estimated_cost,
            remaining_budget_usd=remaining_budget,
        )
    except ProposalValidationError as exc:
        log_event(
            AgentName.AUTORESEARCH,
            LogLevel.ERROR,
            "PROPOSE: rejected invalid Tinker candidate",
            metadata={
                "patch": patch,
                "reason": str(exc),
                "candidate_grid": COARSE_TINKER_PROPOSAL_GRID,
                "estimated_round_cost_usd": estimated_cost,
                "remaining_budget_usd": remaining_budget,
                "search_strategy": hypothesis.get("search_strategy"),
            },
        )
        raise

    normalized_patch = normalized_candidates[0]["patch"]
    resolved_config = _full_training_config_context(
        state,
        {**current_config, **normalized_patch},
    )
    step_plan = _step_plan_for_config_context(state, resolved_config)
    proposal_context = {
        "provenance": (
            "local_playbook"
            if str(hypothesis.get("search_strategy", "")).startswith("tinker_playbook")
            else "claude"
            if _use_claude_proposer()
            else "local_playbook"
        ),
        "candidate_grid": COARSE_TINKER_PROPOSAL_GRID,
        "candidate_count": 1,
        "candidate_count_reason": "single-candidate compatibility mode",
        "estimated_round_cost_usd": estimated_cost,
        "remaining_budget_usd": remaining_budget,
        "candidate": {
            "name": normalized_candidates[0]["name"],
            "patch": normalized_patch,
            "resolved_full_config": resolved_config,
            "target_steps": step_plan.get("target_steps"),
            "step_plan": step_plan,
            "estimated_cost_usd": estimated_cost,
            "rationale": normalized_candidates[0]["rationale"],
        },
    }
    existing_context = hypothesis.get("proposal_context")
    if isinstance(existing_context, Mapping):
        existing = dict(existing_context)
        existing_candidate = existing.pop("candidate", None)
        proposal_context.update(existing)
        if isinstance(existing_candidate, Mapping):
            proposal_context["candidate"].update(dict(existing_candidate))
        proposal_context.setdefault("estimated_round_cost_usd", estimated_cost)
        proposal_context.setdefault("remaining_budget_usd", remaining_budget)

    return Hypothesis(
        description=hypothesis["description"],
        patch=json.dumps(normalized_patch),
        expected_effect=hypothesis["expected_effect"],
        search_strategy=hypothesis["search_strategy"],
        proposal_context=proposal_context,
    )


# ─── GRAPH BUILDER ────────────────────────────────────────────────────────────

def build_autoresearch_graph():
    """Constructs and compiles the AutoResearch cyclic LangGraph StateGraph with checkpointer. Called once at startup."""
    from langgraph.graph import END, StateGraph  # lazy import — not available in test environments without the dep

    graph = StateGraph(AutoResearchState)

    graph.add_node("init", init_node)
    graph.add_node("baseline", baseline_node)
    graph.add_node("propose", propose_node)
    graph.add_node("run", run_node)
    graph.add_node("revert_and_continue", revert_and_continue_node)
    graph.add_node("evaluate", evaluate_node)
    graph.add_node("keep", keep_node)
    graph.add_node("revert", revert_node)
    graph.add_node("log", log_node)

    # Linear entry path
    graph.set_entry_point("init")
    graph.add_edge("init", "baseline")
    graph.add_conditional_edges(
        "baseline",
        continue_edge,
        {"propose": "propose", "__end__": END},
    )

    # Cyclic core: propose → run → (early-stop check) → evaluate → (keep/revert) → log → ...
    graph.add_edge("propose", "run")
    graph.add_conditional_edges(
        "run",
        early_stop_edge,
        {"evaluate": "evaluate", "revert_and_continue": "revert_and_continue"},
    )
    graph.add_conditional_edges(
        "evaluate",
        decision_edge,
        {"keep": "keep", "revert": "revert"},
    )
    graph.add_edge("keep", "log")
    graph.add_edge("revert", "log")
    graph.add_edge("revert_and_continue", "log")
    graph.add_conditional_edges(
        "log",
        continue_edge,
        {"propose": "propose", "__end__": END},
    )

    return graph.compile()


def invoke_autoresearch_graph(
    plan: TrainingPlan,
    config: OrchestrationConfig,
    cost_manager,
) -> TrainedModel:
    """Entry point called by the Manager's orchestrate_node. Returns the best TrainedModel."""
    graph = build_autoresearch_graph()

    initial_state: AutoResearchState = {
        "plan": plan,
        "config": config,
        "cost_manager": cost_manager,
        "eval_suite": None,
        "current_script": plan.get("dataset_path", ""),
        "current_config": _current_config_for_plan(plan, config),
        "current_patch": None,
        "last_description": None,
        "original_content": None,
        "diary": [],
        "baseline_score": None,
        "baseline_result": None,
        "best_score": None,
        "best_script": plan.get("dataset_path", ""),
        "last_result": None,
        "last_score": None,
        "last_delta": None,
        "proposal_context": None,
        "iteration": 0,
        "no_improve_streak": 0,
        "should_stop": False,
    }

    raise_if_cancelled()
    final_state = graph.invoke(initial_state)
    raise_if_cancelled()

    termination = (
        "budget_limit"
        if _budget_exhausted(final_state) or _next_tinker_candidate_budget_stop_reason(final_state)
        else "training_complete"
    )
    cost_breakdown = _cost_breakdown_from_state(final_state, termination)

    return {
        "weights_path": final_state["best_script"],
        "metrics": final_state["best_score"],
        "cost": cost_breakdown,
        "n_iterations": final_state["iteration"],
        "research_diary_path": str(_diary_path()),
    }


# ─── NODE FUNCTIONS ───────────────────────────────────────────────────────────

def init_node(state: AutoResearchState) -> dict:
    """LangGraph node. Calls create_eval_suite(). Returns: { eval_suite, current_script, current_config, iteration: 0 }."""
    raise_if_cancelled()
    _write_current_config(_training_config_from_state(state))
    task_analysis: TaskAnalysis = {
        "task_type": state["config"]["training_procedure"]["task_type"],
        "modality": "text",
        "has_pretrained_base": state["plan"]["base_model"] is not None,
        "eval_metric": state["plan"]["eval_metric"],
        "complexity": "medium",
    }
    dataset_result = _dataset_result_from_plan(state["plan"])

    eval_suite = create_eval_suite(task_analysis, dataset_result)

    log_event(
        AgentName.AUTORESEARCH,
        LogLevel.INFO,
        "INIT: eval suite ready",
        metadata={
            "primary_metric": eval_suite["primary_metric"],
            "metrics": eval_suite["metrics"],
            "use_llm_grading": eval_suite["use_llm_grading"],
        },
    )

    return {
        "eval_suite": eval_suite,
        "current_script": state["plan"].get("dataset_path", ""),
        "current_config": _current_config_for_plan(state["plan"], state["config"]),
        "iteration": 0,
    }


def baseline_node(state: AutoResearchState) -> dict:
    """LangGraph node. Submits and evaluates the unmodified baseline script. Returns: { baseline_score, best_score }."""
    raise_if_cancelled()
    log_event(
        AgentName.AUTORESEARCH,
        LogLevel.INFO,
        "BASELINE: submitting unmodified training script",
    )

    experiment = _run_tinker_experiment_for_state(state, phase="baseline")
    budget_status = _record_experiment_cost(state, experiment)
    raise_if_cancelled()
    baseline_score = run_evals(experiment["model_path"], state["eval_suite"])

    log_event(
        AgentName.AUTORESEARCH,
        LogLevel.INFO,
        f"BASELINE: scalar={baseline_score['scalar']:.4f}",
        metadata={"score": baseline_score, "job_id": experiment["job_id"]},
    )

    return {
        "baseline_score": baseline_score,
        "baseline_result": experiment,
        "best_score": baseline_score,
        "best_script": experiment["model_path"],
        "last_result": experiment,
        "should_stop": (
            budget_status == BudgetStatus.EXCEEDED
            or experiment["status"] == JobStatus.CANCELLED
        ),
    }


def propose_node(state: AutoResearchState) -> dict:
    """LangGraph node. Calls propose_hypothesis() and apply_patch(). Returns: { current_script, current_patch, last_description, original_content }."""
    raise_if_cancelled()
    task_analysis: TaskAnalysis = {
        "task_type": state["config"]["training_procedure"]["task_type"],
        "modality": "text",
        "has_pretrained_base": state["plan"]["base_model"] is not None,
        "eval_metric": state["plan"]["eval_metric"],
        "complexity": "medium",
    }
    log_event(
        AgentName.AUTORESEARCH,
        LogLevel.INFO,
        f"PROPOSE: generating hypothesis for iteration {state['iteration'] + 1}",
        metadata={"iteration": state["iteration"] + 1},
    )
    allowed_params = (
        sorted(SUPPORTED_TINKER_TUNABLES)
        if state["plan"].get("backend") == "tinker_sft"
        else None
    )
    if _use_claude_proposer():
        hypothesis = _call_propose_hypothesis(
            state,
            task_analysis,
            allowed_params=allowed_params,
        )
    else:
        hypothesis = _local_propose_hypothesis(state, task_analysis)
    raise_if_cancelled()
    hypothesis = _validate_and_normalize_hypothesis(state, hypothesis)

    # Bug fix: patch the config JSON, not the training script (.py files are not patchable).
    original_content = apply_patch(str(_config_path()), hypothesis["patch"])

    proposal_context = hypothesis.get("proposal_context", {})
    log_event(
        AgentName.AUTORESEARCH,
        LogLevel.INFO,
        hypothesis["description"],
        metadata={
            "patch": hypothesis["patch"],
            "expected_effect": hypothesis["expected_effect"],
            "strategy": hypothesis["search_strategy"],
            "proposal_context": proposal_context,
        },
    )
    return {
        # current_script keeps the training script path — it is never changed by PROPOSE.
        "current_script": state["plan"].get("dataset_path", ""),
        # current_patch carries the JSON patch string so log_node can build a diary entry.
        "current_patch": hypothesis["patch"],
        # last_description carries Claude's human-readable explanation for the diary.
        "last_description": hypothesis["description"],
        "proposal_context": proposal_context,
        "original_content": original_content,
    }


def run_node(state: AutoResearchState) -> dict:
    """LangGraph node. Runs a bounded SDK-native Tinker experiment. Returns: { last_result }."""
    raise_if_cancelled()
    log_event(
        AgentName.AUTORESEARCH,
        LogLevel.INFO,
        f"RUN: submitting experiment for iteration {state['iteration'] + 1}",
        metadata={"iteration": state["iteration"] + 1},
    )

    result = _run_tinker_experiment_for_state(state, phase="iteration")
    budget_status = _record_experiment_cost(state, result)

    log_event(
        AgentName.AUTORESEARCH,
        LogLevel.INFO,
        f"RUN: job {result['job_id']} finished — status={result['status']}",
        metadata={"job_id": result["job_id"], "cost_usd": result["cost_usd"]},
    )
    raise_if_cancelled()

    return {
        "last_result": result,
        "should_stop": (
            budget_status == BudgetStatus.EXCEEDED
            or result["status"] == JobStatus.CANCELLED
        ),
    }


def revert_and_continue_node(state: AutoResearchState) -> dict:
    """LangGraph node (early stop path). Reverts the patch before normal logging."""
    raise_if_cancelled()
    revert_patch(str(_config_path()), state["original_content"])

    budget_skipped = _last_result_was_budget_skipped(state)
    reason = (
        "budget preflight skipped iteration"
        if budget_skipped
        else "catastrophic failure"
    )
    log_event(
        AgentName.AUTORESEARCH,
        LogLevel.WARN,
        f"REVERTED (early-stop): {reason} on iteration {state['iteration'] + 1}",
        metadata={
            "iteration": state["iteration"] + 1,
            "metrics": state["last_result"]["metrics"] if state.get("last_result") else {},
        },
    )

    return {
        "current_script": state["plan"].get("dataset_path", ""),
        "original_content": None,
        "last_delta": None,  # signals early-stop path to log_node.
    }


def _format_score_delta(delta: ScoreDelta) -> str:
    return f"{delta['absolute']:+.9f} ({delta['relative_pct']:+.6f}%)"


def _format_score_delta_for_note(delta: ScoreDelta) -> str:
    return f"delta={delta['relative_pct']:+.6f}% (absolute {delta['absolute']:+.9f})"


def evaluate_node(state: AutoResearchState) -> dict:
    """LangGraph node. Calls run_evals(), compare_scores(), flag_regression(). Returns: { last_score, last_delta }."""
    raise_if_cancelled()
    last_score = run_evals(state["last_result"]["model_path"], state["eval_suite"])
    reference_score = state.get("best_score") or state["baseline_score"]
    last_delta = compare_scores(last_score, reference_score)
    regressed = flag_regression(last_delta)

    log_event(
        AgentName.AUTORESEARCH,
        LogLevel.INFO,
        f"EVALUATE: scalar={last_score['scalar']:.4f}  "
        f"delta={_format_score_delta(last_delta)}"
        + ("  ⚠ REGRESSION" if regressed else ""),
        metadata={
            "score": last_score,
            "reference_score": reference_score,
            "delta": last_delta,
            "regression": regressed,
        },
    )

    # A flagged regression forces a REVERT without waiting for decide_keep_or_revert.
    # We express this by overwriting improved=False so decision_edge returns "revert".
    if regressed and last_delta["improved"]:
        last_delta = ScoreDelta(
            absolute=last_delta["absolute"],
            relative_pct=last_delta["relative_pct"],
            improved=False,
        )

    return {"last_score": last_score, "last_delta": last_delta}


def keep_node(state: AutoResearchState) -> dict:
    """LangGraph node. Updates best_score and best_script. Resets no_improve_streak. Returns: { best_score, best_script, no_improve_streak: 0 }."""
    raise_if_cancelled()
    log_event(
        AgentName.AUTORESEARCH,
        LogLevel.INFO,
        f"KEEP: new best scalar={state['last_score']['scalar']:.4f} "
        f"(was {state['best_score']['scalar']:.4f})",
        metadata={"iteration": state["iteration"] + 1},
    )
    # Bug fix: advance current_config to reflect the accepted patch so the next
    # call to propose_hypothesis() sees the real current state, not the original baseline.
    patch_dict = json.loads(state.get("current_patch", "{}"))
    updated_config = {**state["current_config"], **patch_dict}
    if state["plan"].get("backend") == "tinker_sft":
        updated_config = _canonicalize_tinker_hyperparameters(updated_config)

    return {
        "best_score": state["last_score"],
        "best_script": state["last_result"]["model_path"],
        "current_config": updated_config,
        "no_improve_streak": 0,
    }


def revert_node(state: AutoResearchState) -> dict:
    """LangGraph node. Calls revert_patch(). Increments no_improve_streak. Returns: { current_script, no_improve_streak }."""
    raise_if_cancelled()
    revert_patch(str(_config_path()), state["original_content"])

    new_streak = state["no_improve_streak"] + 1
    log_event(
        AgentName.AUTORESEARCH,
        LogLevel.INFO,
        f"REVERT: patch rolled back — no_improve_streak={new_streak}",
        metadata={"iteration": state["iteration"] + 1, "streak": new_streak},
    )
    return {
        "current_script": state["plan"].get("dataset_path", ""),
        "original_content": None,
        "no_improve_streak": new_streak,
    }


def log_node(state: AutoResearchState) -> dict:
    """LangGraph node. Calls log_iteration(). Calls adapt_eval_suite() every 10 iters. Returns: { diary, eval_suite, iteration }."""
    raise_if_cancelled()
    iteration_number = state["iteration"] + 1

    # revert_and_continue_node already logged its entry and updated state["diary"].
    # Detect that path by checking if iteration_number is already recorded.
    already_logged = any(r["iteration"] == iteration_number for r in state["diary"])

    if not already_logged:
        # Normal path: build and persist the IterationRecord.
        if state["last_delta"] is not None and state["last_delta"]["improved"]:
            decision = "KEPT"
            notes = (
                "best so far; "
                f"{_format_score_delta_for_note(state['last_delta'])} "
                f"on {state['eval_suite']['primary_metric']}"
            )
        elif _last_result_was_early_stopped(state):
            decision = "REVERTED"
            notes = (
                "Skipped: budget preflight rejected the Tinker run"
                if _last_result_was_budget_skipped(state)
                else "Early-stopped: catastrophic failure (NaN/Inf loss or primary metric collapse)"
            )
        else:
            decision = "REVERTED"
            notes = "no improvement"
            if state["last_delta"]:
                notes += f"; {_format_score_delta_for_note(state['last_delta'])}"

        metrics: TrainingMetrics = (
            state["last_result"]["metrics"]
            if state.get("last_result")
            else {"train_loss": 0.0, "val_loss": 0.0, "test_loss": 0.0, "primary_metric": 0.0}
        )
        proposal_context = dict(state.get("proposal_context") or {})
        if state.get("last_result"):
            proposal_context["result"] = _result_context(state["last_result"])
        patch_dict = json.loads(state.get("current_patch", "{}"))
        diff = _patch_to_diff(patch_dict, _pre_patch_config_from_state(state))
        record: IterationRecord = {
            "iteration": iteration_number,
            "hypothesis": state.get("last_description", str(patch_dict)),
            "patch": diff,
            "cost_usd": state["last_result"]["cost_usd"] if state.get("last_result") else 0.0,
            "metrics": metrics,
            "decision": decision,
            "notes": notes,
            "proposal_context": proposal_context,
        }
        updated_diary = log_iteration(state["diary"], record)
        log_event(
            AgentName.AUTORESEARCH,
            LogLevel.INFO,
            f"DECIDE: iteration {iteration_number} {decision}",
            metadata={
                "iteration": iteration_number,
                "decision": decision,
                "notes": notes,
                "patch": patch_dict,
                "best_validation_score": metrics.get("best_validation_score"),
                "best_validation_step": metrics.get("best_validation_step"),
                "proposal_context": proposal_context,
            },
        )
    else:
        updated_diary = state["diary"]

    # Every 10 iterations identify systematic weaknesses and harden the eval suite.
    updated_suite = state["eval_suite"]
    if iteration_number % 10 == 0:
        recent_reverts = [
            r for r in updated_diary[-10:]
            if r["decision"] == "REVERTED"
        ]
        if recent_reverts:
            weaknesses = [r["notes"] for r in recent_reverts]
            skip_reason = _eval_adaptation_skip_reason()
            if skip_reason:
                log_event(
                    AgentName.AUTORESEARCH,
                    LogLevel.WARN,
                    f"ADAPT: skipped eval suite update after {iteration_number} iterations",
                    metadata={"reason": skip_reason, "weaknesses": weaknesses},
                )
            else:
                updated_suite = adapt_eval_suite(state["eval_suite"], weaknesses)
                log_event(
                    AgentName.AUTORESEARCH,
                    LogLevel.INFO,
                    f"ADAPT: eval suite updated after {iteration_number} iterations",
                    metadata={"weaknesses": weaknesses},
                )

    return {
        "diary": updated_diary,
        "eval_suite": updated_suite,
        "iteration": iteration_number,
    }


# ─── CONDITIONAL EDGE FUNCTIONS ───────────────────────────────────────────────

def early_stop_edge(state: AutoResearchState) -> Literal["evaluate", "revert_and_continue"]:
    """After run_node. Returns 'revert_and_continue' on catastrophic failure, 'evaluate' otherwise."""
    if state["last_result"] is None:
        return "revert_and_continue"
    if state["last_result"]["status"] in {JobStatus.FAILED, JobStatus.CANCELLED}:
        return "revert_and_continue"
    if check_early_stop(state["last_result"]["metrics"]):
        return "revert_and_continue"
    return "evaluate"


def _last_result_was_early_stopped(state: AutoResearchState) -> bool:
    if state.get("last_delta") is not None:
        return False
    last_result = state.get("last_result")
    if last_result is None:
        return True
    if last_result["status"] in {JobStatus.FAILED, JobStatus.CANCELLED}:
        return True
    return check_early_stop(last_result["metrics"])


def _last_result_was_budget_skipped(state: AutoResearchState) -> bool:
    last_result = state.get("last_result")
    if not last_result:
        return False
    try:
        manifest_path = Path(last_result["model_path"]) / "manifest.json"
    except (KeyError, TypeError):
        return False
    if not manifest_path.exists():
        return False
    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return bool(manifest.get("budget_preflight_skipped"))


def decision_edge(state: AutoResearchState) -> Literal["keep", "revert"]:
    """After evaluate_node. Calls decide_keep_or_revert(state.last_delta). Returns 'keep' or 'revert'."""
    verdict = decide_keep_or_revert(state["last_delta"])
    return "keep" if verdict == "KEEP" else "revert"


def continue_edge(state: AutoResearchState) -> Literal["propose", "__end__"]:
    """After log_node. Returns '__end__' if budget exhausted / convergence, else 'propose' to loop."""
    raise_if_cancelled()
    if state["should_stop"]:
        return "__end__"

    budget = state["config"].get("compute_budget", float("inf"))
    spent = _spent_usd_from_state(state)
    if _budget_exhausted(state):
        log_event(
            AgentName.AUTORESEARCH,
            LogLevel.INFO,
            f"STOP: budget exhausted (spent ${spent:.2f} of ${budget:.2f})",
        )
        return "__end__"

    budget_stop_reason = _next_tinker_candidate_budget_stop_reason(state)
    if budget_stop_reason:
        log_event(
            AgentName.AUTORESEARCH,
            LogLevel.INFO,
            budget_stop_reason,
        )
        return "__end__"

    if state["no_improve_streak"] >= _MAX_NO_IMPROVE:
        log_event(
            AgentName.AUTORESEARCH,
            LogLevel.INFO,
            f"STOP: convergence — {_MAX_NO_IMPROVE} consecutive non-improving iterations",
        )
        return "__end__"

    if state["iteration"] >= _MAX_ITERATIONS:
        log_event(
            AgentName.AUTORESEARCH,
            LogLevel.INFO,
            f"STOP: reached max iterations ({_MAX_ITERATIONS})",
        )
        return "__end__"

    return "propose"


def _pre_patch_config_from_state(state: AutoResearchState) -> dict[str, Any]:
    original_content = state.get("original_content")
    if original_content:
        try:
            original_config = json.loads(original_content)
        except json.JSONDecodeError:
            original_config = None
        if isinstance(original_config, dict):
            return original_config
    return state["current_config"]


def _run_metadata_from_state(
    state: AutoResearchState,
    *,
    phase: str,
) -> dict[str, Any] | None:
    if phase != "iteration":
        return None

    patch_text = state.get("current_patch")
    try:
        patch_dict = json.loads(patch_text or "{}")
    except (TypeError, json.JSONDecodeError):
        patch_dict = {}

    diff = _patch_to_diff(patch_dict, _pre_patch_config_from_state(state)) if patch_dict else None
    metadata: dict[str, Any] = {
        "autoresearch_iteration": state["iteration"] + 1,
        "decision": "PENDING",
    }
    description = state.get("last_description")
    if isinstance(description, str) and description.strip():
        metadata["hypothesis"] = description.strip()
    elif patch_dict:
        metadata["hypothesis"] = str(patch_dict)
    if diff:
        metadata["patch"] = diff
    if patch_dict:
        metadata["patch_json"] = patch_dict
    proposal_context = state.get("proposal_context")
    if isinstance(proposal_context, Mapping):
        metadata["proposal_context"] = dict(proposal_context)
    return metadata


def _spent_usd_from_state(state: AutoResearchState) -> float:
    cost_manager = state.get("cost_manager")
    if cost_manager is not None and hasattr(cost_manager, "spent_usd"):
        return float(cost_manager.spent_usd)
    baseline_cost = (
        state.get("baseline_result", {}).get("cost_usd", 0.0)
        if state.get("baseline_result")
        else 0.0
    )
    return baseline_cost + sum(r["cost_usd"] for r in state["diary"])


def _budget_exhausted(state: AutoResearchState) -> bool:
    if state.get("should_stop"):
        return True
    cost_manager = state.get("cost_manager")
    if cost_manager is not None and getattr(cost_manager, "status", None) == BudgetStatus.EXCEEDED:
        return True
    budget = state["config"].get("compute_budget", float("inf"))
    return _spent_usd_from_state(state) >= budget


def _cost_breakdown_from_state(
    state: AutoResearchState,
    termination_reason: str,
) -> CostBreakdown:
    cost_manager = state.get("cost_manager")
    if cost_manager is not None and hasattr(cost_manager, "cost_breakdown"):
        return cost_manager.cost_breakdown(termination_reason=termination_reason)

    total_cost = _spent_usd_from_state(state)
    return {
        "data_gen_usd": 0.0,
        "training_usd": total_cost,
        "llm_calls_usd": 0.0,
        "total_usd": total_cost,
        "termination_reason": termination_reason,
    }


# ─── PROPOSE HELPERS ──────────────────────────────────────────────────────────

_PROPOSAL_DETAIL_LIMIT = 5


def _int_or_none(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _dataset_sizes_from_state(state: AutoResearchState) -> dict[str, int]:
    dataset_meta = state.get("plan", {}).get("dataset")
    if not isinstance(dataset_meta, Mapping):
        return {"train_examples": 0, "val_examples": 0, "test_examples": 0}
    return {
        "train_examples": max(0, int(dataset_meta.get("train_size") or 0)),
        "val_examples": max(0, int(dataset_meta.get("val_size") or 0)),
        "test_examples": max(0, int(dataset_meta.get("test_size") or 0)),
    }


def _full_training_config_context(
    state: AutoResearchState,
    source_config: Mapping[str, Any],
) -> dict[str, Any]:
    data = dict(source_config)
    if state["plan"].get("backend") == "tinker_sft":
        data = _canonicalize_tinker_hyperparameters(data)
    data.setdefault(
        "model_name",
        state["config"]["training_procedure"].get("base_model")
        or state["plan"].get("base_model")
        or DEFAULT_TINKER_MODEL,
    )
    lora = state["plan"].get("lora_config")
    if lora:
        data.setdefault("lora_rank", lora["rank"])
        data.setdefault("lora_alpha", lora["alpha"])
    try:
        snapshot = TrainingConfig.from_dict(data).to_dict()
    except TypeError:
        snapshot = dict(data)
    for key, value in data.items():
        if key not in snapshot:
            snapshot[key] = value
    return snapshot


def _baseline_config_context(state: AutoResearchState) -> dict[str, Any]:
    procedure = state["config"].get("training_procedure", {})
    hyperparameters = (
        procedure.get("hyperparameters", {})
        if isinstance(procedure, Mapping)
        else {}
    )
    baseline = dict(hyperparameters or state.get("current_config") or {})
    if isinstance(procedure, Mapping) and procedure.get("base_model"):
        baseline.setdefault("model_name", procedure["base_model"])
    return _full_training_config_context(state, baseline)


def _step_plan_for_config_context(
    state: AutoResearchState,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    dataset_sizes = _dataset_sizes_from_state(state)
    train_examples = dataset_sizes["train_examples"]
    batch_size = max(1, _int_or_none(config.get("batch_size")) or 1)
    num_epochs = max(1, _int_or_none(config.get("num_epochs")) or 1)
    max_steps_override = _int_or_none(config.get("max_steps"))
    epoch_derived_steps = (
        max(1, math.ceil(train_examples / batch_size) * num_epochs)
        if train_examples > 0
        else None
    )
    target_steps = (
        max_steps_override
        if max_steps_override is not None
        else epoch_derived_steps
    )
    validation_every_train_examples = max(
        1,
        _int_or_none(config.get("validation_every_train_examples")) or 1024,
    )
    validation_every_steps = max(
        1,
        math.ceil(validation_every_train_examples / batch_size),
    )
    return {
        **dataset_sizes,
        "batch_size": batch_size,
        "num_epochs": num_epochs,
        "epoch_derived_steps": epoch_derived_steps,
        "max_steps_override": max_steps_override,
        "target_steps": target_steps,
        "max_steps_overrode_epoch_derived_steps": max_steps_override is not None,
        "validation_every_train_examples": validation_every_train_examples,
        "validation_every_steps": validation_every_steps,
    }


def _json_file(path: Any) -> dict[str, Any] | None:
    if not path:
        return None
    try:
        payload = json.loads(Path(str(path)).read_text(encoding="utf-8"))
    except (OSError, TypeError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _jsonl_rows(path: Any) -> list[dict[str, Any]]:
    if not path:
        return []
    try:
        lines = Path(str(path)).read_text(encoding="utf-8").splitlines()
    except (OSError, TypeError):
        return []
    rows: list[dict[str, Any]] = []
    for line in lines:
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def _manifest_for_result(result: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(result, Mapping):
        return None
    model_path = result.get("model_path")
    if not model_path:
        return None
    return _json_file(Path(str(model_path)) / "manifest.json")


def _metrics_context(metrics: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(metrics, Mapping):
        return {}
    best_validation_score = _float_or_none(
        metrics.get("best_validation_score", metrics.get("primary_metric"))
    )
    return {
        "train_ce_per_token": _float_or_none(metrics.get("train_loss")),
        "train_loss_weight": _float_or_none(metrics.get("train_loss_weight")),
        "train_target_tokens": _int_or_none(metrics.get("train_target_tokens")),
        "val_ce_per_token": _float_or_none(
            metrics.get("best_val_loss", metrics.get("val_loss"))
        ),
        "best_val_loss": _float_or_none(metrics.get("best_val_loss")),
        "best_validation_score": best_validation_score,
        "best_validation_step": _int_or_none(metrics.get("best_validation_step")),
        "best_validation_loss_weight": _float_or_none(
            metrics.get("best_validation_loss_weight")
        ),
        "best_validation_target_tokens": _int_or_none(
            metrics.get("best_validation_target_tokens")
        ),
        "best_validation_examples": _int_or_none(
            metrics.get("best_validation_examples")
        ),
        "final_primary_metric": _float_or_none(metrics.get("primary_metric")),
    }


def _validation_trajectory_from_logs(
    logs_path: Any,
    metrics: Mapping[str, Any] | None,
) -> dict[str, Any]:
    points: list[dict[str, Any]] = []
    for row in _jsonl_rows(logs_path):
        score = _float_or_none(row.get("primary_metric"))
        val_loss = _float_or_none(row.get("val_loss"))
        step = _int_or_none(row.get("step"))
        if score is None or val_loss is None or step is None:
            continue
        points.append({
            "step": step,
            "validation_score": score,
            "val_ce_per_token": val_loss,
        })

    if points:
        first = points[0]
        final = points[-1]
        best = max(points, key=lambda item: item["validation_score"])
        step_span = final["step"] - first["step"]
        slope = (
            (final["validation_score"] - first["validation_score"]) / step_span
            if step_span
            else 0.0
        )
        return {
            "validation_points": len(points),
            "first_validation_score": first["validation_score"],
            "first_validation_step": first["step"],
            "best_validation_score": best["validation_score"],
            "best_validation_step": best["step"],
            "final_validation_score": final["validation_score"],
            "final_validation_step": final["step"],
            "slope_per_train_step": slope,
        }

    metrics_summary = _metrics_context(metrics)
    best_score = metrics_summary.get("best_validation_score")
    if best_score is not None:
        return {
            "validation_points": None,
            "first_validation_score": None,
            "first_validation_step": None,
            "best_validation_score": best_score,
            "best_validation_step": metrics_summary.get("best_validation_step"),
            "final_validation_score": None,
            "final_validation_step": None,
            "slope_per_train_step": None,
            "unavailable_reason": "metrics log unavailable; summary metrics only",
        }
    return {
        "validation_points": 0,
        "first_validation_score": None,
        "first_validation_step": None,
        "best_validation_score": None,
        "best_validation_step": None,
        "final_validation_score": None,
        "final_validation_step": None,
        "slope_per_train_step": None,
        "unavailable_reason": "no validation score was recorded",
    }


def _cost_ledger_context(manifest: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(manifest, Mapping):
        return {}
    ledger = manifest.get("cost_ledger")
    if not isinstance(ledger, Mapping):
        return {}
    return {
        "model_id": ledger.get("model_id"),
        "pricing_source": ledger.get("pricing_source"),
        "token_counts_by_category": ledger.get("token_counts_by_category", {}),
        "price_per_million_by_category": ledger.get(
            "price_per_million_by_category",
            {},
        ),
        "cost_by_category": ledger.get("cost_by_category", {}),
        "total_live_token_ledger_cost_usd": ledger.get(
            "total_live_token_ledger_cost_usd"
        ),
        "unavailable_reason": ledger.get("unavailable_reason"),
    }


def _result_context(result: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(result, Mapping):
        return {}
    manifest = _manifest_for_result(result)
    metrics = result.get("metrics") if isinstance(result.get("metrics"), Mapping) else {}
    logs_path = result.get("logs_path")
    if isinstance(manifest, Mapping):
        logs_path = logs_path or manifest.get("metrics_log_path")
    metrics_summary = _metrics_context(metrics)
    ledger = _cost_ledger_context(manifest)
    counts = ledger.get("token_counts_by_category", {})
    return {
        "job_id": result.get("job_id"),
        "status": result.get("status"),
        "model_path": result.get("model_path"),
        "logs_path": logs_path,
        "cost_usd": _float_or_none(result.get("cost_usd")),
        "runtime_seconds": _float_or_none(
            result.get("runtime_seconds")
            or (manifest.get("runtime_seconds") if isinstance(manifest, Mapping) else None)
        ),
        "target_steps": _int_or_none(
            manifest.get("target_steps") if isinstance(manifest, Mapping) else None
        ),
        "metrics": metrics_summary,
        "token_counts": {
            "train_model_input_tokens": _int_or_none(
                counts.get("train_forward_backward")
                if isinstance(counts, Mapping)
                else None
            ),
            "validation_model_input_tokens": _int_or_none(
                counts.get("validation_forward")
                if isinstance(counts, Mapping)
                else None
            ),
            "train_target_tokens": metrics_summary.get("train_target_tokens"),
            "validation_target_tokens": metrics_summary.get(
                "best_validation_target_tokens"
            ),
        },
        "validation_trajectory": _validation_trajectory_from_logs(logs_path, metrics),
        "cost_ledger": ledger,
    }


def _patch_from_iteration_record(record: Mapping[str, Any]) -> dict[str, Any]:
    context = record.get("proposal_context")
    if isinstance(context, Mapping):
        candidate = context.get("candidate")
        if isinstance(candidate, Mapping) and isinstance(candidate.get("patch"), Mapping):
            return _canonicalize_tinker_hyperparameters(candidate["patch"])
    patch_value = record.get("patch")
    if isinstance(patch_value, Mapping):
        return _canonicalize_tinker_hyperparameters(patch_value)
    if isinstance(patch_value, str):
        try:
            parsed = json.loads(patch_value)
        except json.JSONDecodeError:
            parsed = parse_diff_to_patch(patch_value)
        if isinstance(parsed, Mapping):
            return _canonicalize_tinker_hyperparameters(parsed)
    return {}


def _candidate_history_context(
    state: AutoResearchState,
    baseline_config: Mapping[str, Any],
) -> dict[str, Any]:
    rolling_best_config = dict(baseline_config)
    compact_table: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
    reverted_or_rejected: list[dict[str, Any]] = []

    for record in state["diary"]:
        patch = _patch_from_iteration_record(record)
        context = record.get("proposal_context")
        context = context if isinstance(context, Mapping) else {}
        candidate = context.get("candidate") if isinstance(context.get("candidate"), Mapping) else {}
        resolved_config = candidate.get("resolved_full_config") if isinstance(candidate, Mapping) else None
        if not isinstance(resolved_config, Mapping):
            resolved_config = _full_training_config_context(
                state,
                {**rolling_best_config, **patch},
            )
        step_plan = (
            candidate.get("step_plan")
            if isinstance(candidate, Mapping) and isinstance(candidate.get("step_plan"), Mapping)
            else _step_plan_for_config_context(state, resolved_config)
        )
        metrics = record.get("metrics") if isinstance(record.get("metrics"), Mapping) else {}
        result_context = (
            context.get("result")
            if isinstance(context.get("result"), Mapping)
            else {}
        )
        metrics_summary = _metrics_context(metrics)
        trajectory = (
            result_context.get("validation_trajectory")
            if isinstance(result_context, Mapping)
            and isinstance(result_context.get("validation_trajectory"), Mapping)
            else _validation_trajectory_from_logs(None, metrics)
        )
        token_counts = (
            result_context.get("token_counts")
            if isinstance(result_context, Mapping)
            and isinstance(result_context.get("token_counts"), Mapping)
            else {
                "train_target_tokens": metrics_summary.get("train_target_tokens"),
                "validation_target_tokens": metrics_summary.get(
                    "best_validation_target_tokens"
                ),
            }
        )
        cost = _float_or_none(record.get("cost_usd"))
        runtime_seconds = (
            _float_or_none(result_context.get("runtime_seconds"))
            if isinstance(result_context, Mapping)
            else None
        )
        row = {
            "iteration": record.get("iteration"),
            "patch": patch,
            "resolved_full_config": resolved_config,
            "target_steps": step_plan.get("target_steps"),
            "train_tokens": (
                token_counts.get("train_model_input_tokens")
                if isinstance(token_counts, Mapping)
                else None
            ),
            "validation_tokens": (
                token_counts.get("validation_model_input_tokens")
                if isinstance(token_counts, Mapping)
                else None
            ),
            "train_target_tokens": metrics_summary.get("train_target_tokens"),
            "validation_target_tokens": metrics_summary.get(
                "best_validation_target_tokens"
            ),
            "final_validation_score": trajectory.get("final_validation_score"),
            "best_validation_score": metrics_summary.get("best_validation_score"),
            "best_validation_step": metrics_summary.get("best_validation_step"),
            "train_ce_per_token": metrics_summary.get("train_ce_per_token"),
            "val_ce_per_token": metrics_summary.get("val_ce_per_token"),
            "cost_usd": cost,
            "runtime_seconds": runtime_seconds,
            "decision": record.get("decision"),
            "reason": record.get("notes"),
            "validation_trajectory_summary": trajectory,
        }
        compact_table.append(row)
        if record.get("decision") == "REVERTED":
            reverted_or_rejected.append({
                "iteration": record.get("iteration"),
                "patch": patch,
                "reason": record.get("notes"),
                "best_validation_score": row["best_validation_score"],
            })
        if record.get("decision") == "KEPT":
            rolling_best_config = dict(resolved_config)
        detail = dict(row)
        detail["hypothesis"] = record.get("hypothesis")
        detail["proposal_context"] = context
        details.append(detail)

    return {
        "candidate_count": len(compact_table),
        "compact_full_history_table": compact_table,
        "recent_candidate_details": details[-_PROPOSAL_DETAIL_LIMIT:],
        "rejected_candidate_reasons": reverted_or_rejected,
        "history_compaction": (
            "compact_full_history_table contains every prior iteration; "
            f"recent_candidate_details contains the last {_PROPOSAL_DETAIL_LIMIT}."
        ),
    }


def _build_proposal_context(
    state: AutoResearchState,
    task: TaskAnalysis,
    allowed_params: list[str] | None,
) -> dict[str, Any]:
    baseline_config = _baseline_config_context(state)
    current_best_config = _full_training_config_context(state, state["current_config"])
    baseline_result = _result_context(state.get("baseline_result"))
    estimated_next = _estimated_run_cost_from_state(state)
    remaining_budget = _remaining_budget_from_state(state)
    history = _candidate_history_context(state, baseline_config)
    return {
        "task": {
            "task_type": task["task_type"],
            "primary_metric": task["eval_metric"],
            "complexity": task["complexity"],
        },
        "current_best_config": current_best_config,
        "baseline_config": baseline_config,
        "baseline_metrics": baseline_result.get("metrics", {}),
        "baseline_validation_trajectory": baseline_result.get(
            "validation_trajectory",
            {},
        ),
        "baseline_result": {
            "job_id": baseline_result.get("job_id"),
            "status": baseline_result.get("status"),
            "cost_usd": baseline_result.get("cost_usd"),
            "runtime_seconds": baseline_result.get("runtime_seconds"),
            "target_steps": baseline_result.get("target_steps"),
            "token_counts": baseline_result.get("token_counts"),
        },
        "prior_candidates": history,
        "rejected_candidate_reasons": history["rejected_candidate_reasons"],
        "budget": {
            "total_budget_usd": state["config"].get("compute_budget"),
            "spent_usd": _spent_usd_from_state(state),
            "remaining_budget_usd": remaining_budget,
            "estimated_next_candidate_cost_usd": estimated_next,
            "estimated_candidate_costs": [{
                "candidate": "single_candidate_compatibility_mode",
                "estimated_cost_usd": estimated_next,
                "fits_remaining_budget": estimated_next <= remaining_budget,
            }],
        },
        "allowed_params": allowed_params,
        "candidate_grid": COARSE_TINKER_PROPOSAL_GRID if allowed_params else None,
        "instruction": (
            "Use compact_full_history_table for all prior iterations. Do not "
            "reason from only the most recent five diary entries. Use "
            "recent_candidate_details only when detailed metadata is needed."
        ),
    }


def _call_propose_hypothesis(
    state: AutoResearchState,
    task: TaskAnalysis,
    *,
    allowed_params: list[str] | None,
) -> Hypothesis:
    kwargs: dict[str, Any] = {"allowed_params": allowed_params}
    try:
        signature = inspect.signature(propose_hypothesis)
    except (TypeError, ValueError):
        signature = None
    supports_context = (
        signature is not None
        and (
            "proposal_context" in signature.parameters
            or any(
                param.kind == inspect.Parameter.VAR_KEYWORD
                for param in signature.parameters.values()
            )
        )
    )
    if supports_context:
        kwargs["proposal_context"] = _build_proposal_context(
            state,
            task,
            allowed_params,
        )
    return propose_hypothesis(
        state["current_config"],
        state["diary"],
        task,
        **kwargs,
    )


def propose_hypothesis(
    current_config: dict,
    diary: ResearchDiary,
    task: TaskAnalysis,
    allowed_params: list[str] | None = None,
    proposal_context: Mapping[str, Any] | None = None,
) -> Hypothesis:
    """Calls Claude API (claude-haiku-4-5-20251001) to generate a single testable hypothesis as a code/config diff."""
    _raise_if_no_spend_live_llm("Claude hypothesis proposal")
    client = anthropic.Anthropic()
    prompt_config = (
        _canonicalize_tinker_hyperparameters(current_config)
        if allowed_params
        else current_config
    )
    prompt_context: Mapping[str, Any] = proposal_context or {
        "current_best_config": prompt_config,
        "candidate_count": len(diary),
        "compact_full_history_table": list(diary),
        "recent_candidate_details": list(diary[-_PROPOSAL_DETAIL_LIMIT:]),
        "history_compaction": (
            "compact_full_history_table contains every prior iteration; "
            f"recent_candidate_details contains the last {_PROPOSAL_DETAIL_LIMIT}."
        ),
    }

    system = (
        "You are an ML hyperparameter optimization assistant for the AutoResearch Loop. "
        "You propose exactly ONE config-level change per iteration, grounded in the "
        "experiment history. Return only valid JSON — no prose, no markdown fences."
    )
    change_rule = (
        f"Change exactly ONE of these supported hyperparameters: {', '.join(allowed_params)}."
        if allowed_params
        else "Change exactly ONE hyperparameter."
    )
    if allowed_params:
        bounds_rule = (
            "Use only the live Tinker coarse candidate grid: "
            "learning_rate in [5e-5, 1e-4, 2e-4, 3e-4], "
            "batch_size in [64, 128, 256, 512], "
            "max_seq_length in [4096, 8192, 16384, 32768], "
            "lora_rank in [16, 32, 64], num_epochs in [1, 2, 3]. "
            "Learning-rate changes must be at least 2x or 0.5x unless this is "
            "explicitly final-refinement mode. Do not propose tiny continuous nudges, "
            "one-off integer tweaks, odd batch sizes, or near-identical learning rates."
        )
    else:
        bounds_rule = (
            "Stay within safe bounds: learning_rate [1e-6, 1e-2], batch_size [4, 8192], "
            "max_seq_length [128, 32768], lora_rank in [4,8,16,32,64,128], "
            "warmup_steps [0, 2000], dropout [0, 0.5]."
        )
    user = f"""Current training configuration:
{json.dumps(prompt_config, indent=2)}

Task:
- type: {task['task_type']}
- primary metric: {task['eval_metric']}
- complexity: {task['complexity']}

Proposal context:
{json.dumps(prompt_context, indent=2)}

Rules:
- {change_rule}
- {bounds_rule}
- Use the full compact prior-candidate table when history exists; do not base live Tinker proposals only on the last five diary entries.
- Avoid repeating a change that recently caused a REVERTED outcome.
- Prefer evidence-based choices over random exploration when history exists.
- Make the rationale direction-specific: if the patch lowers a value, explain why lowering it helps.
- If max_steps is present in the current config, treat it as a hard fixed-step cap.
  In that case, batch_size proposals test batch composition and gradient noise under
  the cap; do not claim they change epoch-derived update count.

Respond with this JSON object and nothing else:
{{
  "description": "<one sentence: what changes and why, e.g. 'Decrease learning_rate from 3e-4 to 1e-4 to reduce loss spikes.'>",
  "patch": {{"<param_name>": <new_value>}},
  "expected_effect": "<one sentence: which metric should improve and by how much>",
  "search_strategy": "<random | local | playbook>"
}}"""

    message = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=512,
        messages=[{"role": "user", "content": user}],
        system=system,
    )
    raw = message.content[0].text.strip()
    # Strip accidental markdown code fences
    if raw.startswith("```"):
        raw = "\n".join(
            line for line in raw.splitlines()
            if not line.startswith("```")
        )
    parsed = json.loads(raw)
    patch = parsed["patch"]
    if allowed_params:
        patch = _canonicalize_tinker_hyperparameters(patch)
        unsupported = [key for key in patch if key not in set(allowed_params)]
        if unsupported:
            raise ValueError(
                f"Unsupported Tinker SFT hyperparameter(s): {unsupported}. "
                f"Allowed: {allowed_params}"
            )
    return Hypothesis(
        description=parsed["description"],
        patch=json.dumps(patch),
        expected_effect=parsed["expected_effect"],
        search_strategy=parsed["search_strategy"],
    )


def apply_patch(script_path: str, patch: str) -> str:
    """
    Applies a patch to a config or script file. Returns original content for revert.

    For .json files: patch is a JSON-encoded dict of key→value overrides.
    For .py files:   patch is a unified diff string (future; requires RUN phase).

    The returned string is the file's exact pre-patch content, suitable for
    passing directly to revert_patch().
    """
    path = Path(script_path)
    original = path.read_text()

    if path.suffix == ".json":
        config_dict = json.loads(original)
        patch_dict = json.loads(patch)
        config_dict = TrainingConfig.from_dict(config_dict).apply_patch(patch_dict).to_dict()
        # Write atomically via a temp file + rename so a crash mid-write
        # never leaves a partially-written config on disk.
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(config_dict, indent=2))
        tmp.replace(path)
    elif path.suffix == ".py":
        # Future: apply unified diff when RUN phase is wired up.
        # import subprocess
        # result = subprocess.run(["patch", script_path], input=patch, text=True, capture_output=True)
        # if result.returncode != 0:
        #     raise RuntimeError(f"patch failed: {result.stderr}")
        raise NotImplementedError(
            "Script-level patching not yet implemented. "
            "The Tinker SFT v1 path patches JSON config only."
        )
    else:
        raise ValueError(f"Unsupported file type for patching: {path.suffix!r}")

    return original


def revert_patch(script_path: str, original_content: str) -> None:
    """Restores script_path to its pre-patch content."""
    Path(script_path).write_text(original_content)


# ─── RUN HELPERS ──────────────────────────────────────────────────────────────

def _dataset_result_from_plan(plan: TrainingPlan) -> DatasetResult:
    dataset_meta = plan.get("dataset")
    if isinstance(dataset_meta, Mapping):
        dataset_path = str(
            dataset_meta.get("path")
            or plan.get("dataset_path")
            or ""
        )
        dataset_format = str(dataset_meta.get("format") or "jsonl")
        train_size = max(0, int(dataset_meta.get("train_size") or 0))
        val_size = max(0, int(dataset_meta.get("val_size") or 0))
        test_size = max(0, int(dataset_meta.get("test_size") or 0))
    else:
        dataset_path = plan.get("dataset_path") or ""
        dataset_format = "jsonl"
        train_size = 0
        val_size = 0
        test_size = 0

    return {
        "dataset": {
            "path": dataset_path,
            "format": dataset_format,
            "train_size": train_size,
            "val_size": val_size,
            "test_size": test_size,
        },
        "mode_used": "A",
        "quality_notes": "AutoResearch Tinker SFT dataset",
        "validation_report": {
            "passed": True,
            "issues": [],
            "sample_accuracy_estimate": 0.0,
        },
    }


def _training_config_from_state(
    state: AutoResearchState,
    *,
    include_pending_patch: bool = False,
) -> TrainingConfig:
    data: dict[str, Any] = (
        _canonicalize_tinker_hyperparameters(state["current_config"])
        if state["plan"].get("backend") == "tinker_sft"
        else dict(state["current_config"])
    )
    data.setdefault("model_name", state["plan"].get("base_model") or DEFAULT_TINKER_MODEL)
    lora = state["plan"].get("lora_config")
    if lora and "lora_rank" not in data:
        data["lora_rank"] = lora["rank"]
    if lora and "lora_alpha" not in data:
        data["lora_alpha"] = lora["alpha"]
    config = TrainingConfig.from_dict(data)
    if include_pending_patch and state.get("current_patch"):
        config = config.apply_patch(json.loads(state["current_patch"]))
    return config


def _write_current_config(config: TrainingConfig) -> None:
    config.save(_config_path())


def _training_config_from_plan(plan: TrainingPlan) -> TrainingConfig:
    config_path = _config_path()
    if config_path.exists():
        data = TrainingConfig.load(config_path).to_dict()
    else:
        data = {"model_name": plan.get("base_model") or DEFAULT_TINKER_MODEL}
    data["model_name"] = plan.get("base_model") or data.get("model_name") or DEFAULT_TINKER_MODEL
    lora = plan.get("lora_config")
    if lora:
        data.setdefault("lora_rank", lora["rank"])
        data.setdefault("lora_alpha", lora["alpha"])
    return TrainingConfig.from_dict(data)


def _max_steps_from_state(state: AutoResearchState) -> int | None:
    procedure = state["config"].get("training_procedure", {})
    hyperparameters = procedure.get("hyperparameters", {})
    for source in (state["current_config"], hyperparameters, procedure):
        value = source.get("max_steps") if isinstance(source, dict) else None
        if value is not None:
            return max(1, int(value))
    return None


def _estimated_run_cost_from_state(state: AutoResearchState) -> float:
    """Returns the best available USD estimate for the next Tinker launch."""
    plan = state.get("plan", {})
    procedure = state.get("config", {}).get("training_procedure", {})
    hyperparameters = (
        procedure.get("hyperparameters", {})
        if isinstance(procedure, Mapping)
        else {}
    )
    candidates = (
        plan.get("estimated_run_cost_usd"),
        hyperparameters.get("estimated_run_cost_usd")
        if isinstance(hyperparameters, Mapping)
        else None,
    )
    base_estimate = 0.0
    for value in candidates:
        if value is None:
            continue
        try:
            base_estimate = max(0.0, float(value))
            break
        except (TypeError, ValueError):
            continue
    return max(base_estimate, _historical_tinker_cost_estimate(state))


def _historical_tinker_cost_estimate(state: AutoResearchState) -> float:
    """Conservatively estimate the next candidate from completed Tinker history."""
    if state.get("plan", {}).get("backend") != "tinker_sft":
        return 0.0

    target_steps = _pending_candidate_target_steps(state)
    historical: list[tuple[float, int | None]] = []
    baseline_result = state.get("baseline_result")
    if baseline_result:
        historical.append(_result_cost_and_steps(baseline_result))
    for record in state.get("diary", []):
        if record.get("decision") not in {"KEPT", "REVERTED"}:
            continue
        cost = _float_or_none(record.get("cost_usd"))
        steps = None
        context = record.get("proposal_context")
        if isinstance(context, Mapping):
            result_context = context.get("result")
            if isinstance(result_context, Mapping):
                steps = _int_or_none(result_context.get("target_steps"))
            candidate = context.get("candidate")
            if steps is None and isinstance(candidate, Mapping):
                steps = _int_or_none(candidate.get("target_steps"))
        if cost is not None and cost > 0:
            historical.append((cost, steps))

    estimates: list[float] = []
    for cost, steps in historical:
        if target_steps and steps and steps > 0:
            estimates.append(cost * (target_steps / steps))
        else:
            estimates.append(cost)
    return max(estimates) if estimates else 0.0


def _pending_candidate_target_steps(state: AutoResearchState) -> int | None:
    context = state.get("proposal_context")
    if not isinstance(context, Mapping):
        return None
    candidate = context.get("candidate")
    if not isinstance(candidate, Mapping):
        return None
    target_steps = _int_or_none(candidate.get("target_steps"))
    if target_steps is not None:
        return target_steps
    step_plan = candidate.get("step_plan")
    if isinstance(step_plan, Mapping):
        return _int_or_none(step_plan.get("target_steps"))
    return None


def _result_cost_and_steps(result: Mapping[str, Any]) -> tuple[float, int | None]:
    cost = _float_or_none(result.get("cost_usd")) or 0.0
    manifest = _manifest_for_result(result)
    steps = None
    if isinstance(manifest, Mapping):
        steps = _int_or_none(manifest.get("target_steps") or manifest.get("max_steps"))
    return cost, steps


def _next_tinker_candidate_budget_stop_reason(state: AutoResearchState) -> str | None:
    if state.get("plan", {}).get("backend") != "tinker_sft":
        return None
    estimated_cost = _estimated_run_cost_from_state(state)
    if estimated_cost <= 0:
        return None
    remaining = _remaining_budget_from_state(state)
    if estimated_cost <= remaining:
        return None
    return (
        "STOP: remaining budget "
        f"${remaining:.2f} is below estimated next Tinker candidate cost "
        f"${estimated_cost:.2f}; ending with the current best completed checkpoint"
    )


def _remaining_budget_from_state(state: AutoResearchState) -> float:
    cost_manager = state.get("cost_manager")
    if cost_manager is not None and hasattr(cost_manager, "remaining_budget"):
        try:
            return max(0.0, float(cost_manager.remaining_budget))
        except (TypeError, ValueError):
            pass

    budget = state.get("config", {}).get("compute_budget", float("inf"))
    try:
        return max(0.0, float(budget) - _spent_usd_from_state(state))
    except (TypeError, ValueError):
        return float("inf")


def _budget_preflight_skip_reason(
    state: AutoResearchState,
    estimated_cost: float,
) -> str | None:
    cost_manager = state.get("cost_manager")
    remaining = _remaining_budget_from_state(state)

    if cost_manager is not None and hasattr(cost_manager, "can_start_run"):
        can_start = cost_manager.can_start_run(estimated_cost)
    else:
        can_start = remaining > 0 and estimated_cost <= remaining

    if can_start:
        return None
    if remaining <= 0:
        return "remaining budget is exhausted before launch"
    if estimated_cost > remaining:
        return (
            f"estimated run cost ${estimated_cost:.2f} exceeds remaining "
            f"budget ${remaining:.2f}"
        )
    return "budget preflight rejected launch"


def _budget_limited_experiment_result(
    run_id: str,
    *,
    reason: str,
    estimated_cost: float,
    remaining_budget: float,
    output_dir: str = "outputs/experiments",
) -> ExperimentResult:
    run_dir = Path(output_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics: TrainingMetrics = {
        "train_loss": _BUDGET_SKIPPED_LOSS,
        "val_loss": _BUDGET_SKIPPED_LOSS,
        "test_loss": _BUDGET_SKIPPED_LOSS,
        "primary_metric": 0.0,
    }
    metrics_row = {
        "step": 0,
        **metrics,
        "budget_preflight_skipped": True,
        "reason": reason,
    }
    metrics_path = run_dir / "metrics.jsonl"
    metrics_path.write_text(json.dumps(metrics_row, allow_nan=False) + "\n")
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))
    (run_dir / "manifest.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "status": JobStatus.CANCELLED,
                "backend": "tinker_sft",
                "budget_preflight_skipped": True,
                "budget_skip_reason": reason,
                "estimated_cost_usd": round(float(estimated_cost), 6),
                "remaining_budget_usd": round(float(remaining_budget), 6),
                "completed_steps": 0,
                "checkpoints": {},
            },
            indent=2,
        )
    )
    (run_dir / "sample.json").write_text(
        json.dumps({"prompt": [], "text": "", "tokens": [], "error": reason}, indent=2)
    )
    return {
        "job_id": run_id,
        "status": JobStatus.CANCELLED,
        "metrics": metrics,
        "model_path": str(run_dir),
        "cost_usd": 0.0,
        "logs_path": str(metrics_path),
    }


def _run_tinker_experiment_for_state(
    state: AutoResearchState,
    *,
    phase: str,
) -> ExperimentResult:
    run_id = f"autoresearch-{phase}-{state['iteration']}-{uuid4().hex[:8]}"
    estimated_cost = _estimated_run_cost_from_state(state)
    remaining_budget = _remaining_budget_from_state(state)
    skip_reason = _budget_preflight_skip_reason(state, estimated_cost)
    if skip_reason:
        log_event(
            AgentName.AUTORESEARCH,
            LogLevel.WARN,
            "BUDGET: skipped Tinker launch before spend",
            metadata={
                "run_id": run_id,
                "phase": phase,
                "estimated_cost_usd": estimated_cost,
                "remaining_budget_usd": remaining_budget,
                "reason": skip_reason,
            },
        )
        return _budget_limited_experiment_result(
            run_id,
            reason=skip_reason,
            estimated_cost=estimated_cost,
            remaining_budget=remaining_budget,
            output_dir=str(_experiments_output_dir()),
        )

    cost_manager = state.get("cost_manager")
    if cost_manager is not None and hasattr(cost_manager, "start"):
        cost_manager.start(run_id)
    try:
        return run_tinker_sft_experiment(
            _training_config_from_state(
                state,
                include_pending_patch=phase == "iteration",
            ),
            _dataset_result_from_plan(state["plan"]),
            run_id=run_id,
            max_steps=_max_steps_from_state(state),
            output_dir=str(_experiments_output_dir()),
            run_metadata=_run_metadata_from_state(state, phase=phase),
        )
    finally:
        if cost_manager is not None and hasattr(cost_manager, "stop"):
            cost_manager.stop()


def _record_experiment_cost(
    state: AutoResearchState,
    result: ExperimentResult,
    category: str = "training",
) -> str | None:
    cost_manager = state.get("cost_manager")
    if cost_manager is None or not hasattr(cost_manager, "record_spend"):
        return None
    accounted_cost = _accounted_experiment_cost(state, result)
    result["cost_usd"] = accounted_cost
    _write_accounted_cost_to_manifest(result, accounted_cost)
    return cost_manager.record_spend(accounted_cost, category=category)


def _write_accounted_cost_to_manifest(result: ExperimentResult, accounted_cost: float) -> None:
    try:
        manifest_path = Path(result["model_path"]) / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
    except (KeyError, TypeError, OSError, json.JSONDecodeError):
        return
    if not isinstance(manifest, dict):
        return
    manifest["accounted_cost_usd"] = round(float(accounted_cost), 6)
    try:
        manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    except OSError:
        return


def _accounted_experiment_cost(
    state: AutoResearchState,
    result: ExperimentResult,
) -> float:
    actual_cost = max(0.0, float(result.get("cost_usd", 0.0)))
    if _experiment_result_was_budget_skipped(result):
        return actual_cost
    dry_run_cost = _dry_run_profile_accounted_cost(state, result)
    if dry_run_cost is not None:
        return max(actual_cost, dry_run_cost)
    return max(actual_cost, _estimated_run_cost_from_state(state))


def _dry_run_profile_accounted_cost(
    state: AutoResearchState,
    result: ExperimentResult,
) -> float | None:
    try:
        manifest_path = Path(result["model_path"]) / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
    except (KeyError, TypeError, OSError, json.JSONDecodeError):
        return None
    if manifest.get("backend") != "dry_run":
        return None

    base_cost = _estimated_run_cost_from_state(state)
    try:
        completed_steps = max(1, int(manifest.get("completed_steps") or 1))
        max_steps = max(completed_steps, int(manifest.get("max_steps") or completed_steps))
    except (TypeError, ValueError):
        completed_steps = 1
        max_steps = 1

    model_name = str(manifest.get("model_name") or "")
    model_multiplier = 1.0
    if any(marker in model_name for marker in ("30B-A3B", "35B-A3B", "gpt-oss-20b", "Nemotron-3-Nano")):
        model_multiplier = 1.22
    elif any(marker in model_name for marker in ("Llama-3.1-8B", "Qwen3-8B", "Qwen3.5-9B")):
        model_multiplier = 1.08

    step_multiplier = 0.55 + 0.65 * (completed_steps / max(1, max_steps))
    return round(max(0.01, base_cost * step_multiplier * model_multiplier), 6)


def _experiment_result_was_budget_skipped(result: ExperimentResult) -> bool:
    try:
        manifest_path = Path(result["model_path"]) / "manifest.json"
    except (KeyError, TypeError):
        return False
    if not manifest_path.exists():
        return False
    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return bool(manifest.get("budget_preflight_skipped"))


def submit_experiment(
    script_path: str,
    plan: TrainingPlan,
    timeout_min: int = 5,
) -> str:
    """Run a constrained SDK-native Tinker experiment and return its run ID.

    Kept as a compatibility wrapper for older call sites; it no longer submits
    a REST job.
    """
    _ = script_path, timeout_min
    result = run_tinker_sft_experiment(
        _training_config_from_plan(plan),
        _dataset_result_from_plan(plan),
        max_steps=DEFAULT_LIVE_SMOKE_STEPS,
        output_dir=str(_experiments_output_dir()),
    )
    _EXPERIMENT_CACHE[result["job_id"]] = result
    return result["job_id"]


def wait_for_experiment(job_id: str, timeout_min: int) -> ExperimentResult:
    """Return a completed SDK-native Tinker experiment result."""
    _ = timeout_min
    if job_id in _EXPERIMENT_CACHE:
        return _EXPERIMENT_CACHE[job_id]

    run_dir = _experiments_output_dir() / job_id
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.exists():
        raise TimeoutError(f"Tinker run {job_id} has no metrics artifact")
    metrics: TrainingMetrics = json.loads(metrics_path.read_text())
    manifest_path = run_dir / "manifest.json"
    status = JobStatus.COMPLETED
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        status = manifest.get("status", status)
    return {
        "job_id": job_id,
        "status": status,
        "metrics": metrics,
        "model_path": str(run_dir),
        "cost_usd": 0.0,
        "logs_path": str(run_dir / "metrics.jsonl"),
    }


def check_early_stop(metrics: TrainingMetrics) -> bool:
    """Returns True on catastrophic failure: non-finite loss or primary metric collapse."""
    for key in ("train_loss", "val_loss"):
        val = metrics.get(key)
        if val is not None and (math.isnan(val) or math.isinf(val)):
            return True

    primary = metrics.get("primary_metric")
    if primary is not None and (
        math.isnan(primary) or math.isinf(primary) or primary < 0.01
    ):
        return True

    return False


# ─── EVALUATE HELPERS ─────────────────────────────────────────────────────────

def compute_accuracy(predictions: list[str], references: list[str]) -> float:
    if not predictions:
        return 0.0
    return sum(p == r for p, r in zip(predictions, references)) / len(references)

def compute_f1_score(predictions: list[str], references: list[str]) -> tuple[float, float, float]:
    if not predictions:
        return 0.0, 0.0, 0.0
    classes = set(references)
    per_precision, per_recall, per_f1 = [], [], []
    
    for c in classes:
        true_positive = sum(p == c and r == c for p, r in zip(predictions, references))
        false_positive = sum(p == c and r != c for p, r in zip(predictions, references))
        false_negative = sum(p != c and r == c for p, r in zip(predictions, references))

        if (true_positive + false_positive) > 0:
            precision = true_positive / (true_positive + false_positive)
        else:
            precision = 0.0
        
        recall = true_positive / (true_positive + false_negative) if (true_positive + false_negative) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        per_precision.append(precision)
        per_recall.append(recall)
        per_f1.append(f1)
    k = len(per_f1)

    return sum(per_f1) / k, sum(per_precision) / k, sum(per_recall) / k

def compute_rouge(predictions: list[str], references: list[str], variant: str) -> float:
    if not predictions:
        return 0.0
    scorer = rouge_scorer.RougeScorer([variant], use_stemmer=True)
    scores = []
    for pred, ref in zip(predictions, references):
        result = scorer.score(ref, pred)
        scores.append(result[variant].fmeasure)
    return sum(scores) / len(scores)



def run_evals(model_path: str, eval_suite: EvalSuite) -> EvalScore:
    """Runs the evaluation suite against the model and returns a scalar score + per-metric breakdown."""
    # Wire-in point for the model inference layer (transformers / PEFT / Tinker artifacts).
    #
    # Expected implementation:
    #   1. Load the model from model_path (AutoModelForSequenceClassification or equivalent).
    #   2. Load the test split from eval_suite["test_split_path"].
    #   3. Run inference and compute each metric in eval_suite["metrics"].
    #   4. If eval_suite["use_llm_grading"], call Claude to score free-form outputs.
    #   5. Return EvalScore with scalar = primary metric value, metrics = per-metric dict.
    #
    # Blocked on: transformers model loading + Tinker artifact download (F4).

    # Step 1: derive score from Tinker experiment metrics already written to model_path.
    # Full model inference (load model → run on test split → compute metrics) is deferred
    # until the Tinker SamplingClient / transformers integration is wired up.
    metrics_file = Path(model_path) / "metrics.json"
    if metrics_file.is_file():
        try:
            stored = json.loads(metrics_file.read_text())
            primary = eval_suite.get("primary_metric", "primary_metric")

            validation_score: float | None = None
            best_validation_score = _float_or_none(stored.get("best_validation_score"))
            if best_validation_score is not None and math.isfinite(best_validation_score):
                validation_score = best_validation_score
            else:
                validation_loss = _float_or_none(stored.get("best_val_loss", stored.get("val_loss")))
                if validation_loss is not None and math.isfinite(validation_loss) and validation_loss >= 0:
                    validation_score = 1.0 / (1.0 + validation_loss)

            if validation_score is not None:
                stored[primary] = validation_score
            elif primary == "primary_metric":
                stored[primary] = 0.0
            elif primary in stored:
                primary_value = _float_or_none(stored[primary])
                stored[primary] = (
                    primary_value
                    if primary_value is not None and math.isfinite(primary_value)
                    else 0.0
                )
            else:
                stored[primary] = 0.0

            scalar = float(stored[primary])
            metric_scores: dict[str, float] = {
                k: float(v)
                for k, v in stored.items()
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            }
            return EvalScore(
                scalar=scalar,
                metrics=metric_scores,
                critique=(
                    "Score derived from Tinker validation metrics."
                    if validation_score is not None
                    else "No validation score available in Tinker metrics."
                ),
            )
        except Exception:
            pass

    # Fallback: no metrics available
    return EvalScore(scalar=0.0, metrics={}, critique="No metrics available.")

    # Step 3: Compute each metric
    metric_scores: dict[str, float] = {}
    for metric in eval_suite["metrics"]:
        if metric == "accuracy":
            metric_scores[metric] = compute_accuracy(predictions, labels)
        elif metric == "f1":
            metric_scores[metric] = compute_f1_score(predictions, labels)[0]
        elif metric == "rouge_l":
            metric_scores[metric] = compute_rouge(predictions, labels, "rouge_l")
        elif metric == "rouge_1":
            metric_scores[metric] = compute_rouge(predictions, labels, "rouge_1")
        elif metric == "bleu":
            metric_scores[metric] = compute_rouge(predictions, labels, "rougeL")
        else:
            metric_scores[metric] = 0.0

    scalar = metric_scores.get(eval_suite["primary_metric"], 0.0)
    critique = ""

    if eval_suite["use_llm_grading"]:
        client = anthropic.Anthropic()
        user = f"""You are evaluating model outputs for an ML training run.

Primary metric: {eval_suite["primary_metric"]}

Sample predictions vs references (first 10):
{json.dumps([{"prediction": p, "reference": r} for p, r in zip(predictions[:10], labels[:10])], indent=2)}

Rate the overall output quality from 0.0 to 1.0 and provide a one-sentence critique.
Respond with JSON only:
{{"score": 0.0, "critique": "..."}}"""

        message = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=256,
            messages=[{"role": "user", "content": user}],
        )
        parsed = json.loads(message.content[0].text.strip())
        llm_score = parsed["score"]
        critique = parsed["critique"]
        scalar = (scalar + llm_score) / 2  # blend heuristic + LLM score

    # Step 5: Return EvalScore
    return {
        "scalar": scalar,
        "metrics": metric_scores,
        "critique": critique,
    }


def compare_scores(new_score: EvalScore, baseline_score: EvalScore) -> ScoreDelta:
    """Computes score movement and marks strict improvements on the primary eval metric."""
    new_val = new_score["scalar"]
    base_val = baseline_score["scalar"]
    absolute = new_val - base_val
    relative_pct = (absolute / base_val * 100.0) if base_val != 0.0 else 0.0
    improved = absolute > _SCORE_IMPROVEMENT_EPSILON
    return {
        "absolute": absolute,
        "relative_pct": relative_pct,
        "improved": improved,
    }


# ─── DECIDE HELPERS ───────────────────────────────────────────────────────────

def decide_keep_or_revert(delta: ScoreDelta) -> Literal["KEEP", "REVERT"]:
    """Returns KEEP if hypothesis improved primary metric, REVERT otherwise. Ties default to REVERT."""
    return "KEEP" if delta["improved"] else "REVERT"


def log_iteration(diary: ResearchDiary, record: IterationRecord) -> ResearchDiary:
    """Appends an IterationRecord to the research diary and writes to disk as JSONL."""
    diary_path = _diary_path()
    diary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(diary_path, "a") as f:
        f.write(json.dumps(record) + "\n")
    return [*diary, record]


# ─── EVALUATOR SUB-FEATURE ────────────────────────────────────────────────────

def create_eval_suite(task: TaskAnalysis, dataset: DatasetResult) -> EvalSuite:
    """Creates the evaluation suite: selects metrics, holds out test split, optionally adds LLM-graded stress tests."""
    # Map task type to the most informative primary metric and supporting metrics.
    _METRIC_MAP: dict[str, tuple[str, list[str]]] = {
        "text-classification": ("f1", ["f1", "accuracy", "precision", "recall"]),
        "seq2seq":             ("rouge_l", ["rouge_l", "rouge_1", "bleu"]),
        "custom":              ("accuracy", ["accuracy"]),
    }
    task_type = task.get("task_type", "custom")
    primary, metrics = _METRIC_MAP.get(task_type, ("accuracy", ["accuracy"]))

    # Caller-specified eval_metric overrides the default.
    if task.get("eval_metric"):
        primary = task["eval_metric"]
        if primary not in metrics:
            metrics = [primary] + metrics

    # Use LLM grading for high-complexity tasks where heuristic metrics miss nuance.
    use_llm_grading = task.get("complexity") == "high"

    test_split_path = str(Path(dataset["dataset"]["path"]) / "test")

    log_event(
        AgentName.AUTORESEARCH,
        LogLevel.INFO,
        f"create_eval_suite: primary={primary}, llm_grading={use_llm_grading}",
        metadata={"metrics": metrics, "test_split_path": test_split_path},
    )

    return {
        "primary_metric": primary,
        "metrics": metrics,
        "test_split_path": test_split_path,
        "use_llm_grading": use_llm_grading,
    }


def adapt_eval_suite(suite: EvalSuite, weaknesses: list[str]) -> EvalSuite:
    """Adds harder eval examples targeting systematic weaknesses detected across recent iterations."""
    _raise_if_no_spend_live_llm("Claude eval suite adaptation")
    client = anthropic.Anthropic()

    user = f"""You are an ML evaluation expert reviewing an AutoResearch experiment loop.

Current eval suite:
- primary metric: {suite['primary_metric']}
- metrics: {suite['metrics']}

Systematic weaknesses detected in recent iterations:
{json.dumps(weaknesses, indent=2)}

Which additional evaluation metrics or stress-test categories would best expose these weaknesses?
Respond with a JSON array of short metric/category names only — no prose, no markdown:
["metric_or_category_1", "metric_or_category_2", ...]"""

    message = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=256,
        messages=[{"role": "user", "content": user}],
    )
    raw = message.content[0].text.strip()
    if raw.startswith("```"):
        raw = "\n".join(line for line in raw.splitlines() if not line.startswith("```"))
    try:
        additions: list[str] = json.loads(raw)
    except json.JSONDecodeError:
        additions = []

    # Merge without duplicates, preserving existing order.
    existing = set(suite["metrics"])
    new_metrics = suite["metrics"] + [m for m in additions if m not in existing]

    return {
        "primary_metric": suite["primary_metric"],
        "metrics": new_metrics,
        "test_split_path": suite["test_split_path"],
        "use_llm_grading": True,  # always enable LLM grading once weaknesses are identified
    }


def flag_regression(delta: ScoreDelta, threshold: float = -0.01) -> bool:
    """Returns True if score degraded beyond threshold, triggering automatic revert."""
    return delta["absolute"] < threshold
