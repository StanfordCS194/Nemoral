"""
Feature 0 — Manager Agent
Owner: Sid Potti

LangGraph StateGraph(ManagerState) with 5 linear nodes:
  query_data_node → reason_node → search_datasets_node → build_config_node → orchestrate_node
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

from src.autoresearch.config import (
    DEFAULT_SFT_BATCH_SIZE,
    DEFAULT_SFT_LEARNING_RATE,
    DEFAULT_SFT_LORA_ALPHA,
    DEFAULT_SFT_LORA_RANK,
    DEFAULT_SFT_MAX_SEQ_LENGTH,
    DEFAULT_SFT_NUM_EPOCHS,
)
from src.data_sources import looks_like_local_data_path, normalize_hf_dataset_source
from src.runtime_context import get_output_root, raise_if_cancelled
from src.types import (
    DatasetResult,
    ManagerState,
    OrchestrationConfig,
    TaskReasoning,
    TrainedModel,
)

LOG_PATH = os.environ.get("DECISIONS_LOG", "decisions.jsonl")
_MANAGER_REASONER_ENV = "MANAGER_REASONER"


def build_manager_graph():
    """Constructs and compiles the Manager LangGraph StateGraph. Called once at startup.

    Graph: query_data → reason → search_datasets → build_config → orchestrate (linear)
    """
    from langgraph.graph import StateGraph, END

    graph = StateGraph(ManagerState)

    graph.add_node("query_data", query_data_node)
    graph.add_node("reason", reason_node)
    graph.add_node("search_datasets", search_datasets_node)
    graph.add_node("build_config", build_config_node)
    graph.add_node("orchestrate", orchestrate_node)

    graph.set_entry_point("query_data")
    graph.add_edge("query_data", "reason")
    graph.add_edge("reason", "search_datasets")
    graph.add_edge("search_datasets", "build_config")
    graph.add_edge("build_config", "orchestrate")
    graph.add_edge("orchestrate", END)

    return graph.compile()


def invoke_manager_graph(
    prompt: str,
    budget: float,
    data_path: str | None = None,
    *,
    interactive_data_prompt: bool = False,
    task_type_hint: str | None = None,
) -> TrainedModel:
    """Main entry point for the system.

    Programmatic callers default to no-data Mode C when ``data_path`` is not
    supplied. CLI-style callers can opt into the legacy stdin prompt with
    ``interactive_data_prompt=True``.
    """
    graph = build_manager_graph()
    initial_state: ManagerState = {
        "prompt": prompt,
        "budget": budget,
        "data_path": data_path,
        "has_data": data_path is not None,
        "interactive_data_prompt": interactive_data_prompt,
        "task_type_hint": task_type_hint,
        "task_reasoning": None,
        "suggested_hf_datasets": [],
        "config": None,
        "result": None,
    }
    raise_if_cancelled()
    final_state = graph.invoke(initial_state)
    raise_if_cancelled()
    return final_state["result"]


# ─── NODE FUNCTIONS ───────────────────────────────────────────────────────────

def query_data_node(state: ManagerState) -> dict:
    """LangGraph node. Calls query_user_for_data(). Returns: { has_data, data_path }."""
    raise_if_cancelled()
    existing_path = state.get("data_path")
    if existing_path:
        expanded_path = Path(existing_path).expanduser()
        if expanded_path.exists():
            resolved_path = str(expanded_path.resolve())
            return {"has_data": True, "data_path": resolved_path}
        if looks_like_local_data_path(existing_path):
            return {"has_data": False, "data_path": None}
        hf_source = normalize_hf_dataset_source(existing_path)
        if hf_source:
            return {"has_data": True, "data_path": hf_source}
        return {"has_data": False, "data_path": None}

    if not state.get("interactive_data_prompt", True):
        return {"has_data": False, "data_path": None}

    try:
        path = query_user_for_data()
    except EOFError:
        path = None
    return {"has_data": path is not None, "data_path": path}


def reason_node(state: ManagerState) -> dict:
    """LangGraph node. Calls reason_about_task() via Claude API. Returns: { task_reasoning }."""
    raise_if_cancelled()
    reasoning = reason_about_task(
        state["prompt"],
        state["budget"],
        state["has_data"],
        task_type_hint=state.get("task_type_hint"),
    )
    raise_if_cancelled()
    return {"task_reasoning": reasoning}


def search_datasets_node(state: ManagerState) -> dict:
    """LangGraph node. Searches HuggingFace Hub for relevant datasets.

    Skipped when the user already provided data (Mode A) or an explicit
    HF dataset ID (already in data_path). Returns: { suggested_hf_datasets }.
    """
    from src.hf_dataset_search import search_hf_datasets
    from src.observability.observability import log_event
    from src.types import AgentName, LogLevel

    raise_if_cancelled()

    # Skip if user already has data or an explicit HF path
    if state.get("has_data") or state.get("data_path"):
        return {"suggested_hf_datasets": []}

    prompt = state["prompt"]
    task_type = (state.get("task_reasoning") or {}).get("task_type")

    log_event(
        AgentName.MANAGER,
        LogLevel.INFO,
        f"Searching HuggingFace for datasets matching: {prompt!r}",
        {},
    )

    matches = search_hf_datasets(prompt, task_type=task_type, top_k=3)
    dataset_ids = [m["id"] for m in matches]

    if dataset_ids:
        log_event(
            AgentName.MANAGER,
            LogLevel.INFO,
            f"HF dataset search found: {dataset_ids}",
            {"matches": matches},
        )
    else:
        log_event(
            AgentName.MANAGER,
            LogLevel.INFO,
            "HF dataset search returned no results — will use Mode C",
            {},
        )

    raise_if_cancelled()
    return {"suggested_hf_datasets": dataset_ids}


def build_config_node(state: ManagerState) -> dict:
    """LangGraph node. Builds OrchestrationConfig and logs the decision. Returns: { config }."""
    raise_if_cancelled()
    config = build_orchestration_config(
        state["task_reasoning"],
        state["prompt"],
        state["budget"],
        state["has_data"],
        suggested_hf_datasets=state.get("suggested_hf_datasets") or [],
    )
    log_decision(
        step="build_config",
        rationale=state["task_reasoning"]["notes"],
        config=config,
    )
    raise_if_cancelled()
    return {"config": config}


def orchestrate_node(state: ManagerState) -> dict:
    """LangGraph node. Sequences DataGen → DecisionEngine → AutoResearch. Returns: { result }."""
    from src.data_generator.graph import invoke_data_generator_graph
    from src.data_curation.graph import invoke_data_curation_graph
    from src.decision_engine.decision_engine import run_decision_engine
    from src.autoresearch.autoresearch import invoke_autoresearch_graph
    from src.cost_manager.cost_manager import CostManager
    from src.observability.observability import log_event
    from src.types import AgentName, LogLevel

    config = state["config"]
    budget = config["compute_budget"]

    # ── 1. Data acquisition ──────────────────────────────────────────────────
    raise_if_cancelled()
    # Accept a pre-fetched handoff from the server's staged approval flow so
    # data generation isn't run a second time after the user approves.
    if "_prefetched_handoff" in state:
        handoff = state["_prefetched_handoff"]  # type: ignore[typeddict-item]
        log_event(AgentName.MANAGER, LogLevel.INFO, "Using pre-fetched DataGen handoff", {})
    else:
        log_event(AgentName.MANAGER, LogLevel.INFO, "Starting DataGen sub-agent", {})
        handoff = invoke_data_generator_graph(config, state.get("data_path"))
    raise_if_cancelled()
    log_event(AgentName.MANAGER, LogLevel.INFO, "Starting DataCuration sub-agent", {})
    dataset_result = invoke_data_curation_graph(handoff)
    _ensure_dataset_is_trainable(dataset_result)

    # ── 2. Decision Engine — pick model, estimate cost, write training script
    raise_if_cancelled()
    log_event(AgentName.MANAGER, LogLevel.INFO, "Running Decision Engine", {})
    plan = run_decision_engine(config, dataset_result)
    raise_if_cancelled()
    log_decision(
        step="orchestrate",
        rationale=f"strategy={plan['strategy']} model={plan['base_model']} "
                  f"estimated_cost=${plan['estimated_cost']:.2f}",
        config=config,
    )

    # ── 3. Cost monitor (background thread) ─────────────────────────────────
    cost_manager = CostManager(budget)

    # ── 4. AutoResearch loop ─────────────────────────────────────────────────
    raise_if_cancelled()
    log_event(AgentName.MANAGER, LogLevel.INFO, "Launching AutoResearch loop", {})
    result = invoke_autoresearch_graph(plan, config, cost_manager)
    raise_if_cancelled()

    termination = result["cost"].get("termination_reason")
    if termination == "budget_limit" and result["n_iterations"] == 0:
        summary = "Training skipped by budget guard"
    elif termination == "budget_limit":
        summary = "Training stopped at budget limit"
    else:
        summary = "Training complete"
    log_event(
        AgentName.MANAGER,
        LogLevel.INFO,
        f"{summary} — {result['n_iterations']} AutoResearch candidate iterations, "
        f"accounted_cost=${result['cost']['total_usd']:.2f}",
        {},
    )
    result["data_curation"] = dataset_result
    return {"result": result}


# ─── HELPER FUNCTIONS ─────────────────────────────────────────────────────────

def query_user_for_data() -> str | None:
    """Interactively asks the user whether they have existing training data.
    Returns the file path if provided, else None.
    """
    answer = input("Do you have existing training data? (y/n): ").strip().lower()
    if answer != "y":
        return None
    path = input("Enter the path to your data file or directory: ").strip()
    if not path or not os.path.exists(path):
        print(f"[Manager] Path '{path}' not found — proceeding without user data.")
        return None
    return os.path.abspath(path)


def log_decision(step: str, rationale: str, config: OrchestrationConfig) -> None:
    """Appends a timestamped entry to the audit trail log (decisions.jsonl)."""
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "step": step,
        "rationale": rationale,
        "config_snapshot": dict(config),
    }
    log_path = _decision_log_path()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a") as f:
        f.write(json.dumps(entry) + "\n")


def _decision_log_path() -> Path:
    root = get_output_root()
    if root is not None:
        return root / "decisions.jsonl"
    return Path(os.environ.get("DECISIONS_LOG", LOG_PATH))


def reason_about_task(
    prompt: str,
    budget: float,
    has_data: bool,
    *,
    task_type_hint: str | None = None,
) -> TaskReasoning:
    """Infer task type, training type, base model, and starting hyperparams."""
    if _use_local_reasoner():
        return _local_task_reasoning(prompt, budget, has_data)

    import anthropic

    hint = _normalize_task_type_hint(task_type_hint)
    client = anthropic.Anthropic()
    system = (
        "You are an ML infrastructure planner. Given a task description and budget, "
        "return a JSON object with these exact keys:\n"
        "  task_type: str (e.g. 'text-classification', 'seq2seq', 'token-classification', 'custom')\n"
        "  data_format: str (e.g. 'jsonl with input/output fields', 'csv', 'image directory')\n"
        "  training_type: str ('SFT', 'RL', or 'pre-train')\n"
        "  suggested_base_model: str or null (HuggingFace model ID, e.g. 'bert-base-uncased')\n"
        "  hyperparameters: dict with keys learning_rate, batch_size, epochs, max_seq_len\n"
        "  notes: str (one sentence reasoning summary)\n"
        "If a requested UI task type is provided, treat it as an operator hint: "
        "classification usually maps to text-classification, regression may be "
        "a custom supervised task, and fine-tuning means infer the concrete task "
        "from the objective and data.\n"
        "Respond with raw JSON only. No markdown, no explanation."
    )
    user_msg = (
        f"Task: {prompt}\n"
        f"Budget: ${budget:.2f}\n"
        f"User has existing data: {has_data}"
    )
    if hint:
        user_msg += f"\nRequested UI task type: {hint}"
    message = client.messages.create(
        model="claude-haiku-4-5",
        max_tokens=512,
        system=system,
        messages=[{"role": "user", "content": user_msg}],
    )
    raw_text = message.content[0].text
    return _parse_task_reasoning_response(raw_text)


def _manager_reasoner_mode() -> str:
    raw = os.getenv(_MANAGER_REASONER_ENV, "auto").strip().lower()
    if raw in {"", "auto"}:
        return "auto"
    if raw in {"local", "offline", "heuristic"}:
        return "local"
    if raw in {"claude", "anthropic", "live", "required"}:
        return "claude"
    raise ValueError(f"{_MANAGER_REASONER_ENV} must be one of: auto, local, claude")


def _use_local_reasoner() -> bool:
    mode = _manager_reasoner_mode()
    if _env_flag_enabled("NO_SPEND"):
        return True
    if mode == "local":
        return True
    if mode == "claude":
        return False
    return not bool(os.getenv("ANTHROPIC_API_KEY"))


def _env_flag_enabled(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _local_task_reasoning(prompt: str, budget: float, has_data: bool) -> TaskReasoning:
    """Deterministic fallback planner for no-live Manager runs."""
    task_type = _infer_local_task_type(prompt)
    data_format = (
        "jsonl with messages or input/output fields"
        if has_data
        else "generated jsonl with messages or input/output fields"
    )
    hyperparameters = {
        "learning_rate": DEFAULT_SFT_LEARNING_RATE,
        "batch_size": DEFAULT_SFT_BATCH_SIZE,
        "epochs": DEFAULT_SFT_NUM_EPOCHS,
        "num_epochs": DEFAULT_SFT_NUM_EPOCHS,
        "max_seq_len": DEFAULT_SFT_MAX_SEQ_LENGTH,
        "max_seq_length": DEFAULT_SFT_MAX_SEQ_LENGTH,
        "lora_rank": DEFAULT_SFT_LORA_RANK,
        "lora_alpha": DEFAULT_SFT_LORA_ALPHA,
    }
    explicit_max_steps = _explicit_max_steps_from_prompt(prompt)
    if explicit_max_steps is not None:
        hyperparameters["max_steps"] = explicit_max_steps
    return TaskReasoning(
        task_type=task_type,
        data_format=data_format,
        training_type="SFT",
        suggested_base_model=None,
        hyperparameters=hyperparameters,
        notes=(
            "Local deterministic planner used because live Manager reasoning "
            "was not enabled."
        ),
    )


def _explicit_max_steps_from_prompt(prompt: str) -> int | None:
    """Return a user-requested hard step cap, if the prompt explicitly contains one."""
    text = prompt.lower()
    patterns = (
        r"(?:max[_\s-]?steps|step\s+cap|hard\s+cap)\D{0,24}(\d{1,6})",
        r"(\d{1,6})\s*(?:train(?:ing)?\s*)?steps?\b",
    )
    for pattern in patterns:
        match = re.search(pattern, text)
        if not match:
            continue
        try:
            value = int(match.group(1))
        except (TypeError, ValueError):
            continue
        if value > 0:
            return value
    return None


def _infer_local_task_type(prompt: str) -> str:
    text = prompt.lower()
    if any(term in text for term in ("translate", "translation")):
        return "translation"
    if any(term in text for term in ("summarize", "summarise", "summary")):
        return "summarization"
    if any(term in text for term in ("question answering", "question-answering", "qa")):
        return "question-answering"
    if any(
        term in text
        for term in (
            "classify",
            "classification",
            "sentiment",
            "label",
            "category",
            "categorize",
            "categorise",
            "intent",
        )
    ):
        return "text-classification"
    return "custom"


def _parse_task_reasoning_response(raw_text: str) -> TaskReasoning:
    """Parse and validate the Manager LLM's task-reasoning JSON."""
    try:
        parsed = json.loads(_extract_json_payload(raw_text))
    except json.JSONDecodeError as exc:
        preview = raw_text.strip().replace("\n", " ")[:200]
        raise ValueError(
            f"Manager reasoning response was not valid JSON: {preview!r}"
        ) from exc

    if not isinstance(parsed, dict):
        raise ValueError("Manager reasoning response must be a JSON object.")

    required = {
        "task_type",
        "data_format",
        "training_type",
        "suggested_base_model",
        "hyperparameters",
        "notes",
    }
    missing = sorted(required - parsed.keys())
    if missing:
        raise ValueError(f"Manager reasoning response missing keys: {missing}")
    if not isinstance(parsed["hyperparameters"], dict):
        raise ValueError("Manager reasoning hyperparameters must be a JSON object.")

    return TaskReasoning(
        task_type=str(parsed["task_type"]),
        data_format=str(parsed["data_format"]),
        training_type=str(parsed["training_type"]),
        suggested_base_model=(
            None
            if parsed["suggested_base_model"] is None
            else str(parsed["suggested_base_model"])
        ),
        hyperparameters=dict(parsed["hyperparameters"]),
        notes=str(parsed["notes"]),
    )


def _extract_json_payload(raw_text: str) -> str:
    text = raw_text.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    if fenced:
        return fenced.group(1).strip()
    return text


def _normalize_task_type_hint(task_type_hint: str | None) -> str | None:
    if task_type_hint is None:
        return None
    value = str(task_type_hint).strip().lower()
    return value if value in {"classification", "regression", "fine-tuning"} else None


def _handoff_to_dataset_result(handoff: dict) -> DatasetResult:
    """Converts a DataGen handoff payload into a DatasetResult for the Decision Engine.

    Persists records to outputs/datasets/train_data.jsonl and computes an 80/10/10 split.
    """
    from src.data_generator.curation import curate_handoff_to_dataset_result

    return curate_handoff_to_dataset_result(handoff)


def _ensure_dataset_is_trainable(dataset: DatasetResult) -> None:
    validation = dataset["validation_report"]
    split = dataset["dataset"]
    if validation["passed"] and split["train_size"] > 0:
        return

    issues = "; ".join(validation.get("issues") or [])
    if not issues:
        issues = "no trainable examples were produced"
    raise ValueError(f"DataGen did not produce a trainable dataset: {issues}")


def build_orchestration_config(
    reasoning: TaskReasoning,
    prompt: str,
    budget: float,
    has_data: bool,
    *,
    suggested_hf_datasets: list[str] | None = None,
) -> OrchestrationConfig:
    """Assembles the OrchestrationConfig dict passed to all downstream agents."""
    config = OrchestrationConfig(
        data=has_data,
        prompt=prompt,
        compute_budget=budget,
        training_procedure={
            "task_type": reasoning["task_type"],
            "data_format": reasoning["data_format"],
            "training_type": reasoning["training_type"],
            "base_model": reasoning["suggested_base_model"],
            "hyperparameters": reasoning["hyperparameters"],
            "notes": reasoning["notes"],
        },
    )
    # Inject HF dataset IDs so DataGen's Mode B triggers automatically
    if suggested_hf_datasets:
        config["hf_dataset_ids"] = suggested_hf_datasets  # type: ignore[index]
    return config
