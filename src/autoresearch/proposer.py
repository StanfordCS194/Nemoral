"""
Proposal strategies for the PROPOSE phase of the AutoResearch Loop.

Two concrete strategies are provided:

  RandomSearchProposalStrategy
    Samples one tunable parameter uniformly (or log-uniformly) within its
    safe range, independent of history. Useful early in the search when
    there is little prior information.

  LocalPerturbationProposalStrategy
    Applies a small ±perturbation around the current best config. Biases
    away from parameters that recently caused REVERTED entries, so the loop
    spends less time re-testing known-bad directions.

Both strategies are pure algorithmic — no Claude API calls — so they are
cheap, fast, and deterministic given a seed. The LangGraph propose_node
uses Claude (propose_hypothesis in autoresearch.py) for richer reasoning;
these strategies are used by the CLI scaffold (AutoResearchLoop in loop.py)
and can also be composed with the Claude path.
"""

from __future__ import annotations

import abc
import json
import math
import random
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from src.autoresearch.config import BOUNDS, TrainingConfig
from src.tinker_api.sft_runner import SUPPORTED_TINKER_TUNABLES
from src.types import IterationRecord


COARSE_TINKER_PROPOSAL_GRID: dict[str, tuple[Any, ...]] = {
    "learning_rate": (5e-5, 1e-4, 2e-4, 3e-4),
    "batch_size": (64, 128, 256, 512),
    "max_seq_length": (4096, 8192, 16384, 32768),
    "lora_rank": (16, 32, 64),
    "num_epochs": (1, 2, 3),
}
TINKER_PLAYBOOK_MAX_CANDIDATES = 3


class ProposalValidationError(ValueError):
    """Raised when an AutoResearch candidate violates live Tinker proposal rules."""


def _coerce_grid_value(param: str, value: Any) -> Any:
    if param == "learning_rate":
        try:
            return float(value)
        except (TypeError, ValueError) as exc:
            raise ProposalValidationError(
                f"learning_rate={value!r} is not a valid float"
            ) from exc
    if param in {"batch_size", "max_seq_length", "lora_rank", "num_epochs"}:
        try:
            parsed = int(value)
        except (TypeError, ValueError) as exc:
            raise ProposalValidationError(f"{param}={value!r} is not a valid integer") from exc
        if isinstance(value, float) and not value.is_integer():
            raise ProposalValidationError(f"{param}={value!r} must be an integer grid value")
        return parsed
    return value


def _grid_contains(param: str, value: Any) -> bool:
    if param == "learning_rate":
        return any(math.isclose(float(value), float(candidate), rel_tol=0.0, abs_tol=1e-12)
                   for candidate in COARSE_TINKER_PROPOSAL_GRID[param])
    return value in COARSE_TINKER_PROPOSAL_GRID[param]


def validate_tinker_proposal_patch(
    patch: Mapping[str, Any],
    current_config: Mapping[str, Any],
    *,
    final_refinement: bool = False,
) -> dict[str, Any]:
    """
    Validate and normalize one Tinker AutoResearch candidate patch.

    This is intentionally stricter than TrainingConfig bounds: live Tinker
    candidates must use coarse, auditable grid values instead of tiny nudges.
    """
    if not patch:
        raise ProposalValidationError("Tinker AutoResearch proposal patch is empty")
    if len(patch) != 1:
        raise ProposalValidationError(
            "Tinker AutoResearch currently launches one hyperparameter change per candidate"
        )

    param, raw_value = next(iter(patch.items()))
    if param not in COARSE_TINKER_PROPOSAL_GRID:
        raise ProposalValidationError(
            f"{param!r} is not allowed for live Tinker AutoResearch proposals. "
            f"Allowed grid keys: {sorted(COARSE_TINKER_PROPOSAL_GRID)}"
        )
    if param not in SUPPORTED_TINKER_TUNABLES:
        raise ProposalValidationError(f"{param!r} is not supported by Tinker SFT")

    value = _coerce_grid_value(param, raw_value)
    if not _grid_contains(param, value):
        raise ProposalValidationError(
            f"{param}={value!r} is outside the coarse live Tinker grid "
            f"{list(COARSE_TINKER_PROPOSAL_GRID[param])}"
        )

    old_value = current_config.get(param)
    if old_value is not None:
        old_value = _coerce_grid_value(param, old_value)
        if param == "learning_rate":
            if math.isclose(float(value), float(old_value), rel_tol=0.0, abs_tol=1e-12):
                raise ProposalValidationError("learning_rate proposal does not change the config")
            if not final_refinement and float(old_value) > 0:
                ratio = float(value) / float(old_value)
                if ratio > 0.5 and ratio < 2.0:
                    raise ProposalValidationError(
                        "learning_rate changes must be at least 2x or 0.5x "
                        "outside final-refinement mode"
                    )
        elif value == old_value:
            raise ProposalValidationError(f"{param} proposal does not change the config")

    return {param: value}


def validate_tinker_candidate_round(
    candidates: Sequence[Mapping[str, Any]],
    current_config: Mapping[str, Any],
    *,
    estimated_round_cost_usd: float | None = None,
    remaining_budget_usd: float | None = None,
    dry_run_override: bool = False,
) -> list[dict[str, Any]]:
    """Validate structured 1-N candidate output before any Tinker launch is allowed."""
    if not candidates:
        raise ProposalValidationError("AutoResearch round must contain at least one candidate")
    max_candidates = len(candidates) if dry_run_override else TINKER_PLAYBOOK_MAX_CANDIDATES
    if len(candidates) > max_candidates:
        raise ProposalValidationError(
            f"AutoResearch round has {len(candidates)} candidates; "
            f"live Tinker max is {TINKER_PLAYBOOK_MAX_CANDIDATES}"
        )
    if (
        estimated_round_cost_usd is not None
        and remaining_budget_usd is not None
        and float(estimated_round_cost_usd) > float(remaining_budget_usd)
    ):
        raise ProposalValidationError(
            f"estimated round cost ${float(estimated_round_cost_usd):.2f} exceeds "
            f"remaining budget ${float(remaining_budget_usd):.2f}"
        )

    seen_hypotheses: set[str] = set()
    normalized: list[dict[str, Any]] = []
    for idx, candidate in enumerate(candidates, start=1):
        rationale = str(candidate.get("rationale") or candidate.get("hypothesis") or "").strip()
        name = str(candidate.get("name") or f"candidate_{idx}").strip()
        distinct_key = rationale or name
        if distinct_key in seen_hypotheses:
            raise ProposalValidationError("each AutoResearch candidate must have a distinct hypothesis")
        seen_hypotheses.add(distinct_key)
        patch = candidate.get("patch")
        if not isinstance(patch, Mapping):
            raise ProposalValidationError(f"candidate {name!r} is missing a patch object")
        normalized.append({
            "name": name,
            "patch": validate_tinker_proposal_patch(patch, current_config),
            "rationale": rationale,
        })
    return normalized


# ─── PROPOSAL DATACLASS ───────────────────────────────────────────────────────

@dataclass
class Proposal:
    """
    Atomic config-level proposal from a ProposalStrategy.

    hypothesis: natural-language description of the change and its rationale.
    patch:      dict with exactly one key — the parameter being changed.
    target:     what is being patched (always "training_config" for now;
                "training_script" will be used once train.py patching is wired in).
    metadata:   strategy name, seed, and any strategy-specific context for
                diary logging and reproducibility.
    """
    hypothesis: str
    patch: dict[str, Any]
    target: str = "training_config"
    metadata: dict[str, Any] = field(default_factory=dict)


# ─── SEARCH SPACE ─────────────────────────────────────────────────────────────

class SearchSpace:
    """
    Declares which parameters are tunable and how to sample or perturb them.

    Reads directly from BOUNDS in config.py so adding a new hyperparameter
    there automatically makes it available for exploration here.
    """

    # Parameters the proposer should never touch
    NON_TUNABLE: frozenset[str] = frozenset({"model_name"})

    @classmethod
    def tunable_params(cls, backend: str | None = None) -> list[str]:
        params = [k for k in BOUNDS if k not in cls.NON_TUNABLE]
        if backend == "tinker_sft":
            return [k for k in params if k in SUPPORTED_TINKER_TUNABLES]
        return params

    @classmethod
    def sample_value(cls, param: str, rng: random.Random) -> Any:
        """Sample a value for param from its full allowed range."""
        spec = BOUNDS[param]
        if "candidates" in spec:
            return rng.choice(spec["candidates"])
        lo, hi = spec["min"], spec["max"]
        if spec.get("scale") == "log":
            val = math.exp(rng.uniform(math.log(lo), math.log(hi)))
        else:
            val = rng.uniform(lo, hi)
        if spec.get("type") == int:
            val = int(round(val))
        return val

    @classmethod
    def sample_value_except(cls, param: str, current: Any, rng: random.Random) -> Any:
        """Sample a valid value that differs from current when the space allows it."""
        spec = BOUNDS[param]
        if "candidates" in spec:
            candidates = [value for value in spec["candidates"] if value != current]
            return rng.choice(candidates or spec["candidates"])

        for _ in range(16):
            val = cls.sample_value(param, rng)
            if val != current:
                return val

        lo = spec.get("min", current)
        hi = spec.get("max", current)
        if spec.get("type") == int:
            current_int = int(current)
            if current_int < hi:
                return current_int + 1
            if current_int > lo:
                return current_int - 1
        if current != lo:
            return lo
        return hi

    @classmethod
    def perturb_value(cls, param: str, current: Any, factor: float, rng: random.Random) -> Any:
        """
        Apply a multiplicative ±factor perturbation around current, clamped to bounds.

        For discrete candidates, moves one step up or down the ordered list.
        If current is None (e.g. lora_rank=None meaning LoRA is disabled),
        falls back to sampling a fresh value from the full range.
        """
        spec = BOUNDS[param]
        if "candidates" in spec:
            candidates = spec["candidates"]
            if current is None:
                return rng.choice(candidates)
            try:
                idx = candidates.index(current)
            except ValueError:
                return cls.sample_value_except(param, current, rng)
            neighbor_indices = [i for i in (idx - 1, idx + 1) if 0 <= i < len(candidates)]
            if not neighbor_indices:
                return current
            new_idx = rng.choice(neighbor_indices)
            return candidates[new_idx]
        # current=None or current=0 with a multiplicative scheme would get stuck;
        # fall back to sampling from the full range in those cases.
        if current is None or current == 0:
            return cls.sample_value_except(param, current, rng)
        lo = spec.get("min", current)
        hi = spec.get("max", current)
        if spec.get("type") == int:
            current_int = int(current)
            direction = rng.choice([-1, 1])
            if current_int <= lo:
                direction = 1
            elif current_int >= hi:
                direction = -1
            max_step = max(1, int(round(abs(current_int) * factor)))
            step = rng.randint(1, max_step) * direction
            val = max(lo, min(hi, current_int + step))
            if val == current_int:
                return cls.sample_value_except(param, current_int, rng)
            return int(val)
        direction = rng.choice([-1.0, 1.0])
        magnitude = rng.uniform(max(factor * 0.1, 1e-12), factor)
        multiplier = 1.0 + direction * magnitude
        val = current * multiplier
        val = max(lo, min(hi, val))
        if val == current:
            return cls.sample_value_except(param, current, rng)
        return val


def _local_perturbation_hypothesis(
    *,
    param: str,
    old_val: Any,
    new_val: Any,
    direction: str,
    factor: float,
) -> str:
    percent = int(factor * 100)
    if param == "learning_rate":
        return (
            f"{direction.capitalize()} learning_rate from {old_val} to {new_val} "
            "to test whether the validation curve benefits from a gentler optimizer step "
            "without changing the rest of the training recipe."
        )
    if param == "batch_size":
        return (
            f"{direction.capitalize()} batch_size from {old_val} to {new_val} "
            "to trade gradient noise against per-step throughput and see whether the best "
            "validation checkpoint arrives sooner."
        )
    if param in {"max_seq_len", "max_seq_length"}:
        return (
            f"{direction.capitalize()} {param} from {old_val} to {new_val} "
            "to test whether the examples need a wider context window or whether shorter "
            "sequences regularize the run."
        )
    if param == "lora_rank":
        return (
            f"{direction.capitalize()} lora_rank from {old_val} to {new_val} "
            "to probe whether adapter capacity is limiting validation quality for this dataset."
        )
    if param in {"epochs", "num_epochs"}:
        return (
            f"{direction.capitalize()} {param} from {old_val} to {new_val} "
            "to check whether another pass over the curated split improves validation score "
            "or starts overfitting."
        )
    return (
        f"{direction.capitalize()} {param} from {old_val} to {new_val} "
        f"(local ±{percent}% perturbation) to refine the current best configuration."
    )


def _history_patch_keys(history: Sequence[IterationRecord]) -> set[str]:
    keys: set[str] = set()
    for entry in history:
        for line in str(entry.get("patch", "")).splitlines():
            if line.startswith("+ "):
                key = line[2:].partition(":")[0].strip()
                if key:
                    keys.add(key)
    return keys


def _playbook_candidate(
    *,
    name: str,
    param: str,
    old_value: Any,
    new_value: Any,
    rationale: str,
) -> dict[str, Any]:
    direction = "increase" if (
        isinstance(old_value, (int, float))
        and isinstance(new_value, (int, float))
        and new_value > old_value
    ) else "decrease"
    return {
        "name": name,
        "patch": {param: new_value},
        "rationale": rationale,
        "hypothesis": f"{direction.capitalize()} {param} from {old_value} to {new_value}: {rationale}",
    }


def tinker_playbook_candidates(
    config: TrainingConfig,
    history: Sequence[IterationRecord] | None = None,
) -> list[dict[str, Any]]:
    """Return coarse, semantically meaningful Tinker SFT candidates in priority order."""
    tried = _history_patch_keys(history or [])
    candidates: list[dict[str, Any]] = []

    current_seq = int(config.max_seq_length)
    if current_seq > 8192 and "max_seq_length" not in tried:
        candidates.append(_playbook_candidate(
            name="shorter_context",
            param="max_seq_length",
            old_value=current_seq,
            new_value=8192,
            rationale=(
                "test whether GSM-style worked answers fit comfortably in a shorter "
                "context window, reducing token spend and validation cadence cost"
            ),
        ))

    current_lr = float(config.learning_rate)
    if not math.isclose(current_lr, 5e-5, rel_tol=0.0, abs_tol=1e-12):
        candidates.append(_playbook_candidate(
            name="lower_lr",
            param="learning_rate",
            old_value=current_lr,
            new_value=5e-5,
            rationale="test stability on long assistant-target answers with a 0.5x optimizer step",
        ))
    if not math.isclose(current_lr, 2e-4, rel_tol=0.0, abs_tol=1e-12):
        candidates.append(_playbook_candidate(
            name="higher_lr",
            param="learning_rate",
            old_value=current_lr,
            new_value=2e-4,
            rationale="test faster adaptation under the same validation cadence with a 2x optimizer step",
        ))
    if current_lr <= 1e-4 and not math.isclose(current_lr, 3e-4, rel_tol=0.0, abs_tol=1e-12):
        candidates.append(_playbook_candidate(
            name="aggressive_lr",
            param="learning_rate",
            old_value=current_lr,
            new_value=3e-4,
            rationale="probe the upper learning-rate bucket only when the baseline is conservative",
        ))

    current_rank = config.lora_rank
    if current_rank is not None and int(current_rank) < 64 and "lora_rank" not in tried:
        candidates.append(_playbook_candidate(
            name="higher_rank",
            param="lora_rank",
            old_value=int(current_rank),
            new_value=64,
            rationale="test whether adapter capacity limits validation CE/token on worked-solution targets",
        ))

    current_epochs = int(config.num_epochs)
    if current_epochs == 1 and "num_epochs" not in tried:
        candidates.append(_playbook_candidate(
            name="second_epoch",
            param="num_epochs",
            old_value=current_epochs,
            new_value=2,
            rationale="test whether a second pass improves validation before overfitting",
        ))

    current_batch = int(config.batch_size)
    if current_batch not in {128, 512} and "batch_size" not in tried:
        target_batch = 128 if current_batch >= 256 else 256
        candidates.append(_playbook_candidate(
            name="round_batch",
            param="batch_size",
            old_value=current_batch,
            new_value=target_batch,
            rationale=(
                "test a round batch-size bucket while keeping validation cadence "
                "and token-ledger cost easy to reason about"
            ),
        ))

    valid: list[dict[str, Any]] = []
    current = config.to_dict()
    for candidate in candidates:
        try:
            normalized_patch = validate_tinker_proposal_patch(candidate["patch"], current)
        except ProposalValidationError:
            continue
        valid.append({**candidate, "patch": normalized_patch})
    return valid


# ─── ABSTRACT BASE ────────────────────────────────────────────────────────────

class ProposalStrategy(abc.ABC):
    """
    Abstract base for all proposal strategies.

    Each concrete strategy must implement propose(), which takes the current
    best TrainingConfig and the recent diary history and returns an atomic
    Proposal changing exactly one hyperparameter.
    """

    @abc.abstractmethod
    def propose(
        self,
        config: TrainingConfig,
        history: list[IterationRecord],
    ) -> Proposal:
        ...


# ─── RANDOM SEARCH ────────────────────────────────────────────────────────────

class RandomSearchProposalStrategy(ProposalStrategy):
    """
    Samples one tunable parameter uniformly (or log-uniformly) within its
    allowed range, independent of history.

    Best for early exploration when there is little prior signal. The seed
    stored in Proposal.metadata makes any iteration reproducible.
    """

    def __init__(self, seed: int | None = None, backend: str | None = None) -> None:
        # _next_seed advances on each call so a fixed initial seed still
        # produces a distinct proposal every iteration.
        self._next_seed = seed
        self._initial_seed = seed
        self._backend = backend

    def propose(self, config: TrainingConfig, history: list[IterationRecord]) -> Proposal:
        if self._next_seed is not None:
            seed = self._next_seed
            self._next_seed = (self._next_seed + 1) % (2**32)
        else:
            seed = random.randint(0, 2**32 - 1)
        rng = random.Random(seed)
        param = rng.choice(SearchSpace.tunable_params(self._backend))
        old_val = getattr(config, param, None)
        new_val = SearchSpace.sample_value_except(param, old_val, rng)
        hypothesis = (
            f"Change {param} from {old_val} to {new_val} via random search "
            f"to explore a different region of the hyperparameter space."
        )
        return Proposal(
            hypothesis=hypothesis,
            patch={param: new_val},
            metadata={"strategy": "random_search", "seed": seed, "param": param},
        )


class TinkerPlaybookProposalStrategy(ProposalStrategy):
    """Deterministic coarse-grid proposal strategy for expensive Tinker SFT runs."""

    def __init__(self, seed: int | None = None) -> None:
        self._next_seed = seed

    def propose(self, config: TrainingConfig, history: list[IterationRecord]) -> Proposal:
        if self._next_seed is not None:
            seed = self._next_seed
            self._next_seed = (self._next_seed + 1) % (2**32)
        else:
            seed = random.randint(0, 2**32 - 1)

        candidates = tinker_playbook_candidates(config, history)
        if not candidates:
            raise ProposalValidationError(
                "No valid coarse-grid Tinker proposal remains for the current config"
            )
        selected = candidates[seed % len(candidates)]
        normalized_round = validate_tinker_candidate_round(
            [selected],
            config.to_dict(),
            estimated_round_cost_usd=0.0,
            remaining_budget_usd=None,
        )
        selected = {**selected, "patch": normalized_round[0]["patch"]}
        param = next(iter(selected["patch"]))

        return Proposal(
            hypothesis=str(selected["hypothesis"]),
            patch=dict(selected["patch"]),
            metadata={
                "strategy": "tinker_playbook",
                "provenance": "local_playbook",
                "seed": seed,
                "param": param,
                "round_goal": "evaluate one high-information Tinker SFT candidate",
                "candidate_grid": COARSE_TINKER_PROPOSAL_GRID,
                "candidate_count": 1,
                "candidate_count_reason": "single-candidate compatibility mode",
                "candidate": {
                    "name": selected["name"],
                    "patch": selected["patch"],
                    "rationale": selected["rationale"],
                },
                "available_candidate_count": len(candidates),
            },
        )


# ─── LOCAL PERTURBATION ───────────────────────────────────────────────────────

class LocalPerturbationProposalStrategy(ProposalStrategy):
    """
    Applies a small ±perturbation around the current best config.

    Uses recent diary history to bias the choice of parameter: parameters
    that recently caused REVERTED entries are deprioritised, so the strategy
    naturally avoids re-testing known-bad directions.

    perturbation_factor: relative magnitude of the perturbation, e.g.
        0.2 means ±20% of the current value.
    history_window: how many recent diary entries to consider for bias.
    """

    def __init__(
        self,
        perturbation_factor: float = 0.2,
        seed: int | None = None,
        history_window: int = 5,
        backend: str | None = None,
    ) -> None:
        self._factor = perturbation_factor
        self._next_seed = seed
        self._window = history_window
        self._backend = backend

    def propose(self, config: TrainingConfig, history: list[IterationRecord]) -> Proposal:
        if self._backend == "tinker_sft":
            if self._next_seed is not None:
                seed = self._next_seed
                self._next_seed = (self._next_seed + 1) % (2**32)
            else:
                seed = random.randint(0, 2**32 - 1)
            return TinkerPlaybookProposalStrategy(seed=seed).propose(config, history)

        if self._next_seed is not None:
            seed = self._next_seed
            self._next_seed = (self._next_seed + 1) % (2**32)
        else:
            seed = random.randint(0, 2**32 - 1)
        rng = random.Random(seed)
        candidates = SearchSpace.tunable_params(self._backend)

        # Collect params that appeared in recently REVERTED patches.
        # The diary "patch" field is a diff string (format_patch_as_diff output),
        # not JSON — extract changed keys by parsing "+ key: value" lines.
        regressed: set[str] = set()
        for entry in history[-self._window:]:
            if entry.get("decision") == "REVERTED":
                for line in entry.get("patch", "").splitlines():
                    if line.startswith("+ "):
                        key = line[2:].partition(":")[0].strip()
                        if key:
                            regressed.add(key)

        preferred = [p for p in candidates if p not in regressed] or candidates
        param = rng.choice(preferred)
        old_val = getattr(config, param, None)
        new_val = SearchSpace.perturb_value(param, old_val, self._factor, rng)

        direction = "increase" if (
            isinstance(new_val, (int, float)) and isinstance(old_val, (int, float))
            and new_val > old_val
        ) else "decrease"
        hypothesis = _local_perturbation_hypothesis(
            param=param,
            old_val=old_val,
            new_val=new_val,
            direction=direction,
            factor=self._factor,
        )
        return Proposal(
            hypothesis=hypothesis,
            patch={param: new_val},
            metadata={
                "strategy": "local_perturbation",
                "seed": seed,
                "param": param,
                "factor": self._factor,
                "regressed_params": list(regressed),
            },
        )
