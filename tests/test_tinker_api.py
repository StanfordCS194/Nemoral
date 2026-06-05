"""Tests for Tinker SDK Wrapper (owner: Sid Potti)

All tests mock the `tinker` package so the suite runs without the SDK
installed (CI / dev environments).
"""

import builtins
import sys
import types as builtin_types
from unittest.mock import MagicMock, patch

import pytest


_MISSING = object()


# ---------------------------------------------------------------------------
# Helpers — build a minimal fake tinker package
# ---------------------------------------------------------------------------

def _make_tinker_mock():
    """Returns (tinker_mod, tinker_types_mod) MagicMocks that behave like the real SDK."""
    tinker_mod = MagicMock(name="tinker")
    types_mod = MagicMock(name="tinker.types")

    # Simulate Datum / ModelInput / AdamParams construction
    types_mod.Datum = MagicMock(side_effect=lambda **kw: MagicMock(**kw))
    types_mod.ModelInput.from_ints = MagicMock(
        side_effect=lambda tokens: MagicMock(tokens=tokens)
    )
    types_mod.AdamParams = MagicMock(side_effect=lambda **kw: MagicMock(**kw))
    types_mod.SamplingParams = MagicMock(side_effect=lambda **kw: MagicMock(**kw))

    tinker_mod.types = types_mod
    return tinker_mod, types_mod


def _install_tinker_mock(tinker_mod, types_mod):
    sys.modules["tinker"] = tinker_mod
    sys.modules["tinker.types"] = types_mod


def _remove_tinker_mock():
    sys.modules.pop("tinker", None)
    sys.modules.pop("tinker.types", None)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def fresh_tinker_state(monkeypatch):
    """Each test gets a clean tinker mock and a fresh import of the wrapper module."""
    monkeypatch.delenv("NO_SPEND", raising=False)
    monkeypatch.delenv("TINKER_BACKEND", raising=False)

    parent_package = sys.modules.get("src.tinker_api")
    previous_package_attr = (
        getattr(parent_package, "tinker_api", _MISSING)
        if parent_package is not None
        else _MISSING
    )
    previous_modules = {
        name: sys.modules.get(name, _MISSING)
        for name in ("tinker", "tinker.types", "src.tinker_api.tinker_api")
    }

    tinker_mod, types_mod = _make_tinker_mock()
    _install_tinker_mock(tinker_mod, types_mod)

    # Force re-import so the module picks up the mocked tinker
    sys.modules.pop("src.tinker_api.tinker_api", None)
    if parent_package is not None and hasattr(parent_package, "tinker_api"):
        delattr(parent_package, "tinker_api")

    yield tinker_mod, types_mod

    _remove_tinker_mock()
    sys.modules.pop("src.tinker_api.tinker_api", None)
    for name, module in previous_modules.items():
        if module is _MISSING:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = module
    if parent_package is not None:
        if previous_package_attr is _MISSING:
            if hasattr(parent_package, "tinker_api"):
                delattr(parent_package, "tinker_api")
        else:
            setattr(parent_package, "tinker_api", previous_package_attr)


def _api():
    """Lazily import the module under test (after mocks are installed)."""
    import importlib
    return importlib.import_module("src.tinker_api.tinker_api")


# ---------------------------------------------------------------------------
# create_service_client
# ---------------------------------------------------------------------------

def test_create_service_client_returns_client(fresh_tinker_state):
    tinker_mod, _ = fresh_tinker_state
    api = _api()

    client = api.create_service_client()
    tinker_mod.ServiceClient.assert_called_once()
    assert client is tinker_mod.ServiceClient.return_value


def test_create_service_client_wraps_sdk_error(fresh_tinker_state):
    tinker_mod, _ = fresh_tinker_state
    tinker_mod.ServiceClient.side_effect = RuntimeError("auth failed")
    api = _api()

    with pytest.raises(api.TinkerAPIError, match="auth failed"):
        api.create_service_client()


# ---------------------------------------------------------------------------
# create_lora_training_client
# ---------------------------------------------------------------------------

def test_create_lora_training_client_passes_args(fresh_tinker_state):
    tinker_mod, _ = fresh_tinker_state
    service_client = tinker_mod.ServiceClient.return_value
    api = _api()

    training_client = api.create_lora_training_client(
        service_client, base_model="meta-llama/Llama-3.2-1B", rank=16
    )
    service_client.create_lora_training_client.assert_called_once_with(
        base_model="meta-llama/Llama-3.2-1B", rank=16
    )
    assert training_client is service_client.create_lora_training_client.return_value


# ---------------------------------------------------------------------------
# make_datum
# ---------------------------------------------------------------------------

def test_make_datum_causal_lm_shift(fresh_tinker_state):
    _, types_mod = fresh_tinker_state
    api = _api()

    tokens = [1, 2, 3, 4, 5]
    datum = api.make_datum(tokens)

    # ModelInput should be called with tokens[:-1]
    types_mod.ModelInput.from_ints.assert_called_once_with([1, 2, 3, 4])
    # Datum should receive loss_fn_inputs with target=tokens[1:]
    call_kwargs = types_mod.Datum.call_args.kwargs
    assert call_kwargs["loss_fn_inputs"]["target_tokens"] == [2, 3, 4, 5]
    assert len(call_kwargs["loss_fn_inputs"]["weights"]) == 4


def test_make_datum_explicit_targets(fresh_tinker_state):
    _, types_mod = fresh_tinker_state
    api = _api()

    api.make_datum([10, 20], target_tokens=[20, 30], weights=[0.5, 0.5])
    types_mod.ModelInput.from_ints.assert_called_once_with([10, 20])
    call_kwargs = types_mod.Datum.call_args.kwargs
    assert call_kwargs["loss_fn_inputs"]["target_tokens"] == [20, 30]
    assert call_kwargs["loss_fn_inputs"]["weights"] == [0.5, 0.5]


# ---------------------------------------------------------------------------
# run_training_step
# ---------------------------------------------------------------------------

def _make_training_client(types_mod):
    """Returns a mock training_client whose forward_backward/optim_step chain works."""
    tc = MagicMock()
    fwdbwd_result = MagicMock(loss=0.42)
    tc.forward_backward.return_value.result.return_value = fwdbwd_result
    tc.optim_step.return_value.result.return_value = MagicMock()
    return tc


def _make_batch(types_mod, n_batches=2, tokens_each=10):
    """Returns a list of Datum-like mocks with .model_input.tokens attributes."""
    batch = []
    for _ in range(n_batches):
        datum = MagicMock()
        datum.model_input.tokens = list(range(tokens_each))
        batch.append(datum)
    return batch


def test_run_training_step_calls_sdk_methods(fresh_tinker_state):
    _, types_mod = fresh_tinker_state
    api = _api()
    tc = _make_training_client(types_mod)
    batch = _make_batch(types_mod)

    result = api.run_training_step(tc, batch, learning_rate=1e-4)

    tc.forward_backward.assert_called_once_with(batch, loss_fn="cross_entropy")
    tc.optim_step.assert_called_once()
    assert result["tokens_processed"] == 20   # 2 datums × 10 tokens
    assert result["loss"] == pytest.approx(0.42)


def test_run_training_step_records_tokens_with_job_id(fresh_tinker_state):
    _, types_mod = fresh_tinker_state
    api = _api()
    tc = _make_training_client(types_mod)
    batch = _make_batch(types_mod, n_batches=1, tokens_each=5)

    api.run_training_step(tc, batch, job_id="job-xyz")
    assert api._token_ledger.get("job-xyz", 0) == 5


def test_run_training_step_wraps_sdk_error(fresh_tinker_state):
    _, types_mod = fresh_tinker_state
    api = _api()
    tc = MagicMock()
    tc.forward_backward.side_effect = RuntimeError("gpu oom")

    with pytest.raises(api.TinkerAPIError, match="gpu oom"):
        api.run_training_step(tc, [])


# ---------------------------------------------------------------------------
# Token ledger / cost tracking
# ---------------------------------------------------------------------------

def test_record_tokens_accumulates(fresh_tinker_state):
    api = _api()
    api.record_tokens("job-1", 500_000)
    api.record_tokens("job-1", 500_000)
    assert api._token_ledger["job-1"] == 1_000_000


def test_get_cumulative_spend_zero_for_unknown_job(fresh_tinker_state):
    api = _api()
    assert api.get_cumulative_spend("unknown-job") == 0.0


def test_get_cumulative_spend_one_million_tokens(fresh_tinker_state):
    api = _api()
    api.record_tokens("job-2", 1_000_000, model_id="Qwen/Qwen3.5-9B")
    spend = api.get_cumulative_spend("job-2")
    assert spend == pytest.approx(1.33, rel=1e-4)


def test_get_cumulative_spend_returns_float(fresh_tinker_state):
    api = _api()
    api.record_tokens("job-3", 250_000, model_id="Qwen/Qwen3.5-9B")
    assert isinstance(api.get_cumulative_spend("job-3"), float)


def test_category_specific_token_cost_calculation(fresh_tinker_state):
    api = _api()

    api.record_token_usage(
        "job-priced",
        api.TRAIN_FORWARD_BACKWARD,
        1_000_000,
        model_id="Qwen/Qwen3.5-9B",
    )
    api.record_token_usage(
        "job-priced",
        api.VALIDATION_FORWARD,
        500_000,
        model_id="Qwen/Qwen3.5-9B",
    )
    api.record_token_usage(
        "job-priced",
        api.SAMPLING_PROMPT,
        250_000,
        model_id="Qwen/Qwen3.5-9B",
    )
    api.record_token_usage(
        "job-priced",
        api.SAMPLING_GENERATED,
        100_000,
        model_id="Qwen/Qwen3.5-9B",
    )

    ledger = api.get_cost_ledger_snapshot("job-priced")
    assert ledger["model_id"] == "Qwen/Qwen3.5-9B"
    assert ledger["pricing_source"] == api.PRICING_SOURCE_URL
    assert ledger["token_counts_by_category"] == {
        api.TRAIN_FORWARD_BACKWARD: 1_000_000,
        api.VALIDATION_FORWARD: 500_000,
        api.SAMPLING_PROMPT: 250_000,
        api.SAMPLING_GENERATED: 100_000,
    }
    assert ledger["price_per_million_by_category"] == {
        api.TRAIN_FORWARD_BACKWARD: 1.33,
        api.VALIDATION_FORWARD: 0.44,
        api.SAMPLING_PROMPT: 0.44,
        api.SAMPLING_GENERATED: 1.33,
    }
    assert ledger["cost_by_category"][api.TRAIN_FORWARD_BACKWARD] == pytest.approx(1.33)
    assert ledger["cost_by_category"][api.VALIDATION_FORWARD] == pytest.approx(0.22)
    assert ledger["cost_by_category"][api.SAMPLING_PROMPT] == pytest.approx(0.11)
    assert ledger["cost_by_category"][api.SAMPLING_GENERATED] == pytest.approx(0.133)
    assert ledger["total_live_token_ledger_cost_usd"] == pytest.approx(1.793)


def test_unknown_model_records_cost_unavailable_reason(fresh_tinker_state):
    api = _api()

    api.record_token_usage(
        "job-unknown-model",
        api.TRAIN_FORWARD_BACKWARD,
        1_000_000,
        model_id="unknown/model",
    )

    ledger = api.get_cost_ledger_snapshot("job-unknown-model")
    assert ledger["total_live_token_ledger_cost_usd"] == 0.0
    assert "unknown/model" in ledger["unavailable_reason"]


# ---------------------------------------------------------------------------
# cancel_job / is_cancelled
# ---------------------------------------------------------------------------

def test_cancel_job_sets_signal(fresh_tinker_state):
    api = _api()
    assert not api.is_cancelled("job-a")
    api.cancel_job("job-a")
    assert api.is_cancelled("job-a")


def test_cancel_job_does_not_affect_other_jobs(fresh_tinker_state):
    api = _api()
    api.cancel_job("job-b")
    assert not api.is_cancelled("job-c")


# ---------------------------------------------------------------------------
# run_training_loop
# ---------------------------------------------------------------------------

def test_run_training_loop_runs_all_steps(fresh_tinker_state):
    _, types_mod = fresh_tinker_state
    api = _api()
    tc = _make_training_client(types_mod)
    batches = [_make_batch(types_mod, n_batches=1, tokens_each=4) for _ in range(3)]

    result = api.run_training_loop(tc, batches, job_id="loop-job")
    assert result["steps"] == 3
    assert result["tokens"] == 12
    assert result["cancelled"] is False


def test_run_training_loop_stops_on_cancel(fresh_tinker_state):
    _, types_mod = fresh_tinker_state
    api = _api()
    tc = _make_training_client(types_mod)

    # Cancel after the first step by side-effecting via a counter
    call_count = {"n": 0}
    original_step = api.run_training_step

    def _step_with_cancel(tc_, batch, **kw):
        call_count["n"] += 1
        r = original_step(tc_, batch, **kw)
        if call_count["n"] == 1:
            api.cancel_job("cancel-loop")
        return r

    batches = [_make_batch(types_mod) for _ in range(5)]

    with patch.object(api, "run_training_step", side_effect=_step_with_cancel):
        result = api.run_training_loop(tc, batches, job_id="cancel-loop")

    assert result["steps"] == 1
    assert result["cancelled"] is True


# ---------------------------------------------------------------------------
# save_checkpoint / save_weights
# ---------------------------------------------------------------------------

def test_save_checkpoint_returns_sampling_client(fresh_tinker_state):
    api = _api()
    tc = MagicMock()
    sc = api.save_checkpoint(tc, name="my-ckpt")
    tc.save_weights_and_get_sampling_client.assert_called_once_with(name="my-ckpt")
    assert sc is tc.save_weights_and_get_sampling_client.return_value


def test_save_weights_calls_save_for_sampler(fresh_tinker_state):
    api = _api()
    tc = MagicMock()
    api.save_weights(tc, name="v1")
    tc.save_weights_for_sampler.assert_called_once_with(name="v1")


# ---------------------------------------------------------------------------
# Inference sampling
# ---------------------------------------------------------------------------

def test_sample_passes_requested_cap_as_tinker_max_tokens(fresh_tinker_state):
    _, types_mod = fresh_tinker_state
    api = _api()
    sampling_client = MagicMock()
    sampling_client.sample.return_value = builtin_types.SimpleNamespace(
        sequences=[builtin_types.SimpleNamespace(tokens=[10, 11])]
    )

    outputs = api.sample(
        sampling_client,
        prompt_tokens=[1, 2, 3],
        max_new_tokens=17,
        temperature=0.25,
    )

    assert outputs == [[10, 11]]
    types_mod.SamplingParams.assert_called_once_with(
        max_tokens=17,
        temperature=0.25,
    )
    sampling_client.sample.assert_called_once()


def test_sample_records_prompt_and_generated_token_categories(fresh_tinker_state):
    _, _types_mod = fresh_tinker_state
    api = _api()
    sampling_client = MagicMock()
    sampling_client.sample.return_value = builtin_types.SimpleNamespace(
        sequences=[
            builtin_types.SimpleNamespace(tokens=[10, 11, 12]),
            builtin_types.SimpleNamespace(tokens=[20]),
        ]
    )

    api.sample(
        sampling_client,
        prompt_tokens=[1, 2, 3, 4],
        num_samples=2,
        max_new_tokens=8,
        job_id="sample-job",
        model_id="Qwen/Qwen3.5-9B",
    )

    ledger = api.get_cost_ledger_snapshot("sample-job")
    assert ledger["token_counts_by_category"][api.SAMPLING_PROMPT] == 4
    assert ledger["token_counts_by_category"][api.SAMPLING_GENERATED] == 4
    assert ledger["cost_by_category"][api.SAMPLING_PROMPT] == pytest.approx(
        round(4 / 1_000_000 * 0.44, 6)
    )
    assert ledger["cost_by_category"][api.SAMPLING_GENERATED] == pytest.approx(
        round(4 / 1_000_000 * 1.33, 6)
    )


# ---------------------------------------------------------------------------
# NO_SPEND / dry-run guards
# ---------------------------------------------------------------------------

def _assert_live_tinker_call_blocked(api, call, reason):
    with pytest.raises(api.TinkerAPIError) as excinfo:
        call()
    message = str(excinfo.value)
    assert "live Tinker API calls are disabled" in message
    assert reason in message


@pytest.mark.parametrize(
    ("env_name", "env_value", "reason"),
    [
        ("NO_SPEND", "1", "NO_SPEND=1"),
        ("NO_SPEND", "true", "NO_SPEND=1"),
        ("NO_SPEND", "on", "NO_SPEND=1"),
        ("TINKER_BACKEND", "dry_run", "TINKER_BACKEND=dry_run"),
        ("TINKER_BACKEND", "dry-run", "TINKER_BACKEND=dry_run"),
    ],
)
def test_no_spend_guards_block_sdk_helpers_before_construction_or_use(
    fresh_tinker_state, monkeypatch, env_name, env_value, reason
):
    tinker_mod, types_mod = fresh_tinker_state
    api = _api()
    monkeypatch.setenv(env_name, env_value)

    _assert_live_tinker_call_blocked(api, api.create_service_client, reason)
    tinker_mod.ServiceClient.assert_not_called()

    service_client = MagicMock()
    _assert_live_tinker_call_blocked(
        api,
        lambda: api.create_lora_training_client(
            service_client, base_model="meta-llama/Llama-3.2-1B", rank=16
        ),
        reason,
    )
    service_client.create_lora_training_client.assert_not_called()

    training_client = _make_training_client(types_mod)
    _assert_live_tinker_call_blocked(
        api, lambda: api.get_tokenizer(training_client), reason
    )
    training_client.get_tokenizer.assert_not_called()

    _assert_live_tinker_call_blocked(api, lambda: api.make_datum([1, 2, 3]), reason)
    types_mod.ModelInput.from_ints.assert_not_called()
    types_mod.Datum.assert_not_called()

    batch = _make_batch(types_mod, n_batches=1, tokens_each=3)
    _assert_live_tinker_call_blocked(
        api,
        lambda: api.run_training_step(
            training_client, batch, learning_rate=1e-4, job_id="blocked-job"
        ),
        reason,
    )
    training_client.forward_backward.assert_not_called()
    training_client.optim_step.assert_not_called()
    types_mod.AdamParams.assert_not_called()
    assert "blocked-job" not in api._token_ledger

    _assert_live_tinker_call_blocked(
        api,
        lambda: api.run_training_loop(
            training_client, [batch], learning_rate=1e-4, job_id="blocked-loop"
        ),
        reason,
    )
    training_client.forward_backward.assert_not_called()
    training_client.optim_step.assert_not_called()
    training_client.save_weights_for_sampler.assert_not_called()
    assert "blocked-loop" not in api._token_ledger

    _assert_live_tinker_call_blocked(
        api, lambda: api.save_checkpoint(training_client, name="ckpt"), reason
    )
    training_client.save_weights_and_get_sampling_client.assert_not_called()

    _assert_live_tinker_call_blocked(
        api, lambda: api.save_weights(training_client, name="weights"), reason
    )
    training_client.save_weights_for_sampler.assert_not_called()

    sampling_client = MagicMock()
    _assert_live_tinker_call_blocked(
        api, lambda: api.sample(sampling_client, prompt_tokens=[1, 2, 3]), reason
    )
    sampling_client.sample.assert_not_called()
    types_mod.ModelInput.from_ints.assert_not_called()
    types_mod.SamplingParams.assert_not_called()


@pytest.mark.parametrize(
    ("env_name", "env_value"),
    [
        ("NO_SPEND", "1"),
        ("NO_SPEND", "true"),
        ("TINKER_BACKEND", "dry_run"),
        ("TINKER_BACKEND", "dry-run"),
    ],
)
def test_no_spend_guards_allow_ledger_and_cancel_helpers(
    fresh_tinker_state, monkeypatch, env_name, env_value
):
    api = _api()
    monkeypatch.setenv(env_name, env_value)

    api.record_tokens("guarded-job", 250_000)
    api.record_tokens("guarded-job", 250_000, model_id="Qwen/Qwen3.5-9B")
    assert api.get_cumulative_spend("guarded-job") == pytest.approx(0.665)

    api.cancel_job("guarded-job")
    assert api.is_cancelled("guarded-job")


def test_no_spend_guard_does_not_import_tinker_sdk(monkeypatch):
    _remove_tinker_mock()
    sys.modules.pop("src.tinker_api.tinker_api", None)
    monkeypatch.setenv("NO_SPEND", "1")

    real_import = builtins.__import__

    def fail_tinker_import(name, *args, **kwargs):
        if name == "tinker" or name.startswith("tinker."):
            raise AssertionError("no-spend guard should not import tinker")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fail_tinker_import)

    import importlib

    api = importlib.import_module("src.tinker_api.tinker_api")
    assert api._TINKER_AVAILABLE is None
    _assert_live_tinker_call_blocked(api, api.create_service_client, "NO_SPEND=1")
    assert api._TINKER_AVAILABLE is None


# ---------------------------------------------------------------------------
# TinkerAPIError when tinker not available
# ---------------------------------------------------------------------------

def test_tinker_api_error_when_not_installed(fresh_tinker_state):
    """If tinker import failed, every SDK call should raise TinkerAPIError."""
    # Temporarily hide tinker from the mock state
    sys.modules.pop("tinker", None)
    sys.modules.pop("tinker.types", None)
    sys.modules.pop("src.tinker_api.tinker_api", None)

    # Re-import with _TINKER_AVAILABLE = False
    import importlib
    import unittest.mock as mock

    with mock.patch.dict(sys.modules, {"tinker": None, "tinker.types": None}):
        sys.modules.pop("src.tinker_api.tinker_api", None)
        api = importlib.import_module("src.tinker_api.tinker_api")
        # _TINKER_AVAILABLE should be False because import was None
        # Force the flag for this test
        api._TINKER_AVAILABLE = False

        with pytest.raises(api.TinkerAPIError):
            api.create_service_client()
        with pytest.raises(api.TinkerAPIError):
            api.make_datum([1, 2, 3])
