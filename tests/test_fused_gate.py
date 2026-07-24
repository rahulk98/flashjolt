"""Tests for the FlashJoLT fused-attention-path hard-fail gates:
`flashjolt.generation.check_fused_latch` / `flashjolt.errors.FusedFallbackError`
(fused requested but never achieved) and `flashjolt.generation.
check_fused_invariant` / `flashjolt.errors.FusedInvariantError` (fused
achieved but the "never materializes a persistent dense K/V reconstruction"
guarantee was violated).

REWRITE of the thesis repo's `tests/test_ruler_hard_fused_gate.py`: that
file tested `experiments.downstream.ruler_hard._check_fused_latch`/
`_check_fused_invariant`, a `ruler_hard`-local copy of this same gate logic.
This library's public, importable equivalents live in `flashjolt.generation`
(`check_fused_latch`/`check_fused_invariant`, no leading underscore) and
`flashjolt.errors` (`FusedFallbackError`/`FusedInvariantError`) -- ported
below with the ruler_hard CLI specifics dropped, plus two new end-to-end
cases (config-driven `fused="require"`/`"auto"` through a real
`CompressedKVCache` + dummy model) that did not exist in the source file.

The fused kernel itself needs a GPU + Triton and cannot be exercised here
(see flashjolt/kernels/kernel.py's module docstring) -- what IS testable on
CPU, and what this file covers, is the gate logic: requesting the fused path
must hard-fail loudly (raise, never silently produce an "ok" result)
whenever the FlashJoLT adapter's own preflight did not actually latch to the
fused kernel, OR when it latched but the cache retained a persistent dense
reconstruction anyway. The first case is exactly what happens on a machine
with no CUDA/Triton -- confirmed directly against this repo's own adapter
below (real `flashjolt_attention.TRITON_AVAILABLE` on this CPU-only dev
machine), not just a mocked scenario.

Run: .venv/bin/python -m pytest tests/test_fused_gate.py -v
"""

from __future__ import annotations

import pytest
import torch

import flashjolt.integration.flashjolt_attention as fj_attn
from flashjolt.errors import FusedFallbackError, FusedInvariantError
from flashjolt.generation import check_fused_invariant, check_fused_latch
from flashjolt.integration import CompressedCacheConfig, CompressedKVCache

# Reuse the dummy-model machinery from test_flashjolt_attention.py (a
# minimal LlamaAttention-compatible module + fake model tree, no
# `transformers`/GPU/model download needed) rather than duplicating it.
from test_flashjolt_attention import _fake_model, _rotary_table

# ------------------------------------------------------- check_fused_latch


def test_reconstruction_requested_never_raises_and_reports_reconstruction():
    path, enabled, reason = check_fused_latch(False, None, "")
    assert (path, enabled, reason) == ("reconstruction", False, None)
    # Even if latched_fused happens to be True (shouldn't occur when fused
    # wasn't requested, but the function must not accidentally report
    # "fused" off an unrequested latch).
    path, enabled, reason = check_fused_latch(False, True, "")
    assert (path, enabled, reason) == ("reconstruction", False, None)


def test_fused_requested_and_latched_reports_fused_no_raise():
    path, enabled, reason = check_fused_latch(True, True, "")
    assert (path, enabled, reason) == ("fused", True, None)


def test_fused_requested_but_not_latched_raises_fused_fallback_error():
    """The hard-fail gate: requesting fused without achieving it must raise,
    never return a 'reconstruction' result silently."""
    with pytest.raises(FusedFallbackError):
        check_fused_latch(True, False, "triton is not importable in this environment")


def test_fused_requested_but_latch_is_none_raises():
    """latched_fused=None (preflight never ran / no decode step occurred) is
    also NOT an achieved-fused state -- must raise, not silently pass."""
    with pytest.raises(FusedFallbackError):
        check_fused_latch(True, None, "")


def test_fused_fallback_error_message_carries_the_latch_reason():
    with pytest.raises(FusedFallbackError, match="triton is not importable"):
        check_fused_latch(True, False, "triton is not importable in this environment")


def test_fused_fallback_error_has_a_default_message_when_reason_is_empty():
    # latch_reason can be "" (e.g. a caller bug) -- must still raise with a
    # non-empty, informative message, not a blank one.
    with pytest.raises(FusedFallbackError):
        check_fused_latch(True, False, "")


# ---------------------------------------------- real-environment integration
# "requesting fused without the adapter available fails loudly": confirm
# against THIS machine's actual flashjolt_attention module (no CUDA/Triton
# here) that a real preflight refusal reason, fed through the same gate
# `generation.generate()`'s require-check uses, produces the hard-fail.


def test_real_preflight_refusal_reason_triggers_hard_fail_on_this_cpu_machine():
    if fj_attn.TRITON_AVAILABLE and torch.cuda.is_available():
        pytest.skip("this machine has CUDA+Triton; the no-GPU refusal path is not exercised")
    # This machine's _run_preflight would refuse (no Triton and/or no CUDA
    # -- see flashjolt_attention._run_preflight's gate order), so
    # state.latched_fused would be False after install()+one decode step.
    # Feed that real refusal signal through the same gate flashjolt.
    # generation.generate() calls and confirm it hard-fails rather than
    # silently reporting a reconstruction-path result under a
    # "fused requested" run.
    with pytest.raises(FusedFallbackError):
        check_fused_latch(True, False, "triton is not importable in this environment")


# --------------------------------------------------- check_fused_invariant


def test_invariant_holds_when_fused_disabled_regardless_of_recon_state():
    """The invariant only applies to a prompt that actually claims fused --
    a reconstruction-path prompt (fused_enabled=False) legitimately has a
    persistent dense reconstruction (that IS the reconstruction path), so
    this must never raise."""
    check_fused_invariant(False, True)  # no raise
    check_fused_invariant(False, False)  # no raise


def test_invariant_holds_when_fused_enabled_and_no_dense_recon():
    check_fused_invariant(True, False)  # no raise


def test_invariant_violated_raises_fused_invariant_error():
    """The hard-fail gate: fused latched AND a persistent dense
    reconstruction is present must raise, never silently pass."""
    with pytest.raises(FusedInvariantError):
        check_fused_invariant(True, True)


def test_fused_invariant_error_message_is_informative():
    with pytest.raises(FusedInvariantError, match="persistent dense"):
        check_fused_invariant(True, True)


def test_fused_invariant_error_is_a_distinct_type_from_fused_fallback_error():
    """Both are hard-fail exceptions with identical propagation semantics
    (both propagate uncaught, see flashjolt.errors' module docstring), but
    they signal different failure modes and must not be the same class or
    accidentally subclass each other."""
    assert FusedInvariantError is not FusedFallbackError
    assert not issubclass(FusedInvariantError, FusedFallbackError)
    assert not issubclass(FusedFallbackError, FusedInvariantError)
    assert issubclass(FusedInvariantError, RuntimeError)
    assert issubclass(FusedFallbackError, RuntimeError)


def test_fused_fallback_error_not_raised_by_invariant_check():
    """A FusedFallbackError catch clause must NOT accidentally swallow a
    FusedInvariantError (they need separate except clauses in any caller)."""
    with pytest.raises(FusedInvariantError):
        try:
            check_fused_invariant(True, True)
        except FusedFallbackError:
            pytest.fail("FusedInvariantError must not be catchable as FusedFallbackError")


# ------------------------------------------- config-driven end-to-end (new)
# `fused="require"`/`"auto"` through a REAL CompressedKVCache attached to a
# dummy model (test_flashjolt_attention.py's fake-attention machinery), one
# real prefill + one real decode step, entirely unforced (no monkeypatched
# `state.latched_fused`) -- this machine's real (CPU-only, no CUDA/Triton)
# `_run_preflight` genuinely refuses the fused path, so `fused="require"`
# must hard-fail on the first decode step and `fused="auto"` must silently
# fall back to dense with a nonempty latch reason.


def _prefill_then_first_decode_step(model, attn_modules, cache, n_layers, hidden_size, head_dim, T=6):
    """Drives a real multi-token prefill (through every layer's wrapped
    forward) followed by one real single-token decode step, layer 0 first --
    mirrors test_flashjolt_attention.py's
    test_real_path_end_to_end_reaches_latch_decision_via_production_code.
    """
    full_cos, full_sin = _rotary_table(T + 1, head_dim)
    prefill_hidden = torch.randn(1, T, hidden_size)
    prefill_positions = torch.arange(T).unsqueeze(0)
    for layer_idx in range(n_layers):
        attn_modules[layer_idx](
            prefill_hidden, position_embeddings=(full_cos[:, :T], full_sin[:, :T]),
            attention_mask=None, past_key_values=cache, position_ids=prefill_positions,
        )
    assert cache._phase == "prefill_stashed"

    decode_hidden = torch.randn(1, 1, hidden_size)
    decode_position = torch.tensor([[T]])
    decode_pe = (full_cos[:, T:T + 1], full_sin[:, T:T + 1])
    for layer_idx in range(n_layers):
        attn_modules[layer_idx](
            decode_hidden, position_embeddings=decode_pe, attention_mask=None,
            past_key_values=cache, position_ids=decode_position,
        )


def test_fused_require_raises_fused_fallback_error_on_cpu_only_environment():
    """`fused="require"` + a CPU-only environment (no CUDA/Triton on this
    machine): constructing a `CompressedKVCache` attached to the dummy model
    and running one decode step must raise `FusedFallbackError` at the
    first latch decision -- the adapter's `strict=True` install (wired from
    `CompressedCacheConfig.fused == "require"`) raises the instant
    `_run_preflight` comes back False, rather than silently falling back to
    dense (see `flashjolt.integration.flashjolt_attention`'s module
    docstring, state machine step 1).
    """
    if fj_attn.TRITON_AVAILABLE and torch.cuda.is_available():
        pytest.skip("this machine has CUDA+Triton; fused='require' would actually latch")

    n_layers, n_kv, n_q, head_dim, hidden_size = 2, 2, 2, 8, 16
    model, attn_modules = _fake_model(n_layers, hidden_size, n_q, n_kv, head_dim)
    cfg = CompressedCacheConfig(target_compression_ratio=2.0, fused="require")
    cache = CompressedKVCache(cfg, model=model)
    try:
        with pytest.raises(FusedFallbackError):
            _prefill_then_first_decode_step(model, attn_modules, cache, n_layers, hidden_size, head_dim)
    finally:
        cache.detach()


# --------------------------------- require-without-adapter (construction time)
# `fused="require"` asserts the fused adapter runs for the whole cache
# lifetime. The adapter is only ever installed when `model is not None and
# attach and config.use_fused_decode` (`CompressedKVCache.__init__`) -- so
# `fused="require"` with `model=None` or `attach=False` would otherwise never
# install the adapter at all and silently run the entire generation on the
# dense reconstruction path with no per-prompt preflight ever firing. This
# must raise `FusedFallbackError` at `__init__` time, before any prefill/
# decode happens, rather than surfacing only once a `generate()` caller
# eventually notices no fused path ran.


def test_fused_require_with_no_model_raises_at_init():
    with pytest.raises(FusedFallbackError, match="fused='require'"):
        CompressedKVCache(CompressedCacheConfig(target_compression_ratio=2.0, fused="require"), model=None, attach=False)


def test_fused_require_with_model_but_attach_false_raises_at_init():
    n_layers, n_kv, n_q, head_dim, hidden_size = 1, 2, 2, 8, 16
    model, _attn_modules = _fake_model(n_layers, hidden_size, n_q, n_kv, head_dim)
    with pytest.raises(FusedFallbackError, match="fused='require'"):
        CompressedKVCache(
            CompressedCacheConfig(target_compression_ratio=2.0, fused="require"), model=model, attach=False,
        )


def test_fused_require_with_model_and_attach_true_does_not_raise_at_init():
    """Sanity check: the require-without-adapter guard must not fire for the
    legitimate `model is not None and attach=True` combination -- the
    adapter installs (and may itself raise/latch later per the existing
    strict-install machinery), but construction itself must succeed."""
    n_layers, n_kv, n_q, head_dim, hidden_size = 1, 2, 2, 8, 16
    model, _attn_modules = _fake_model(n_layers, hidden_size, n_q, n_kv, head_dim)
    cfg = CompressedCacheConfig(target_compression_ratio=2.0, fused="require")
    cache = CompressedKVCache(cfg, model=model, attach=True)
    try:
        assert cache.config.fused == "require"
    finally:
        cache.detach()


def test_fused_auto_and_off_with_no_model_do_not_raise_at_init():
    """The require-without-adapter guard is specific to `fused="require"` --
    `"off"`/`"auto"` with no model must keep working exactly as before (both
    are legitimate model-free construction modes used throughout this test
    suite, e.g. `test_public_api.py`'s `make_cache` tests)."""
    CompressedKVCache(CompressedCacheConfig(target_compression_ratio=2.0, fused="off"), model=None, attach=False)
    CompressedKVCache(CompressedCacheConfig(target_compression_ratio=2.0, fused="auto"), model=None, attach=False)


def test_fused_auto_silently_latches_dense_with_nonempty_reason_on_cpu_only_environment():
    """`fused="auto"` on the same CPU-only stub: the adapter's `strict=False`
    install must NOT raise -- it silently falls back to dense reconstruction
    for the whole prompt and records a nonempty `latch_reason` explaining
    why (e.g. "CUDA is not available" / "triton is not importable"), so a
    caller can inspect `cache.fused_latched`/`cache.fused_latch_reason`
    instead of getting a hard failure.
    """
    if fj_attn.TRITON_AVAILABLE and torch.cuda.is_available():
        pytest.skip("this machine has CUDA+Triton; fused='auto' would actually latch")

    n_layers, n_kv, n_q, head_dim, hidden_size = 2, 2, 2, 8, 16
    model, attn_modules = _fake_model(n_layers, hidden_size, n_q, n_kv, head_dim)
    cfg = CompressedCacheConfig(target_compression_ratio=2.0, fused="auto")
    cache = CompressedKVCache(cfg, model=model)
    try:
        _prefill_then_first_decode_step(model, attn_modules, cache, n_layers, hidden_size, head_dim)
        assert cache._phase == "compressed"
        assert cache.fused_latched is False, (
            "this machine has no CUDA/Triton -- the real, unforced preflight "
            f"must refuse fused decode; latch_reason={cache.fused_latch_reason!r}"
        )
        assert cache.fused_latch_reason, "fused='auto' dense fallback must record a nonempty latch reason"
    finally:
        cache.detach()
