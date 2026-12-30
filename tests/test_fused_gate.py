from __future__ import annotations

import pytest
import torch

import flashjolt.integration.flashjolt_attention as fj_attn
from flashjolt.errors import FusedFallbackError, FusedInvariantError
from flashjolt.generation import check_fused_invariant, check_fused_latch
from flashjolt.integration import CompressedCacheConfig, CompressedKVCache

from test_flashjolt_attention import _fake_model, _rotary_table


def test_reconstruction_requested_never_raises_and_reports_reconstruction():
    path, enabled, reason = check_fused_latch(False, None, "")
    assert (path, enabled, reason) == ("reconstruction", False, None)
    path, enabled, reason = check_fused_latch(False, True, "")
    assert (path, enabled, reason) == ("reconstruction", False, None)


def test_fused_requested_and_latched_reports_fused_no_raise():
    path, enabled, reason = check_fused_latch(True, True, "")
    assert (path, enabled, reason) == ("fused", True, None)


def test_fused_requested_but_not_latched_raises_fused_fallback_error():
    with pytest.raises(FusedFallbackError):
        check_fused_latch(True, False, "triton is not importable in this environment")


def test_fused_requested_but_latch_is_none_raises():
    with pytest.raises(FusedFallbackError):
        check_fused_latch(True, None, "")


def test_fused_fallback_error_message_carries_the_latch_reason():
    with pytest.raises(FusedFallbackError, match="triton is not importable"):
        check_fused_latch(True, False, "triton is not importable in this environment")


def test_fused_fallback_error_has_a_default_message_when_reason_is_empty():
    with pytest.raises(FusedFallbackError):
        check_fused_latch(True, False, "")


def test_real_preflight_refusal_reason_triggers_hard_fail_on_this_cpu_machine():
    if fj_attn.TRITON_AVAILABLE and torch.cuda.is_available():
        pytest.skip("this machine has CUDA+Triton; the no-GPU refusal path is not exercised")
    with pytest.raises(FusedFallbackError):
        check_fused_latch(True, False, "triton is not importable in this environment")


def test_invariant_holds_when_fused_disabled_regardless_of_recon_state():
    check_fused_invariant(False, True)
    check_fused_invariant(False, False)


def test_invariant_holds_when_fused_enabled_and_no_dense_recon():
    check_fused_invariant(True, False)


def test_invariant_violated_raises_fused_invariant_error():
    with pytest.raises(FusedInvariantError):
        check_fused_invariant(True, True)


def test_fused_invariant_error_message_is_informative():
    with pytest.raises(FusedInvariantError, match="persistent dense"):
        check_fused_invariant(True, True)


def test_fused_invariant_error_is_a_distinct_type_from_fused_fallback_error():
    assert FusedInvariantError is not FusedFallbackError
    assert not issubclass(FusedInvariantError, FusedFallbackError)
    assert not issubclass(FusedFallbackError, FusedInvariantError)
    assert issubclass(FusedInvariantError, RuntimeError)
    assert issubclass(FusedFallbackError, RuntimeError)


def test_fused_fallback_error_not_raised_by_invariant_check():
    with pytest.raises(FusedInvariantError):
        try:
            check_fused_invariant(True, True)
        except FusedFallbackError:
            pytest.fail("FusedInvariantError must not be catchable as FusedFallbackError")


def _prefill_then_first_decode_step(model, attn_modules, cache, n_layers, hidden_size, head_dim, T=6):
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
    if fj_attn.TRITON_AVAILABLE and torch.cuda.is_available():
        pytest.skip("this machine has CUDA+Triton; fused='require' would actually latch")

    n_layers, n_kv, n_q, head_dim, hidden_size = 2, 2, 2, 32, 16
    model, attn_modules = _fake_model(n_layers, hidden_size, n_q, n_kv, head_dim)
    cfg = CompressedCacheConfig(target_compression_ratio=2.0, fused="require")
    cache = CompressedKVCache(cfg, model=model)
    try:
        with pytest.raises(FusedFallbackError):
            _prefill_then_first_decode_step(model, attn_modules, cache, n_layers, hidden_size, head_dim)
    finally:
        cache.detach()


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
    n_layers, n_kv, n_q, head_dim, hidden_size = 1, 2, 2, 8, 16
    model, _attn_modules = _fake_model(n_layers, hidden_size, n_q, n_kv, head_dim)
    cfg = CompressedCacheConfig(target_compression_ratio=2.0, fused="require")
    cache = CompressedKVCache(cfg, model=model, attach=True)
    try:
        assert cache.config.fused == "require"
    finally:
        cache.detach()


def test_fused_auto_and_off_with_no_model_do_not_raise_at_init():
    CompressedKVCache(CompressedCacheConfig(target_compression_ratio=2.0, fused="off"), model=None, attach=False)
    CompressedKVCache(CompressedCacheConfig(target_compression_ratio=2.0, fused="auto"), model=None, attach=False)


def test_fused_auto_silently_latches_dense_with_nonempty_reason_on_cpu_only_environment():
    if fj_attn.TRITON_AVAILABLE and torch.cuda.is_available():
        pytest.skip("this machine has CUDA+Triton; fused='auto' would actually latch")

    n_layers, n_kv, n_q, head_dim, hidden_size = 2, 2, 2, 32, 16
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
