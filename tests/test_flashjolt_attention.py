"""Tests for FlashJoLT Step 6: the instance-scoped forward adapter
(`flashjolt/integration/flashjolt_attention.py`) that wires the fused
decode kernel into a real attention module's `forward` entry point.

This machine has no CUDA/Triton (see flashjolt/kernels/kernel.py's
module docstring), so every test here that needs to exercise the actual
GLUE code the adapter adds (tensor reshaping HF-layout -> kernel-layout,
exactly-once tail append, query-position validation, factor-handle/slot
routing, the empty-recon-cache invariant) forces `state.latched_fused = True`
directly and lets `kernel.fused_decode_attention`'s own dispatcher fall
through to its CPU backend (`fused_decode_attention_cpu`, itself the SAME
already-validated `reference.attention_on_factors` code path Step 1-5's
test suite exercises exhaustively) -- what is under test here is the NEW
glue, not the numerics, which are validated elsewhere. Tests of the
ENVIRONMENT gate itself (`_run_preflight` correctly refusing fused decode
when Triton/CUDA is unavailable) run unforced, using this machine's real
(CPU-only) environment directly -- no mocking needed for that half.

The real fused Triton kernel end to end against a real local model is gated
behind CUDA + `FLASHJOLT_TEST_MODEL_DIR` and runs on orion.

Run: .venv/bin/python -m pytest tests/test_flashjolt_attention.py -v
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from conftest import local_model_dir
import flashjolt.integration.flashjolt_attention as fj_attn
from flashjolt.kernels import kernel
from flashjolt.integration import CompressedCacheConfig, CompressedKVCache

# `FLASHJOLT_TEST_MODEL_DIR` points directly at a local HF model checkout
# (config.json + *.safetensors) of any supported LLaMA-family model -- see
# tests/conftest.py's `local_model_dir`.
_LOCAL_MODEL_DIR = local_model_dir()

CUDA_AVAILABLE = torch.cuda.is_available()
LOCAL_MODEL_AVAILABLE = _LOCAL_MODEL_DIR is not None


# ------------------------------------------------------------ fake attention
# A minimal LlamaAttention-compatible module: same forward signature (the
# validated transformers==5.5.4 order), same q/k/v/o_proj + head_dim +
# num_key_value_groups + scaling + layer_idx attributes, same eager
# attention math (repeat_kv + matmul + softmax) -- but NOT `transformers`
# itself, so these tests run with no GPU and no model download.
# `apply_rotary_pos_emb` below is a MODULE-LEVEL function (matching HF's
# convention) so `flashjolt_attention.install()`'s
# `importlib.import_module(type(attn).__module__)` resolution finds it here,
# exactly as it would find the real one in modeling_llama.py.


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    b, n_kv, s, d = x.shape
    return x[:, :, None, :, :].expand(b, n_kv, n_rep, s, d).reshape(b, n_kv * n_rep, s, d)


class _FakeAttention(nn.Module):
    """Same forward parameter order as the validated transformers 5.5.4
    `LlamaAttention.forward` (see flashjolt_attention.py's module docstring):
    hidden_states, position_embeddings, attention_mask, past_key_values,
    **kwargs.
    """

    def __init__(self, hidden_size: int, n_q: int, n_kv: int, head_dim: int, layer_idx: int):
        super().__init__()
        self.head_dim = head_dim
        self.num_key_value_groups = n_q // n_kv
        self.scaling = head_dim ** -0.5
        self.layer_idx = layer_idx
        self.q_proj = nn.Linear(hidden_size, n_q * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, n_kv * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, n_kv * head_dim, bias=False)
        self.o_proj = nn.Linear(n_q * head_dim, hidden_size, bias=False)

    def forward(self, hidden_states, position_embeddings=None, attention_mask=None, past_key_values=None, **kwargs):
        bsz, q_len, _ = hidden_states.shape
        hs = (bsz, q_len, -1, self.head_dim)
        q = self.q_proj(hidden_states).view(hs).transpose(1, 2)
        k = self.k_proj(hidden_states).view(hs).transpose(1, 2)
        v = self.v_proj(hidden_states).view(hs).transpose(1, 2)
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        if past_key_values is not None:
            k, v = past_key_values.update(k, v, self.layer_idx)
        n_rep = self.num_key_value_groups
        k_rep, v_rep = _repeat_kv(k, n_rep), _repeat_kv(v, n_rep)
        weights = torch.matmul(q, k_rep.transpose(2, 3)) * self.scaling
        if attention_mask is not None:
            weights = weights + attention_mask
        weights = torch.softmax(weights, dim=-1)
        out = torch.matmul(weights, v_rep).transpose(1, 2).contiguous()
        out = out.reshape(bsz, q_len, -1).contiguous()
        return self.o_proj(out), weights


class _FakeLayer:
    def __init__(self, self_attn):
        self.self_attn = self_attn


class _FakeInnerModel:
    def __init__(self, layers):
        self.layers = layers


class _FakeCausalLM:
    def __init__(self, layers):
        self.model = _FakeInnerModel(layers)


def _fake_model(n_layers, hidden_size, n_q, n_kv, head_dim):
    attn_modules = [_FakeAttention(hidden_size, n_q, n_kv, head_dim, i) for i in range(n_layers)]
    model = _FakeCausalLM([_FakeLayer(a) for a in attn_modules])
    # `.config` is only read by `PreRoPECapture.__init__` (real pre-RoPE/
    # cos-sin hook attach, `CompressedKVCache(model=..., attach=True)`) --
    # existing tests that build the cache via `_build_cache`'s
    # `inject_prefill_layer` shortcut never touch `.config`, so adding it
    # here does not change any existing test's behavior.
    model.config = SimpleNamespace(num_key_value_heads=n_kv, head_dim=head_dim)
    return model, attn_modules


def _rotary_table(max_pos: int, head_dim: int) -> torch.Tensor:
    """Full (1, max_pos, head_dim) cos/sin-stacked table; callers slice a
    step's absolute position out of it. Returns (cos, sin), batch dim 1
    matching HF's rotary embedding module convention.
    """
    pos = torch.arange(max_pos, dtype=torch.float32)
    inv_freq = 1.0 / (10000 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().unsqueeze(0), emb.sin().unsqueeze(0)


def _build_cache(n_layers, n_kv, T, head_dim, ratio=2.0, seed=0):
    cfg = CompressedCacheConfig(target_compression_ratio=ratio)
    cache = CompressedKVCache(cfg, model=None, attach=False)
    g = torch.Generator().manual_seed(seed)
    for i in range(n_layers):
        a = torch.randn(n_kv, T, 4, generator=g)
        b = torch.randn(n_kv, 4, head_dim, generator=g)
        k = (a @ b + 0.05 * torch.randn(n_kv, T, head_dim, generator=g)).unsqueeze(0)
        a2 = torch.randn(n_kv, T, 4, generator=g)
        b2 = torch.randn(n_kv, 4, head_dim, generator=g)
        v = (a2 @ b2 + 0.05 * torch.randn(n_kv, T, head_dim, generator=g)).unsqueeze(0)
        cache.inject_prefill_layer(i, k, v)
    cos, sin = _rotary_table(T, head_dim)
    cache.inject_prefill_cos_sin(cos, sin)
    return cache


# ----------------------------------------------------- signature / mask gates


def test_signature_check_accepts_validated_order():
    def forward(hidden_states, position_embeddings=None, attention_mask=None, past_key_values=None, **kwargs):
        pass

    ok, reason = fj_attn._signature_check(forward)
    assert ok is True and reason == ""


@pytest.mark.parametrize(
    "forward",
    [
        lambda hidden_states, attention_mask=None, position_embeddings=None, past_key_values=None, **kw: None,
        lambda hidden_states, position_embeddings=None, attention_mask=None, past_key_values=None: None,
        lambda x, position_embeddings=None, attention_mask=None, past_key_values=None, **kw: None,
    ],
    ids=["swapped_order", "no_trailing_kwargs", "wrong_first_name"],
)
def test_signature_check_rejects_mismatched_forward(forward):
    ok, reason = fj_attn._signature_check(forward)
    assert ok is False
    assert reason


def test_mask_is_trivial_causal_none_and_all_allowed():
    assert fj_attn._mask_is_trivial_causal(None) is True
    assert fj_attn._mask_is_trivial_causal(torch.zeros(1, 1, 1, 8, dtype=torch.float32)) is True
    assert fj_attn._mask_is_trivial_causal(torch.zeros(1, 1, 1, 8, dtype=torch.bfloat16)) is True


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_mask_is_trivial_causal_rejects_real_masking(dtype):
    mask = torch.zeros(1, 1, 1, 8, dtype=dtype)
    mask[..., -1] = torch.finfo(dtype).min
    assert fj_attn._mask_is_trivial_causal(mask) is False


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_mask_is_trivial_causal_rejects_finite_nonzero_bias(dtype):
    """H2 (first form): a FINITE additive bias (e.g. -100.0, not the
    dtype-min sentinel) still changes attention and must NOT be classified
    trivial. The old check only compared against `finfo(dtype).min / 2`, so
    any finite value (however large in magnitude) passed as "trivial".
    """
    mask = torch.zeros(1, 1, 1, 8, dtype=dtype)
    mask[..., -1] = -100.0
    assert fj_attn._mask_is_trivial_causal(mask) is False


# ----------------------------------------------------------- preflight gate
# Unforced: this machine really has no CUDA/Triton, so `_run_preflight`
# should genuinely refuse fused decode.


def _dummy_state(num_layers=1):
    return fj_attn._RuntimeState(
        cache=None, apply_rotary_pos_emb=apply_rotary_pos_emb,
        signature_ok=True, signature_reason="", num_layers=num_layers,
    )


def test_preflight_rejects_when_triton_unavailable(monkeypatch):
    monkeypatch.setattr(fj_attn, "TRITON_AVAILABLE", False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    state = _dummy_state()
    ok, reason = fj_attn._run_preflight(state, torch.zeros(1, 1, 4), None, {})
    assert ok is False
    assert "triton" in reason.lower()


def test_preflight_rejects_when_cuda_unavailable(monkeypatch):
    monkeypatch.setattr(fj_attn, "TRITON_AVAILABLE", True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    state = _dummy_state()
    ok, reason = fj_attn._run_preflight(state, torch.zeros(1, 1, 4), None, {})
    assert ok is False
    assert "cuda" in reason.lower()


def test_preflight_rejects_pre_ampere_compute_capability(monkeypatch):
    """RTX 2080 Ti (sm_75) empirically threw a hard ptxas RuntimeError
    mid-generation because the old preflight latched fused without a
    compute-capability check (see Docs/flashjolt_kernel_challenges.md,
    2026-07-22 entry). Simulate a CUDA+Triton-available but pre-Ampere
    (sm_75) device and assert `_run_preflight` falls back to dense --
    returns (False, reason), never raises.
    """
    monkeypatch.setattr(fj_attn, "TRITON_AVAILABLE", True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (7, 5))
    state = _dummy_state()
    fake_hidden_states = SimpleNamespace(is_cuda=True, device="cuda:0")
    ok, reason = fj_attn._run_preflight(state, fake_hidden_states, None, {})
    assert ok is False
    assert "compute capability" in reason
    assert "sm_75" in reason


def test_preflight_rejects_signature_mismatch_before_anything_else():
    state = fj_attn._RuntimeState(
        cache=None, apply_rotary_pos_emb=None,
        signature_ok=False, signature_reason="layer 3: bad signature", num_layers=4,
    )
    ok, reason = fj_attn._run_preflight(state, torch.zeros(1, 1, 4), None, {})
    assert ok is False and reason == "layer 3: bad signature"


def test_preflight_rejects_output_attentions_requested(monkeypatch):
    monkeypatch.setattr(fj_attn, "TRITON_AVAILABLE", True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    state = _dummy_state()
    ok, reason = fj_attn._run_preflight(
        state, torch.zeros(1, 1, 4), None, {"output_attentions": True}
    )
    assert ok is False
    assert "output_attentions" in reason


def test_preflight_rejects_nontrivial_mask(monkeypatch):
    monkeypatch.setattr(fj_attn, "TRITON_AVAILABLE", True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (8, 0))
    state = _dummy_state()
    mask = torch.zeros(1, 1, 1, 4)
    mask[..., 0] = torch.finfo(mask.dtype).min
    fake_hidden_states = SimpleNamespace(is_cuda=True, device="cuda:0")
    ok, reason = fj_attn._run_preflight(state, fake_hidden_states, mask, {})
    assert ok is False
    assert "mask" in reason


# -------------------------------------------------- install / restore identity


def test_install_then_uninstall_restores_original_forward_byte_for_byte():
    model, attn_modules = _fake_model(n_layers=2, hidden_size=16, n_q=4, n_kv=4, head_dim=8)
    hidden_states = torch.randn(1, 1, 16)
    cos, sin = _rotary_table(1, 8)

    raw_outputs = [
        a(hidden_states, position_embeddings=(cos, sin), attention_mask=None, past_key_values=None)[0]
        for a in attn_modules
    ]
    for a in attn_modules:
        assert "forward" not in vars(a)

    cfg = CompressedCacheConfig(target_compression_ratio=2.0)
    cache = CompressedKVCache(cfg, model=None, attach=False)
    installation = fj_attn.install(model, cache)
    for a in attn_modules:
        assert "forward" in vars(a)

    installation.uninstall()
    for a in attn_modules:
        assert "forward" not in vars(a)

    restored_outputs = [
        a(hidden_states, position_embeddings=(cos, sin), attention_mask=None, past_key_values=None)[0]
        for a in attn_modules
    ]
    for raw, restored in zip(raw_outputs, restored_outputs):
        assert torch.equal(raw, restored)


def test_install_rejects_empty_layers():
    model = _FakeCausalLM([])
    cache = CompressedKVCache(CompressedCacheConfig(target_compression_ratio=2.0), model=None, attach=False)
    with pytest.raises(ValueError):
        fj_attn.install(model, cache)


# --------------------------------------------- dense fallback (signature guard)


def test_signature_guard_disables_fused_forever_for_this_installation(monkeypatch):
    """A mismatched attention signature must permanently disable fused decode
    for the WHOLE installation (never a per-layer decision) -- `_fused_forward`
    must never be called even once a decode-phase cache exists.
    """

    class _BadAttention(_FakeAttention):
        def forward(self, hidden_states, attention_mask=None, position_embeddings=None, past_key_values=None, **kw):
            # swapped param order relative to the validated signature
            return super().forward(hidden_states, position_embeddings, attention_mask, past_key_values, **kw)

    layers = [_FakeLayer(_BadAttention(16, 4, 4, 8, 0))]
    model = _FakeCausalLM(layers)
    cache = _build_cache(n_layers=1, n_kv=4, T=6, head_dim=8)

    def _boom(*a, **kw):
        raise AssertionError("_fused_forward must never run when the signature guard rejected install")

    monkeypatch.setattr(fj_attn, "_fused_forward", _boom)
    installation = fj_attn.install(model, cache)
    assert installation.state.signature_ok is False

    # Do NOT call cache.force_compress() here: that would jump straight past
    # the prefill_stashed -> compressed EDGE that
    # `cache.prepare_decode_transition()` (called inside `wrapped_forward`)
    # detects, so the latch would never actually run. Instead call the
    # wrapped module directly while the cache is still "prefill_stashed" --
    # exactly like a real first-decode-step forward would.
    cos, sin = _rotary_table(1, 8)
    hidden_states = torch.randn(1, 1, 16)
    out, _ = layers[0].self_attn(
        hidden_states, position_embeddings=(cos[:, :1], sin[:, :1]), attention_mask=None,
        past_key_values=cache, position_ids=torch.tensor([[cache._prefill_seq_len]]),
    )
    assert out.shape == (1, 1, 16)
    assert installation.state.latched_fused is False
    assert "signature" in installation.state.latch_reason


# -------------------------------------------------------- glue-code correctness
# Forces state.latched_fused=True (this machine has no CUDA/Triton) to
# exercise the NEW glue this step adds; the numerical kernel call underneath
# dispatches to the already-validated CPU backend. See module docstring.


def _manual_qkv(attn, hidden_states, position_embeddings):
    bsz, q_len, _ = hidden_states.shape
    hs = (bsz, q_len, -1, attn.head_dim)
    q = attn.q_proj(hidden_states).view(hs).transpose(1, 2)
    k = attn.k_proj(hidden_states).view(hs).transpose(1, 2)
    v = attn.v_proj(hidden_states).view(hs).transpose(1, 2)
    cos, sin = position_embeddings
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    return q, k, v


def _independent_expected(attn, cache, layer_idx, hidden_states, position_embeddings, n_rep):
    """Independently assembles the expected fused-decode output by calling
    `kernel.fused_decode_attention_cpu` (a DIFFERENT module than the
    adapter) directly, reading cache state BEFORE the adapter's own append
    mutates it.
    """
    q_manual, k_manual, v_manual = _manual_qkv(attn, hidden_states, position_embeddings)
    query_position = cache.get_seq_length(layer_idx)
    old_tail_k = cache._tail_k.get(layer_idx)
    old_tail_v = cache._tail_v.get(layer_idx)
    if old_tail_k is None:
        tail_k, tail_v = k_manual, v_manual
    else:
        tail_k = torch.cat([old_tail_k, k_manual], dim=-2)
        tail_v = torch.cat([old_tail_v, v_manual], dim=-2)
    handle = cache.flashjolt_factor_handle(layer_idx)
    cos, sin = cache._cos_sin_for(hidden_states.dtype, hidden_states.device)
    out = kernel.fused_decode_attention_cpu(
        handle.tucker_k, handle.residual_k, handle.tucker_v, handle.residual_v, handle.slot,
        cos[0], sin[0], q_manual[0, :, 0, :], query_position, n_rep,
        tail_k=tail_k[0], tail_v=tail_v[0], sm_scale=attn.scaling, causal=True,
    )
    return attn.o_proj(out.reshape(1, 1, -1))


# --------------------------------------------------- T1: temporal recon-spy
# The headline claim ("no dense prefill reconstruction resident during
# decode") was previously checked only by asserting the cache's recon-cache
# dicts are EMPTY after decode completes (see `_recon_cache_k`/`_recon_cache_v`/
# `_recon_cache_layer` checks below) -- a broken fused path that
# materialized dense K/V, used it, then cleared those dicts before the
# assertion would still pass. `_install_recon_spy` makes the check TEMPORAL:
# any call into a dense-reconstruction entry point, at any point during the
# instrumented window, fails the test immediately (Codex xhigh review,
# 2026-07-20).


def _install_recon_spy(monkeypatch) -> None:
    """Instrument every dense-reconstruction entry point reachable through
    `CompressedKVCache`'s own decode path: `_decode_ready_layer` and
    `_reconstruct_layer`. Each call raises immediately rather than merely
    being counted, so the failure happens at the exact call site, at the
    exact moment it happens -- not only detectable after the fact via an
    end-state dict check.

    jolt_library port: the thesis repo's version also instrumented
    `TuckerJointFastCompressor.reconstruct` (a separate compressor used by
    that repo's `experiments/comparison` offline harness, not reachable
    through `CompressedKVCache`'s decode path) as defense in depth; that
    class does not exist in this library (no offline experiment harness
    shipped), so it is dropped here.
    """
    for obj, attr in (
        (CompressedKVCache, "_decode_ready_layer"),
        (CompressedKVCache, "_reconstruct_layer"),
    ):
        qualname = f"{obj.__name__}.{attr}"

        def _spy(*args, _qualname=qualname, **kwargs):
            raise AssertionError(
                f"dense reconstruction entry point {_qualname} was called during "
                "the instrumented window -- this violates the 'no dense prefill "
                "reconstruction resident during decode' headline claim"
            )

        monkeypatch.setattr(obj, attr, _spy)


def test_recon_spy_fires_on_real_dense_decode_path(monkeypatch):
    """Proves `_install_recon_spy` is not vacuous BEFORE the fused-path tests
    below rely on it never firing: drives ONE real decode step through the
    adapter's REAL dense fallback (this machine has no CUDA/Triton, so
    `_run_preflight` genuinely refuses fused decode and `wrapped_forward`
    falls through to the saved original bound forward, which calls
    `past_key_values.update()` -> `CompressedKVCache._handle_decode_layer`
    -> `_decode_ready_layer`) and confirms the spy raises exactly there. Without
    this, a broken spy (wrong attribute name, wrong class, ...) would let the
    fused-path tests below pass trivially -- they'd never have exercised the
    dense path to begin with, spy or no spy.
    """
    n_layers, n_kv, n_q, head_dim, T, hidden_size = 1, 2, 2, 8, 8, 16
    model, attn_modules = _fake_model(n_layers, hidden_size, n_q, n_kv, head_dim)
    cache = _build_cache(n_layers=n_layers, n_kv=n_kv, T=T, head_dim=head_dim, seed=777)
    fj_attn.install(model, cache)
    _install_recon_spy(monkeypatch)

    cos, sin = _rotary_table(T + 1, head_dim)
    hidden_states = torch.randn(1, 1, hidden_size)
    with pytest.raises(AssertionError, match="dense reconstruction entry point"):
        attn_modules[0](
            hidden_states, position_embeddings=(cos[:, T:T + 1], sin[:, T:T + 1]),
            attention_mask=None, past_key_values=cache, position_ids=torch.tensor([[T]]),
        )


@pytest.mark.parametrize(
    "n_kv,n_q,head_dim,label",
    [(2, 8, 8, "gqa_n_rep_4"), (3, 3, 6, "mha_n_rep_1")],
)
def test_fused_forward_matches_independent_cpu_oracle(n_kv, n_q, head_dim, label, monkeypatch):
    """THE KEY TEST (plus GQA/MHA head mapping, group-slot routing, and
    exactly-once tail append, all exercised together): two jointly-fitted
    layers (guaranteed by AdaptiveGrouping's median-split rule to land in
    ONE group of size 2 -- see experiments/flashjolt/validate_model.py's
    `_fit_and_compare_multi_slot_group` docstring for the exact argument),
    so layer 0 is slot 0 and layer 1 is slot 1. Three decode steps, both
    layers per step, each checked bit-exact against an independently
    assembled oracle. `_install_recon_spy` is armed for the WHOLE decode
    loop (temporal proof, see above) -- any call into a dense-reconstruction
    entry point during those three steps fails immediately, not just at the
    end. After the run, `_recon_cache_k`/`_recon_cache_v`/`_recon_cache_layer`
    must ALSO be EMPTY (kept as a belt-and-suspenders end-state check).
    """
    n_layers, T, hidden_size = 2, 12, 16
    model, attn_modules = _fake_model(n_layers, hidden_size, n_q, n_kv, head_dim)
    cache = _build_cache(n_layers=n_layers, n_kv=n_kv, T=T, head_dim=head_dim, seed=hash(label) % 1000)
    installation = fj_attn.install(model, cache)

    transitioned = cache.prepare_decode_transition()
    assert transitioned is True
    assert cache._groups == [[0, 1]], "expected AdaptiveGrouping to merge both layers into one group"
    installation.state.latched_fused = True
    installation.state.factor_cache = {i: cache.flashjolt_factor_handle(i) for i in range(n_layers)}
    assert cache.flashjolt_factor_handle(0).slot == 0
    assert cache.flashjolt_factor_handle(1).slot == 1

    _install_recon_spy(monkeypatch)  # armed for the whole decode loop below

    n_rep = n_q // n_kv
    full_cos, full_sin = _rotary_table(T + 5, head_dim)
    for step in range(3):
        pos = T + step
        hidden_states = torch.randn(1, 1, hidden_size)
        pe = (full_cos[:, pos:pos + 1], full_sin[:, pos:pos + 1])
        position_ids = torch.tensor([[pos]])
        for layer_idx in range(n_layers):
            attn = attn_modules[layer_idx]
            expected = _independent_expected(attn, cache, layer_idx, hidden_states, pe, n_rep)
            got, weights = attn(
                hidden_states, position_embeddings=pe, attention_mask=None,
                past_key_values=cache, position_ids=position_ids,
            )
            assert weights is None, "fused path must not fabricate attention weights"
            assert torch.equal(got, expected), f"{label} step={step} layer={layer_idx}: fused output mismatch"

    installation.uninstall()
    assert cache._recon_cache_k == {}
    assert cache._recon_cache_v == {}
    assert cache._recon_cache_layer == {}


def test_fused_forward_rejects_position_mismatch():
    """Requirement #5: reject rather than silently compute a wrong result
    when the supplied position_ids disagrees with the cache's own
    bookkeeping (cache cropping / reordering / left padding)."""
    n_layers, n_kv, n_q, head_dim, T, hidden_size = 1, 2, 2, 8, 10, 16
    model, attn_modules = _fake_model(n_layers, hidden_size, n_q, n_kv, head_dim)
    cache = _build_cache(n_layers=n_layers, n_kv=n_kv, T=T, head_dim=head_dim)
    installation = fj_attn.install(model, cache)
    cache.prepare_decode_transition()
    installation.state.latched_fused = True
    installation.state.factor_cache = {0: cache.flashjolt_factor_handle(0)}

    cos, sin = _rotary_table(T + 2, head_dim)
    hidden_states = torch.randn(1, 1, hidden_size)
    wrong_position = T + 7  # cache expects exactly T
    with pytest.raises(RuntimeError, match="query_position"):
        attn_modules[0](
            hidden_states, position_embeddings=(cos[:, :1], sin[:, :1]), attention_mask=None,
            past_key_values=cache, position_ids=torch.tensor([[wrong_position]]),
        )
    # A rejected step must never have mutated the tail.
    assert 0 not in cache._tail_k


def test_fused_forward_rejects_nontrivial_mask_introduced_after_latch():
    """H2 (second form): the mask/output_attentions gate ran ONLY at
    preflight in the old code. A later decode step in the SAME latched
    prompt that introduces a non-trivial mask (or output_attentions=True)
    must still be refused, not silently attended over with the fused kernel
    ignoring the mask entirely.
    """
    n_layers, n_kv, n_q, head_dim, T, hidden_size = 1, 2, 2, 8, 10, 16
    model, attn_modules = _fake_model(n_layers, hidden_size, n_q, n_kv, head_dim)
    cache = _build_cache(n_layers=n_layers, n_kv=n_kv, T=T, head_dim=head_dim)
    installation = fj_attn.install(model, cache)
    cache.prepare_decode_transition()
    installation.state.latched_fused = True
    installation.state.factor_cache = {0: cache.flashjolt_factor_handle(0)}

    cos, sin = _rotary_table(T + 2, head_dim)
    hidden_states = torch.randn(1, 1, hidden_size)
    nontrivial_mask = torch.zeros(1, 1, 1, T + 1)
    nontrivial_mask[..., -1] = -100.0  # finite, non-trivial bias
    with pytest.raises(RuntimeError, match="mask|output_attentions"):
        attn_modules[0](
            hidden_states, position_embeddings=(cos[:, :1], sin[:, :1]), attention_mask=nontrivial_mask,
            past_key_values=cache, position_ids=torch.tensor([[T]]),
        )
    # A rejected step must never have mutated the tail.
    assert 0 not in cache._tail_k

    with pytest.raises(RuntimeError, match="mask|output_attentions"):
        attn_modules[0](
            hidden_states, position_embeddings=(cos[:, :1], sin[:, :1]), attention_mask=None,
            past_key_values=cache, position_ids=torch.tensor([[T]]), output_attentions=True,
        )
    assert 0 not in cache._tail_k


def test_fused_forward_rejects_mismatched_supplied_cache():
    """H3: the fused branch must verify the SUPPLIED `past_key_values` is
    the SAME object this installation is bound to (`state.cache`) before
    attending -- otherwise, if the adapter is left installed and called
    with a different (or no) cache while the bound cache is still latched
    fused, it would silently attend over and mutate the WRONG prompt's
    tail. `past_key_values=None` and a genuinely different `CompressedKVCache`
    must both be refused, and the bound cache's own tail must stay untouched.
    """
    n_layers, n_kv, n_q, head_dim, T, hidden_size = 1, 2, 2, 8, 10, 16
    model, attn_modules = _fake_model(n_layers, hidden_size, n_q, n_kv, head_dim)
    cache = _build_cache(n_layers=n_layers, n_kv=n_kv, T=T, head_dim=head_dim)
    installation = fj_attn.install(model, cache)
    cache.prepare_decode_transition()
    installation.state.latched_fused = True
    installation.state.factor_cache = {0: cache.flashjolt_factor_handle(0)}

    cos, sin = _rotary_table(T + 2, head_dim)
    hidden_states = torch.randn(1, 1, hidden_size)

    other_cache = _build_cache(n_layers=n_layers, n_kv=n_kv, T=T, head_dim=head_dim, seed=123)

    for wrong_pkv in (None, other_cache):
        with pytest.raises(RuntimeError, match="cache"):
            attn_modules[0](
                hidden_states, position_embeddings=(cos[:, :1], sin[:, :1]), attention_mask=None,
                past_key_values=wrong_pkv, position_ids=torch.tensor([[T]]),
            )
        # The BOUND cache's tail must never have been mutated by a call that
        # supplied a different (or no) cache.
        assert 0 not in cache._tail_k


# ----------------------------------------------------------- reset semantics


def test_latch_and_factor_cache_recompute_after_reset():
    """Two full prompts through the SAME installation, driven entirely
    through the adapter's real call path (never `cache.prepare_decode_
    transition()` called directly, so `wrapped_forward`'s own transition
    detection and factor_cache clear/repopulate logic is what is under
    test). Cycle 1 lands in dense fallback for real (no CUDA/Triton on this
    machine). Before cycle 2, `factor_cache` is deliberately salted with a
    sentinel entry to prove the SECOND transition actually clears it rather
    than silently carrying stale per-layer state across prompts.
    """
    n_layers, n_kv, n_q, head_dim, T, hidden_size = 1, 2, 2, 8, 8, 16
    model, attn_modules = _fake_model(n_layers, hidden_size, n_q, n_kv, head_dim)
    cache = _build_cache(n_layers=n_layers, n_kv=n_kv, T=T, head_dim=head_dim, seed=1)
    installation = fj_attn.install(model, cache)

    def _step(cache_, position):
        cos, sin = _rotary_table(position + 1, head_dim)
        hidden_states = torch.randn(1, 1, hidden_size)
        return attn_modules[0](
            hidden_states, position_embeddings=(cos[:, position:position + 1], sin[:, position:position + 1]),
            attention_mask=None, past_key_values=cache_, position_ids=torch.tensor([[position]]),
        )

    # Cycle 1: real (CPU-only) preflight -> dense fallback.
    out1, _ = _step(cache, T)
    assert out1.shape == (1, 1, hidden_size)
    assert installation.state.latched_fused is False
    assert installation.state.factor_cache == {}

    cache.reset()
    # Salt factor_cache with a sentinel that could only survive if the next
    # transition failed to clear it.
    installation.state.factor_cache = {999: "stale-sentinel-from-cycle-1"}

    for i in range(n_layers):
        cache.inject_prefill_layer(i, torch.randn(1, n_kv, T, head_dim), torch.randn(1, n_kv, T, head_dim))
    cache.inject_prefill_cos_sin(*_rotary_table(T, head_dim))

    out2, _ = _step(cache, T)
    assert out2.shape == (1, 1, hidden_size)
    assert cache._phase == "compressed"
    assert installation.state.factor_cache == {}, "cycle 2's transition must clear cycle 1's stale factor_cache"
    assert installation.state.latched_fused is False


# ------------------------------------------------- T2: unforced, real-path latch


def test_real_path_end_to_end_reaches_latch_decision_via_production_code(monkeypatch):
    """`test_fused_forward_matches_independent_cpu_oracle` (THE KEY TEST
    above) manually forces `state.latched_fused = True` and hand-fills
    `state.factor_cache` -- necessary to exercise the fused GLUE code at all
    on a machine with no CUDA/Triton, but it means that test never proves
    `_run_preflight` actually ran (exactly once, not once per layer) or that
    `wrapped_forward` reaches a latch decision UNAIDED.

    This test drives the REAL, entirely unforced adapter-owned path: a real
    `CompressedKVCache(model=...)` with real pre-RoPE-K/cos-sin capture
    hooks attached (NOT `_build_cache`'s `inject_prefill_layer` shortcut
    every other test in this file uses), a real multi-token prefill forward
    through every layer's WRAPPED forward (not a manually-injected stash),
    then a real first-decode forward through every layer -- and asserts the
    resulting latch decision was set by `_run_preflight` running inside
    `wrapped_forward` itself, counted via a spy that wraps (not replaces)
    the real function.

    This machine has no CUDA/Triton, so the REAL preflight genuinely and
    correctly refuses fused decode here -- `state.latched_fused` being False
    is the CORRECT outcome for this environment, not a stand-in for "fused
    decode works"; the property under test is that `wrapped_forward` reaches
    this decision by calling the real, unmocked `_run_preflight` exactly
    once per prompt, unaided by any test-side force.
    """
    n_layers, n_kv, n_q, head_dim, T, hidden_size = 3, 2, 2, 8, 6, 16
    model, attn_modules = _fake_model(n_layers, hidden_size, n_q, n_kv, head_dim)
    cache = CompressedKVCache(CompressedCacheConfig(target_compression_ratio=2.0), model=model)
    installation = fj_attn.install(model, cache)

    preflight_calls: list = []
    real_preflight = fj_attn._run_preflight

    def _counting_preflight(*args, **kwargs):
        preflight_calls.append(1)
        return real_preflight(*args, **kwargs)

    monkeypatch.setattr(fj_attn, "_run_preflight", _counting_preflight)

    try:
        # Real prefill: one multi-token (T tokens at once -- the actual
        # shape a real prefill call has) forward per layer, through each
        # layer's WRAPPED forward, never `inject_prefill_layer`'s shortcut.
        # `PreRoPECapture`'s `k_proj` forward hook and `apply_rotary_pos_emb`
        # patch (installed by `CompressedKVCache.__init__` above, since
        # `_FakeAttention` calls the module-level `apply_rotary_pos_emb` by
        # name -- same resolution trick `fj_attn.install()` itself relies on,
        # see this file's module docstring) capture pre-RoPE K and cos/sin
        # exactly as they would for a real model.
        full_cos, full_sin = _rotary_table(T + 1, head_dim)
        prefill_hidden = torch.randn(1, T, hidden_size)
        prefill_positions = torch.arange(T).unsqueeze(0)
        for layer_idx in range(n_layers):
            attn_modules[layer_idx](
                prefill_hidden, position_embeddings=(full_cos[:, :T], full_sin[:, :T]),
                attention_mask=None, past_key_values=cache, position_ids=prefill_positions,
            )
        assert cache._phase == "prefill_stashed"
        assert installation.state.latched_fused is None, "latch must not be decided before the first decode step"
        assert len(preflight_calls) == 0, "preflight must not run during prefill"

        # Real first decode step, layer 0 first (matching a real decoder
        # layer stack's call order) -- no manual `prepare_decode_transition()`
        # call, no manual `latched_fused`/`factor_cache` force anywhere.
        decode_hidden = torch.randn(1, 1, hidden_size)
        decode_position = torch.tensor([[T]])
        decode_pe = (full_cos[:, T:T + 1], full_sin[:, T:T + 1])
        for layer_idx in range(n_layers):
            out, _weights = attn_modules[layer_idx](
                decode_hidden, position_embeddings=decode_pe, attention_mask=None,
                past_key_values=cache, position_ids=decode_position,
            )
            assert out.shape == (1, 1, hidden_size)

        assert cache._phase == "compressed"
        assert len(preflight_calls) == 1, (
            f"_run_preflight must run EXACTLY ONCE for the whole decode step "
            f"(all {n_layers} layers), not once per layer; ran {len(preflight_calls)} times"
        )
        assert installation.state.latched_fused is False, (
            "this machine has no CUDA/Triton -- the real, unforced preflight must "
            f"refuse fused decode; latch_reason={installation.state.latch_reason!r}"
        )
        reason = installation.state.latch_reason.lower()
        assert "cuda" in reason or "triton" in reason, (
            f"expected the real preflight to refuse for a CUDA/Triton-availability "
            f"reason, not a test artifact; got latch_reason={installation.state.latch_reason!r}"
        )
        assert installation.state.factor_cache == {}, (
            "preflight failed on its environment check before reaching the "
            "per-layer factor-handle loop, so factor_cache must still be empty"
        )
    finally:
        installation.uninstall()
        cache.detach()


# ---------------------------------------------- opt-in lifecycle (fused="auto")
# These exercise the production wiring: `CompressedCacheConfig.fused` (jolt_
# library port: replaces the thesis repo's bool `use_fused_decode` field --
# `use_fused_decode` is now a derived, read-only property, `True` whenever
# `fused != "off"`) drives an auto-install in `CompressedKVCache.__init__`
# and an uninstall in `detach()`. All CPU (no CUDA/Triton), so a
# fused-latched prompt would fall back to dense -- but that is not what
# these test: they test the install/uninstall LIFECYCLE and the "default
# OFF changes nothing" guarantee.


def test_fused_auto_installs_and_detach_restores_byte_for_byte():
    """`fused="auto"` makes `CompressedKVCache.__init__` auto-install
    the instance-scoped adapter (recording `model._flashjolt_installation`),
    and `detach()` uninstalls it, restoring every `attn.forward` byte-for-byte.
    """
    model, attn_modules = _fake_model(n_layers=2, hidden_size=16, n_q=4, n_kv=4, head_dim=8)
    hidden_states = torch.randn(1, 1, 16)
    cos, sin = _rotary_table(1, 8)

    # Baseline outputs captured BEFORE any capture/install patches anything.
    raw_outputs = [
        a(hidden_states, position_embeddings=(cos, sin), attention_mask=None, past_key_values=None)[0]
        for a in attn_modules
    ]
    for a in attn_modules:
        assert "forward" not in vars(a)

    cfg = CompressedCacheConfig(target_compression_ratio=2.0, fused="auto")
    cache = CompressedKVCache(cfg, model=model)
    try:
        handle = cache._flashjolt_installation
        assert handle is not None
        assert getattr(model, "_flashjolt_installation", None) is handle
        for a in attn_modules:
            assert "forward" in vars(a)
    finally:
        cache.detach()

    assert cache._flashjolt_installation is None
    assert getattr(model, "_flashjolt_installation", None) is None
    for a in attn_modules:
        assert "forward" not in vars(a)

    restored_outputs = [
        a(hidden_states, position_embeddings=(cos, sin), attention_mask=None, past_key_values=None)[0]
        for a in attn_modules
    ]
    for raw, restored in zip(raw_outputs, restored_outputs):
        assert torch.equal(raw, restored)


def test_two_fused_caches_over_same_model_do_not_nest():
    """The GSM8K harness builds one cache per example over a REUSED model. Even
    if the first cache's `detach()` is skipped, constructing a second fused
    cache must uninstall the first (the `install()` idempotency guard), so
    wrappers never nest; after teardown, forwards are the original class-method
    byte-for-byte and at most one installation is ever active.
    """
    model, attn_modules = _fake_model(n_layers=2, hidden_size=16, n_q=4, n_kv=4, head_dim=8)
    hidden_states = torch.randn(1, 1, 16)
    cos, sin = _rotary_table(1, 8)
    raw_outputs = [
        a(hidden_states, position_embeddings=(cos, sin), attention_mask=None, past_key_values=None)[0]
        for a in attn_modules
    ]

    cfg = CompressedCacheConfig(target_compression_ratio=2.0, fused="auto")
    cache1 = CompressedKVCache(cfg, model=model)
    cache2 = None
    try:
        handle1 = cache1._flashjolt_installation
        assert handle1 is not None

        # Second cache over the SAME model WITHOUT detaching the first --
        # exercises the guard that prevents nesting even when detach is skipped.
        cache2 = CompressedKVCache(cfg, model=model)
        handle2 = cache2._flashjolt_installation
        assert handle2 is not None and handle2 is not handle1

        # The guard must have uninstalled handle1 before installing handle2.
        assert getattr(model, "_flashjolt_installation", None) is handle2
        assert handle1._attn_modules == [], "prior installation must have been uninstalled first"
        # Exactly one wrapper per module (handle2's) -- never a nested stack.
        for a in attn_modules:
            assert "forward" in vars(a)

        cache2.detach()
        assert getattr(model, "_flashjolt_installation", None) is None
        for a in attn_modules:
            assert "forward" not in vars(a)
    finally:
        # LIFO teardown: the module-level `apply_rotary_pos_emb` patch stacks
        # (cache2 captured cache1's wrapped fn as its "original"), so cache2's
        # capture must be detached before cache1's to fully restore the module.
        if cache2 is not None:
            cache2.detach()
        cache1.detach()

    restored_outputs = [
        a(hidden_states, position_embeddings=(cos, sin), attention_mask=None, past_key_values=None)[0]
        for a in attn_modules
    ]
    for raw, restored in zip(raw_outputs, restored_outputs):
        assert torch.equal(raw, restored)


def test_default_no_fused_decode_skips_install_entirely():
    """The "existing flow unchanged" guarantee: with the flag omitted (default
    `False`), `__init__` installs NO fused adapter -- no `model.
    _flashjolt_installation`, no instance-level `forward` override -- so every
    current `CompressedKVCache` consumer keeps the dense path byte-for-byte.
    """
    model, attn_modules = _fake_model(n_layers=2, hidden_size=16, n_q=4, n_kv=4, head_dim=8)
    cfg = CompressedCacheConfig(target_compression_ratio=2.0)  # fused defaults to "off"
    cache = CompressedKVCache(cfg, model=model)
    try:
        assert cache._flashjolt_installation is None
        assert not hasattr(model, "_flashjolt_installation")
        for a in attn_modules:
            assert "forward" not in vars(a)
    finally:
        cache.detach()


# jolt_library port: the thesis repo's `test_use_fused_decode_rejects_non_bool`
# (a `__post_init__` type guard on a bool `use_fused_decode` kwarg) dropped
# here -- `use_fused_decode` is no longer a constructor field in this
# library (it is a derived, read-only property; `fused: str` is the real
# knob, see `CompressedCacheConfig`), so passing `use_fused_decode=` to the
# constructor now raises a plain `TypeError` (unexpected keyword), not the
# config-specific `ValueError` the old test targeted. The equivalent
# invariant -- an invalid `fused` value is rejected at config time -- is
# covered by `test_public_api.py::test_joltconfig_rejects_invalid_fused`.


def test_reset_clears_per_prompt_latch_and_factor_cache_but_keeps_install():
    """`reset()` must drop the adapter's PER-PROMPT state (`latched_fused`,
    `factor_cache`) so a finished prompt's factor handles are not pinned, while
    the installation itself SURVIVES reset (Fable review 2026-07-22, #4).
    """
    model, attn_modules = _fake_model(n_layers=2, hidden_size=16, n_q=4, n_kv=4, head_dim=8)
    cfg = CompressedCacheConfig(target_compression_ratio=2.0, fused="auto")
    cache = CompressedKVCache(cfg, model=model)
    try:
        handle = cache._flashjolt_installation
        # Simulate a prompt that latched fused with a populated factor cache.
        handle.state.latched_fused = True
        handle.state.latch_reason = "fused enabled for this prompt"
        handle.state.factor_cache = {0: "prev-prompt-handle", 1: "prev-prompt-handle"}

        cache.reset()

        # Per-prompt state cleared...
        assert handle.state.latched_fused is None
        assert handle.state.latch_reason == ""
        assert handle.state.factor_cache == {}
        # ...but the installation survives: forwards still wrapped, back-ref intact.
        assert cache._flashjolt_installation is handle
        assert getattr(model, "_flashjolt_installation", None) is handle
        for a in attn_modules:
            assert "forward" in vars(a)
    finally:
        cache.detach()


def test_manual_install_syncs_cache_handle_so_detach_tears_it_down():
    """`install(model, cache)` records the handle on the cache too, so
    `cache.detach()` uninstalls it whether it was created by the __init__
    auto-install or a manual `install()` (Fable review 2026-07-22, #6).
    """
    model, attn_modules = _fake_model(n_layers=2, hidden_size=16, n_q=4, n_kv=4, head_dim=8)
    cfg = CompressedCacheConfig(target_compression_ratio=2.0)  # flag OFF: no auto-install
    cache = CompressedKVCache(cfg, model=model, attach=False)
    assert cache._flashjolt_installation is None

    handle = fj_attn.install(model, cache)
    try:
        assert cache._flashjolt_installation is handle
        for a in attn_modules:
            assert "forward" in vars(a)
    finally:
        cache.detach()

    assert cache._flashjolt_installation is None
    assert getattr(model, "_flashjolt_installation", None) is None
    for a in attn_modules:
        assert "forward" not in vars(a)


def test_install_failure_detaches_capture_no_leak():
    """If the fused `install()` raises inside `__init__` (here: an empty-layers
    model), the already-attached PreRoPECapture (module-level rope patch) must
    be detached before the exception propagates, or it leaks with no owning
    handle (Fable review 2026-07-22, #5).
    """
    import sys

    this_module = sys.modules[__name__]
    original_rope = this_module.apply_rotary_pos_emb

    model = _FakeCausalLM([])  # empty layers -> install() raises ValueError
    model.config = SimpleNamespace(num_key_value_heads=2, head_dim=8)

    cfg = CompressedCacheConfig(target_compression_ratio=2.0, fused="auto")
    with pytest.raises(ValueError, match="layers is empty"):
        CompressedKVCache(cfg, model=model)

    # The capture's module-level `apply_rotary_pos_emb` patch was rolled back.
    assert this_module.apply_rotary_pos_emb is original_rope
    assert not hasattr(model, "_flashjolt_installation")


# ---------------------------------------------------------------- real model


@pytest.mark.skipif(
    not (CUDA_AVAILABLE and LOCAL_MODEL_AVAILABLE),
    reason="requires CUDA + FLASHJOLT_TEST_MODEL_DIR pointing at a local model checkout; runs on orion",
)
def test_real_model_fused_decode_matches_dense_generation(monkeypatch):
    """End-to-end gate: fused-decode-adapter generation vs. dense
    reconstruction generation on a REAL local model, same compressed
    factors on both sides (`fused="off"` for dense, default fused for the
    other), run in fp32 so the two are the same computation on identical
    compressed factors (expected diff ~1e-6; measured 1.05e-06 on
    Qwen2.5-0.5B layer 0, identical tokens). Comparing against the
    UNCOMPRESSED base model here would measure compression loss, not a
    fused-kernel regression -- that comparison lives in
    `tests/integration/test_compressed_cache.py`. Tolerance is
    `helpers.LOGIT_TOL` (1e-3), tight because both sides are fp32.

    bf16 fused-vs-dense is NOT asserted here: on bias-heavy models (e.g.
    Qwen2.5-0.5B, |K| ~130 vs ~7 on Mistral-7B) bf16 score rounding before
    softmax and K rounding before RoPE amplify a 1.54e-2 layer-0 diff into a
    17.7 max-abs logit gap by decode step 12, which is base-model bf16
    rounding, not a fused-kernel bug -- so a bf16 assertion here would be
    dishonest rather than a real regression gate.

    `_install_recon_spy` (see the T1 section above) is armed for the WHOLE
    fused `model.generate()` call below -- this is the REAL production path
    the project's headline claim ("no dense prefill reconstruction resident
    during decode") is actually about, so any call into a dense-
    reconstruction entry point during real fused generation fails
    immediately, not just via the end-state dict check kept below.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from helpers import LOGIT_TOL, STEP0_SANITY_TOL, exact_sequence_match, max_abs_diff

    # fp32 only: fused and dense are the same computation in fp32, so this
    # is a real regression gate (see docstring for why bf16 is not asserted).
    device = "cuda:0"
    model_fp32 = AutoModelForCausalLM.from_pretrained(
        str(_LOCAL_MODEL_DIR), dtype=torch.float32, attn_implementation="eager"
    ).to(device)
    model_fp32.eval()
    tokenizer = AutoTokenizer.from_pretrained(str(_LOCAL_MODEL_DIR))

    prompt = (
        "It is a truth universally acknowledged, that a single man in possession "
        "of a good fortune, must be in want of a wife."
    )
    ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    attention_mask = torch.ones_like(ids)

    logit_tol = LOGIT_TOL
    max_new_tokens = 12
    gen_kwargs = dict(
        max_new_tokens=max_new_tokens, min_new_tokens=max_new_tokens, do_sample=False,
        output_scores=True, return_dict_in_generate=True, attention_mask=attention_mask,
        pad_token_id=tokenizer.eos_token_id,
    )

    dense_cfg = CompressedCacheConfig(target_compression_ratio=3.0, fused="off")
    dense_cache = CompressedKVCache(dense_cfg, model=model_fp32)
    dense_installation = fj_attn.install(model_fp32, dense_cache)
    try:
        with torch.no_grad():
            gen_dense = model_fp32.generate(ids, past_key_values=dense_cache, **gen_kwargs)
    finally:
        dense_installation.uninstall()
        dense_cache.detach()

    cfg = CompressedCacheConfig(target_compression_ratio=3.0)
    cache = CompressedKVCache(cfg, model=model_fp32)
    installation = fj_attn.install(model_fp32, cache)
    _install_recon_spy(monkeypatch)
    try:
        with torch.no_grad():
            gen_fused = model_fp32.generate(ids, past_key_values=cache, **gen_kwargs)
        achieved_ratio = cache.last_compression_ratio
        assert cache._recon_cache_k == {}
        assert cache._recon_cache_v == {}
        assert cache._recon_cache_layer == {}
    finally:
        installation.uninstall()
        cache.detach()

    assert installation.state.latched_fused is True, (
        f"fused decode did not engage on the real model; "
        f"latch_reason={installation.state.latch_reason!r}"
    )

    T = ids.shape[-1]
    toks_fused = gen_fused.sequences[0, T:].tolist()
    toks_dense = gen_dense.sequences[0, T:].tolist()
    match_info = exact_sequence_match(toks_fused, toks_dense)

    step0_diff = max_abs_diff(gen_fused.scores[0][0], gen_dense.scores[0][0])
    assert step0_diff <= STEP0_SANITY_TOL, (
        f"step-0 logits (both from the compressed-cache prefill forward) differ "
        f"by {step0_diff} -- harness wiring bug, not a fused-kernel issue"
    )

    later_diffs = [max_abs_diff(fs[0], ds[0]) for fs, ds in zip(gen_fused.scores[1:], gen_dense.scores[1:])]
    logit_max_diff = max(later_diffs) if later_diffs else step0_diff

    print(
        f"[flashjolt_attention real-model] compression_ratio={achieved_ratio:.3f} "
        f"tol={logit_tol:.3e} "
        f"observed_max_abs_diff={logit_max_diff:.3e} greedy_exact_match={match_info['match']}"
    )

    assert logit_max_diff <= logit_tol, (
        f"fused-decode next-token logits diverge from dense generation: "
        f"max_abs_diff={logit_max_diff:.3e} > tol={logit_tol:.3e}"
    )
    assert match_info["match"], (
        f"greedy generation diverged: fused={toks_fused} dense={toks_dense} "
        f"first_divergence_idx={match_info['first_divergence_idx']}"
    )
