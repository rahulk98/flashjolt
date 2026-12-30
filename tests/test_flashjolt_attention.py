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

_LOCAL_MODEL_DIR = local_model_dir()

CUDA_AVAILABLE = torch.cuda.is_available()
LOCAL_MODEL_AVAILABLE = _LOCAL_MODEL_DIR is not None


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
    model.config = SimpleNamespace(num_key_value_heads=n_kv, head_dim=head_dim)
    return model, attn_modules


def _rotary_table(max_pos: int, head_dim: int) -> torch.Tensor:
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
    mask = torch.zeros(1, 1, 1, 8, dtype=dtype)
    mask[..., -1] = -100.0
    assert fj_attn._mask_is_trivial_causal(mask) is False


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


def test_signature_guard_disables_fused_forever_for_this_installation(monkeypatch):

    class _BadAttention(_FakeAttention):
        def forward(self, hidden_states, attention_mask=None, position_embeddings=None, past_key_values=None, **kw):
            return super().forward(hidden_states, position_embeddings, attention_mask, past_key_values, **kw)

    layers = [_FakeLayer(_BadAttention(16, 4, 4, 32, 0))]
    model = _FakeCausalLM(layers)
    cache = _build_cache(n_layers=1, n_kv=4, T=6, head_dim=32)

    def _boom(*a, **kw):
        raise AssertionError("_fused_forward must never run when the signature guard rejected install")

    monkeypatch.setattr(fj_attn, "_fused_forward", _boom)
    installation = fj_attn.install(model, cache)
    assert installation.state.signature_ok is False

    cos, sin = _rotary_table(1, 32)
    hidden_states = torch.randn(1, 1, 16)
    out, _ = layers[0].self_attn(
        hidden_states, position_embeddings=(cos[:, :1], sin[:, :1]), attention_mask=None,
        past_key_values=cache, position_ids=torch.tensor([[cache._prefill_seq_len]]),
    )
    assert out.shape == (1, 1, 16)
    assert installation.state.latched_fused is False
    assert "signature" in installation.state.latch_reason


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


def _install_recon_spy(monkeypatch) -> None:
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
    n_layers, n_kv, n_q, head_dim, T, hidden_size = 1, 2, 2, 32, 8, 16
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
    [(2, 8, 32, "gqa_n_rep_4"), (3, 3, 32, "mha_n_rep_1")],
)
def test_fused_forward_matches_independent_cpu_oracle(n_kv, n_q, head_dim, label, monkeypatch):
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

    _install_recon_spy(monkeypatch)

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
    n_layers, n_kv, n_q, head_dim, T, hidden_size = 1, 2, 2, 32, 10, 16
    model, attn_modules = _fake_model(n_layers, hidden_size, n_q, n_kv, head_dim)
    cache = _build_cache(n_layers=n_layers, n_kv=n_kv, T=T, head_dim=head_dim)
    installation = fj_attn.install(model, cache)
    cache.prepare_decode_transition()
    installation.state.latched_fused = True
    installation.state.factor_cache = {0: cache.flashjolt_factor_handle(0)}

    cos, sin = _rotary_table(T + 2, head_dim)
    hidden_states = torch.randn(1, 1, hidden_size)
    wrong_position = T + 7
    with pytest.raises(RuntimeError, match="query_position"):
        attn_modules[0](
            hidden_states, position_embeddings=(cos[:, :1], sin[:, :1]), attention_mask=None,
            past_key_values=cache, position_ids=torch.tensor([[wrong_position]]),
        )
    assert 0 not in cache._tail_k


def test_fused_forward_rejects_nontrivial_mask_introduced_after_latch():
    n_layers, n_kv, n_q, head_dim, T, hidden_size = 1, 2, 2, 32, 10, 16
    model, attn_modules = _fake_model(n_layers, hidden_size, n_q, n_kv, head_dim)
    cache = _build_cache(n_layers=n_layers, n_kv=n_kv, T=T, head_dim=head_dim)
    installation = fj_attn.install(model, cache)
    cache.prepare_decode_transition()
    installation.state.latched_fused = True
    installation.state.factor_cache = {0: cache.flashjolt_factor_handle(0)}

    cos, sin = _rotary_table(T + 2, head_dim)
    hidden_states = torch.randn(1, 1, hidden_size)
    nontrivial_mask = torch.zeros(1, 1, 1, T + 1)
    nontrivial_mask[..., -1] = -100.0
    with pytest.raises(RuntimeError, match="mask|output_attentions"):
        attn_modules[0](
            hidden_states, position_embeddings=(cos[:, :1], sin[:, :1]), attention_mask=nontrivial_mask,
            past_key_values=cache, position_ids=torch.tensor([[T]]),
        )
    assert 0 not in cache._tail_k

    with pytest.raises(RuntimeError, match="mask|output_attentions"):
        attn_modules[0](
            hidden_states, position_embeddings=(cos[:, :1], sin[:, :1]), attention_mask=None,
            past_key_values=cache, position_ids=torch.tensor([[T]]), output_attentions=True,
        )
    assert 0 not in cache._tail_k


def test_fused_forward_rejects_mismatched_supplied_cache():
    n_layers, n_kv, n_q, head_dim, T, hidden_size = 1, 2, 2, 32, 10, 16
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
        assert 0 not in cache._tail_k


def test_latch_and_factor_cache_recompute_after_reset():
    n_layers, n_kv, n_q, head_dim, T, hidden_size = 1, 2, 2, 32, 8, 16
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

    out1, _ = _step(cache, T)
    assert out1.shape == (1, 1, hidden_size)
    assert installation.state.latched_fused is False
    assert installation.state.factor_cache == {}

    cache.reset()
    installation.state.factor_cache = {999: "stale-sentinel-from-cycle-1"}

    for i in range(n_layers):
        cache.inject_prefill_layer(i, torch.randn(1, n_kv, T, head_dim), torch.randn(1, n_kv, T, head_dim))
    cache.inject_prefill_cos_sin(*_rotary_table(T, head_dim))

    out2, _ = _step(cache, T)
    assert out2.shape == (1, 1, hidden_size)
    assert cache._phase == "compressed"
    assert installation.state.factor_cache == {}, "cycle 2's transition must clear cycle 1's stale factor_cache"
    assert installation.state.latched_fused is False


def test_real_path_end_to_end_reaches_latch_decision_via_production_code(monkeypatch):
    n_layers, n_kv, n_q, head_dim, T, hidden_size = 3, 2, 2, 32, 6, 16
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


def test_fused_auto_installs_and_detach_restores_byte_for_byte():
    model, attn_modules = _fake_model(n_layers=2, hidden_size=16, n_q=4, n_kv=4, head_dim=8)
    hidden_states = torch.randn(1, 1, 16)
    cos, sin = _rotary_table(1, 8)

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

        cache2 = CompressedKVCache(cfg, model=model)
        handle2 = cache2._flashjolt_installation
        assert handle2 is not None and handle2 is not handle1

        assert getattr(model, "_flashjolt_installation", None) is handle2
        assert handle1._attn_modules == [], "prior installation must have been uninstalled first"
        for a in attn_modules:
            assert "forward" in vars(a)

        cache2.detach()
        assert getattr(model, "_flashjolt_installation", None) is None
        for a in attn_modules:
            assert "forward" not in vars(a)
    finally:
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
    model, attn_modules = _fake_model(n_layers=2, hidden_size=16, n_q=4, n_kv=4, head_dim=8)
    cfg = CompressedCacheConfig(target_compression_ratio=2.0)
    cache = CompressedKVCache(cfg, model=model)
    try:
        assert cache._flashjolt_installation is None
        assert not hasattr(model, "_flashjolt_installation")
        for a in attn_modules:
            assert "forward" not in vars(a)
    finally:
        cache.detach()


def test_reset_clears_per_prompt_latch_and_factor_cache_but_keeps_install():
    model, attn_modules = _fake_model(n_layers=2, hidden_size=16, n_q=4, n_kv=4, head_dim=8)
    cfg = CompressedCacheConfig(target_compression_ratio=2.0, fused="auto")
    cache = CompressedKVCache(cfg, model=model)
    try:
        handle = cache._flashjolt_installation
        handle.state.latched_fused = True
        handle.state.latch_reason = "fused enabled for this prompt"
        handle.state.factor_cache = {0: "prev-prompt-handle", 1: "prev-prompt-handle"}

        cache.reset()

        assert handle.state.latched_fused is None
        assert handle.state.latch_reason == ""
        assert handle.state.factor_cache == {}
        assert cache._flashjolt_installation is handle
        assert getattr(model, "_flashjolt_installation", None) is handle
        for a in attn_modules:
            assert "forward" in vars(a)
    finally:
        cache.detach()


def test_manual_install_syncs_cache_handle_so_detach_tears_it_down():
    model, attn_modules = _fake_model(n_layers=2, hidden_size=16, n_q=4, n_kv=4, head_dim=8)
    cfg = CompressedCacheConfig(target_compression_ratio=2.0)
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
    import sys

    this_module = sys.modules[__name__]
    original_rope = this_module.apply_rotary_pos_emb

    model = _FakeCausalLM([])
    model.config = SimpleNamespace(num_key_value_heads=2, head_dim=8)

    cfg = CompressedCacheConfig(target_compression_ratio=2.0, fused="auto")
    with pytest.raises(ValueError, match="layers is empty"):
        CompressedKVCache(cfg, model=model)

    assert this_module.apply_rotary_pos_emb is original_rope
    assert not hasattr(model, "_flashjolt_installation")


@pytest.mark.skipif(
    not (CUDA_AVAILABLE and LOCAL_MODEL_AVAILABLE),
    reason="requires CUDA + FLASHJOLT_TEST_MODEL_DIR pointing at a local model checkout",
)
def test_real_model_fused_decode_matches_dense_generation(monkeypatch):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from helpers import LOGIT_TOL, STEP0_SANITY_TOL, exact_sequence_match, max_abs_diff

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
