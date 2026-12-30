from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn as nn

from flashjolt.integration.pre_rope_capture import PreRoPECapture


class _StubAttn(nn.Module):
    def __init__(self, hidden_size: int, n_kv: int, head_dim: int):
        super().__init__()
        self.k_proj = nn.Linear(hidden_size, n_kv * head_dim, bias=False)


class _StubLayer:
    def __init__(self, self_attn):
        self.self_attn = self_attn


class _StubInnerModel:
    def __init__(self, layers):
        self.layers = layers


class _StubCausalLM:
    def __init__(self, layers, config):
        self.model = _StubInnerModel(layers)
        self.config = config


def _mha_stub_model(n_layers: int, hidden_size: int, n_heads: int, head_dim: int) -> tuple[object, list]:
    attn_modules = [_StubAttn(hidden_size, n_heads, head_dim) for _ in range(n_layers)]
    config = SimpleNamespace(num_attention_heads=n_heads, hidden_size=hidden_size, head_dim=head_dim)
    assert not hasattr(config, "num_key_value_heads")
    model = _StubCausalLM([_StubLayer(a) for a in attn_modules], config)
    return model, attn_modules


def _gqa_stub_model(n_layers: int, hidden_size: int, n_q: int, n_kv: int, head_dim: int) -> tuple[object, list]:
    attn_modules = [_StubAttn(hidden_size, n_kv, head_dim) for _ in range(n_layers)]
    config = SimpleNamespace(
        num_attention_heads=n_q, num_key_value_heads=n_kv, hidden_size=hidden_size, head_dim=head_dim,
    )
    model = _StubCausalLM([_StubLayer(a) for a in attn_modules], config)
    return model, attn_modules


def test_mha_config_without_num_key_value_heads_falls_back_to_num_attention_heads():
    n_layers, hidden_size, n_heads, head_dim = 3, 16, 4, 8
    model, _attn_modules = _mha_stub_model(n_layers, hidden_size, n_heads, head_dim)

    capture = PreRoPECapture(model)

    assert not hasattr(model.config, "num_key_value_heads"), (
        "test setup broken: MHA config must not define num_key_value_heads at all"
    )
    assert capture.num_kv_heads == n_heads
    assert capture.head_dim == head_dim
    assert len(capture.attn_layers) == n_layers


def test_gqa_config_uses_num_key_value_heads():
    n_layers, hidden_size, n_q, n_kv, head_dim = 2, 16, 4, 2, 8
    model, _attn_modules = _gqa_stub_model(n_layers, hidden_size, n_q, n_kv, head_dim)

    capture = PreRoPECapture(model)

    assert capture.num_kv_heads == n_kv
    assert capture.num_kv_heads != n_q, "test setup broken: GQA n_kv must differ from n_q"
    assert capture.head_dim == head_dim


def test_mha_fallback_head_dim_derived_from_hidden_size_when_absent():
    n_layers, n_heads, head_dim = 2, 4, 8
    hidden_size = n_heads * head_dim
    attn_modules = [_StubAttn(hidden_size, n_heads, head_dim) for _ in range(n_layers)]
    config = SimpleNamespace(num_attention_heads=n_heads, hidden_size=hidden_size)
    assert not hasattr(config, "num_key_value_heads")
    assert not hasattr(config, "head_dim")
    model = _StubCausalLM([_StubLayer(a) for a in attn_modules], config)

    capture = PreRoPECapture(model)

    assert capture.num_kv_heads == n_heads
    assert capture.head_dim == head_dim


def test_mha_stub_attach_and_detach_capture_pre_rope_k_with_fallback_shape():
    n_layers, hidden_size, n_heads, head_dim = 1, 16, 4, 8
    model, attn_modules = _mha_stub_model(n_layers, hidden_size, n_heads, head_dim)
    capture = PreRoPECapture(model)
    capture.attach()
    try:
        bsz, T = 1, 5
        hidden_states = torch.randn(bsz, T, hidden_size)
        attn_modules[0].k_proj(hidden_states)
        k_pre = capture.pop_pre_rope_k(0)
        assert k_pre.shape == (bsz, n_heads, T, head_dim)
    finally:
        capture.detach()
