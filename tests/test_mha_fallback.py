"""Tests for `PreRoPECapture`'s MHA fallback: models whose config has no
`num_key_value_heads` at all (e.g. LLaMA-2, plain multi-head attention) must
resolve `num_kv_heads` to `num_attention_heads` (every query head is its own
KV group), while GQA models (`num_key_value_heads` set and smaller than
`num_attention_heads`) must use `num_key_value_heads` directly.

See `flashjolt/integration/pre_rope_capture.py::PreRoPECapture.__init__`:

    self.num_kv_heads = int(getattr(model.config, "num_key_value_heads", None)
                            or model.config.num_attention_heads)

A minimal stub model (not a real `transformers` model) is built here --
mirrors `test_flashjolt_attention.py`'s dummy-model machinery (a bare
`self_attn.k_proj` + `model.model.layers` tree, `model.config` a
`SimpleNamespace`) -- just enough for `PreRoPECapture.__init__` (attribute
reads only) and `attach()`/`detach()` (a real `k_proj` forward hook) to
succeed with no `transformers` dependency and no GPU.

Run: .venv/bin/python -m pytest tests/test_mha_fallback.py -v
"""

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
    """MHA config: `num_key_value_heads` is entirely ABSENT from `.config`
    (mirrors a real LLaMA-2-style config object, which has no such field at
    all -- not merely `None`), so `getattr(..., "num_key_value_heads", None)`
    falls through to `num_attention_heads`.
    """
    attn_modules = [_StubAttn(hidden_size, n_heads, head_dim) for _ in range(n_layers)]
    config = SimpleNamespace(num_attention_heads=n_heads, hidden_size=hidden_size, head_dim=head_dim)
    assert not hasattr(config, "num_key_value_heads")
    model = _StubCausalLM([_StubLayer(a) for a in attn_modules], config)
    return model, attn_modules


def _gqa_stub_model(n_layers: int, hidden_size: int, n_q: int, n_kv: int, head_dim: int) -> tuple[object, list]:
    """GQA config: `num_key_value_heads` explicitly set and smaller than
    `num_attention_heads` (e.g. Mistral-7B-v0.3's 32/8 split)."""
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
    """`head_dim` itself also falls back (to `hidden_size // num_attention_heads`)
    when the config has no explicit `head_dim` field -- exercised together
    with the MHA num_kv_heads fallback since both read the same minimal
    config shape a real bare-bones LLaMA-family config could have.
    """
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
    """Beyond the constructor-level fallback: attach a REAL forward hook on
    the stub's `k_proj` (truthful stub, not just a dataclass check) and
    confirm the captured pre-RoPE K tensor is reshaped using the
    MHA-fallback `num_kv_heads` (== num_attention_heads here), i.e.
    (B, num_attention_heads, T, head_dim) -- proving the fallback value is
    actually used downstream, not merely stored.
    """
    n_layers, hidden_size, n_heads, head_dim = 1, 16, 4, 8
    model, attn_modules = _mha_stub_model(n_layers, hidden_size, n_heads, head_dim)
    capture = PreRoPECapture(model)
    capture.attach()
    try:
        bsz, T = 1, 5
        hidden_states = torch.randn(bsz, T, hidden_size)
        attn_modules[0].k_proj(hidden_states)  # fires the pre-RoPE-K capture hook
        k_pre = capture.pop_pre_rope_k(0)
        assert k_pre.shape == (bsz, n_heads, T, head_dim)
    finally:
        capture.detach()
