from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from flashjolt.integration.pre_rope_capture import PreRoPECapture


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    b, n_kv, s, d = x.shape
    return x[:, :, None, :, :].expand(b, n_kv, n_rep, s, d).reshape(b, n_kv * n_rep, s, d)


class _FakeKeyNorm(nn.Module):

    def __init__(self, width: int, eps: float = 1e-5, scale: float = 1.5):
        super().__init__()
        self.weight = nn.Parameter(torch.full((width,), scale))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x = x.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return self.weight * x.to(input_dtype)


class _FakeBadKeyNorm(nn.Module):

    def __init__(self, head_dim: int):
        super().__init__()
        self.head_dim = head_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[..., : self.head_dim]


class _FakePerHeadKeyNorm(nn.Module):

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class _FakePerHeadKeyNormAttention(nn.Module):

    def __init__(self, hidden_size: int, n_kv: int, head_dim: int, layer_idx: int):
        super().__init__()
        self.head_dim = head_dim
        self.layer_idx = layer_idx
        self.k_proj = nn.Linear(hidden_size, n_kv * head_dim, bias=False)
        self.k_norm = _FakePerHeadKeyNorm()

    def forward(self, hidden_states, **kwargs):
        bsz, q_len, _ = hidden_states.shape
        n_kv = self.k_proj.out_features // self.head_dim
        return self.k_norm(
            self.k_proj(hidden_states).view(bsz, q_len, n_kv, self.head_dim)
        )


class _FakeKeyNormAttention(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        n_q: int,
        n_kv: int,
        head_dim: int,
        layer_idx: int,
        clip_qkv: float | None = None,
        bad_key_norm: bool = False,
    ):
        super().__init__()
        self.head_dim = head_dim
        self.num_key_value_groups = n_q // n_kv
        self.scaling = head_dim ** -0.5
        self.layer_idx = layer_idx
        self.clip_qkv = clip_qkv
        self.q_norm_scale = 1.0
        self.q_proj = nn.Linear(hidden_size, n_q * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, n_kv * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, n_kv * head_dim, bias=False)
        self.o_proj = nn.Linear(n_q * head_dim, hidden_size, bias=False)
        self.k_norm: nn.Module = (
            _FakeBadKeyNorm(head_dim) if bad_key_norm else _FakeKeyNorm(n_kv * head_dim)
        )

    def forward(self, hidden_states, position_embeddings=None, attention_mask=None, past_key_values=None, **kwargs):
        bsz, q_len, _ = hidden_states.shape
        n_q = self.q_proj.out_features // self.head_dim
        n_kv = self.k_proj.out_features // self.head_dim

        query_flat = self.q_proj(hidden_states) * self.q_norm_scale
        key_flat = self.k_norm(self.k_proj(hidden_states))
        value_flat = self.v_proj(hidden_states)
        if self.clip_qkv is not None:
            query_flat = query_flat.clamp(min=-self.clip_qkv, max=self.clip_qkv)
            key_flat = key_flat.clamp(min=-self.clip_qkv, max=self.clip_qkv)
            value_flat = value_flat.clamp(min=-self.clip_qkv, max=self.clip_qkv)

        q = query_flat.view(bsz, q_len, n_q, self.head_dim).transpose(1, 2)
        k = key_flat.view(bsz, q_len, n_kv, self.head_dim).transpose(1, 2)
        v = value_flat.view(bsz, q_len, n_kv, self.head_dim).transpose(1, 2)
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


class _FakeDenseAttention(nn.Module):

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
        n_q = self.q_proj.out_features // self.head_dim
        n_kv = self.k_proj.out_features // self.head_dim
        q = self.q_proj(hidden_states).view(bsz, q_len, n_q, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(bsz, q_len, n_kv, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, q_len, n_kv, self.head_dim).transpose(1, 2)
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        if past_key_values is not None:
            k, v = past_key_values.update(k, v, self.layer_idx)
        n_rep = self.num_key_value_groups
        k_rep, v_rep = _repeat_kv(k, n_rep), _repeat_kv(v, n_rep)
        weights = torch.matmul(q, k_rep.transpose(2, 3)) * self.scaling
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


def _fake_key_norm_model(
    n_layers, hidden_size, n_q, n_kv, head_dim, clip_qkv=None, bad_key_norm=False
):
    attn_modules = [
        _FakeKeyNormAttention(hidden_size, n_q, n_kv, head_dim, i, clip_qkv=clip_qkv, bad_key_norm=bad_key_norm)
        for i in range(n_layers)
    ]
    model = _FakeCausalLM([_FakeLayer(a) for a in attn_modules])
    model.config = SimpleNamespace(
        num_key_value_heads=n_kv, head_dim=head_dim, clip_qkv=clip_qkv
    )
    return model, attn_modules


def _fake_dense_model(n_layers, hidden_size, n_q, n_kv, head_dim):
    attn_modules = [_FakeDenseAttention(hidden_size, n_q, n_kv, head_dim, i) for i in range(n_layers)]
    model = _FakeCausalLM([_FakeLayer(a) for a in attn_modules])
    model.config = SimpleNamespace(num_key_value_heads=n_kv, head_dim=head_dim)
    return model, attn_modules


def _rotary_table(seq_len: int, head_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (10000 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    t = torch.arange(seq_len, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().unsqueeze(0), emb.sin().unsqueeze(0)


def test_has_key_norm_flag_detects_k_norm_submodule():
    model_kn, _ = _fake_key_norm_model(1, hidden_size=8, n_q=2, n_kv=2, head_dim=4)
    model_dense, _ = _fake_dense_model(1, hidden_size=8, n_q=2, n_kv=2, head_dim=4)
    assert PreRoPECapture(model_kn).has_key_norm is True
    assert PreRoPECapture(model_dense).has_key_norm is False


def test_key_norm_capture_is_post_norm_pre_rope():
    n_layers, n_kv, n_q, head_dim, T, hidden_size = 2, 4, 4, 8, 5, 16
    model, attn_modules = _fake_key_norm_model(n_layers, hidden_size, n_q, n_kv, head_dim)
    capture = PreRoPECapture(model)
    assert capture.has_key_norm is True
    capture.attach()
    try:
        hidden_states = torch.randn(1, T, hidden_size)
        cos, sin = _rotary_table(T, head_dim)
        with torch.no_grad():
            for layer_idx in range(n_layers):
                attn_modules[layer_idx](
                    hidden_states, position_embeddings=(cos, sin),
                    attention_mask=None, past_key_values=None,
                )

        for layer_idx in range(n_layers):
            captured = capture.pop_pre_rope_k(layer_idx)
            attn = attn_modules[layer_idx]
            assert captured.shape == (1, n_kv, T, head_dim)

            with torch.no_grad():
                post_norm_ref = attn.k_norm(attn.k_proj(hidden_states))
                post_norm_ref = post_norm_ref.view(1, T, n_kv, head_dim).transpose(1, 2)
                raw_ref = attn.k_proj(hidden_states).view(1, T, n_kv, head_dim).transpose(1, 2)
                q_ref = (attn.q_proj(hidden_states) * attn.q_norm_scale).view(
                    1, T, n_q, head_dim
                ).transpose(1, 2)
                _, k_post_rope_ref = apply_rotary_pos_emb(q_ref, post_norm_ref, cos, sin)

            assert torch.equal(captured, post_norm_ref), (
                f"layer {layer_idx}: captured pre-RoPE K must equal the "
                "post-k_norm reshape exactly"
            )
            assert not torch.equal(captured, raw_ref), (
                f"layer {layer_idx}: captured K must NOT equal the raw "
                "pre-norm k_proj reshape (k_norm must actually be applied)"
            )
            assert not torch.allclose(captured, k_post_rope_ref), (
                f"layer {layer_idx}: captured K must be PRE-RoPE, not "
                "post-RoPE"
            )
    finally:
        capture.detach()


def test_no_key_norm_capture_matches_k_proj_reshape_byte_identical_regression_guard():
    n_layers, n_kv, n_q, head_dim, T, hidden_size = 2, 2, 2, 8, 6, 16
    model, attn_modules = _fake_dense_model(n_layers, hidden_size, n_q, n_kv, head_dim)
    capture = PreRoPECapture(model)
    assert capture.has_key_norm is False
    capture.attach()
    try:
        hidden_states = torch.randn(1, T, hidden_size)
        cos, sin = _rotary_table(T, head_dim)
        with torch.no_grad():
            for layer_idx in range(n_layers):
                attn_modules[layer_idx](
                    hidden_states, position_embeddings=(cos, sin),
                    attention_mask=None, past_key_values=None,
                )
        for layer_idx in range(n_layers):
            captured = capture.pop_pre_rope_k(layer_idx)
            attn = attn_modules[layer_idx]
            with torch.no_grad():
                ref = attn.k_proj(hidden_states).view(1, T, n_kv, head_dim).transpose(1, 2)
            assert torch.equal(captured, ref), (
                f"layer {layer_idx}: dense (no k_norm) capture must be "
                "byte-identical to the plain k_proj hook path"
            )
    finally:
        capture.detach()


def test_clip_qkv_is_mirrored_in_key_norm_capture():
    n_layers, n_kv, n_q, head_dim, T, hidden_size = 1, 2, 2, 4, 5, 8
    clip = 0.05
    model, attn_modules = _fake_key_norm_model(
        n_layers, hidden_size, n_q, n_kv, head_dim, clip_qkv=clip
    )
    capture = PreRoPECapture(model)
    capture.attach()
    try:
        hidden_states = torch.randn(1, T, hidden_size)
        cos, sin = _rotary_table(T, head_dim)
        with torch.no_grad():
            attn_modules[0](
                hidden_states, position_embeddings=(cos, sin),
                attention_mask=None, past_key_values=None,
            )
        captured = capture.pop_pre_rope_k(0)
        attn = attn_modules[0]
        with torch.no_grad():
            unclamped = attn.k_norm(attn.k_proj(hidden_states))
            unclamped = unclamped.view(1, T, n_kv, head_dim).transpose(1, 2)
            clamped_ref = unclamped.clamp(min=-clip, max=clip)
        assert torch.equal(captured, clamped_ref), (
            "captured K must mirror the model's clip_qkv clamp"
        )
        assert not torch.equal(captured, unclamped), (
            "the clamp must actually change something, or this test proves nothing"
        )
    finally:
        capture.detach()


def test_q_norm_does_not_affect_captured_key():
    n_layers, n_kv, n_q, head_dim, T, hidden_size = 1, 2, 2, 4, 5, 8
    model, attn_modules = _fake_key_norm_model(n_layers, hidden_size, n_q, n_kv, head_dim)
    attn = attn_modules[0]
    capture = PreRoPECapture(model)
    capture.attach()
    try:
        hidden_states = torch.randn(1, T, hidden_size)
        cos, sin = _rotary_table(T, head_dim)

        attn.q_norm_scale = 1.0
        with torch.no_grad():
            attn(hidden_states, position_embeddings=(cos, sin), attention_mask=None, past_key_values=None)
        k_scale_1 = capture.pop_pre_rope_k(0).clone()

        capture.begin_forward()
        attn.q_norm_scale = 7.0
        with torch.no_grad():
            attn(hidden_states, position_embeddings=(cos, sin), attention_mask=None, past_key_values=None)
        k_scale_7 = capture.pop_pre_rope_k(0)

        assert torch.equal(k_scale_1, k_scale_7), (
            "captured K must not depend on q_norm at all"
        )
    finally:
        capture.detach()


def test_key_norm_width_mismatch_raises_runtime_error():
    n_layers, n_kv, n_q, head_dim, T, hidden_size = 1, 2, 2, 4, 3, 8
    model, attn_modules = _fake_key_norm_model(
        n_layers, hidden_size, n_q, n_kv, head_dim, bad_key_norm=True
    )
    capture = PreRoPECapture(model)
    capture.attach()
    try:
        hidden_states = torch.randn(1, T, hidden_size)
        cos, sin = _rotary_table(T, head_dim)
        with pytest.raises(RuntimeError, match="k_norm output width"):
            attn_modules[0](
                hidden_states, position_embeddings=(cos, sin),
                attention_mask=None, past_key_values=None,
            )
    finally:
        capture.detach()


def test_per_head_key_norm_4d_output_raises_runtime_error():
    n_kv, head_dim, T, hidden_size = 2, 4, 3, 8
    attn = _FakePerHeadKeyNormAttention(hidden_size, n_kv, head_dim, 0)
    model = _FakeCausalLM([_FakeLayer(attn)])
    model.config = SimpleNamespace(num_key_value_heads=n_kv, head_dim=head_dim)

    capture = PreRoPECapture(model)
    assert capture.has_key_norm is True
    capture.attach()
    try:
        with pytest.raises(RuntimeError, match="k_norm output width"):
            attn(torch.randn(1, T, hidden_size))
    finally:
        capture.detach()


def test_detach_leaves_no_hooks_on_the_model():
    n_layers, n_kv, n_q, head_dim, hidden_size = 3, 2, 2, 4, 8
    kn_model, kn_attn = _fake_key_norm_model(n_layers, hidden_size, n_q, n_kv, head_dim)
    dense_model, dense_attn = _fake_dense_model(n_layers, hidden_size, n_q, n_kv, head_dim)

    for model, attn_modules, hooked in (
        (kn_model, kn_attn, "k_norm"),
        (dense_model, dense_attn, "k_proj"),
    ):
        capture = PreRoPECapture(model)
        capture.attach()
        assert all(
            len(getattr(a, hooked)._forward_hooks) == 1 for a in attn_modules
        ), f"{hooked} hook should be installed on every layer after attach()"
        capture.detach()
        capture.detach()
        for a in attn_modules:
            assert len(a.k_proj._forward_hooks) == 0
            if hooked == "k_norm":
                assert len(a.k_norm._forward_hooks) == 0
