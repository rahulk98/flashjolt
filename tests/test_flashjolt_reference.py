from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

from flashjolt.decompositions.tucker2_partial import Tucker2Partial
from flashjolt.kernels.layout import (
    AttentionInputs,
    FactorizedKVGroup,
    GroupLayout,
    HeadMap,
    ResidualPayload,
    TuckerGroupFactors,
    canonicalize_residual_payload,
    canonicalize_tucker_factors,
)
from flashjolt.kernels.reference import (
    _reconstruct_block,
    _rope_block,
    attention_on_factors,
    reconstruct_dense,
    reconstruct_dense_k_post_rope,
    unpack_block,
)
from flashjolt.kernels import kernel
import flashjolt.kernels.reference as ref
from flashjolt.integration.pre_rope_capture import apply_rope_to_k
from flashjolt.residuals._quant import pack, quant_range, unpack
from flashjolt.residuals.jl_rotated import JLRotatedResidual

from conftest import requires_cuda


def _payload_from_encoded(encoded, enc: JLRotatedResidual, orig_shape) -> ResidualPayload:
    p = encoded.payload
    rotation = enc._rotation(orig_shape[-1], p.packed.device, torch.float32)
    return canonicalize_residual_payload(
        packed=p.packed,
        scale=p.scale,
        bits=p.bits,
        numel=p.numel,
        rotation=rotation,
        orig_shape=orig_shape,
    )


def _rotary_table(T: int, head_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    pos = torch.arange(T, dtype=torch.float32)
    inv_freq = 1.0 / (10000 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


def _build_group(
    n_layers: int,
    n_kv: int,
    T: int,
    head_dim: int,
    r_t_k: int,
    r_d_k: int,
    r_t_v: int,
    r_d_v: int,
    bits_k: int,
    bits_v: int,
    seed: int = 0,
    n_q: int | None = None,
) -> tuple[FactorizedKVGroup, torch.Tensor, torch.Tensor, dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    g = torch.Generator().manual_seed(seed)
    X_k = torch.randn(n_layers, n_kv, T, head_dim, generator=g, dtype=torch.float32)
    X_v = torch.randn(n_layers, n_kv, T, head_dim, generator=g, dtype=torch.float32)

    approx_k = Tucker2Partial().fit(X_k, (n_layers, n_kv, r_t_k, r_d_k))
    approx_v = Tucker2Partial().fit(X_v, (n_layers, n_kv, r_t_v, r_d_v))
    tucker_k = canonicalize_tucker_factors(approx_k.core, approx_k.factors[2], approx_k.factors[3])
    tucker_v = canonicalize_tucker_factors(approx_v.core, approx_v.factors[2], approx_v.factors[3])

    Xk_recon = approx_k.reconstruct()
    Xv_recon = approx_v.reconstruct()

    layout = GroupLayout(groups=[list(range(n_layers))])
    residual_k: dict[int, ResidualPayload | None] = {}
    residual_v: dict[int, ResidualPayload | None] = {}
    expected_k: dict[int, torch.Tensor] = {}
    expected_v: dict[int, torch.Tensor] = {}
    for slot in range(n_layers):
        if bits_k > 0:
            E = X_k[slot] - Xk_recon[slot]
            enc = JLRotatedResidual(bits=bits_k, seed=seed * 100 + slot)
            encoded = enc.encode(E)
            residual_k[slot] = _payload_from_encoded(encoded, enc, tuple(E.shape))
            expected_k[slot] = Xk_recon[slot] + enc.decode(encoded)
        else:
            residual_k[slot] = None
            expected_k[slot] = Xk_recon[slot]
        if bits_v > 0:
            E = X_v[slot] - Xv_recon[slot]
            enc = JLRotatedResidual(bits=bits_v, seed=seed * 100 + slot + 7)
            encoded = enc.encode(E)
            residual_v[slot] = _payload_from_encoded(encoded, enc, tuple(E.shape))
            expected_v[slot] = Xv_recon[slot] + enc.decode(encoded)
        else:
            residual_v[slot] = None
            expected_v[slot] = Xv_recon[slot]

    head_map = HeadMap(num_query_heads=n_q or n_kv, num_kv_heads=n_kv)
    group = FactorizedKVGroup(
        layout=layout,
        tucker_k=tucker_k,
        tucker_v=tucker_v,
        residual_k=residual_k,
        residual_v=residual_v,
        head_map=head_map,
    )
    group.validate()
    return group, X_k, X_v, expected_k, expected_v


def _dense_attention_reference(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    head_map: HeadMap,
    scale: float,
    causal: bool,
    query_positions: torch.Tensor,
    key_positions: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    n_q, T_q, D = Q.shape
    out = torch.empty_like(Q)
    for kv_head in range(head_map.num_kv_heads):
        q_heads = head_map.query_heads_for_kv(kv_head)
        Qh = Q[q_heads]
        Kh, Vh = K[kv_head], V[kv_head]
        scores = torch.einsum("rtd,sd->rts", Qh, Kh) * scale
        if causal:
            allowed = query_positions.unsqueeze(-1) >= key_positions.unsqueeze(0)
            scores = scores.masked_fill(~allowed.unsqueeze(0), float("-inf"))
        if attn_mask is not None:
            if attn_mask.dim() == 2:
                scores = scores + attn_mask.unsqueeze(0)
            else:
                scores = scores + attn_mask[q_heads]
        probs = torch.softmax(scores, dim=-1)
        out[q_heads] = torch.einsum("rts,sd->rtd", probs, Vh)
    return out


def test_group_layout_rejects_duplicate_layer():
    with pytest.raises(ValueError):
        GroupLayout(groups=[[0, 1], [1, 2]]).validate()


def test_group_layout_rejects_empty_group():
    with pytest.raises(ValueError):
        GroupLayout(groups=[[0], []]).validate()


def test_tucker_group_factors_rejects_noncontiguous_token_factor():
    core = torch.randn(1, 2, 4, 4, dtype=torch.bfloat16)
    token_factor = torch.randn(10, 8, dtype=torch.bfloat16)[:, :4]
    feature_factor = torch.randn(4, 4, dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        TuckerGroupFactors(core=core, token_factor=token_factor, feature_factor=feature_factor).validate()


def test_tucker_group_factors_rejects_wrong_dtype():
    core = torch.randn(1, 2, 4, 4).half()
    token_factor = torch.randn(10, 4, dtype=torch.bfloat16)
    feature_factor = torch.randn(4, 4, dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        TuckerGroupFactors(core=core, token_factor=token_factor, feature_factor=feature_factor).validate()


def test_tucker_group_factors_rejects_rank_mismatch():
    core = torch.randn(1, 2, 4, 5, dtype=torch.bfloat16).contiguous()
    token_factor = torch.randn(10, 4, dtype=torch.bfloat16).contiguous()
    feature_factor = torch.randn(6, 3, dtype=torch.bfloat16).contiguous()
    with pytest.raises(ValueError):
        TuckerGroupFactors(core=core, token_factor=token_factor, feature_factor=feature_factor).validate()


def test_residual_payload_rejects_bad_bits():
    with pytest.raises(ValueError):
        ResidualPayload(
            packed=torch.zeros(4, dtype=torch.uint8),
            scale=torch.zeros(2, 3, dtype=torch.float32),
            bits=3,
            numel=6,
            rotation=torch.eye(2, dtype=torch.float32),
            orig_shape=(2, 3, 2),
        ).validate()


def test_residual_payload_rejects_mismatched_scale_shape():
    with pytest.raises(ValueError):
        ResidualPayload(
            packed=torch.zeros(6, dtype=torch.uint8),
            scale=torch.zeros(2, 2, dtype=torch.float32),
            bits=8,
            numel=6,
            rotation=torch.eye(2, dtype=torch.float32),
            orig_shape=(2, 3, 2),
        ).validate()


def test_head_map_rejects_non_multiple():
    with pytest.raises(ValueError):
        HeadMap(num_query_heads=10, num_kv_heads=3).validate()


def test_head_map_gqa_and_mha_conventions():
    mistral = HeadMap(num_query_heads=32, num_kv_heads=8)
    assert mistral.group_size() == 4
    assert mistral.query_heads_for_kv(7) == [28, 29, 30, 31]

    llama = HeadMap(num_query_heads=40, num_kv_heads=40)
    assert llama.group_size() == 1
    assert llama.query_heads_for_kv(17) == [17]


@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize(
    "numel,start,end",
    [
        (256, 0, 256),
        (256, 10, 200),
        (130, 0, 130),
        (130, 5, 130),
        (130, 0, 77),
        (37, 0, 37),
        (37, 3, 29),
    ],
)
def test_unpack_block_matches_full_unpack_slice(bits, numel, start, end):
    qmin, qmax = quant_range(bits)
    g = torch.Generator().manual_seed(0)
    codes = torch.randint(qmin, qmax + 1, (numel,), generator=g).to(torch.int8)
    packed = pack(codes, bits).reshape(-1)
    full = unpack(packed, bits, numel)
    block = unpack_block(packed, bits, numel, start, end)
    assert torch.equal(full[start:end], block), f"bits={bits} numel={numel} [{start}:{end}]"


@pytest.mark.parametrize("bits", [0, 2, 4, 8])
def test_reconstruct_dense_matches_production_within_ulp_tolerance(bits):
    n_layers, n_kv, T, head_dim = 3, 2, 37, 17
    r_t, r_d = 5, 6
    g = torch.Generator().manual_seed(3)
    X = torch.randn(n_layers, n_kv, T, head_dim, generator=g, dtype=torch.float32)
    approx = Tucker2Partial().fit(X, (n_layers, n_kv, r_t, r_d))
    tucker = canonicalize_tucker_factors(approx.core, approx.factors[2], approx.factors[3])
    X_recon = approx.reconstruct()

    for slot in range(n_layers):
        if bits == 0:
            residual = None
            expected = X_recon[slot]
        else:
            E = X[slot] - X_recon[slot]
            enc = JLRotatedResidual(bits=bits, seed=slot)
            encoded = enc.encode(E)
            residual = _payload_from_encoded(encoded, enc, tuple(E.shape))
            expected = X_recon[slot] + enc.decode(encoded)
        got = reconstruct_dense(tucker, residual, slot)
        _assert_close_bf16_reconstruction(
            got, expected,
            label=f"bits={bits} slot={slot}: reference reconstruction vs production",
        )


def test_reconstruct_dense_asymmetric_kv_ranks():
    group, X_k, X_v, expected_k, expected_v = _build_group(
        n_layers=2, n_kv=3, T=29, head_dim=13,
        r_t_k=4, r_d_k=5, r_t_v=9, r_d_v=11,
        bits_k=4, bits_v=0, seed=42,
    )
    assert group.tucker_k.token_rank == 4 and group.tucker_k.feature_rank == 5
    assert group.tucker_v.token_rank == 9 and group.tucker_v.feature_rank == 11
    for slot in range(2):
        got_k = reconstruct_dense(group.tucker_k, group.residual_k[slot], slot)
        got_v = reconstruct_dense(group.tucker_v, group.residual_v[slot], slot)
        assert got_k.shape == X_k[slot].shape
        assert got_v.shape == X_v[slot].shape
        _assert_close_bf16_reconstruction(got_k, expected_k[slot], label=f"asymmetric K slot={slot}")
        _assert_close_bf16_reconstruction(got_v, expected_v[slot], label=f"asymmetric V slot={slot}")


@pytest.mark.parametrize("bits", [0, 2, 4, 8])
def test_block_reconstruction_matches_dense_slices(bits):
    group, _X_k, _X_v, _exp_k, _exp_v = _build_group(
        n_layers=2, n_kv=3, T=53, head_dim=11,
        r_t_k=6, r_d_k=5, r_t_v=4, r_d_v=7,
        bits_k=bits, bits_v=bits, seed=9,
    )
    T = group.tucker_k.seq_len
    for slot in range(2):
        dense_k = reconstruct_dense(group.tucker_k, group.residual_k[slot], slot)
        dense_v = reconstruct_dense(group.tucker_v, group.residual_v[slot], slot)
        for kv_head in range(3):
            for t0 in range(0, T, 17):
                t1 = min(t0 + 17, T)
                blk_k = _reconstruct_block(group.tucker_k, group.residual_k[slot], slot, kv_head, t0, t1)
                blk_v = _reconstruct_block(group.tucker_v, group.residual_v[slot], slot, kv_head, t0, t1)
                torch.testing.assert_close(blk_k, dense_k[kv_head, t0:t1], rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(blk_v, dense_v[kv_head, t0:t1], rtol=1e-5, atol=1e-6)


def test_rope_block_matches_apply_rope_to_k():
    n_kv, T, head_dim = 2, 40, 8
    g = torch.Generator().manual_seed(5)
    K = torch.randn(1, n_kv, T, head_dim, generator=g, dtype=torch.float32)
    cos, sin = _rotary_table(T, head_dim)
    full = apply_rope_to_k(K, cos.unsqueeze(0), sin.unsqueeze(0), unsqueeze_dim=1)

    block_size = 13
    for kv_head in range(n_kv):
        pieces = []
        for t0 in range(0, T, block_size):
            t1 = min(t0 + block_size, T)
            pieces.append(_rope_block(K[0, kv_head, t0:t1], cos[t0:t1], sin[t0:t1]))
        got = torch.cat(pieces, dim=0)
        torch.testing.assert_close(got, full[0, kv_head], rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize(
    "n_q,n_kv,head_dim",
    [
        (32, 8, 16),
        (40, 40, 16),
    ],
)
def test_attention_on_factors_matches_dense_prefill_only(n_q, n_kv, head_dim):
    T = 67
    group, _X_k, _X_v, _exp_k, _exp_v = _build_group(
        n_layers=1, n_kv=n_kv, T=T, head_dim=head_dim,
        r_t_k=9, r_d_k=7, r_t_v=11, r_d_v=6,
        bits_k=4, bits_v=8, seed=11, n_q=n_q,
    )
    layer_idx = slot = 0

    g = torch.Generator().manual_seed(12)
    Q = torch.randn(n_q, T, head_dim, generator=g, dtype=torch.float32)
    cos, sin = _rotary_table(T, head_dim)
    scale = 1.0 / (head_dim ** 0.5)
    positions = torch.arange(T)

    attn = AttentionInputs(
        query=Q, query_positions=positions, cos=cos, sin=sin, scale=scale, causal=True
    )
    out = attention_on_factors(group, layer_idx, attn, block_size=17)

    dense_k = reconstruct_dense_k_post_rope(group.tucker_k, group.residual_k[slot], slot, cos, sin)
    dense_v = reconstruct_dense(group.tucker_v, group.residual_v[slot], slot)
    expected = _dense_attention_reference(Q, dense_k, dense_v, group.head_map, scale, True, positions, positions)

    torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-5)


def test_attention_on_factors_zero_residual_both_sides():
    n_q, n_kv, head_dim, T = 16, 4, 12, 50
    group, _X_k, _X_v, _exp_k, _exp_v = _build_group(
        n_layers=1, n_kv=n_kv, T=T, head_dim=head_dim,
        r_t_k=8, r_d_k=6, r_t_v=8, r_d_v=6,
        bits_k=0, bits_v=0, seed=13, n_q=n_q,
    )
    assert group.residual_k[0] is None and group.residual_v[0] is None
    layer_idx = slot = 0

    g = torch.Generator().manual_seed(14)
    Q = torch.randn(n_q, T, head_dim, generator=g, dtype=torch.float32)
    cos, sin = _rotary_table(T, head_dim)
    scale = 1.0 / (head_dim ** 0.5)
    positions = torch.arange(T)

    attn = AttentionInputs(query=Q, query_positions=positions, cos=cos, sin=sin, scale=scale, causal=True)
    out = attention_on_factors(group, layer_idx, attn, block_size=23)

    dense_k = reconstruct_dense_k_post_rope(group.tucker_k, None, slot, cos, sin)
    dense_v = reconstruct_dense(group.tucker_v, None, slot)
    expected = _dense_attention_reference(Q, dense_k, dense_v, group.head_map, scale, True, positions, positions)
    torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-5)


def test_attention_on_factors_with_dense_tail_matches_concat_dense():
    n_q, n_kv, head_dim, T, T_tail = 16, 4, 14, 45, 6
    group, _X_k, _X_v, _exp_k, _exp_v = _build_group(
        n_layers=1, n_kv=n_kv, T=T, head_dim=head_dim,
        r_t_k=10, r_d_k=8, r_t_v=7, r_d_v=9,
        bits_k=4, bits_v=2, seed=17, n_q=n_q,
    )
    layer_idx = slot = 0
    cos, sin = _rotary_table(T, head_dim)
    scale = 1.0 / (head_dim ** 0.5)

    g = torch.Generator().manual_seed(18)
    Q = torch.randn(n_q, T_tail, head_dim, generator=g, dtype=torch.float32)
    tail_k = torch.randn(n_kv, T_tail, head_dim, generator=g, dtype=torch.float32)
    tail_v = torch.randn(n_kv, T_tail, head_dim, generator=g, dtype=torch.float32)
    query_positions = torch.arange(T, T + T_tail)

    attn = AttentionInputs(
        query=Q, query_positions=query_positions, cos=cos, sin=sin, scale=scale,
        causal=True, tail_k=tail_k, tail_v=tail_v,
    )
    out = attention_on_factors(group, layer_idx, attn, block_size=13)

    dense_k_prefill = reconstruct_dense_k_post_rope(group.tucker_k, group.residual_k[slot], slot, cos, sin)
    dense_v_prefill = reconstruct_dense(group.tucker_v, group.residual_v[slot], slot)
    dense_k_full = torch.cat([dense_k_prefill, tail_k], dim=1)
    dense_v_full = torch.cat([dense_v_prefill, tail_v], dim=1)
    all_key_positions = torch.arange(T + T_tail)

    expected = _dense_attention_reference(
        Q, dense_k_full, dense_v_full, group.head_map, scale, True, query_positions, all_key_positions
    )
    torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-5)


def test_attention_on_factors_zero_length_tail_equals_none_tail():
    n_q, n_kv, head_dim, T = 4, 2, 8, 20
    group, _X_k, _X_v, _exp_k, _exp_v = _build_group(
        n_layers=1, n_kv=n_kv, T=T, head_dim=head_dim,
        r_t_k=4, r_d_k=4, r_t_v=4, r_d_v=4,
        bits_k=4, bits_v=0, seed=40, n_q=n_q,
    )
    layer_idx = 0
    g = torch.Generator().manual_seed(41)
    Q = torch.randn(n_q, T, head_dim, generator=g, dtype=torch.float32)
    cos, sin = _rotary_table(T, head_dim)
    scale = 1.0 / (head_dim ** 0.5)
    positions = torch.arange(T)

    attn_none = AttentionInputs(
        query=Q, query_positions=positions, cos=cos, sin=sin, scale=scale, causal=True,
    )
    zero_tail_k = torch.empty(n_kv, 0, head_dim, dtype=torch.float32)
    zero_tail_v = torch.empty(n_kv, 0, head_dim, dtype=torch.float32)
    attn_zero_tail = AttentionInputs(
        query=Q, query_positions=positions, cos=cos, sin=sin, scale=scale, causal=True,
        tail_k=zero_tail_k, tail_v=zero_tail_v,
    )
    attn_zero_tail.validate(n_q, n_kv, head_dim, T)

    out_none = attention_on_factors(group, layer_idx, attn_none, block_size=7)
    out_zero_tail = attention_on_factors(group, layer_idx, attn_zero_tail, block_size=7)

    assert torch.equal(out_none, out_zero_tail), (
        "a zero-length dense tail must produce bit-exact identical output to "
        "tail_k=None -- both must skip the tail step entirely"
    )


def test_attention_on_factors_never_materializes_full_dense_kv(monkeypatch):

    n_q, n_kv, head_dim, T, block_size = 8, 2, 10, 200, 32
    group, _X_k, _X_v, _exp_k, _exp_v = _build_group(
        n_layers=1, n_kv=n_kv, T=T, head_dim=head_dim,
        r_t_k=6, r_d_k=5, r_t_v=6, r_d_v=5,
        bits_k=4, bits_v=4, seed=21, n_q=n_q,
    )
    layer_idx = 0
    cos, sin = _rotary_table(T, head_dim)
    Q = torch.randn(n_q, T, head_dim, dtype=torch.float32)
    attn = AttentionInputs(
        query=Q, query_positions=torch.arange(T), cos=cos, sin=sin,
        scale=1.0 / (head_dim ** 0.5), causal=True,
    )

    seen_max_numel = {"value": 0}
    orig = ref._reconstruct_block

    def _spy(*args, **kwargs):
        result = orig(*args, **kwargs)
        seen_max_numel["value"] = max(seen_max_numel["value"], result.numel())
        return result

    monkeypatch.setattr(ref, "_reconstruct_block", _spy)
    ref.attention_on_factors(group, layer_idx, attn, block_size=block_size)

    assert seen_max_numel["value"] > 0, "instrumentation never fired"
    assert seen_max_numel["value"] <= block_size * head_dim, (
        f"reconstruction helper materialized {seen_max_numel['value']} elements, "
        f"exceeding the block bound {block_size * head_dim}"
    )
    assert seen_max_numel["value"] < T * head_dim, (
        "reconstruction helper materialized a full-T-sized tensor"
    )


def _peak_live_bytes(fn) -> int:
    with torch.profiler.profile(profile_memory=True) as prof:
        fn()
    events = sorted(prof.events(), key=lambda e: e.time_range.start)
    running = 0
    peak = 0
    for e in events:
        running += e.self_cpu_memory_usage
        peak = max(peak, running)
    return peak


@pytest.mark.parametrize(
    "n_q,n_kv,head_dim,block_size,bits",
    [
        (8, 2, 10, 32, 4),
        (32, 8, 16, 64, 8),
        (16, 4, 12, 16, 2),
    ],
)
def test_attention_on_factors_peak_memory_is_block_bounded(n_q, n_kv, head_dim, block_size, bits):

    T_q = 4

    def _make(T):
        group, _X_k, _X_v, _exp_k, _exp_v = _build_group(
            n_layers=1, n_kv=n_kv, T=T, head_dim=head_dim,
            r_t_k=6, r_d_k=5, r_t_v=6, r_d_v=5,
            bits_k=bits, bits_v=bits, seed=21, n_q=n_q,
        )
        cos, sin = _rotary_table(T, head_dim)
        Q = torch.randn(n_q, T_q, head_dim, dtype=torch.float32)
        positions = torch.arange(T, T + T_q)
        attn = AttentionInputs(
            query=Q, query_positions=positions, cos=cos, sin=sin,
            scale=1.0 / (head_dim ** 0.5), causal=True,
        )
        return group, attn

    T_small, T_large = 200, 3200
    group_small, attn_small = _make(T_small)
    group_large, attn_large = _make(T_large)

    peak_small = _peak_live_bytes(
        lambda: ref.attention_on_factors(group_small, 0, attn_small, block_size=block_size)
    )
    peak_large = _peak_live_bytes(
        lambda: ref.attention_on_factors(group_large, 0, attn_large, block_size=block_size)
    )

    BYTES_CEILING = 8
    SAFETY = 64
    bound = SAFETY * (block_size + T_q) * head_dim * BYTES_CEILING

    assert peak_small > 0 and peak_large > 0, "profiler instrumentation never fired"
    assert peak_small <= bound, (
        f"T={T_small}: peak live memory {peak_small} bytes exceeds the "
        f"T-independent bound {bound} bytes"
    )
    assert peak_large <= bound, (
        f"T={T_large}: peak live memory {peak_large} bytes exceeds the "
        f"T-independent bound {bound} bytes -- suspected O(T) allocation"
    )
    assert peak_large <= peak_small * 2.0, (
        f"peak live memory grew from {peak_small} bytes (T={T_small}) to "
        f"{peak_large} bytes (T={T_large}, {T_large // T_small}x larger) -- "
        f"attention_on_factors is materializing memory proportional to the "
        f"compressed prefill length T, not just the block size"
    )


def test_real_local_kv_reconstruction_and_attention(real_local_kv):
    layer_idx = sorted(real_local_kv)[0]
    K = real_local_kv[layer_idx]["k"]
    V = real_local_kv[layer_idx]["v"]
    n_kv, T, head_dim = K.shape
    assert n_kv > 0 and head_dim > 0, "expected a real GQA/MHA KV shape"

    X_k, X_v = K.unsqueeze(0), V.unsqueeze(0)
    ranks_k = (1, n_kv, min(32, T), min(64, head_dim))
    ranks_v = (1, n_kv, min(48, T), min(96, head_dim))
    approx_k = Tucker2Partial().fit(X_k, ranks_k)
    approx_v = Tucker2Partial().fit(X_v, ranks_v)
    tucker_k = canonicalize_tucker_factors(approx_k.core, approx_k.factors[2], approx_k.factors[3])
    tucker_v = canonicalize_tucker_factors(approx_v.core, approx_v.factors[2], approx_v.factors[3])

    bits_k, bits_v = 4, 8
    E_k = X_k[0] - approx_k.reconstruct()[0]
    E_v = X_v[0] - approx_v.reconstruct()[0]
    enc_k = JLRotatedResidual(bits=bits_k, seed=0)
    enc_v = JLRotatedResidual(bits=bits_v, seed=1)
    encoded_k = enc_k.encode(E_k)
    encoded_v = enc_v.encode(E_v)
    residual_k = _payload_from_encoded(encoded_k, enc_k, tuple(E_k.shape))
    residual_v = _payload_from_encoded(encoded_v, enc_v, tuple(E_v.shape))

    layout = GroupLayout(groups=[[layer_idx]])
    n_q = n_kv * 4
    head_map = HeadMap(num_query_heads=n_q, num_kv_heads=n_kv)
    group = FactorizedKVGroup(
        layout=layout, tucker_k=tucker_k, tucker_v=tucker_v,
        residual_k={layer_idx: residual_k}, residual_v={layer_idx: residual_v},
        head_map=head_map,
    )
    group.validate()

    expected_k = approx_k.reconstruct()[0] + enc_k.decode(encoded_k)
    expected_v = approx_v.reconstruct()[0] + enc_v.decode(encoded_v)
    got_k = reconstruct_dense(tucker_k, residual_k, 0)
    got_v = reconstruct_dense(tucker_v, residual_v, 0)
    _assert_close_bf16_reconstruction(got_k, expected_k, label="real Mistral K reconstruction")
    _assert_close_bf16_reconstruction(got_v, expected_v, label="real Mistral V reconstruction")

    g = torch.Generator().manual_seed(0)
    Q = torch.randn(n_q, T, head_dim, generator=g, dtype=torch.float32)
    cos, sin = _rotary_table(T, head_dim)
    scale = 1.0 / (head_dim ** 0.5)
    positions = torch.arange(T)

    attn = AttentionInputs(query=Q, query_positions=positions, cos=cos, sin=sin, scale=scale, causal=True)
    out = attention_on_factors(group, layer_idx, attn, block_size=37)

    dense_k_post = reconstruct_dense_k_post_rope(tucker_k, residual_k, 0, cos, sin)
    expected = _dense_attention_reference(Q, dense_k_post, got_v, head_map, scale, True, positions, positions)
    torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-5)


def _minimal_attn_inputs(T_q=3, T=5, head_dim=4, **overrides):
    defaults = dict(
        query=torch.randn(2, T_q, head_dim, dtype=torch.float32),
        query_positions=torch.arange(T_q, dtype=torch.int64),
        cos=torch.randn(T, head_dim, dtype=torch.float32),
        sin=torch.randn(T, head_dim, dtype=torch.float32),
        scale=1.0,
        causal=True,
    )
    defaults.update(overrides)
    return AttentionInputs(**defaults)


def test_attention_inputs_validate_accepts_well_formed_inputs():
    attn = _minimal_attn_inputs()
    attn.validate(num_query_heads=2, num_kv_heads=2, head_dim=4, seq_len=5)


def test_attention_inputs_validate_rejects_query_head_count_mismatch():
    attn = _minimal_attn_inputs()
    with pytest.raises(ValueError):
        attn.validate(num_query_heads=1, num_kv_heads=1, head_dim=4, seq_len=5)


def test_attention_inputs_validate_rejects_query_positions_not_1d():
    attn = _minimal_attn_inputs(query_positions=torch.arange(3, dtype=torch.int64).unsqueeze(-1))
    with pytest.raises(ValueError):
        attn.validate(num_query_heads=2, num_kv_heads=2, head_dim=4, seq_len=5)


def test_attention_inputs_validate_rejects_query_positions_wrong_dtype():
    attn = _minimal_attn_inputs(query_positions=torch.arange(3, dtype=torch.int32))
    with pytest.raises(ValueError):
        attn.validate(num_query_heads=2, num_kv_heads=2, head_dim=4, seq_len=5)


def test_attention_inputs_validate_rejects_non_3d_tail():
    tail = torch.randn(2, 4, dtype=torch.float32)
    attn = _minimal_attn_inputs(tail_k=tail, tail_v=tail.clone())
    with pytest.raises(ValueError):
        attn.validate(num_query_heads=2, num_kv_heads=2, head_dim=4, seq_len=5)


def test_attention_inputs_validate_accepts_2d_mask():
    T_q, T = 3, 5
    mask = torch.zeros(T_q, T, dtype=torch.float32)
    attn = _minimal_attn_inputs(T_q=T_q, T=T, attn_mask=mask)
    attn.validate(num_query_heads=2, num_kv_heads=2, head_dim=4, seq_len=T)


def test_attention_inputs_validate_accepts_3d_per_head_mask():
    T_q, T, n_q = 3, 5, 2
    mask = torch.zeros(n_q, T_q, T, dtype=torch.float32)
    attn = _minimal_attn_inputs(T_q=T_q, T=T, attn_mask=mask)
    attn.validate(num_query_heads=n_q, num_kv_heads=2, head_dim=4, seq_len=T)


def test_attention_inputs_validate_rejects_4d_mask():
    T_q, T = 3, 5
    mask = torch.zeros(1, 2, T_q, T, dtype=torch.float32)
    attn = _minimal_attn_inputs(T_q=T_q, T=T, attn_mask=mask)
    with pytest.raises(ValueError):
        attn.validate(num_query_heads=2, num_kv_heads=2, head_dim=4, seq_len=T)


def test_attention_inputs_validate_rejects_3d_mask_wrong_head_count():
    T_q, T = 1, 2
    mask = torch.zeros(4, T_q, T, dtype=torch.float32)
    attn = _minimal_attn_inputs(T_q=T_q, T=T, head_dim=4, attn_mask=mask)
    with pytest.raises(ValueError):
        attn.validate(num_query_heads=2, num_kv_heads=1, head_dim=4, seq_len=T)


def test_attention_inputs_validate_rejects_mask_wrong_total_length():
    T_q, T = 3, 5
    mask = torch.zeros(T_q, T + 1, dtype=torch.float32)
    attn = _minimal_attn_inputs(T_q=T_q, T=T, attn_mask=mask)
    with pytest.raises(ValueError):
        attn.validate(num_query_heads=2, num_kv_heads=2, head_dim=4, seq_len=T)


def test_attention_inputs_validate_rejects_device_mismatch():
    attn = _minimal_attn_inputs(sin=torch.randn(5, 4, dtype=torch.float32).to("meta"))
    with pytest.raises(ValueError):
        attn.validate(num_query_heads=2, num_kv_heads=2, head_dim=4, seq_len=5)


def _minimal_tucker(num_slots=1, num_kv=1, token_rank=1, feature_rank=1, T=2, head_dim=2):
    core = torch.zeros(num_slots, num_kv, token_rank, feature_rank, dtype=torch.bfloat16)
    token_factor = torch.zeros(T, token_rank, dtype=torch.bfloat16)
    feature_factor = torch.zeros(head_dim, feature_rank, dtype=torch.bfloat16)
    return TuckerGroupFactors(core=core, token_factor=token_factor, feature_factor=feature_factor)


def test_factorized_kv_group_rejects_k_v_slot_count_mismatch():
    tucker_k = _minimal_tucker(num_slots=2)
    tucker_v = _minimal_tucker(num_slots=1)
    group = FactorizedKVGroup(
        layout=GroupLayout(groups=[[0, 1]]),
        tucker_k=tucker_k, tucker_v=tucker_v,
        residual_k={0: None, 1: None}, residual_v={0: None, 1: None},
        head_map=HeadMap(num_query_heads=1, num_kv_heads=1),
    )
    with pytest.raises(ValueError):
        group.validate()


def test_factorized_kv_group_rejects_multiple_layout_groups():
    tucker_k = _minimal_tucker(num_slots=1)
    tucker_v = _minimal_tucker(num_slots=1)
    group = FactorizedKVGroup(
        layout=GroupLayout(groups=[[0], [1]]),
        tucker_k=tucker_k, tucker_v=tucker_v,
        residual_k={0: None, 1: None}, residual_v={0: None, 1: None},
        head_map=HeadMap(num_query_heads=1, num_kv_heads=1),
    )
    with pytest.raises(ValueError):
        group.validate()


def test_factorized_kv_group_rejects_missing_residual_entry():
    tucker_k = _minimal_tucker(num_slots=2)
    tucker_v = _minimal_tucker(num_slots=2)
    group = FactorizedKVGroup(
        layout=GroupLayout(groups=[[0, 1]]),
        tucker_k=tucker_k, tucker_v=tucker_v,
        residual_k={0: None},
        residual_v={0: None, 1: None},
        head_map=HeadMap(num_query_heads=1, num_kv_heads=1),
    )
    with pytest.raises(ValueError):
        group.validate()


def test_residual_payload_rejects_nonempty_packed_at_bits_zero():
    with pytest.raises(ValueError):
        ResidualPayload(
            packed=torch.zeros(4, dtype=torch.uint8),
            scale=torch.zeros(0, dtype=torch.float32),
            bits=0,
            numel=0,
            rotation=torch.eye(2, dtype=torch.float32),
            orig_shape=(1, 1, 2),
        ).validate()


def test_residual_payload_rejects_nonempty_scale_at_bits_zero():
    with pytest.raises(ValueError):
        ResidualPayload(
            packed=torch.zeros(0, dtype=torch.uint8),
            scale=torch.zeros(1, 1, dtype=torch.float32),
            bits=0,
            numel=0,
            rotation=torch.eye(2, dtype=torch.float32),
            orig_shape=(1, 1, 2),
        ).validate()


def test_residual_payload_accepts_empty_packed_and_scale_at_bits_zero():
    ResidualPayload(
        packed=torch.zeros(0, dtype=torch.uint8),
        scale=torch.zeros(0, dtype=torch.float32),
        bits=0,
        numel=0,
        rotation=torch.eye(2, dtype=torch.float32),
        orig_shape=(1, 1, 2),
    ).validate()


def test_softmax_denominator_invariant_catches_corrupted_accumulator():

    ref._assert_softmax_denominator_invariants(torch.zeros(2, 3), torch.zeros(2, 3, 4))
    ref._assert_softmax_denominator_invariants(torch.ones(2, 3), torch.randn(2, 3, 4))

    with pytest.raises(AssertionError):
        ref._assert_softmax_denominator_invariants(torch.zeros(1, 1), torch.ones(1, 1, 4))

    with pytest.raises(AssertionError):
        ref._assert_softmax_denominator_invariants(
            torch.full((1, 1), -1.0), torch.zeros(1, 1, 4)
        )

    with pytest.raises(AssertionError):
        ref._assert_softmax_denominator_invariants(
            torch.full((1, 1), float("nan")), torch.zeros(1, 1, 4)
        )


def test_attention_on_factors_masked_first_block_then_valid_negative_logit(monkeypatch):

    n_q, n_kv, head_dim, T = 1, 1, 2, 2
    group, _X_k, _X_v, _exp_k, _exp_v = _build_group(
        n_layers=1, n_kv=n_kv, T=T, head_dim=head_dim,
        r_t_k=1, r_d_k=1, r_t_v=1, r_d_v=1,
        bits_k=0, bits_v=0, seed=30, n_q=n_q,
    )
    layer_idx = 0

    def fake_reconstruct_block(tucker, residual, slot, kv_head, t_start, t_end):
        is_k = tucker is group.tucker_k
        if t_start == 0:
            return torch.zeros(t_end - t_start, head_dim, dtype=torch.float32)
        return (
            torch.tensor([[-1000.0, 0.0]], dtype=torch.float32)
            if is_k
            else torch.tensor([[3.0, 4.0]], dtype=torch.float32)
        )

    monkeypatch.setattr(ref, "_reconstruct_block", fake_reconstruct_block)

    Q = torch.tensor([[[1.0, 0.0]]])
    cos = torch.ones(T, head_dim, dtype=torch.float32)
    sin = torch.zeros(T, head_dim, dtype=torch.float32)
    mask = torch.tensor([[float("-inf"), 0.0]])

    attn = AttentionInputs(
        query=Q, query_positions=torch.tensor([0], dtype=torch.int64),
        cos=cos, sin=sin, scale=1.0, causal=False, attn_mask=mask,
    )
    out = ref.attention_on_factors(group, layer_idx, attn, block_size=1)

    torch.testing.assert_close(out[0, 0], torch.tensor([3.0, 4.0]), rtol=1e-6, atol=1e-6)
    assert not torch.isnan(out).any()


def test_attention_on_factors_entirely_masked_row_returns_zeros():
    n_q, n_kv, head_dim, T = 2, 1, 4, 4
    group, _X_k, _X_v, _exp_k, _exp_v = _build_group(
        n_layers=1, n_kv=n_kv, T=T, head_dim=head_dim,
        r_t_k=2, r_d_k=2, r_t_v=2, r_d_v=2,
        bits_k=0, bits_v=0, seed=31, n_q=n_q,
    )
    layer_idx = slot = 0
    g = torch.Generator().manual_seed(32)
    Q = torch.randn(n_q, 1, head_dim, generator=g, dtype=torch.float32)
    cos, sin = _rotary_table(T, head_dim)
    scale = 1.0 / (head_dim ** 0.5)
    positions = torch.tensor([0], dtype=torch.int64)

    mask = torch.zeros(n_q, 1, T, dtype=torch.float32)
    mask[0, 0, :] = float("-inf")

    attn = AttentionInputs(
        query=Q, query_positions=positions,
        cos=cos, sin=sin, scale=scale, causal=False, attn_mask=mask,
    )
    out = attention_on_factors(group, layer_idx, attn, block_size=2)

    assert not torch.isnan(out).any(), "fully-masked row must not produce NaN"
    torch.testing.assert_close(out[0, 0], torch.zeros(head_dim), rtol=0, atol=0)

    dense_k = reconstruct_dense_k_post_rope(group.tucker_k, group.residual_k[slot], slot, cos, sin)
    dense_v = reconstruct_dense(group.tucker_v, group.residual_v[slot], slot)
    expected = _dense_attention_reference(
        Q, dense_k, dense_v, group.head_map, scale, False, positions, torch.arange(T), attn_mask=mask
    )
    torch.testing.assert_close(out[1], expected[1], rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize(
    "n_q,n_kv,head_dim",
    [
        (32, 8, 16),
        (40, 40, 16),
    ],
)
def test_attention_on_factors_2d_mask_matches_dense(n_q, n_kv, head_dim):
    T = 40
    group, _X_k, _X_v, _exp_k, _exp_v = _build_group(
        n_layers=1, n_kv=n_kv, T=T, head_dim=head_dim,
        r_t_k=8, r_d_k=6, r_t_v=8, r_d_v=6,
        bits_k=4, bits_v=8, seed=23, n_q=n_q,
    )
    layer_idx = slot = 0
    g = torch.Generator().manual_seed(24)
    Q = torch.randn(n_q, T, head_dim, generator=g, dtype=torch.float32)
    cos, sin = _rotary_table(T, head_dim)
    scale = 1.0 / (head_dim ** 0.5)
    positions = torch.arange(T)

    mask = torch.zeros(T, T, dtype=torch.float32)
    mask[:, 1::3] = float("-inf")

    attn = AttentionInputs(
        query=Q, query_positions=positions, cos=cos, sin=sin, scale=scale,
        causal=True, attn_mask=mask,
    )
    out = attention_on_factors(group, layer_idx, attn, block_size=17)

    dense_k = reconstruct_dense_k_post_rope(group.tucker_k, group.residual_k[slot], slot, cos, sin)
    dense_v = reconstruct_dense(group.tucker_v, group.residual_v[slot], slot)
    expected = _dense_attention_reference(
        Q, dense_k, dense_v, group.head_map, scale, True, positions, positions, attn_mask=mask
    )
    torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize(
    "n_q,n_kv,head_dim",
    [
        (32, 8, 16),
        (40, 40, 16),
    ],
)
def test_attention_on_factors_3d_per_head_mask_matches_dense(n_q, n_kv, head_dim):
    T = 40
    group, _X_k, _X_v, _exp_k, _exp_v = _build_group(
        n_layers=1, n_kv=n_kv, T=T, head_dim=head_dim,
        r_t_k=8, r_d_k=6, r_t_v=8, r_d_v=6,
        bits_k=2, bits_v=4, seed=25, n_q=n_q,
    )
    layer_idx = slot = 0
    g = torch.Generator().manual_seed(26)
    Q = torch.randn(n_q, T, head_dim, generator=g, dtype=torch.float32)
    cos, sin = _rotary_table(T, head_dim)
    scale = 1.0 / (head_dim ** 0.5)
    positions = torch.arange(T)

    mask = torch.zeros(n_q, T, T, dtype=torch.float32)
    for q in range(n_q):
        target = 1 + (q % (T - 1))
        mask[q, :, target] = float("-inf")

    attn = AttentionInputs(
        query=Q, query_positions=positions, cos=cos, sin=sin, scale=scale,
        causal=True, attn_mask=mask,
    )
    out = attention_on_factors(group, layer_idx, attn, block_size=17)

    dense_k = reconstruct_dense_k_post_rope(group.tucker_k, group.residual_k[slot], slot, cos, sin)
    dense_v = reconstruct_dense(group.tucker_v, group.residual_v[slot], slot)
    expected = _dense_attention_reference(
        Q, dense_k, dense_v, group.head_map, scale, True, positions, positions, attn_mask=mask
    )
    torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-5)


def _tucker_to_device(tucker: TuckerGroupFactors, device: str) -> TuckerGroupFactors:
    return TuckerGroupFactors(
        core=tucker.core.to(device),
        token_factor=tucker.token_factor.to(device),
        feature_factor=tucker.feature_factor.to(device),
    )


def _residual_to_device(residual: ResidualPayload | None, device: str) -> ResidualPayload | None:
    if residual is None:
        return None
    return ResidualPayload(
        packed=residual.packed.to(device),
        scale=residual.scale.to(device),
        bits=residual.bits,
        numel=residual.numel,
        rotation=residual.rotation.to(device),
        orig_shape=residual.orig_shape,
    )


def _assert_close_per_element(got: torch.Tensor, expected: torch.Tensor, *, ulp_mult: float, label: str) -> None:
    eps = torch.finfo(torch.float32).eps
    atol = ulp_mult * eps
    rtol = ulp_mult * eps
    got_finite = torch.isfinite(got)
    exp_finite = torch.isfinite(expected)
    if not bool((got_finite & exp_finite).all()):
        n_got_bad = int((~got_finite).sum())
        n_exp_bad = int((~exp_finite).sum())
        bad_mask = ~(got_finite & exp_finite)
        flat_idx = int(bad_mask.flatten().nonzero()[0])
        raise AssertionError(
            f"{label}: nonfinite values in comparison -- {n_got_bad} nonfinite "
            f"element(s) in got, {n_exp_bad} in expected (of {got.numel()}); "
            f"first offender at flat index {flat_idx} "
            f"(got={got.flatten()[flat_idx].item()}, "
            f"expected={expected.flatten()[flat_idx].item()}). NaN/inf can "
            f"never legitimately satisfy a tolerance bound; failing loudly "
            f"instead of vacuously passing (NaN > bound is False)."
        )
    diff = (got - expected).abs()
    bound = atol + rtol * expected.abs()
    bad = diff > bound
    if bool(bad.any()):
        flat_idx = int(diff.flatten().argmax())
        raise AssertionError(
            f"{label}: {int(bad.sum())} element(s) (of {bad.numel()}) exceed the "
            f"per-element tolerance (atol=rtol={ulp_mult}*eps={atol:.3e}); worst "
            f"offender: diff={diff.flatten()[flat_idx].item():.3e} at flat index "
            f"{flat_idx} (expected={expected.flatten()[flat_idx].item():.3e}, "
            f"got={got.flatten()[flat_idx].item():.3e}), bound there="
            f"{bound.flatten()[flat_idx].item():.3e}"
        )


_BF16_FACTOR_ATOL = 0.03
_BF16_FACTOR_RTOL = 0.02


def _assert_close_bf16_reconstruction(got: torch.Tensor, expected: torch.Tensor, *, label: str) -> None:
    got_finite = torch.isfinite(got)
    exp_finite = torch.isfinite(expected)
    if not bool((got_finite & exp_finite).all()):
        n_got_bad = int((~got_finite).sum())
        n_exp_bad = int((~exp_finite).sum())
        raise AssertionError(
            f"{label}: nonfinite values in comparison -- {n_got_bad} nonfinite "
            f"element(s) in got, {n_exp_bad} in expected (of {got.numel()})"
        )
    diff = (got - expected).abs()
    channel_max = expected.abs().amax(dim=tuple(range(expected.dim() - 1)), keepdim=True)
    bf16_eps = 2 ** -8
    bound = _BF16_FACTOR_ATOL + _BF16_FACTOR_RTOL * expected.abs() + 4 * bf16_eps * channel_max
    bad = diff > bound
    if bool(bad.any()):
        ratio = torch.where(bad, diff / bound, torch.zeros_like(diff))
        flat_idx = int(ratio.flatten().argmax())
        raise AssertionError(
            f"{label}: {int(bad.sum())} element(s) (of {bad.numel()}) exceed the "
            f"bf16-factor-storage tolerance (atol={_BF16_FACTOR_ATOL}, "
            f"rtol={_BF16_FACTOR_RTOL}); worst offender: "
            f"diff={diff.flatten()[flat_idx].item():.3e} at flat index {flat_idx} "
            f"(expected={expected.flatten()[flat_idx].item():.3e}, "
            f"got={got.flatten()[flat_idx].item():.3e}), bound there="
            f"{bound.flatten()[flat_idx].item():.3e}"
        )


def test_assert_close_per_element_rejects_all_nan_got():
    expected = torch.randn(8, 16, generator=torch.Generator().manual_seed(0))
    got = torch.full_like(expected, float("nan"))
    with pytest.raises(AssertionError, match="nonfinite"):
        _assert_close_per_element(got, expected, ulp_mult=64, label="all-nan got")


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_assert_close_per_element_rejects_single_nonfinite_got(bad):
    expected = torch.ones(4, 4)
    got = expected.clone()
    got[2, 3] = bad
    with pytest.raises(AssertionError, match="nonfinite"):
        _assert_close_per_element(got, expected, ulp_mult=64, label="one bad elem")


def test_assert_close_per_element_rejects_nonfinite_expected():
    got = torch.ones(4)
    expected = torch.ones(4)
    expected[1] = float("nan")
    with pytest.raises(AssertionError, match="nonfinite"):
        _assert_close_per_element(got, expected, ulp_mult=64, label="bad oracle")


def test_assert_close_per_element_still_passes_and_fails_on_finite_inputs():
    g = torch.Generator().manual_seed(1)
    expected = torch.randn(8, 16, generator=g)
    _assert_close_per_element(expected.clone(), expected, ulp_mult=64, label="equal")
    eps = torch.finfo(torch.float32).eps
    nudged = expected * (1.0 + 4 * eps)
    _assert_close_per_element(nudged, expected, ulp_mult=64, label="in-tolerance")
    wrong = expected.clone()
    wrong[3, 7] += 1.0
    with pytest.raises(AssertionError, match="exceed the"):
        _assert_close_per_element(wrong, expected, ulp_mult=64, label="finite error")


def test_kernel_module_imports_cleanly_without_triton():
    import flashjolt.kernels.kernel as kernel_mod

    try:
        import triton
        expected = True
    except ImportError:
        expected = False
    assert kernel_mod.TRITON_AVAILABLE is expected


def _fused_decode_expected_dense(
    group: FactorizedKVGroup,
    slot: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
    Q: torch.Tensor,
    query_position: int,
    scale: float,
    causal: bool,
    tail_k: torch.Tensor | None = None,
    tail_v: torch.Tensor | None = None,
) -> torch.Tensor:
    K_dense = reconstruct_dense_k_post_rope(group.tucker_k, group.residual_k[slot], slot, cos, sin)
    V_dense = reconstruct_dense(group.tucker_v, group.residual_v[slot], slot)
    if tail_k is not None and tail_k.shape[1] > 0:
        K_dense = torch.cat([K_dense, tail_k], dim=1)
        V_dense = torch.cat([V_dense, tail_v], dim=1)
    T_total = K_dense.shape[1]
    key_positions = torch.arange(T_total, device=Q.device)
    query_positions = torch.tensor([query_position], dtype=torch.int64, device=Q.device)
    out = _dense_attention_reference(
        Q.unsqueeze(1), K_dense, V_dense, group.head_map, scale, causal, query_positions, key_positions,
    )
    return out.squeeze(1)


def test_fused_decode_attention_cpu_matches_both_oracles():

    n_kv, T, head_dim, n_rep = 2, 70, 16, 3
    n_q = n_kv * n_rep
    group, _X_k, _X_v, _exp_k, _exp_v = _build_group(
        n_layers=3, n_kv=n_kv, T=T, head_dim=head_dim,
        r_t_k=5, r_d_k=6, r_t_v=4, r_d_v=7,
        bits_k=4, bits_v=4, seed=90, n_q=n_q,
    )
    slot = 1
    cos, sin = _rotary_table(T, head_dim)
    Q = torch.randn(n_q, head_dim, dtype=torch.float32)
    query_position = T + 3
    scale = 1.0 / (head_dim ** 0.5)
    T_tail = 4
    tail_k = torch.randn(n_kv, T_tail, head_dim, dtype=torch.float32)
    tail_v = torch.randn(n_kv, T_tail, head_dim, dtype=torch.float32)

    assert kernel.select_backend(group.tucker_k.core.device) == "cpu"
    got = kernel.fused_decode_attention(
        group.tucker_k, group.residual_k[slot], group.tucker_v, group.residual_v[slot], slot,
        cos, sin, Q, query_position, n_rep, tail_k=tail_k, tail_v=tail_v, sm_scale=scale, causal=True,
    )

    attn = AttentionInputs(
        query=Q.unsqueeze(1), query_positions=torch.tensor([query_position]), cos=cos, sin=sin,
        scale=scale, causal=True, tail_k=tail_k, tail_v=tail_v,
    )
    expected_ref = attention_on_factors(group, slot, attn).squeeze(1)
    assert torch.equal(got, expected_ref), "CPU dispatcher must be bit-exact with attention_on_factors"

    expected_dense = _fused_decode_expected_dense(
        group, slot, cos, sin, Q, query_position, scale, True, tail_k=tail_k, tail_v=tail_v,
    )
    _assert_close_per_element(got, expected_dense, ulp_mult=64, label="fused decode CPU vs dense eager oracle")


def test_fused_decode_attention_cpu_zero_length_tail_equals_no_tail():

    n_kv, T, head_dim, n_rep = 2, 40, 8, 2
    n_q = n_kv * n_rep
    group, _X_k, _X_v, _exp_k, _exp_v = _build_group(
        n_layers=1, n_kv=n_kv, T=T, head_dim=head_dim,
        r_t_k=3, r_d_k=4, r_t_v=3, r_d_v=4,
        bits_k=4, bits_v=4, seed=97, n_q=n_q,
    )
    slot = 0
    cos, sin = _rotary_table(T, head_dim)
    Q = torch.randn(n_q, head_dim, dtype=torch.float32)
    query_position = T + 1
    scale = 1.0 / (head_dim ** 0.5)

    zero_tail_k = torch.empty(n_kv, 0, head_dim, dtype=torch.float32)
    zero_tail_v = torch.empty(n_kv, 0, head_dim, dtype=torch.float32)

    out_none = kernel.fused_decode_attention(
        group.tucker_k, group.residual_k[slot], group.tucker_v, group.residual_v[slot], slot,
        cos, sin, Q, query_position, n_rep, sm_scale=scale, causal=True,
    )
    out_zero = kernel.fused_decode_attention(
        group.tucker_k, group.residual_k[slot], group.tucker_v, group.residual_v[slot], slot,
        cos, sin, Q, query_position, n_rep, tail_k=zero_tail_k, tail_v=zero_tail_v, sm_scale=scale, causal=True,
    )
    assert torch.equal(out_none, out_zero)


@requires_cuda
@pytest.mark.parametrize("bits", [0, 2, 4, 8])
def test_triton_fused_decode_matches_both_oracles(bits):

    n_kv, T, head_dim, n_rep = 2, 150, 16, 3
    n_q = n_kv * n_rep
    group, _X_k, _X_v, _exp_k, _exp_v = _build_group(
        n_layers=3, n_kv=n_kv, T=T, head_dim=head_dim,
        r_t_k=5, r_d_k=6, r_t_v=4, r_d_v=7,
        bits_k=bits, bits_v=bits, seed=91, n_q=n_q,
    )
    slot = 2
    cos, sin = _rotary_table(T, head_dim)
    g = torch.Generator().manual_seed(92)
    Q = torch.randn(n_q, head_dim, generator=g, dtype=torch.float32)
    query_position = T + 5
    scale = 1.0 / (head_dim ** 0.5)
    T_tail = 6
    tail_k = torch.randn(n_kv, T_tail, head_dim, generator=g, dtype=torch.float32)
    tail_v = torch.randn(n_kv, T_tail, head_dim, generator=g, dtype=torch.float32)

    attn = AttentionInputs(
        query=Q.unsqueeze(1), query_positions=torch.tensor([query_position]), cos=cos, sin=sin,
        scale=scale, causal=True, tail_k=tail_k, tail_v=tail_v,
    )
    expected_ref = attention_on_factors(group, slot, attn).squeeze(1)
    expected_dense = _fused_decode_expected_dense(
        group, slot, cos, sin, Q, query_position, scale, True, tail_k=tail_k, tail_v=tail_v,
    )

    tucker_k_cuda = _tucker_to_device(group.tucker_k, "cuda")
    tucker_v_cuda = _tucker_to_device(group.tucker_v, "cuda")
    residual_k_cuda = _residual_to_device(group.residual_k[slot], "cuda")
    residual_v_cuda = _residual_to_device(group.residual_v[slot], "cuda")
    cos_cuda, sin_cuda = cos.to("cuda"), sin.to("cuda")
    Q_cuda = Q.to("cuda")
    tail_k_cuda, tail_v_cuda = tail_k.to("cuda"), tail_v.to("cuda")

    assert kernel.select_backend(tucker_k_cuda.core.device) == "triton"
    got = kernel.fused_decode_attention(
        tucker_k_cuda, residual_k_cuda, tucker_v_cuda, residual_v_cuda, slot,
        cos_cuda, sin_cuda, Q_cuda, query_position, n_rep,
        tail_k=tail_k_cuda, tail_v=tail_v_cuda, sm_scale=scale, causal=True,
    ).cpu()

    _assert_close_per_element(
        got, expected_ref, ulp_mult=64,
        label=f"fused decode triton vs attention_on_factors (bits={bits})",
    )
    _assert_close_per_element(
        got, expected_dense, ulp_mult=64,
        label=f"fused decode triton vs dense eager oracle (bits={bits})",
    )


@requires_cuda
@pytest.mark.parametrize("tail_len", [31, 32, 33, 65])
def test_triton_fused_decode_tail_spans_multiple_blocks(tail_len):

    n_kv, T, head_dim, n_rep = 2, 100, 16, 3
    n_q = n_kv * n_rep
    group, _X_k, _X_v, _exp_k, _exp_v = _build_group(
        n_layers=2, n_kv=n_kv, T=T, head_dim=head_dim,
        r_t_k=5, r_d_k=6, r_t_v=4, r_d_v=7,
        bits_k=4, bits_v=4, seed=101, n_q=n_q,
    )
    slot = 1
    cos, sin = _rotary_table(T, head_dim)
    g = torch.Generator().manual_seed(102)
    Q = torch.randn(n_q, head_dim, generator=g, dtype=torch.float32)
    scale = 1.0 / (head_dim ** 0.5)
    tail_k = torch.randn(n_kv, tail_len, head_dim, generator=g, dtype=torch.float32)
    tail_v = torch.randn(n_kv, tail_len, head_dim, generator=g, dtype=torch.float32)
    query_position = T + tail_len - 1

    attn = AttentionInputs(
        query=Q.unsqueeze(1), query_positions=torch.tensor([query_position]), cos=cos, sin=sin,
        scale=scale, causal=True, tail_k=tail_k, tail_v=tail_v,
    )
    expected_ref = attention_on_factors(group, slot, attn).squeeze(1)
    expected_dense = _fused_decode_expected_dense(
        group, slot, cos, sin, Q, query_position, scale, True, tail_k=tail_k, tail_v=tail_v,
    )

    tucker_k_cuda = _tucker_to_device(group.tucker_k, "cuda")
    tucker_v_cuda = _tucker_to_device(group.tucker_v, "cuda")
    residual_k_cuda = _residual_to_device(group.residual_k[slot], "cuda")
    residual_v_cuda = _residual_to_device(group.residual_v[slot], "cuda")
    cos_cuda, sin_cuda = cos.to("cuda"), sin.to("cuda")
    Q_cuda = Q.to("cuda")
    tail_k_cuda, tail_v_cuda = tail_k.to("cuda"), tail_v.to("cuda")

    assert kernel.select_backend(tucker_k_cuda.core.device) == "triton"
    got = kernel.fused_decode_attention(
        tucker_k_cuda, residual_k_cuda, tucker_v_cuda, residual_v_cuda, slot,
        cos_cuda, sin_cuda, Q_cuda, query_position, n_rep,
        tail_k=tail_k_cuda, tail_v=tail_v_cuda, sm_scale=scale, causal=True,
    ).cpu()

    _assert_close_per_element(
        got, expected_ref, ulp_mult=64,
        label=f"fused decode triton vs attention_on_factors (tail_len={tail_len})",
    )
    _assert_close_per_element(
        got, expected_dense, ulp_mult=64,
        label=f"fused decode triton vs dense eager oracle (tail_len={tail_len})",
    )


@requires_cuda
def test_triton_fused_decode_n_rep_4_production_ratio_matches_dense_eager_oracle():

    n_kv, T, head_dim, n_rep = 8, 100, 16, 4
    n_q = n_kv * n_rep
    group, _X_k, _X_v, _exp_k, _exp_v = _build_group(
        n_layers=2, n_kv=n_kv, T=T, head_dim=head_dim,
        r_t_k=6, r_d_k=7, r_t_v=5, r_d_v=8,
        bits_k=4, bits_v=4, seed=111, n_q=n_q,
    )
    slot = 1
    cos, sin = _rotary_table(T, head_dim)
    g = torch.Generator().manual_seed(112)
    Q = torch.randn(n_q, head_dim, generator=g, dtype=torch.float32)
    scale = 1.0 / (head_dim ** 0.5)
    T_tail = 5
    tail_k = torch.randn(n_kv, T_tail, head_dim, generator=g, dtype=torch.float32)
    tail_v = torch.randn(n_kv, T_tail, head_dim, generator=g, dtype=torch.float32)
    query_position = T + T_tail - 1

    attn = AttentionInputs(
        query=Q.unsqueeze(1), query_positions=torch.tensor([query_position]), cos=cos, sin=sin,
        scale=scale, causal=True, tail_k=tail_k, tail_v=tail_v,
    )
    expected_ref = attention_on_factors(group, slot, attn).squeeze(1)
    expected_dense = _fused_decode_expected_dense(
        group, slot, cos, sin, Q, query_position, scale, True, tail_k=tail_k, tail_v=tail_v,
    )

    tucker_k_cuda = _tucker_to_device(group.tucker_k, "cuda")
    tucker_v_cuda = _tucker_to_device(group.tucker_v, "cuda")
    residual_k_cuda = _residual_to_device(group.residual_k[slot], "cuda")
    residual_v_cuda = _residual_to_device(group.residual_v[slot], "cuda")
    cos_cuda, sin_cuda = cos.to("cuda"), sin.to("cuda")
    Q_cuda = Q.to("cuda")
    tail_k_cuda, tail_v_cuda = tail_k.to("cuda"), tail_v.to("cuda")

    assert kernel.select_backend(tucker_k_cuda.core.device) == "triton"
    got = kernel.fused_decode_attention(
        tucker_k_cuda, residual_k_cuda, tucker_v_cuda, residual_v_cuda, slot,
        cos_cuda, sin_cuda, Q_cuda, query_position, n_rep,
        tail_k=tail_k_cuda, tail_v=tail_v_cuda, sm_scale=scale, causal=True,
    ).cpu()

    _assert_close_per_element(
        got, expected_dense, ulp_mult=64,
        label="fused decode triton n_rep=4 (Llama-3.2-1B ratio) vs dense eager oracle",
    )
    _assert_close_per_element(
        got, expected_ref, ulp_mult=64,
        label="fused decode triton n_rep=4 (Llama-3.2-1B ratio) vs attention_on_factors",
    )


@requires_cuda
def test_triton_fused_decode_zero_length_tail_equals_no_tail():

    n_kv, T, head_dim, n_rep = 2, 50, 16, 2
    n_q = n_kv * n_rep
    group, _X_k, _X_v, _exp_k, _exp_v = _build_group(
        n_layers=1, n_kv=n_kv, T=T, head_dim=head_dim,
        r_t_k=4, r_d_k=5, r_t_v=4, r_d_v=5,
        bits_k=4, bits_v=4, seed=93, n_q=n_q,
    )
    slot = 0
    cos, sin = _rotary_table(T, head_dim)
    Q = torch.randn(n_q, head_dim, dtype=torch.float32)
    query_position = T + 1
    scale = 1.0 / (head_dim ** 0.5)

    tucker_k_cuda = _tucker_to_device(group.tucker_k, "cuda")
    tucker_v_cuda = _tucker_to_device(group.tucker_v, "cuda")
    residual_k_cuda = _residual_to_device(group.residual_k[slot], "cuda")
    residual_v_cuda = _residual_to_device(group.residual_v[slot], "cuda")
    cos_cuda, sin_cuda = cos.to("cuda"), sin.to("cuda")
    Q_cuda = Q.to("cuda")

    zero_tail_k = torch.empty(n_kv, 0, head_dim, dtype=torch.float32, device="cuda")
    zero_tail_v = torch.empty(n_kv, 0, head_dim, dtype=torch.float32, device="cuda")

    out_none = kernel.fused_decode_attention(
        tucker_k_cuda, residual_k_cuda, tucker_v_cuda, residual_v_cuda, slot,
        cos_cuda, sin_cuda, Q_cuda, query_position, n_rep, sm_scale=scale, causal=True,
    ).cpu()
    out_zero = kernel.fused_decode_attention(
        tucker_k_cuda, residual_k_cuda, tucker_v_cuda, residual_v_cuda, slot,
        cos_cuda, sin_cuda, Q_cuda, query_position, n_rep,
        tail_k=zero_tail_k, tail_v=zero_tail_v, sm_scale=scale, causal=True,
    ).cpu()
    assert torch.equal(out_none, out_zero), "zero-length tail must be bit-exact identical to no tail"

    attn = AttentionInputs(
        query=Q.unsqueeze(1), query_positions=torch.tensor([query_position]), cos=cos, sin=sin,
        scale=scale, causal=True,
    )
    expected = attention_on_factors(group, slot, attn).squeeze(1)
    _assert_close_per_element(
        out_none, expected, ulp_mult=64, label="fused decode zero/no tail vs attention_on_factors"
    )


@requires_cuda
def test_triton_fused_decode_large_scores_require_online_max():

    n_kv, T, head_dim, n_rep = 1, 80, 16, 2
    n_q = n_kv * n_rep
    group, _X_k, _X_v, _exp_k, _exp_v = _build_group(
        n_layers=1, n_kv=n_kv, T=T, head_dim=head_dim,
        r_t_k=4, r_d_k=5, r_t_v=4, r_d_v=5,
        bits_k=4, bits_v=4, seed=94, n_q=n_q,
    )
    slot = 0
    cos, sin = _rotary_table(T, head_dim)
    g = torch.Generator().manual_seed(95)
    Q = torch.randn(n_q, head_dim, generator=g, dtype=torch.float32) * 400.0
    query_position = T - 1
    scale = 1.0 / (head_dim ** 0.5)

    K_dense = reconstruct_dense_k_post_rope(group.tucker_k, group.residual_k[slot], slot, cos, sin)
    raw_scores = torch.einsum("qd,kd->qk", Q[:n_rep], K_dense[0]) * scale
    naive_sum = torch.exp(raw_scores).sum()
    assert torch.isinf(naive_sum), (
        "discriminator is vacuous -- raw scores did not overflow fp32 exp(); "
        f"max raw score={raw_scores.max().item()}"
    )

    attn = AttentionInputs(
        query=Q.unsqueeze(1), query_positions=torch.tensor([query_position]), cos=cos, sin=sin,
        scale=scale, causal=True,
    )
    expected_ref = attention_on_factors(group, slot, attn).squeeze(1)
    assert torch.isfinite(expected_ref).all(), "oracle itself is not finite -- test setup is broken"

    tucker_k_cuda = _tucker_to_device(group.tucker_k, "cuda")
    tucker_v_cuda = _tucker_to_device(group.tucker_v, "cuda")
    residual_k_cuda = _residual_to_device(group.residual_k[slot], "cuda")
    residual_v_cuda = _residual_to_device(group.residual_v[slot], "cuda")
    got = kernel.fused_decode_attention(
        tucker_k_cuda, residual_k_cuda, tucker_v_cuda, residual_v_cuda, slot,
        cos.to("cuda"), sin.to("cuda"), Q.to("cuda"), query_position, n_rep,
        sm_scale=scale, causal=True,
    ).cpu()

    assert torch.isfinite(got).all(), "fused decode kernel produced non-finite output under large scores"
    _assert_close_per_element(
        got, expected_ref, ulp_mult=64, label="fused decode large-score numerics vs attention_on_factors"
    )


@requires_cuda
def test_triton_fused_decode_peak_memory_is_block_bounded():

    n_kv, head_dim, n_rep, bits = 2, 16, 3, 4
    n_q = n_kv * n_rep

    def _incremental_peak(T: int) -> int:
        group, _X_k, _X_v, _exp_k, _exp_v = _build_group(
            n_layers=1, n_kv=n_kv, T=T, head_dim=head_dim,
            r_t_k=4, r_d_k=5, r_t_v=4, r_d_v=5,
            bits_k=bits, bits_v=bits, seed=96, n_q=n_q,
        )
        slot = 0
        cos, sin = _rotary_table(T, head_dim)
        Q = torch.randn(n_q, head_dim, dtype=torch.float32)
        query_position = T + 1
        scale = 1.0 / (head_dim ** 0.5)

        tucker_k_cuda = _tucker_to_device(group.tucker_k, "cuda")
        tucker_v_cuda = _tucker_to_device(group.tucker_v, "cuda")
        residual_k_cuda = _residual_to_device(group.residual_k[slot], "cuda")
        residual_v_cuda = _residual_to_device(group.residual_v[slot], "cuda")
        cos_cuda, sin_cuda = cos.to("cuda"), sin.to("cuda")
        Q_cuda = Q.to("cuda")

        def _call():
            kernel.fused_decode_attention(
                tucker_k_cuda, residual_k_cuda, tucker_v_cuda, residual_v_cuda, slot,
                cos_cuda, sin_cuda, Q_cuda, query_position, n_rep, sm_scale=scale, causal=True,
            )

        torch.cuda.synchronize()
        _call()
        torch.cuda.synchronize()

        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        _call()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()
        return max(peak - baseline, 0)

    T_small, T_large = 200, 3200
    peak_small = _incremental_peak(T_small)
    peak_large = _incremental_peak(T_large)

    BLOCK_T = kernel._BLOCK_T_DECODE
    BYTES_CEILING = 8
    SAFETY = 64
    bound = SAFETY * (BLOCK_T + n_q) * head_dim * BYTES_CEILING

    assert peak_small <= bound, (
        f"T={T_small}: incremental peak GPU memory {peak_small} bytes exceeds "
        f"the T-independent bound {bound} bytes"
    )
    assert peak_large <= bound, (
        f"T={T_large}: incremental peak GPU memory {peak_large} bytes exceeds "
        f"the T-independent bound {bound} bytes -- suspected dense K/V "
        f"materialization inside the kernel"
    )
    assert peak_large <= max(peak_small, 1) * 4 + 4096, (
        f"incremental peak GPU memory grew from {peak_small} bytes (T={T_small}) "
        f"to {peak_large} bytes (T={T_large}, {T_large // T_small}x larger) -- "
        f"suspected O(T) allocation inside the fused decode kernel"
    )


def _production_rank_payload(
    n_kv: int, T: int, head_dim: int, bits: int, seed: int, device: str
) -> ResidualPayload:
    g = torch.Generator().manual_seed(seed)
    numel = n_kv * T * head_dim
    packed_len = numel if bits == 8 else (numel * bits + 7) // 8
    packed = torch.randint(0, 256, (packed_len,), generator=g, dtype=torch.uint8)
    scale = torch.rand(n_kv, T, generator=g, dtype=torch.float32) * 0.01
    rotation = torch.linalg.qr(torch.randn(head_dim, head_dim, generator=g, dtype=torch.float32))[0]
    payload = canonicalize_residual_payload(
        packed=packed, scale=scale, bits=bits, numel=numel,
        rotation=rotation, orig_shape=(n_kv, T, head_dim),
    )
    return _residual_to_device(payload, device)


@requires_cuda
def test_triton_kernels_launch_at_production_ranks_ctx8192():
    n_kv, T, head_dim, n_rep = 8, 8192, 128, 4
    token_rank, feature_rank = 256, 128
    n_q = n_kv * n_rep
    device = "cuda"

    g = torch.Generator().manual_seed(4400)
    core = (
        torch.randn(1, n_kv, token_rank, feature_rank, generator=g, dtype=torch.float32)
        / float(token_rank * feature_rank) ** 0.5
    )
    token_factor = torch.randn(T, token_rank, generator=g, dtype=torch.float32)
    feature_factor = torch.randn(head_dim, feature_rank, generator=g, dtype=torch.float32)
    tucker = _tucker_to_device(
        canonicalize_tucker_factors(core, token_factor, feature_factor), device
    )
    residual_k = _production_rank_payload(n_kv, T, head_dim, bits=4, seed=4401, device=device)
    residual_v = _production_rank_payload(n_kv, T, head_dim, bits=4, seed=4402, device=device)
    cos, sin = _rotary_table(T, head_dim)
    cos, sin = cos.to(device), sin.to(device)
    Q = torch.randn(n_q, head_dim, generator=g, dtype=torch.float32).to(device)
    scale = 1.0 / (head_dim ** 0.5)

    out = kernel.fused_decode_attention_triton(
        tucker, residual_k, tucker, residual_v, 0, cos, sin, Q,
        query_position=T, n_rep=n_rep, sm_scale=scale, causal=True,
    )
    assert out.shape == (n_q, head_dim)
    assert torch.isfinite(out).all()


@requires_cuda
def test_triton_kernels_production_ranks_match_cpu_reference():
    n_kv, T, head_dim, n_rep = 2, 320, 128, 4
    n_q = n_kv * n_rep
    group, _X_k, _X_v, _exp_k, _exp_v = _build_group(
        n_layers=1, n_kv=n_kv, T=T, head_dim=head_dim,
        r_t_k=256, r_d_k=128, r_t_v=256, r_d_v=128,
        bits_k=4, bits_v=4, seed=4403, n_q=n_q,
    )
    slot = 0
    assert group.tucker_k.token_rank == 256 and group.tucker_k.feature_rank == 128
    cos, sin = _rotary_table(T, head_dim)
    g = torch.Generator().manual_seed(4404)
    Q = torch.randn(n_q, head_dim, generator=g, dtype=torch.float32)
    query_position = T
    scale = 1.0 / (head_dim ** 0.5)

    attn = AttentionInputs(
        query=Q.unsqueeze(1), query_positions=torch.tensor([query_position]), cos=cos, sin=sin,
        scale=scale, causal=True,
    )
    expected_attn = attention_on_factors(group, slot, attn).squeeze(1)

    tucker_k_cuda = _tucker_to_device(group.tucker_k, "cuda")
    tucker_v_cuda = _tucker_to_device(group.tucker_v, "cuda")
    residual_k_cuda = _residual_to_device(group.residual_k[slot], "cuda")
    residual_v_cuda = _residual_to_device(group.residual_v[slot], "cuda")
    cos_cuda, sin_cuda = cos.to("cuda"), sin.to("cuda")

    got_attn = kernel.fused_decode_attention_triton(
        tucker_k_cuda, residual_k_cuda, tucker_v_cuda, residual_v_cuda, slot,
        cos_cuda, sin_cuda, Q.to("cuda"), query_position, n_rep,
        sm_scale=scale, causal=True,
    ).cpu()
    _assert_close_per_element(
        got_attn, expected_attn, ulp_mult=256,
        label="fused decode triton production ranks (256/128) vs attention_on_factors",
    )


def _overflow_scores_setup(device: str = "cpu"):
    n_kv, T, head_dim, n_rep = 1, 64, 16, 2
    n_q = n_kv * n_rep
    group, _X_k, _X_v, _exp_k, _exp_v = _build_group(
        n_layers=1, n_kv=n_kv, T=T, head_dim=head_dim,
        r_t_k=4, r_d_k=5, r_t_v=4, r_d_v=5,
        bits_k=4, bits_v=4, seed=97, n_q=n_q,
    )
    slot = 0
    cos, sin = _rotary_table(T, head_dim)
    K_dense = reconstruct_dense_k_post_rope(group.tucker_k, group.residual_k[slot], slot, cos, sin)
    k_row0 = K_dense[0, 0]
    sign = torch.where(k_row0 >= 0, torch.ones_like(k_row0), -torch.ones_like(k_row0))
    q_row = sign * 1e38
    assert torch.isfinite(q_row).all(), "test setup broken: Q itself must be finite"
    Q = q_row.unsqueeze(0).expand(n_q, head_dim).contiguous()
    query_position = T - 1
    scale = 1.0

    raw0 = (q_row * k_row0).sum()
    assert torch.isinf(raw0) and raw0 > 0, (
        f"discriminator is vacuous -- the Q,K dot did not overflow fp32 to +inf "
        f"(got {raw0.item()}); the rejection path is not exercised"
    )
    return group, slot, cos, sin, Q, query_position, scale, n_rep


def test_attention_on_factors_rejects_overflowing_scores():
    group, slot, cos, sin, Q, query_position, scale, _n_rep = _overflow_scores_setup()
    attn = AttentionInputs(
        query=Q.unsqueeze(1), query_positions=torch.tensor([query_position]),
        cos=cos, sin=sin, scale=scale, causal=True,
    )
    with pytest.raises(AssertionError, match="denominator"):
        attention_on_factors(group, slot, attn)


@requires_cuda
def test_triton_fused_decode_rejects_overflowing_scores():
    group, slot, cos, sin, Q, query_position, scale, n_rep = _overflow_scores_setup()
    tucker_k_cuda = _tucker_to_device(group.tucker_k, "cuda")
    tucker_v_cuda = _tucker_to_device(group.tucker_v, "cuda")
    residual_k_cuda = _residual_to_device(group.residual_k[slot], "cuda")
    residual_v_cuda = _residual_to_device(group.residual_v[slot], "cuda")
    with pytest.raises(FloatingPointError, match="denominator"):
        kernel.fused_decode_attention_triton(
            tucker_k_cuda, residual_k_cuda, tucker_v_cuda, residual_v_cuda, slot,
            cos.to("cuda"), sin.to("cuda"), Q.to("cuda"), query_position, n_rep,
            sm_scale=scale, causal=True,
        )


def _multi_block_split_geometry() -> tuple[int, int, int]:
    n_kv = 8
    device = torch.device("cuda", torch.cuda.current_device())
    n_splits_alloc = max(1, -(-(kernel._SPLIT_WAVES * kernel._num_sms(device)) // n_kv))
    n_blocks_total = n_splits_alloc + 1
    T = n_blocks_total * kernel._BLOCK_T_DECODE
    n_splits = max(1, min(n_splits_alloc, n_blocks_total))
    blocks_per_split = -(-n_blocks_total // n_splits)
    assert blocks_per_split >= 2, (
        f"geometry setup broken: blocks_per_split={blocks_per_split} < 2 "
        f"(n_blocks_total={n_blocks_total}, n_splits={n_splits}) -- this test "
        "exists to cover multi-block splits"
    )
    assert n_splits * blocks_per_split > n_blocks_total, (
        "geometry setup broken: no empty split (every split owns blocks) -- "
        "this test also exists to cover empty splits in the reduce merge"
    )
    return T, n_splits, blocks_per_split


def _build_multi_block_case(T: int):
    n_kv, head_dim, n_rep = 8, 128, 4
    n_q = n_kv * n_rep
    group, _X_k, _X_v, _exp_k, _exp_v = _build_group(
        n_layers=1, n_kv=n_kv, T=T, head_dim=head_dim,
        r_t_k=6, r_d_k=8, r_t_v=5, r_d_v=7,
        bits_k=4, bits_v=4, seed=98, n_q=n_q,
    )
    slot = 0
    cos, sin = _rotary_table(T, head_dim)
    g = torch.Generator().manual_seed(99)
    Q = torch.randn(n_q, head_dim, generator=g, dtype=torch.float32)
    scale = 1.0 / (head_dim ** 0.5)
    return group, slot, cos, sin, Q, scale, n_rep


def _run_triton_fused(group, slot, cos, sin, Q, query_position, scale, n_rep):
    tucker_k_cuda = _tucker_to_device(group.tucker_k, "cuda")
    tucker_v_cuda = _tucker_to_device(group.tucker_v, "cuda")
    residual_k_cuda = _residual_to_device(group.residual_k[slot], "cuda")
    residual_v_cuda = _residual_to_device(group.residual_v[slot], "cuda")
    assert kernel.select_backend(tucker_k_cuda.core.device) == "triton"
    return kernel.fused_decode_attention_triton(
        tucker_k_cuda, residual_k_cuda, tucker_v_cuda, residual_v_cuda, slot,
        cos.to("cuda"), sin.to("cuda"), Q.to("cuda"), query_position, n_rep,
        sm_scale=scale, causal=True,
    ).cpu()


@requires_cuda
def test_triton_fused_decode_multi_block_per_split_parity():
    T, _n_splits, _bps = _multi_block_split_geometry()
    group, slot, cos, sin, Q, scale, n_rep = _build_multi_block_case(T)
    query_position = T

    attn = AttentionInputs(
        query=Q.unsqueeze(1), query_positions=torch.tensor([query_position]),
        cos=cos, sin=sin, scale=scale, causal=True,
    )
    expected_ref = attention_on_factors(group, slot, attn).squeeze(1)
    expected_dense = _fused_decode_expected_dense(
        group, slot, cos, sin, Q, query_position, scale, True,
    )

    got = _run_triton_fused(group, slot, cos, sin, Q, query_position, scale, n_rep)

    _assert_close_per_element(
        got, expected_ref, ulp_mult=64,
        label=f"fused decode multi-block-per-split (T={T}) vs attention_on_factors",
    )
    _assert_close_per_element(
        got, expected_dense, ulp_mult=64,
        label=f"fused decode multi-block-per-split (T={T}) vs dense eager oracle",
    )


def _launched_partial_views(partials):
    n_kv, alloc, n_rep, hd = (
        partials.n_kv, partials.n_splits_alloc, partials.n_rep, partials.head_dim,
    )
    m = partials.m_partial.view(n_kv, alloc, n_rep)[:, : partials.n_splits]
    l = partials.l_partial.view(n_kv, alloc, n_rep)[:, : partials.n_splits]
    acc = partials.acc_partial.view(n_kv, alloc, n_rep, hd)[:, : partials.n_splits]
    s = partials.s_partial.view(n_kv, alloc, n_rep, partials.rv_pad)[:, : partials.n_splits]
    return m, l, acc, s


def _assert_masked_splits_store_true_neutral_state(partials, first_masked_split, label):
    m, l, acc, s = _launched_partial_views(partials)
    m_masked = m[:, first_masked_split:]
    l_masked = l[:, first_masked_split:]
    acc_masked = acc[:, first_masked_split:]
    s_masked = s[:, first_masked_split:]
    assert bool((m_masked == float("-inf")).all()), (
        f"{label}: a fully-masked split stored a non--inf running max "
        f"(max stored m = {m_masked.max().item()}) -- the TRUE running max "
        f"must be -inf for a split that accumulated no mass; storing e.g. "
        f"m=0 is invisible to merged-output parity (numerator and "
        f"denominator rescale identically) and is exactly the defect this "
        f"assertion exists to catch"
    )
    assert torch.equal(l_masked, torch.zeros_like(l_masked)), (
        f"{label}: fully-masked split stored l != 0"
    )
    assert torch.equal(acc_masked, torch.zeros_like(acc_masked)), (
        f"{label}: fully-masked split stored acc != 0"
    )
    assert torch.equal(s_masked, torch.zeros_like(s_masked)), (
        f"{label}: fully-masked split stored a nonzero absorbed V state s"
    )


@requires_cuda
def test_triton_fused_decode_fully_masked_split_parity():
    T, n_splits_expected, _bps = _multi_block_split_geometry()
    group, slot, cos, sin, Q, scale, n_rep = _build_multi_block_case(T)
    query_position = 40
    assert query_position < 2 * kernel._BLOCK_T_DECODE, (
        "test setup broken: query_position must mask every block past the "
        "first split for the fully-masked-split path to be exercised"
    )

    attn = AttentionInputs(
        query=Q.unsqueeze(1), query_positions=torch.tensor([query_position]),
        cos=cos, sin=sin, scale=scale, causal=True,
    )
    expected_ref = attention_on_factors(group, slot, attn).squeeze(1)
    expected_dense = _fused_decode_expected_dense(
        group, slot, cos, sin, Q, query_position, scale, True,
    )

    got = _run_triton_fused(group, slot, cos, sin, Q, query_position, scale, n_rep)

    partials = kernel._fused_decode_split_partials(
        _tucker_to_device(group.tucker_k, "cuda"),
        _residual_to_device(group.residual_k[slot], "cuda"),
        _tucker_to_device(group.tucker_v, "cuda"),
        _residual_to_device(group.residual_v[slot], "cuda"),
        slot, cos.to("cuda"), sin.to("cuda"), Q.to("cuda"), query_position,
        n_rep, sm_scale=scale, causal=True,
    )
    assert partials.n_splits == n_splits_expected
    label = f"fused decode fully-masked splits (T={T}, qpos=40)"
    _assert_masked_splits_store_true_neutral_state(partials, 1, label)
    m, l, _acc, _s = _launched_partial_views(partials)
    assert bool(torch.isfinite(m[:, 0]).all()) and bool((l[:, 0] > 0).all()), (
        f"{label}: split 0 must carry real, finite mass (it owns the only "
        f"visible blocks) -- geometry setup broken otherwise"
    )

    import dataclasses as _dc

    m_defective = partials.m_partial.clone()
    m_defective.view(partials.n_kv, partials.n_splits_alloc, partials.n_rep)[
        :, 1: partials.n_splits
    ] = 0.0
    defective = _dc.replace(partials, m_partial=m_defective)
    out_defective = kernel._fused_decode_reduce(defective).cpu()
    _assert_close_per_element(
        out_defective, got, ulp_mult=64,
        label=f"{label}: defective (m=0) partials merge to the SAME output "
        f"-- this is exactly why output parity alone cannot catch the "
        f"true-running-max bug",
    )
    with pytest.raises(AssertionError, match="non--inf running max"):
        _assert_masked_splits_store_true_neutral_state(defective, 1, label)

    _assert_close_per_element(
        got, expected_ref, ulp_mult=64,
        label=f"{label} vs attention_on_factors",
    )
    _assert_close_per_element(
        got, expected_dense, ulp_mult=64,
        label=f"{label} vs dense eager oracle",
    )


@requires_cuda
def test_triton_fused_decode_all_splits_masked_returns_zeros():
    T, _n_splits, _bps = _multi_block_split_geometry()
    group, slot, cos, sin, Q, scale, n_rep = _build_multi_block_case(T)
    query_position = -1

    attn = AttentionInputs(
        query=Q.unsqueeze(1), query_positions=torch.tensor([query_position]),
        cos=cos, sin=sin, scale=scale, causal=True,
    )
    expected_ref = attention_on_factors(group, slot, attn).squeeze(1)
    assert torch.equal(expected_ref, torch.zeros_like(expected_ref)), (
        "oracle setup broken: reference must return exact zeros for a fully "
        "masked row (its documented convention)"
    )

    got = _run_triton_fused(group, slot, cos, sin, Q, query_position, scale, n_rep)
    assert torch.equal(got, torch.zeros_like(got)), (
        "fused decode kernel must return exact zeros (never NaN) when every "
        "split is fully masked -- the zero-denominator convention must survive "
        "the split+reduce path"
    )
