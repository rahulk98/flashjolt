"""Tests for FlashJoLT Step 1: the frozen contract (`flashjolt/kernels/
layout.py`) and the pure-PyTorch reference (`flashjolt/kernels/
reference.py`).

Step 1 builds a reference that separates mathematical mistakes from
packing/attention/Triton mistakes later -- no Triton code, no production
file touched. Tolerances are tight (fp32 accumulation, rtol=1e-5/atol=1e-6
for pure reconstruction) because the reference and the "fast" block path
compute the exact same math via structurally different code (full einsum +
whole-array unpack vs. per-kv-head per-block slicing + a byte-range unpack);
any drift between them is a real bug, not floating-point noise. Attention
tolerances are slightly looser (rtol=1e-4/atol=1e-5) ONLY because the
online-softmax reformulation reassociates floating-point sums differently
from a single dense softmax -- an exact algebraic identity in real
arithmetic, so the residual is pure fp32 rounding-order noise, not a
approximation.

Run: .venv/bin/python -m pytest codebase/tests/test_flashjolt_reference.py -v
"""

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

# Every CUDA-gated test below shares one gate: they exercise the real Triton
# kernel, so they skip on the Mac dev machine and run on orion.
requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA/Triton; no GPU on this machine"
)


# --------------------------------------------------------------------- helpers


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
    """A standard (non-real, but mathematically valid) rotary cos/sin table
    -- used only to exercise the RoPE-reuse plumbing; parity is against
    `apply_rope_to_k` itself, so the table's exact frequencies don't matter.
    """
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
    """Fit a single Tucker group (production `Tucker2Partial`, exact SVD) on
    synthetic K/V, JL-encode the residual, and wrap the result in the frozen
    contract. Returns (group, original X_k, original X_v, expected_k,
    expected_v) so callers can check against production reconstructions
    directly -- expected_k/expected_v are per-slot dense reconstructions
    (Tucker low-rank + JL decode) computed via the SAME production calls used
    to build the payloads, independent of `reconstruct_dense`'s own code path.
    """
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
    """Standard (non-blocked, non-streaming) SDPA-style attention over dense
    K/V, with explicit GQA head repetition and causal masking by absolute
    position. Independent of `attention_on_factors` -- this is the ground
    truth it is compared against.

    `attn_mask`, if given, is either 2D (T_q, T_total, shared across heads)
    or 3D (num_query_heads, T_q, T_total, one per query head) -- the same
    two shapes `AttentionInputs.attn_mask` documents.
    """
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


# --------------------------------------------------------- layout validation


def test_group_layout_rejects_duplicate_layer():
    with pytest.raises(ValueError):
        GroupLayout(groups=[[0, 1], [1, 2]]).validate()


def test_group_layout_rejects_empty_group():
    with pytest.raises(ValueError):
        GroupLayout(groups=[[0], []]).validate()


def test_tucker_group_factors_rejects_noncontiguous_token_factor():
    # jolt_library port: core/feature_factor built as bf16 (this library's
    # storage dtype, see kernels/layout.py's module docstring) so the dtype
    # check does not fire FIRST and mask the contiguity check this test
    # actually targets.
    core = torch.randn(1, 2, 4, 4, dtype=torch.bfloat16)
    token_factor = torch.randn(10, 8, dtype=torch.bfloat16)[:, :4]  # column-slice: non-contiguous
    feature_factor = torch.randn(4, 4, dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        TuckerGroupFactors(core=core, token_factor=token_factor, feature_factor=feature_factor).validate()


def test_tucker_group_factors_rejects_wrong_dtype():
    # jolt_library port: the required storage dtype is bf16 here (was fp32
    # in the thesis repo this test was ported from); core stays a WRONG
    # dtype (float16) while token_factor/feature_factor are bf16 (correct),
    # so the raised ValueError isolates core's dtype check.
    core = torch.randn(1, 2, 4, 4).half()
    token_factor = torch.randn(10, 4, dtype=torch.bfloat16)
    feature_factor = torch.randn(4, 4, dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        TuckerGroupFactors(core=core, token_factor=token_factor, feature_factor=feature_factor).validate()


def test_tucker_group_factors_rejects_rank_mismatch():
    # jolt_library port: bf16 dtype (this library's storage contract) so the
    # rank-mismatch check below is what actually fires, not the dtype check.
    core = torch.randn(1, 2, 4, 5, dtype=torch.bfloat16).contiguous()
    token_factor = torch.randn(10, 4, dtype=torch.bfloat16).contiguous()  # token_rank=4 != core's 4 -- ok
    feature_factor = torch.randn(6, 3, dtype=torch.bfloat16).contiguous()  # feature_rank=3 != core's 5 -- mismatch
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
            scale=torch.zeros(2, 2, dtype=torch.float32),  # wrong T
            bits=8,
            numel=6,
            rotation=torch.eye(2, dtype=torch.float32),
            orig_shape=(2, 3, 2),
        ).validate()


def test_head_map_rejects_non_multiple():
    with pytest.raises(ValueError):
        HeadMap(num_query_heads=10, num_kv_heads=3).validate()


def test_head_map_gqa_and_mha_conventions():
    # Mistral-7B-v0.3: 32 query heads / 8 kv heads.
    mistral = HeadMap(num_query_heads=32, num_kv_heads=8)
    assert mistral.group_size() == 4
    assert mistral.kv_head_for_query(0) == 0
    assert mistral.kv_head_for_query(3) == 0
    assert mistral.kv_head_for_query(4) == 1
    assert mistral.kv_head_for_query(31) == 7
    assert mistral.query_heads_for_kv(7) == [28, 29, 30, 31]

    # LLaMA-2-13B MHA: 40 query heads / 40 kv heads (degenerate n_rep=1).
    llama = HeadMap(num_query_heads=40, num_kv_heads=40)
    assert llama.group_size() == 1
    for q in range(40):
        assert llama.kv_head_for_query(q) == q


# --------------------------------------------------------------- unpack_block


@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize(
    "numel,start,end",
    [
        (256, 0, 256),
        (256, 10, 200),
        (130, 0, 130),   # 130 not a multiple of vpb=4 (bits=2) -- padding edge case
        (130, 5, 130),
        (130, 0, 77),
        (37, 0, 37),     # small, not a multiple of any vpb
        (37, 3, 29),
    ],
)
def test_unpack_block_matches_full_unpack_slice(bits, numel, start, end):
    qmin, qmax = quant_range(bits)
    g = torch.Generator().manual_seed(0)
    codes = torch.randint(qmin, qmax + 1, (numel,), generator=g).to(torch.int8)
    packed = pack(codes, bits).reshape(-1)  # canonicalized flat, per the contract
    full = unpack(packed, bits, numel)
    block = unpack_block(packed, bits, numel, start, end)
    assert torch.equal(full[start:end], block), f"bits={bits} numel={numel} [{start}:{end}]"


# ------------------------------------------------------- dense reconstruction


@pytest.mark.parametrize("bits", [0, 2, 4, 8])
def test_reconstruct_dense_matches_production_within_ulp_tolerance(bits):
    # Ragged shape: T and head_dim are neither powers of two nor multiples of
    # a typical block size.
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
        # jolt_library port (2026-07): `tucker` above went through
        # `canonicalize_tucker_factors`, which casts core/token_factor/
        # feature_factor to bf16 in THIS library (a deliberate divergence
        # from the thesis repo this test was ported from -- see kernels/
        # layout.py's module docstring), while `expected` is built from
        # `X_recon = approx.reconstruct()`, the INDEPENDENT fp32 oracle that
        # never passes through that cast. The original ulp_mult=48 bound
        # (calibrated for pure fp32 cross-version accumulation-order noise)
        # is ~1000x too tight for the real bf16 round-off this now carries;
        # `_assert_close_bf16_reconstruction` (defined below, see its
        # docstring for the derivation) replaces it here.
        _assert_close_bf16_reconstruction(
            got, expected,
            label=f"bits={bits} slot={slot}: reference reconstruction vs production",
        )


def test_reconstruct_dense_asymmetric_kv_ranks():
    """K and V get independently-chosen ranks -- confirms the two
    `TuckerGroupFactors` instances (and their reconstructions) do not
    secretly share any state. Asserts on VALUES against an independent
    production oracle (Tucker2Partial.reconstruct() + JLRotatedResidual.decode(),
    computed inside `_build_group` via the exact same production calls used
    to build the payloads) -- shape-only assertions would let a zero or
    wrongly-shared reconstruction of the right shape pass silently.
    """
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
        # jolt_library port: expected_k/v come from _build_group's
        # independent fp32 oracle (Tucker2Partial.reconstruct(), never
        # bf16-cast), while got_k/v reconstruct from group.tucker_k/v --
        # bf16 storage in this library (canonicalize_tucker_factors, see
        # kernels/layout.py). rtol=1e-5/atol=1e-6 (fp32-storage tolerance)
        # replaced by the bf16-storage bound; see
        # _assert_close_bf16_reconstruction's docstring for the derivation.
        _assert_close_bf16_reconstruction(got_k, expected_k[slot], label=f"asymmetric K slot={slot}")
        _assert_close_bf16_reconstruction(got_v, expected_v[slot], label=f"asymmetric V slot={slot}")


# --------------------------------------------------- block vs dense parity


@pytest.mark.parametrize("bits", [0, 2, 4, 8])
def test_block_reconstruction_matches_dense_slices(bits):
    """The memory-bounded per-kv-head per-block primitive
    (`_reconstruct_block` + `unpack_block`) must exactly match slices of the
    independent dense reference (`reconstruct_dense` + whole-array
    `unpack`), for a block size that does NOT evenly divide T.
    """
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
            for t0 in range(0, T, 17):  # 17 does not divide 53
                t1 = min(t0 + 17, T)
                blk_k = _reconstruct_block(group.tucker_k, group.residual_k[slot], slot, kv_head, t0, t1)
                blk_v = _reconstruct_block(group.tucker_v, group.residual_v[slot], slot, kv_head, t0, t1)
                torch.testing.assert_close(blk_k, dense_k[kv_head, t0:t1], rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(blk_v, dense_v[kv_head, t0:t1], rtol=1e-5, atol=1e-6)


# ------------------------------------------------------------- RoPE parity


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


# ------------------------------------------------- attention-on-factors: GQA/MHA


@pytest.mark.parametrize(
    "n_q,n_kv,head_dim",
    [
        (32, 8, 16),   # Mistral-7B-v0.3 GQA ratio (4:1)
        (40, 40, 16),  # LLaMA-2-13B MHA (1:1)
    ],
)
def test_attention_on_factors_matches_dense_prefill_only(n_q, n_kv, head_dim):
    T = 67  # ragged: not a multiple of the block size below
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
    out = attention_on_factors(group, layer_idx, attn, block_size=17)  # 17 does not divide 67

    dense_k = reconstruct_dense_k_post_rope(group.tucker_k, group.residual_k[slot], slot, cos, sin)
    dense_v = reconstruct_dense(group.tucker_v, group.residual_v[slot], slot)
    expected = _dense_attention_reference(Q, dense_k, dense_v, group.head_map, scale, True, positions, positions)

    torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-5)


def test_attention_on_factors_zero_residual_both_sides():
    """bits=0 for BOTH K and V: pure Tucker low-rank attention, no residual
    term at all, must still match dense reference exactly.
    """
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


# ------------------------------------------------------------- dense decode tail


def test_attention_on_factors_with_dense_tail_matches_concat_dense():
    """The single most important structural requirement: compressed prefill
    and a NONEMPTY dense decode tail must be folded into the SAME softmax
    normalization, matching dense eager attention over the concatenation
    exactly -- not two attentions computed separately and blended.
    """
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
    # Query = the T_tail NEW tokens (decode-step style): they attend to the
    # full compressed prefill PLUS the dense tail generated so far.
    Q = torch.randn(n_q, T_tail, head_dim, generator=g, dtype=torch.float32)
    tail_k = torch.randn(n_kv, T_tail, head_dim, generator=g, dtype=torch.float32)  # already post-RoPE
    tail_v = torch.randn(n_kv, T_tail, head_dim, generator=g, dtype=torch.float32)
    query_positions = torch.arange(T, T + T_tail)

    attn = AttentionInputs(
        query=Q, query_positions=query_positions, cos=cos, sin=sin, scale=scale,
        causal=True, tail_k=tail_k, tail_v=tail_v,
    )
    out = attention_on_factors(group, layer_idx, attn, block_size=13)  # 13 does not divide 45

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
    """Reviewer repro: `AttentionInputs.validate()` (layout.py) permits a
    tail with T_tail == 0 (shape (n_kv, 0, head_dim)) -- it is not None, so
    before the fix `attention_on_factors` processed it and crashed inside
    `_step`'s `scores.amax(dim=-1)` on an empty key dimension
    (`IndexError: amax(): Expected reduction dim -1 to have non-zero size`).
    Fixed by treating a zero-length tail as EXACTLY equivalent to
    tail_k=None (see reference.py's tail-handling guard). Prove the two
    produce bit-exact identical output, not just "both don't crash".
    """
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
    attn_zero_tail.validate(n_q, n_kv, head_dim, T)  # must not raise -- permitted by the contract

    out_none = attention_on_factors(group, layer_idx, attn_none, block_size=7)
    out_zero_tail = attention_on_factors(group, layer_idx, attn_zero_tail, block_size=7)

    assert torch.equal(out_none, out_zero_tail), (
        "a zero-length dense tail must produce bit-exact identical output to "
        "tail_k=None -- both must skip the tail step entirely"
    )


# --------------------------------------------------- bounded-memory instrumentation


def test_attention_on_factors_never_materializes_full_dense_kv(monkeypatch):
    """Instrument the reconstruction choke point (`_reconstruct_block`) and
    confirm the largest tensor it ever returns is bounded by the block size,
    not by T -- i.e. the attention path never allocates a full dense
    (kv_heads, T, head_dim) K or V.
    """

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

    # The checks above only see `_reconstruct_block`'s RETURN size -- a future
    # implementation could allocate a full (T, head_dim) buffer INTERNALLY and
    # only slice it down before returning the block-sized piece, which the
    # above would never catch. See `test_attention_on_factors_peak_memory_is_block_bounded`
    # below for the profiler-based strengthening that closes that gap by
    # measuring PEAK LIVE memory across the whole `attention_on_factors` call.


def _peak_live_bytes(fn) -> int:
    """Peak LIVE (not per-event) CPU memory allocated during `fn()`, via
    `torch.profiler`'s `profile_memory=True` events. Each event's
    `self_cpu_memory_usage` is a signed delta (positive for an allocation,
    negative for a free) at that point in time; summing these in temporal
    order and tracking the running maximum reconstructs how much memory was
    LIVE at any single instant during the call -- unlike checking each
    event's delta against a threshold INDIVIDUALLY (the previous version of
    this test), which is blind to several small/moderate simultaneous
    allocations that never individually cross the threshold but together
    exceed it (reviewer repro: two simultaneous full-shape fp16 buffers, 4000
    bytes each, both pass a `< 8000`-byte per-event check that a single fp32
    buffer of the same total size would fail).
    """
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
    """Measure PEAK LIVE memory (see `_peak_live_bytes`) across the WHOLE
    `attention_on_factors` call -- not the largest individual profiler event,
    and not `_reconstruct_block` in isolation -- and confirm it is bounded by
    the block size and query length, never by the compressed prefill length
    T. The bound is expressed purely in ELEMENT COUNTS (block_size, T_q,
    head_dim) times a fixed, generous per-element byte ceiling (8 bytes,
    covering fp64/int64) rather than assuming any particular internal dtype
    -- so it does not depend on whether the implementation happens to use
    fp32, fp16, or int8 anywhere internally (the previous version's `T * D *
    4` threshold silently assumed fp32 and both the per-event granularity and
    the dtype assumption were the reviewer's two independent findings).
    Uses a DECODE-style query (a small, fixed T_q of new tokens attending
    over the compressed prefill), not a full T_q == T self-attention pass --
    the (n_rep, T_q, block_size) attention-score tensor legitimately scales
    with T_q, so pinning T_q small and fixed isolates the property actually
    under test (memory independent of T) from that unrelated, legitimate
    scaling axis.

    Directly proves the T-independence (not just asserting a bound that
    happens to have no T term in it) by running the SAME config at two T
    values 16x apart and requiring the observed peak not to grow between
    them -- a real O(T) leak of any dtype would blow through this
    comparison long before it blew through the absolute bound.
    """

    T_q = 4

    def _make(T):
        group, _X_k, _X_v, _exp_k, _exp_v = _build_group(
            n_layers=1, n_kv=n_kv, T=T, head_dim=head_dim,
            r_t_k=6, r_d_k=5, r_t_v=6, r_d_v=5,
            bits_k=bits, bits_v=bits, seed=21, n_q=n_q,
        )
        cos, sin = _rotary_table(T, head_dim)
        Q = torch.randn(n_q, T_q, head_dim, dtype=torch.float32)
        positions = torch.arange(T, T + T_q)  # decode-step style: new tokens after the prefill
        attn = AttentionInputs(
            query=Q, query_positions=positions, cos=cos, sin=sin,
            scale=1.0 / (head_dim ** 0.5), causal=True,
        )
        return group, attn

    T_small, T_large = 200, 3200  # 16x apart
    group_small, attn_small = _make(T_small)
    group_large, attn_large = _make(T_large)

    peak_small = _peak_live_bytes(
        lambda: ref.attention_on_factors(group_small, 0, attn_small, block_size=block_size)
    )
    peak_large = _peak_live_bytes(
        lambda: ref.attention_on_factors(group_large, 0, attn_large, block_size=block_size)
    )

    BYTES_CEILING = 8  # generous per-element byte assumption (fp64/int64) -- dtype-independent
    SAFETY = 64  # headroom for the handful of legitimate simultaneous temporaries per block
    bound = SAFETY * (block_size + T_q) * head_dim * BYTES_CEILING  # deliberately has NO T term

    assert peak_small > 0 and peak_large > 0, "profiler instrumentation never fired"
    assert peak_small <= bound, (
        f"T={T_small}: peak live memory {peak_small} bytes exceeds the "
        f"T-independent bound {bound} bytes"
    )
    assert peak_large <= bound, (
        f"T={T_large}: peak live memory {peak_large} bytes exceeds the "
        f"T-independent bound {bound} bytes -- suspected O(T) allocation"
    )
    assert peak_large <= peak_small * 1.5, (
        f"peak live memory grew from {peak_small} bytes (T={T_small}) to "
        f"{peak_large} bytes (T={T_large}, {T_large // T_small}x larger) -- "
        f"attention_on_factors is materializing memory proportional to the "
        f"compressed prefill length T, not just the block size"
    )


# ------------------------------------------------------------------- real data
# Real Mistral-7B-v0.3 pre-RoPE K/V (see tests/conftest.py's `real_mistral_kv`
# fixture -- cached at tests/fixtures/mistral_kv_small.pt, no model weights
# needed to run this test on this machine). Query and the rotary table are
# synthetic: this fixture was captured with capture_q=False (conftest.py),
# so no real Q or real captured cos/sin exists to reuse here. That is within
# the project's "real caches only" rule, which is about K/V activation
# realism for the COMPRESSION math (Tucker fit + JL residual), not about
# Q/RoPE-table realism for the attention-plumbing check.


def test_real_mistral_kv_reconstruction_and_attention(real_mistral_kv):
    layer_idx = sorted(real_mistral_kv)[0]
    K = real_mistral_kv[layer_idx]["k"]  # (8, T~142, 128), real pre-RoPE
    V = real_mistral_kv[layer_idx]["v"]
    n_kv, T, head_dim = K.shape
    assert n_kv == 8 and head_dim == 128, "expected real Mistral-7B-v0.3 GQA shape"

    X_k, X_v = K.unsqueeze(0), V.unsqueeze(0)  # single-layer group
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
    n_q = 32  # real Mistral-7B-v0.3 query-head count (n_kv=8 -> GQA ratio 4:1)
    head_map = HeadMap(num_query_heads=n_q, num_kv_heads=n_kv)
    group = FactorizedKVGroup(
        layout=layout, tucker_k=tucker_k, tucker_v=tucker_v,
        residual_k={layer_idx: residual_k}, residual_v={layer_idx: residual_v},
        head_map=head_map,
    )
    group.validate()

    # (a) reconstruction parity vs. production Tucker + JL decode. NOT
    # bit-exact in this library: tucker_k/tucker_v went through
    # canonicalize_tucker_factors, which casts to bf16 storage here (see
    # kernels/layout.py's module docstring -- a deliberate divergence from
    # the thesis repo this test was ported from), while expected_k/v are
    # built from the independent fp32 approx_k/v.reconstruct(). Real
    # Mistral-7B-v0.3 K reaches |K|~7.2 (see notes.md 2026-07-24
    # measurement), so the bf16-storage tolerance
    # (_assert_close_bf16_reconstruction) replaces the fp32-storage
    # rtol=1e-5/atol=1e-6 bound used in the thesis repo's version of this
    # test.
    expected_k = approx_k.reconstruct()[0] + enc_k.decode(encoded_k)
    expected_v = approx_v.reconstruct()[0] + enc_v.decode(encoded_v)
    got_k = reconstruct_dense(tucker_k, residual_k, 0)
    got_v = reconstruct_dense(tucker_v, residual_v, 0)
    _assert_close_bf16_reconstruction(got_k, expected_k, label="real Mistral K reconstruction")
    _assert_close_bf16_reconstruction(got_v, expected_v, label="real Mistral V reconstruction")

    # (b) attention-on-factors vs. dense SDPA-style attention on REAL K/V.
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


# -------------------------------------------- HeadMap exhaustive inverse check


@pytest.mark.parametrize(
    "n_q,n_kv",
    [
        (32, 8),   # Mistral-7B-v0.3 GQA ratio 4:1
        (40, 40),  # LLaMA-2-13B MHA, degenerate n_rep=1
    ],
)
def test_head_map_query_heads_for_kv_is_exhaustive_inverse(n_q, n_kv):
    """`query_heads_for_kv` and `kv_head_for_query` must be exact inverses for
    EVERY kv head, and together must partition all `n_q` query heads with no
    overlaps and no gaps. The existing spot-check test only exercised a
    handful of query heads (0, 3, 4, 31 for GQA; a full sweep for MHA only);
    a wrong partition among an untested kv head could pass every parity
    check that only ever queries the same few heads.
    """
    hm = HeadMap(num_query_heads=n_q, num_kv_heads=n_kv)
    hm.validate()
    seen: set[int] = set()
    for kv_head in range(n_kv):
        q_heads = hm.query_heads_for_kv(kv_head)
        assert len(q_heads) == hm.group_size()
        for q in q_heads:
            assert q not in seen, f"query head {q} assigned to more than one kv head"
            seen.add(q)
            assert hm.kv_head_for_query(q) == kv_head, (
                f"query_heads_for_kv/kv_head_for_query are not inverses: "
                f"q={q}, expected kv_head={kv_head}, got {hm.kv_head_for_query(q)}"
            )
    assert seen == set(range(n_q)), (
        f"query_heads_for_kv does not partition all {n_q} query heads across "
        f"{n_kv} kv heads: covered {sorted(seen)}"
    )


def _assert_consecutive_grouping(hm: HeadMap, n_q: int, n_kv: int) -> None:
    """Spec-derived assertion of the documented consecutive-block GQA
    convention (`HeadMap`'s docstring): kv_head 0 serves query heads
    [0, n_rep), kv_head 1 serves [n_rep, 2*n_rep), etc. The expected mapping
    is computed HERE, directly from n_q/n_kv arithmetic -- NEVER by calling
    `kv_head_for_query`/`query_heads_for_kv` to derive it -- so this is an
    INDEPENDENT oracle. The mutual-inverse/partition test above is not: it
    only checks the two methods agree with EACH OTHER, so a mutation that
    consistently relabels which kv head owns which contiguous block (e.g.
    swapping two interior groups) passes it undetected, since both methods
    would still be exact inverses of each other and still partition all
    query heads -- just under the wrong labeling (Codex xhigh review,
    2026-07-19; see the dedicated regression test below, which proves this
    function catches exactly that mutation).
    """
    n_rep = n_q // n_kv
    for q in range(n_q):
        expected_kv = q // n_rep
        assert hm.kv_head_for_query(q) == expected_kv, (
            f"query head {q}: expected kv_head {expected_kv} (consecutive-block "
            f"convention), got {hm.kv_head_for_query(q)}"
        )
    for kv in range(n_kv):
        expected_q_heads = list(range(kv * n_rep, (kv + 1) * n_rep))
        got_q_heads = hm.query_heads_for_kv(kv)
        assert got_q_heads == expected_q_heads, (
            f"kv head {kv}: expected contiguous interval {expected_q_heads}, "
            f"got {got_q_heads}"
        )


@pytest.mark.parametrize(
    "n_q,n_kv",
    [
        (32, 8),   # Mistral-7B-v0.3 GQA ratio 4:1
        (40, 40),  # LLaMA-2-13B MHA, degenerate n_rep=1
    ],
)
def test_head_map_consecutive_grouping_independent_oracle(n_q, n_kv):
    hm = HeadMap(num_query_heads=n_q, num_kv_heads=n_kv)
    hm.validate()
    _assert_consecutive_grouping(hm, n_q, n_kv)


def test_head_map_independent_oracle_catches_swapped_interior_groups(monkeypatch):
    """Prove `_assert_consecutive_grouping` actually detects a wrong mapping
    that the existing mutual-inverse/partition test does NOT: monkeypatch
    `HeadMap` so kv groups 2 and 5 (both interior, mid-range groups of the
    Mistral 32/8 GQA config) are consistently swapped in BOTH
    `query_heads_for_kv` and `kv_head_for_query`. This preserves mutual
    inverse-ness and the full partition of all 32 query heads -- so (a)
    below, a replay of the OLD exhaustive-inverse test's logic, still
    passes under the swap, exactly as the reviewer found. (b) shows the NEW
    independent oracle catches it.
    """
    n_q, n_kv = 32, 8
    n_rep = n_q // n_kv
    swap = {2: 5, 5: 2}

    def swapped_query_heads_for_kv(self, kv_head):
        actual = swap.get(kv_head, kv_head)
        start = actual * n_rep
        return list(range(start, start + n_rep))

    def swapped_kv_head_for_query(self, q_head):
        raw_kv = q_head // n_rep
        return swap.get(raw_kv, raw_kv)

    monkeypatch.setattr(HeadMap, "query_heads_for_kv", swapped_query_heads_for_kv)
    monkeypatch.setattr(HeadMap, "kv_head_for_query", swapped_kv_head_for_query)

    hm = HeadMap(num_query_heads=n_q, num_kv_heads=n_kv)
    hm.validate()

    # (a) the OLD mutual-inverse/partition test's logic still passes under
    #     the swap -- proving it is NOT an independent oracle.
    seen: set[int] = set()
    for kv_head in range(n_kv):
        q_heads = hm.query_heads_for_kv(kv_head)
        assert len(q_heads) == hm.group_size()
        for q in q_heads:
            assert q not in seen
            seen.add(q)
            assert hm.kv_head_for_query(q) == kv_head
    assert seen == set(range(n_q))

    # (b) the NEW independent oracle DOES catch it.
    with pytest.raises(AssertionError):
        _assert_consecutive_grouping(hm, n_q, n_kv)


# ---------------------------------------- AttentionInputs.validate() contract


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
    attn.validate(num_query_heads=2, num_kv_heads=2, head_dim=4, seq_len=5)  # must not raise


def test_attention_inputs_validate_rejects_query_head_count_mismatch():
    """Reviewer repro: 2 actual query-head rows passed against a HeadMap that
    only declares 1 query head must be rejected, not silently truncated to
    1 output head downstream.
    """
    attn = _minimal_attn_inputs()  # query has 2 heads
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
    tail = torch.randn(2, 4, dtype=torch.float32)  # missing the T_tail axis
    attn = _minimal_attn_inputs(tail_k=tail, tail_v=tail.clone())
    with pytest.raises(ValueError):
        attn.validate(num_query_heads=2, num_kv_heads=2, head_dim=4, seq_len=5)


def test_attention_inputs_validate_accepts_2d_mask():
    T_q, T = 3, 5
    mask = torch.zeros(T_q, T, dtype=torch.float32)
    attn = _minimal_attn_inputs(T_q=T_q, T=T, attn_mask=mask)
    attn.validate(num_query_heads=2, num_kv_heads=2, head_dim=4, seq_len=T)  # must not raise


def test_attention_inputs_validate_accepts_3d_per_head_mask():
    T_q, T, n_q = 3, 5, 2
    mask = torch.zeros(n_q, T_q, T, dtype=torch.float32)
    attn = _minimal_attn_inputs(T_q=T_q, T=T, attn_mask=mask)
    attn.validate(num_query_heads=n_q, num_kv_heads=2, head_dim=4, seq_len=T)  # must not raise


def test_attention_inputs_validate_rejects_4d_mask():
    T_q, T = 3, 5
    mask = torch.zeros(1, 2, T_q, T, dtype=torch.float32)
    attn = _minimal_attn_inputs(T_q=T_q, T=T, attn_mask=mask)
    with pytest.raises(ValueError):
        attn.validate(num_query_heads=2, num_kv_heads=2, head_dim=4, seq_len=T)


def test_attention_inputs_validate_rejects_3d_mask_wrong_head_count():
    """Reviewer repro: a valid (4, 1, 2)-shaped per-head mask against a
    HeadMap declaring a different number of query heads must be rejected by
    `validate()` up front, rather than surfacing later as an opaque einsum
    dimensionality error inside `attention_on_factors`.
    """
    T_q, T = 1, 2
    mask = torch.zeros(4, T_q, T, dtype=torch.float32)
    attn = _minimal_attn_inputs(T_q=T_q, T=T, head_dim=4, attn_mask=mask)
    with pytest.raises(ValueError):
        attn.validate(num_query_heads=2, num_kv_heads=1, head_dim=4, seq_len=T)


def test_attention_inputs_validate_rejects_mask_wrong_total_length():
    T_q, T = 3, 5
    mask = torch.zeros(T_q, T + 1, dtype=torch.float32)  # wrong T_total
    attn = _minimal_attn_inputs(T_q=T_q, T=T, attn_mask=mask)
    with pytest.raises(ValueError):
        attn.validate(num_query_heads=2, num_kv_heads=2, head_dim=4, seq_len=T)


def test_attention_inputs_validate_rejects_device_mismatch():
    attn = _minimal_attn_inputs(sin=torch.randn(5, 4, dtype=torch.float32).to("meta"))
    with pytest.raises(ValueError):
        attn.validate(num_query_heads=2, num_kv_heads=2, head_dim=4, seq_len=5)


# --------------------------------------- FactorizedKVGroup.validate() contract


def _minimal_tucker(num_slots=1, num_kv=1, token_rank=1, feature_rank=1, T=2, head_dim=2):
    # jolt_library port: bf16, this library's TuckerGroupFactors storage
    # dtype (was fp32 in the thesis repo this helper was ported from -- see
    # kernels/layout.py's module docstring) -- so callers' FactorizedKVGroup.
    # validate() calls fail on the SPECIFIC invariant each test targets
    # (slot-count mismatch, duplicate layout groups, missing residual entry),
    # not on TuckerGroupFactors.validate()'s bf16 dtype check running first.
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
        layout=GroupLayout(groups=[[0], [1]]),  # two groups -- only one Tucker fit exists
        tucker_k=tucker_k, tucker_v=tucker_v,
        residual_k={0: None, 1: None}, residual_v={0: None, 1: None},
        head_map=HeadMap(num_query_heads=1, num_kv_heads=1),
    )
    with pytest.raises(ValueError):
        group.validate()


def test_factorized_kv_group_rejects_missing_residual_entry():
    """A layer present in the group's layout but absent from `residual_k` (or
    `residual_v`) must be rejected -- previously `.get(layer_idx)` at decode
    time silently turned a missing key into `None`, dropping an intended
    residual with no error anywhere.
    """
    tucker_k = _minimal_tucker(num_slots=2)
    tucker_v = _minimal_tucker(num_slots=2)
    group = FactorizedKVGroup(
        layout=GroupLayout(groups=[[0, 1]]),
        tucker_k=tucker_k, tucker_v=tucker_v,
        residual_k={0: None},  # layer 1 missing
        residual_v={0: None, 1: None},
        head_map=HeadMap(num_query_heads=1, num_kv_heads=1),
    )
    with pytest.raises(ValueError):
        group.validate()


def test_residual_payload_rejects_nonempty_packed_at_bits_zero():
    with pytest.raises(ValueError):
        ResidualPayload(
            packed=torch.zeros(4, dtype=torch.uint8),  # must be empty at bits=0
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
            scale=torch.zeros(1, 1, dtype=torch.float32),  # must be empty at bits=0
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
    ).validate()  # must not raise


# ----------------------------------------------- online-softmax fully-masked


def test_softmax_denominator_invariant_catches_corrupted_accumulator():
    """`_assert_softmax_denominator_invariants` (reference.py, run just
    before `attention_on_factors`'s final `acc / l` division) is a
    correctness ORACLE for a state the real online-softmax recurrence can
    never actually reach: `l` and `acc` always accumulate the same
    non-negative exponential weights, so there is no way to trigger a
    violation by driving `attention_on_factors` itself with any real (even
    adversarial) input -- that is precisely why the previous
    `torch.where(l > 0, l, ones)` substitution silently sanitizing negative
    or NaN `l` was not a live bug. Exercise the invariant function directly
    against deliberately corrupted (l, acc) pairs instead, to prove it
    actually trips on the three failure modes it exists to catch.
    """

    # Valid states must not raise.
    ref._assert_softmax_denominator_invariants(torch.zeros(2, 3), torch.zeros(2, 3, 4))
    ref._assert_softmax_denominator_invariants(torch.ones(2, 3), torch.randn(2, 3, 4))

    # l == 0 (no mass accumulated) but acc != 0 for the same row.
    with pytest.raises(AssertionError):
        ref._assert_softmax_denominator_invariants(torch.zeros(1, 1), torch.ones(1, 1, 4))

    # Negative l.
    with pytest.raises(AssertionError):
        ref._assert_softmax_denominator_invariants(
            torch.full((1, 1), -1.0), torch.zeros(1, 1, 4)
        )

    # NaN l.
    with pytest.raises(AssertionError):
        ref._assert_softmax_denominator_invariants(
            torch.full((1, 1), float("nan")), torch.zeros(1, 1, 4)
        )


def test_attention_on_factors_masked_first_block_then_valid_negative_logit(monkeypatch):
    """Reviewer repro: two one-token compressed blocks, the first fully
    masked and the second with a very negative logit (-1000) and a known
    value. Before the fix, storing the 0-substituted "safe" max back into
    the running max `m` made the second (real) block get normalized against
    0 instead of its own true max, underflowing to exactly zero and turning
    the final division into 0/0 = NaN. Expected: the known value [3, 4],
    not [nan, nan].
    """

    n_q, n_kv, head_dim, T = 1, 1, 2, 2
    group, _X_k, _X_v, _exp_k, _exp_v = _build_group(
        n_layers=1, n_kv=n_kv, T=T, head_dim=head_dim,
        r_t_k=1, r_d_k=1, r_t_v=1, r_d_v=1,
        bits_k=0, bits_v=0, seed=30, n_q=n_q,
    )
    layer_idx = 0

    def fake_reconstruct_block(tucker, residual, slot, kv_head, t_start, t_end):
        is_k = tucker is group.tucker_k
        if t_start == 0:  # first block: values irrelevant, it's masked out below
            return torch.zeros(t_end - t_start, head_dim, dtype=torch.float32)
        return (
            torch.tensor([[-1000.0, 0.0]], dtype=torch.float32)
            if is_k
            else torch.tensor([[3.0, 4.0]], dtype=torch.float32)
        )

    monkeypatch.setattr(ref, "_reconstruct_block", fake_reconstruct_block)

    Q = torch.tensor([[[1.0, 0.0]]])  # (n_q=1, T_q=1, head_dim=2)
    cos = torch.ones(T, head_dim, dtype=torch.float32)
    sin = torch.zeros(T, head_dim, dtype=torch.float32)  # identity RoPE
    mask = torch.tensor([[float("-inf"), 0.0]])  # mask position 0, allow position 1

    attn = AttentionInputs(
        query=Q, query_positions=torch.tensor([0], dtype=torch.int64),
        cos=cos, sin=sin, scale=1.0, causal=False, attn_mask=mask,
    )
    out = ref.attention_on_factors(group, layer_idx, attn, block_size=1)

    torch.testing.assert_close(out[0, 0], torch.tensor([3.0, 4.0]), rtol=1e-6, atol=1e-6)
    assert not torch.isnan(out).any()


def test_attention_on_factors_entirely_masked_row_returns_zeros():
    """A query row masked for its ENTIRE length (every compressed block, no
    dense tail) never accumulates any softmax mass: before the fix this hit
    acc/l == 0/0 == NaN at the final division. Convention: such a row
    returns zeros -- verify no NaN and exact zeros for the masked row, while
    an unmasked row in the SAME call is unaffected.

    Uses a 3D PER-HEAD mask (head 0 fully masked, head 1 left all-zero) so
    the "unmasked row is unaffected" claim is actually exercised: the
    previous version used a 2D mask, which (per `AttentionInputs.attn_mask`'s
    documented shape contract) is shared identically across every query
    head, so it masked BOTH heads here and there was no real unmasked
    control row despite the docstring claiming one (Codex xhigh review,
    2026-07-19).
    """
    n_q, n_kv, head_dim, T = 2, 1, 4, 4  # head_dim even -- required by _rotary_table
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
    mask[0, 0, :] = float("-inf")  # head 0's row masked against every key
    # mask[1] stays all-zero -- the unmasked control row.

    attn = AttentionInputs(
        query=Q, query_positions=positions,
        cos=cos, sin=sin, scale=scale, causal=False, attn_mask=mask,
    )
    out = attention_on_factors(group, layer_idx, attn, block_size=2)

    assert not torch.isnan(out).any(), "fully-masked row must not produce NaN"
    torch.testing.assert_close(out[0, 0], torch.zeros(head_dim), rtol=0, atol=0)

    # Control row: head 1 is NOT masked -- its output must match the dense
    # reference exactly (within the file's attention tolerance), proving the
    # masked head's zero-output convention did not leak into or perturb the
    # unmasked head sharing the same compressed kv_head.
    dense_k = reconstruct_dense_k_post_rope(group.tucker_k, group.residual_k[slot], slot, cos, sin)
    dense_v = reconstruct_dense(group.tucker_v, group.residual_v[slot], slot)
    expected = _dense_attention_reference(
        Q, dense_k, dense_v, group.head_map, scale, False, positions, torch.arange(T), attn_mask=mask
    )
    torch.testing.assert_close(out[1], expected[1], rtol=1e-4, atol=1e-5)


# --------------------------------------------------- attn_mask shape contract


@pytest.mark.parametrize(
    "n_q,n_kv,head_dim",
    [
        (32, 8, 16),   # Mistral-7B-v0.3 GQA ratio 4:1
        (40, 40, 16),  # LLaMA-2-13B MHA, degenerate n_rep=1
    ],
)
def test_attention_on_factors_2d_mask_matches_dense(n_q, n_kv, head_dim):
    """A 2D (T_q, T_total) mask, shared across all query heads, must match
    the dense reference under the SAME mask.
    """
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

    # Mask out every 3rd key position (never position 0, to avoid also
    # causally-masking query row 0 into a fully-masked row -- see the
    # dedicated fully-masked-row test above for that case).
    mask = torch.zeros(T, T, dtype=torch.float32)
    mask[:, 1::3] = float("-inf")

    attn = AttentionInputs(
        query=Q, query_positions=positions, cos=cos, sin=sin, scale=scale,
        causal=True, attn_mask=mask,
    )
    out = attention_on_factors(group, layer_idx, attn, block_size=17)  # 17 does not divide 40

    dense_k = reconstruct_dense_k_post_rope(group.tucker_k, group.residual_k[slot], slot, cos, sin)
    dense_v = reconstruct_dense(group.tucker_v, group.residual_v[slot], slot)
    expected = _dense_attention_reference(
        Q, dense_k, dense_v, group.head_map, scale, True, positions, positions, attn_mask=mask
    )
    torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize(
    "n_q,n_kv,head_dim",
    [
        (32, 8, 16),   # Mistral-7B-v0.3 GQA ratio 4:1
        (40, 40, 16),  # LLaMA-2-13B MHA, degenerate n_rep=1
    ],
)
def test_attention_on_factors_3d_per_head_mask_matches_dense(n_q, n_kv, head_dim):
    """A 3D (num_query_heads, T_q, T_total) per-head mask must be sliced down
    to each kv head's OWN query-head group before use -- not broadcast whole
    or misapplied across the wrong heads. Reviewer repro used a (4, 1, 2)
    mask that raised a RuntimeError inside the einsum; this masks a
    DIFFERENT key position per query head so a head-slicing bug (wrong
    heads, or the whole per-head mask leaking into one kv head's block)
    produces a head-dependent mismatch against the dense oracle.
    """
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

    # Per-query-head mask: head q masks key position `1 + q % (T - 1)`
    # (never position 0, to avoid a causally-fully-masked row 0 for any
    # head). A wrong head selection would apply the wrong head's mask to a
    # given query head's scores, producing a detectably different output.
    mask = torch.zeros(n_q, T, T, dtype=torch.float32)
    for q in range(n_q):
        target = 1 + (q % (T - 1))
        mask[q, :, target] = float("-inf")

    attn = AttentionInputs(
        query=Q, query_positions=positions, cos=cos, sin=sin, scale=scale,
        causal=True, attn_mask=mask,
    )
    out = attention_on_factors(group, layer_idx, attn, block_size=17)  # 17 does not divide 40

    dense_k = reconstruct_dense_k_post_rope(group.tucker_k, group.residual_k[slot], slot, cos, sin)
    dense_v = reconstruct_dense(group.tucker_v, group.residual_v[slot], slot)
    expected = _dense_attention_reference(
        Q, dense_k, dense_v, group.head_map, scale, True, positions, positions, attn_mask=mask
    )
    torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-5)


# ------------------------------------------------------- FlashJoLT Step 3
# Triton reconstruction kernel (flashjolt/kernels/kernel.py). Parity
# target: reference.reconstruct_dense. This machine has no CUDA/Triton, so
# the CUDA-gated tests below skip here and run on orion (see kernel.py's
# module docstring / A100 runbook). What runs and passes HERE: the module
# imports cleanly without Triton, and the CPU-fallback dispatch path is
# exercised end to end.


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
    """Per-element mixed absolute/relative tolerance: `|got_i - expected_i|
    <= ulp_mult*eps + ulp_mult*eps*|expected_i|` for EVERY element `i`
    independently.

    Replaces a GLOBAL bound (`ulp_mult * eps * expected.abs().max()`) that
    was a real correctness hole: Codex xhigh's counterexample showed
    reference returning 8.0 at one position while Triton returned 0.0
    (totally wrong), while a separate large output elsewhere (~6.4e9)
    inflated the global tolerance to ~48828, so `diff <= tol` still passed.
    A per-element bound cannot be inflated by an unrelated large element --
    each position is checked against its OWN expected magnitude.

    `ulp_mult` is not guessed: measured on orion (A100, torch 2.5.1+cu121,
    triton 3.1.0), 2026-07-20, by running every parity scenario in this file
    (reconstruction bits in {0,2,4,8}, RoPE bits in {0,2,4,8}, asymmetric
    K/V ranks+bits, small below-16-lane head_dim, V-never-rotated) and
    recording the actual max per-element absolute diff: ~1.19e-6 (~10 eps)
    uniformly across every scenario, reconstruction and RoPE alike -- there
    was no case where the RoPE-chained path showed materially more error
    than plain reconstruction. Call sites use `ulp_mult=48` for plain
    reconstruction (~4.8x headroom over the ~10-eps measurement) and
    `ulp_mult=64` for the RoPE-chained path (~6.4x headroom, matching the
    original code's intent of extra slack for the longer op chain even
    though the measured error did not actually grow). Not rtol=2e-2 --
    banned in this project as a correctness gate (CLAUDE.md); `ulp_mult*eps`
    is float32 eps (~1.19e-7) scaled by a small integer, several orders of
    magnitude tighter.
    """
    eps = torch.finfo(torch.float32).eps
    atol = ulp_mult * eps
    rtol = ulp_mult * eps
    # FINITENESS GATE (external review, 2026-07-20, "sixth test that cannot
    # fail"): `diff > bound` is False for NaN diff (IEEE: any comparison with
    # NaN is False), so without this gate an ENTIRELY-NaN `got` sailed
    # through the tolerance check below -- the exact vacuous-pass class this
    # helper was introduced to eliminate. Require every element of BOTH
    # sides to be finite BEFORE any tolerance math; fail loudly otherwise.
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


# bf16 Tucker-factor-storage tolerance (jolt_library port, 2026-07). This
# library casts `TuckerGroupFactors.core`/`.token_factor`/`.feature_factor`
# to bfloat16 at `canonicalize_tucker_factors()` (see kernels/layout.py's
# module docstring) -- the thesis repo this file was ported from stores
# those same factors in fp32. Any comparison here between a
# `reconstruct_dense`/`reconstruct_dense_k_post_rope` call over a
# `canonicalize_tucker_factors(...)`-built `TuckerGroupFactors` (bf16) and an
# INDEPENDENT fp32 oracle (`Tucker4DApproximation.reconstruct()`, never
# passed through `canonicalize_tucker_factors`) now carries real bf16
# round-off on top of the pure fp32 accumulation-order noise the ulp-based
# `_assert_close_per_element` above was calibrated for -- that helper's
# atol=rtol=48*eps~5.7e-6 is roughly 1000x too tight for this comparison and
# fails on essentially every element. This is NOT true for comparisons where
# BOTH sides consume the SAME (already bf16-cast) `TuckerGroupFactors`
# instance (e.g. block-vs-dense, attention-on-factors-vs-dense-reconstructed-
# K/V, or a CUDA tensor moved from the same CPU-built tucker object) --
# those stay on `_assert_close_per_element` unchanged, since the bf16
# rounding is identical on both sides and cancels out.
#
# Bound derivation: bfloat16 has an 8-bit mantissa (7 explicit + implicit
# leading bit), so its unit round-off is 2**-8 ~ 3.9e-3 relative per stored
# factor element; propagated through the token-rank/feature-rank Tucker
# contraction in fp32 accumulation, the empirically measured worst-case
# per-element absolute diff (this file's `_build_group`/`Tucker2Partial.fit`
# synthetic scenarios, bits in {0,2,4,8}, 20 seeds, plus the real
# Mistral-7B-v0.3 K/V fixture in `test_real_mistral_kv_reconstruction_and_
# attention`) was ~0.0125 (synthetic, |X| ~ N(0,1)) and ~0.040 (real K,
# |K|_max ~ 7.2) -- both comfortably below the atol+rtol*|expected| bound
# below (worst observed ratio to the bound: 0.32 synthetic, 0.63 real;
# measured 2026-07-24, see notes.md). NOT rtol=2e-2 alone (banned in this
# project as a correctness gate) -- this is a per-element MIXED bound with
# an absolute floor for near-zero elements, same structure as
# `_assert_close_per_element`, just calibrated for bf16 storage instead of
# fp32 accumulation-order noise.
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
    bound = _BF16_FACTOR_ATOL + _BF16_FACTOR_RTOL * expected.abs()
    bad = diff > bound
    if bool(bad.any()):
        flat_idx = int(diff.flatten().argmax())
        raise AssertionError(
            f"{label}: {int(bad.sum())} element(s) (of {bad.numel()}) exceed the "
            f"bf16-factor-storage tolerance (atol={_BF16_FACTOR_ATOL}, "
            f"rtol={_BF16_FACTOR_RTOL}); worst offender: "
            f"diff={diff.flatten()[flat_idx].item():.3e} at flat index {flat_idx} "
            f"(expected={expected.flatten()[flat_idx].item():.3e}, "
            f"got={got.flatten()[flat_idx].item():.3e}), bound there="
            f"{bound.flatten()[flat_idx].item():.3e}"
        )


# ------------------------------------- comparator self-tests (finiteness gate)
# These prove `_assert_close_per_element` DISCRIMINATES: before the
# finiteness gate above, an all-NaN `got` PASSED (NaN > bound is False for
# every element, so `bad.any()` was False). These tests fail on the pre-fix
# helper and pass on the fixed one -- they are the permanent regression
# guard for the vacuous-pass hole.


def test_assert_close_per_element_rejects_all_nan_got():
    """THE hole: an entirely-NaN kernel output previously passed. It must
    now fail loudly with a nonfinite-specific message."""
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
    """A poisoned ORACLE must also fail loudly, never silently anchor a
    vacuous comparison."""
    got = torch.ones(4)
    expected = torch.ones(4)
    expected[1] = float("nan")
    with pytest.raises(AssertionError, match="nonfinite"):
        _assert_close_per_element(got, expected, ulp_mult=64, label="bad oracle")


def test_assert_close_per_element_still_passes_and_fails_on_finite_inputs():
    """The gate must not change behavior for finite inputs: equal tensors
    pass, an in-tolerance perturbation passes, an out-of-tolerance finite
    error still fails with the per-element message."""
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
    """Import must not raise regardless of whether `triton` is installed --
    mirrors `test_triton_unpack.py`'s equivalent check for this new module.
    """
    import flashjolt.kernels.kernel as kernel_mod

    try:
        import triton  # noqa: F401
        expected = True
    except ImportError:
        expected = False
    assert kernel_mod.TRITON_AVAILABLE is expected


def test_kernel_reconstruct_dense_cpu_is_reference_reconstruct_dense():
    """`reconstruct_dense_cpu` must be the actual production
    `reference.reconstruct_dense` function (re-exported, not reimplemented)
    -- if this ever drifted to a separate copy, the two could silently
    diverge.
    """

    assert kernel.reconstruct_dense_cpu is ref.reconstruct_dense


def test_kernel_dispatch_matches_cpu_reference_on_this_machine():
    """No CUDA/Triton on this machine -- `kernel.reconstruct_dense`'s
    dispatcher must report backend="cpu" and match `reference.reconstruct_dense`
    bit-exact (same underlying function, called through the dispatcher).
    """

    n_layers, n_kv, T, head_dim = 2, 2, 20, 8
    r_t, r_d = 3, 4
    g = torch.Generator().manual_seed(60)
    X = torch.randn(n_layers, n_kv, T, head_dim, generator=g, dtype=torch.float32)
    approx = Tucker2Partial().fit(X, (n_layers, n_kv, r_t, r_d))
    tucker = canonicalize_tucker_factors(approx.core, approx.factors[2], approx.factors[3])

    assert kernel.select_backend(tucker.core.device) == "cpu"
    got = kernel.reconstruct_dense(tucker, None, slot=0)
    expected = reconstruct_dense(tucker, None, slot=0)
    assert torch.equal(got, expected)


# --------------------------------------------------------------- CUDA-gated
# Exercise the actual Triton kernel. Skip on this machine (no CUDA/Triton),
# run on orion.


@requires_cuda
@pytest.mark.parametrize("bits", [0, 2, 4, 8])
def test_triton_kernel_reconstruct_dense_matches_cpu_reference(bits):
    """Parity between the Triton kernel and `reference.reconstruct_dense`
    (the normative oracle) across every supported bit width, including
    bits=0 (residual skipped entirely). Deliberately ragged/non-power-of-two
    T and head_dim, a NONZERO group slot, and T=150 > the kernel's fixed
    BLOCK_T=64 so this exercises multiple program launches along the token
    axis, not just a single in-block reconstruction (a program_id-ignoring
    kernel bug would only show up once T exceeds one block -- see the task
    spec's oracle-with-all-small-vectors caveat).
    """

    n_layers, n_kv, T, head_dim = 3, 2, 150, 47
    r_t, r_d = 5, 7
    slot = 2  # nonzero group slot: last of 3 layers
    g = torch.Generator().manual_seed(50)
    X = torch.randn(n_layers, n_kv, T, head_dim, generator=g, dtype=torch.float32)
    approx = Tucker2Partial().fit(X, (n_layers, n_kv, r_t, r_d))
    tucker = canonicalize_tucker_factors(approx.core, approx.factors[2], approx.factors[3])
    X_recon = approx.reconstruct()

    if bits == 0:
        residual = None
    else:
        E = X[slot] - X_recon[slot]
        enc = JLRotatedResidual(bits=bits, seed=slot)
        encoded = enc.encode(E)
        residual = _payload_from_encoded(encoded, enc, tuple(E.shape))

    expected = reconstruct_dense(tucker, residual, slot)  # CPU reference oracle

    tucker_cuda = _tucker_to_device(tucker, "cuda")
    residual_cuda = _residual_to_device(residual, "cuda")
    assert kernel.select_backend(tucker_cuda.core.device) == "triton"

    got = kernel.reconstruct_dense(tucker_cuda, residual_cuda, slot).cpu()
    # Per-element mixed absolute/relative bound, not a global-max tolerance
    # (a totally wrong SMALL element could hide behind an unrelated large
    # element inflating a global bound -- see _assert_close_per_element's
    # docstring) and not rtol=2e-2 (banned in this project as a correctness
    # gate -- see CLAUDE.md). ulp_mult=48 measured on orion for this exact
    # scenario family (see _assert_close_per_element's docstring for the
    # measurement).
    _assert_close_per_element(
        got, expected, ulp_mult=48,
        label=f"reconstruct_dense triton vs reference (bits={bits} slot={slot})",
    )


@requires_cuda
def test_triton_kernel_asymmetric_kv_ranks_and_bits():
    """K and V get independently-chosen ranks AND bit widths, exercised
    through the SAME kernel entry point with two separate calls (the
    contract's per-side design, see layout.py) -- confirms neither call
    secretly shares state with the other, and that different bit widths on
    each side both decode correctly through the shared `_decode_lane`
    device function.
    """

    group, _X_k, _X_v, expected_k, expected_v = _build_group(
        n_layers=2, n_kv=3, T=90, head_dim=37,
        r_t_k=4, r_d_k=9, r_t_v=11, r_d_v=5,
        bits_k=2, bits_v=8, seed=51,
    )
    slot = 1  # nonzero slot
    assert group.tucker_k.token_rank == 4 and group.tucker_k.feature_rank == 9
    assert group.tucker_v.token_rank == 11 and group.tucker_v.feature_rank == 5

    tucker_k_cuda = _tucker_to_device(group.tucker_k, "cuda")
    tucker_v_cuda = _tucker_to_device(group.tucker_v, "cuda")
    residual_k_cuda = _residual_to_device(group.residual_k[slot], "cuda")
    residual_v_cuda = _residual_to_device(group.residual_v[slot], "cuda")

    got_k = kernel.reconstruct_dense(tucker_k_cuda, residual_k_cuda, slot).cpu()
    got_v = kernel.reconstruct_dense(tucker_v_cuda, residual_v_cuda, slot).cpu()

    # jolt_library port: expected_k/v are _build_group's independent fp32
    # oracle; got_k/v reconstruct from group.tucker_k/v, bf16 storage in
    # this library (see kernels/layout.py's module docstring) -- same
    # bf16-storage tolerance swap as the CPU-run tests above (this test
    # itself is @requires_cuda and skips on this machine, fixed here for
    # correctness on an actual GPU run).
    _assert_close_bf16_reconstruction(got_k, expected_k[slot], label="asymmetric K triton vs reference")
    _assert_close_bf16_reconstruction(got_v, expected_v[slot], label="asymmetric V triton vs reference")


# ------------------------------------------------------------------- FlashJoLT Step 4
# In-kernel RoPE, attention dtype conversion, dense decode tail plumbing
# (flashjolt/kernels/kernel.py). Parity targets: `reference.
# reconstruct_dense_k_post_rope` for the RoPE path, `apply_rope_to_k` for
# RoPE correctness itself. CUDA-gated tests skip on this machine (no
# CUDA/Triton) and run on orion. What runs and passes HERE: the CPU
# fallback/dispatch path for every new function, exercised end to end.


def test_kernel_reconstruct_dense_k_post_rope_cpu_is_reference():
    """`reconstruct_dense_k_post_rope_cpu` must be the actual production
    `reference.reconstruct_dense_k_post_rope` function (re-exported, not
    reimplemented) -- mirrors the equivalent Step 3 check for
    `reconstruct_dense_cpu`.
    """

    assert kernel.reconstruct_dense_k_post_rope_cpu is ref.reconstruct_dense_k_post_rope


def test_kernel_reconstruct_dense_k_post_rope_dispatch_matches_cpu_reference_on_this_machine():
    """No CUDA/Triton on this machine -- the dispatcher must report
    backend="cpu" and match `reference.reconstruct_dense_k_post_rope`
    bit-exact.
    """

    n_layers, n_kv, T, head_dim = 2, 2, 30, 8
    r_t, r_d = 3, 4
    g = torch.Generator().manual_seed(61)
    X = torch.randn(n_layers, n_kv, T, head_dim, generator=g, dtype=torch.float32)
    approx = Tucker2Partial().fit(X, (n_layers, n_kv, r_t, r_d))
    tucker = canonicalize_tucker_factors(approx.core, approx.factors[2], approx.factors[3])
    cos, sin = _rotary_table(T, head_dim)

    assert kernel.select_backend(tucker.core.device) == "cpu"
    got = kernel.reconstruct_dense_k_post_rope(tucker, None, slot=0, cos=cos, sin=sin)
    expected = reconstruct_dense_k_post_rope(tucker, None, slot=0, cos=cos, sin=sin)
    assert torch.equal(got, expected)


def test_kernel_reconstruct_dense_out_dtype_cast_on_this_machine():
    """`out_dtype` casts the FINISHED fp32 result, exactly like plain
    `.to(dtype)` applied to the fp32 oracle -- exercised on the CPU dispatch
    path (works without CUDA) for both plain reconstruction and the RoPE'd K
    path. Checked bit-exact (not a loose tolerance): fp32->fp16 downcast is a
    deterministic IEEE round-to-nearest operation, so the kernel's result
    must equal `fp32_result.to(torch.float16)` exactly.
    """

    n_layers, n_kv, T, head_dim = 1, 2, 20, 8
    r_t, r_d = 3, 4
    g = torch.Generator().manual_seed(62)
    X = torch.randn(n_layers, n_kv, T, head_dim, generator=g, dtype=torch.float32)
    approx = Tucker2Partial().fit(X, (n_layers, n_kv, r_t, r_d))
    tucker = canonicalize_tucker_factors(approx.core, approx.factors[2], approx.factors[3])
    cos, sin = _rotary_table(T, head_dim)

    fp32 = kernel.reconstruct_dense(tucker, None, slot=0)
    fp16 = kernel.reconstruct_dense(tucker, None, slot=0, out_dtype=torch.float16)
    assert fp16.dtype == torch.float16
    assert torch.equal(fp16, fp32.to(torch.float16))

    k_fp32 = kernel.reconstruct_dense_k_post_rope(tucker, None, slot=0, cos=cos, sin=sin)
    k_fp16 = kernel.reconstruct_dense_k_post_rope(tucker, None, slot=0, cos=cos, sin=sin, out_dtype=torch.float16)
    assert k_fp16.dtype == torch.float16
    assert torch.equal(k_fp16, k_fp32.to(torch.float16))


def test_kernel_dense_tail_helpers_match_manual_concat_on_this_machine():
    """`reconstruct_dense_k_post_rope_with_tail` / `_v_with_tail` dispatch
    through `select_backend` exactly like the plain reconstruction functions
    -- exercised here on the CPU path (no CUDA needed): a nonempty tail must
    equal a manual `torch.cat`, and a zero-length tail must equal omitting
    the tail entirely (matching `reference.py::attention_on_factors`'s
    tail-handling convention).
    """

    n_kv, T, T_tail, head_dim = 2, 22, 5, 8
    r_t, r_d = 3, 4
    slot = 0
    g = torch.Generator().manual_seed(74)
    X_k = torch.randn(1, n_kv, T, head_dim, generator=g, dtype=torch.float32)
    X_v = torch.randn(1, n_kv, T, head_dim, generator=g, dtype=torch.float32)
    approx_k = Tucker2Partial().fit(X_k, (1, n_kv, r_t, r_d))
    approx_v = Tucker2Partial().fit(X_v, (1, n_kv, r_t, r_d))
    tucker_k = canonicalize_tucker_factors(approx_k.core, approx_k.factors[2], approx_k.factors[3])
    tucker_v = canonicalize_tucker_factors(approx_v.core, approx_v.factors[2], approx_v.factors[3])
    cos, sin = _rotary_table(T, head_dim)

    tail_k = torch.randn(n_kv, T_tail, head_dim, generator=g, dtype=torch.float32)  # already post-RoPE
    tail_v = torch.randn(n_kv, T_tail, head_dim, generator=g, dtype=torch.float32)

    got_k = kernel.reconstruct_dense_k_post_rope_with_tail(tucker_k, None, slot, cos, sin, tail_k=tail_k)
    expected_prefill_k = kernel.reconstruct_dense_k_post_rope(tucker_k, None, slot, cos, sin)
    assert torch.equal(got_k, torch.cat([expected_prefill_k, tail_k], dim=1))

    got_v = kernel.reconstruct_dense_v_with_tail(tucker_v, None, slot, tail_v=tail_v)
    expected_prefill_v = kernel.reconstruct_dense(tucker_v, None, slot)
    assert torch.equal(got_v, torch.cat([expected_prefill_v, tail_v], dim=1))

    # Zero-length tail == no tail (both K and V).
    zero_tail_k = torch.empty(n_kv, 0, head_dim, dtype=torch.float32)
    zero_tail_v = torch.empty(n_kv, 0, head_dim, dtype=torch.float32)
    out_none_k = kernel.reconstruct_dense_k_post_rope_with_tail(tucker_k, None, slot, cos, sin)
    out_zero_k = kernel.reconstruct_dense_k_post_rope_with_tail(tucker_k, None, slot, cos, sin, tail_k=zero_tail_k)
    assert torch.equal(out_none_k, out_zero_k)
    out_none_v = kernel.reconstruct_dense_v_with_tail(tucker_v, None, slot)
    out_zero_v = kernel.reconstruct_dense_v_with_tail(tucker_v, None, slot, tail_v=zero_tail_v)
    assert torch.equal(out_none_v, out_zero_v)


# --------------------------------------------------------------- CUDA-gated (Step 4)
# Exercise the actual Triton RoPE kernel and dense-tail plumbing. Skip on
# this machine (no CUDA/Triton), run on orion.


@requires_cuda
@pytest.mark.parametrize("bits", [0, 2, 4, 8])
def test_triton_rope_k_post_rope_matches_cpu_reference(bits):
    """Parity between the Triton RoPE-fused K reconstruction
    (`kernel.reconstruct_dense_k_post_rope`) and
    `reference.reconstruct_dense_k_post_rope` (the normative oracle) across
    every supported bit width, including bits=0 (residual skipped
    entirely). T=150 > BLOCK_T=64 exercises multiple program launches along
    the token axis for BOTH the reconstruction kernel and the new RoPE
    kernel -- a program_id-ignoring bug would only show up past one block
    (see kernel.py's Step 3 docstring, which already caught exactly this
    class of bug once).
    """

    n_layers, n_kv, T, head_dim = 3, 2, 150, 48  # even head_dim, required for RoPE
    r_t, r_d = 5, 7
    slot = 2  # nonzero group slot: last of 3 layers
    g = torch.Generator().manual_seed(70)
    X = torch.randn(n_layers, n_kv, T, head_dim, generator=g, dtype=torch.float32)
    approx = Tucker2Partial().fit(X, (n_layers, n_kv, r_t, r_d))
    tucker = canonicalize_tucker_factors(approx.core, approx.factors[2], approx.factors[3])
    X_recon = approx.reconstruct()
    cos, sin = _rotary_table(T, head_dim)

    if bits == 0:
        residual = None
    else:
        E = X[slot] - X_recon[slot]
        enc = JLRotatedResidual(bits=bits, seed=slot)
        encoded = enc.encode(E)
        residual = _payload_from_encoded(encoded, enc, tuple(E.shape))

    expected = reconstruct_dense_k_post_rope(tucker, residual, slot, cos, sin)  # CPU reference oracle

    tucker_cuda = _tucker_to_device(tucker, "cuda")
    residual_cuda = _residual_to_device(residual, "cuda")
    cos_cuda, sin_cuda = cos.to("cuda"), sin.to("cuda")
    assert kernel.select_backend(tucker_cuda.core.device) == "triton"

    got = kernel.reconstruct_dense_k_post_rope(tucker_cuda, residual_cuda, slot, cos_cuda, sin_cuda).cpu()
    # Per-element mixed absolute/relative bound (see
    # _assert_close_per_element's docstring for why, not a global-max
    # tolerance) and not rtol=2e-2 (banned in this project as a correctness
    # gate -- see CLAUDE.md). ulp_mult=64 measured on orion for this exact
    # RoPE-chained scenario family: the measured max per-element abs diff
    # was no larger than the plain-reconstruction case (~10 eps), but
    # ulp_mult is kept higher than reconstruction's 48 for extra headroom on
    # the longer op chain (two more elementwise multiplies and one add per
    # output element beyond reconstruction).
    _assert_close_per_element(
        got, expected, ulp_mult=64,
        label=f"reconstruct_dense_k_post_rope triton vs reference (bits={bits} slot={slot})",
    )


@requires_cuda
def test_triton_v_reconstruction_is_never_rotated():
    """V must be byte-for-byte unrotated: `kernel.reconstruct_dense`'s V
    output must match the CPU reference V reconstruction (which also never
    rotates) within the standard Step 3 reconstruction tolerance, AND must
    NOT match a deliberately-rotated version of that same V -- proving this
    test would actually fail if RoPE were mistakenly applied to V.
    """

    n_layers, n_kv, T, head_dim = 2, 2, 90, 16
    r_t, r_d = 4, 5
    slot = 1
    g = torch.Generator().manual_seed(71)
    X = torch.randn(n_layers, n_kv, T, head_dim, generator=g, dtype=torch.float32)
    approx = Tucker2Partial().fit(X, (n_layers, n_kv, r_t, r_d))
    tucker = canonicalize_tucker_factors(approx.core, approx.factors[2], approx.factors[3])
    X_recon = approx.reconstruct()
    cos, sin = _rotary_table(T, head_dim)

    bits = 4
    E = X[slot] - X_recon[slot]
    enc = JLRotatedResidual(bits=bits, seed=slot)
    encoded = enc.encode(E)
    residual = _payload_from_encoded(encoded, enc, tuple(E.shape))

    expected_v = reconstruct_dense(tucker, residual, slot)  # CPU reference, never rotates V

    tucker_cuda = _tucker_to_device(tucker, "cuda")
    residual_cuda = _residual_to_device(residual, "cuda")
    got_v = kernel.reconstruct_dense(tucker_cuda, residual_cuda, slot).cpu()

    _assert_close_per_element(got_v, expected_v, ulp_mult=48, label="V-never-rotated triton vs reference")

    # Discriminator: prove a "V accidentally rotated" bug would be caught.
    # Build what V would look like if RoPE were (wrongly) applied to it, via
    # the SAME production apply_rope_to_k used for K, and confirm it is
    # materially different from the correct (unrotated) V -- otherwise the
    # check above would be vacuous.
    wrongly_rotated_v = apply_rope_to_k(
        expected_v.unsqueeze(0), cos.unsqueeze(0), sin.unsqueeze(0), unsqueeze_dim=1
    ).squeeze(0)
    rotation_effect = (wrongly_rotated_v - expected_v).abs().max().item()
    assert rotation_effect > 1e-2, (
        "rotation had no material effect on V in this test's data -- the "
        "discriminator below would be vacuous"
    )
    assert (got_v - wrongly_rotated_v).abs().max().item() > 1e-2, (
        "kernel V output matches the WRONGLY-rotated V -- RoPE is being "
        "applied to V somewhere, which must never happen"
    )


@requires_cuda
def test_triton_dense_tail_is_not_rotated_twice():
    """The dense decode tail K is ALREADY POST-RoPE and must be passed
    through completely untouched by `reconstruct_dense_k_post_rope_with_tail`
    -- proven two ways: (a) the returned tail segment is BYTE-EXACT identical
    to the input tail_k (no computation touched it at all), and (b) a
    deliberately double-rotated version of that same tail_k is constructed
    and shown to differ materially, so (a)'s byte-exact check is not
    vacuous -- it would fail loudly if a bug re-ran RoPE over the
    already-rotated tail.
    """

    n_kv, T, T_tail, head_dim = 2, 70, 12, 16  # T=70 > BLOCK_T=64
    r_t, r_d = 5, 6
    slot = 0
    g = torch.Generator().manual_seed(72)
    X = torch.randn(1, n_kv, T, head_dim, generator=g, dtype=torch.float32)
    approx = Tucker2Partial().fit(X, (1, n_kv, r_t, r_d))
    tucker = canonicalize_tucker_factors(approx.core, approx.factors[2], approx.factors[3])
    cos, sin = _rotary_table(T, head_dim)

    tail_k = torch.randn(n_kv, T_tail, head_dim, generator=g, dtype=torch.float32)  # already post-RoPE

    tucker_cuda = _tucker_to_device(tucker, "cuda")
    cos_cuda, sin_cuda = cos.to("cuda"), sin.to("cuda")
    tail_k_cuda = tail_k.to("cuda")

    got = kernel.reconstruct_dense_k_post_rope_with_tail(
        tucker_cuda, None, slot, cos_cuda, sin_cuda, tail_k=tail_k_cuda
    ).cpu()
    assert got.shape == (n_kv, T + T_tail, head_dim)
    got_prefill, got_tail = got[:, :T], got[:, T:]
    assert torch.equal(got_tail, tail_k), (
        "the dense decode tail must be passed through byte-exact -- any "
        "floating-point computation touching it (including a second RoPE "
        "application) would break this"
    )

    # Discriminator: a plausible rotary table over T_tail positions, applied
    # to the same tail_k, must differ materially from tail_k itself --
    # otherwise "byte-exact match to tail_k" would trivially pass even under
    # a bug that silently re-rotates the tail.
    tail_cos, tail_sin = _rotary_table(T_tail, head_dim)
    double_rotated_tail = apply_rope_to_k(
        tail_k.unsqueeze(0), tail_cos.unsqueeze(0), tail_sin.unsqueeze(0), unsqueeze_dim=1
    ).squeeze(0)
    rotation_effect = (double_rotated_tail - tail_k).abs().max().item()
    assert rotation_effect > 1e-2, "rotation had no material effect -- discriminator would be vacuous"
    assert not torch.equal(got_tail, double_rotated_tail), (
        "kernel tail output matches a rotated version of tail_k -- the tail "
        "is being rotated somewhere, which must never happen"
    )

    # The prefill portion must match the plain (no-tail) RoPE'd
    # reconstruction exactly -- the tail's presence must not perturb it.
    expected_prefill = kernel.reconstruct_dense_k_post_rope(tucker_cuda, None, slot, cos_cuda, sin_cuda).cpu()
    assert torch.equal(got_prefill, expected_prefill)


@requires_cuda
def test_triton_zero_length_tail_equals_no_tail():
    """A zero-length tail (T_tail == 0) must produce bit-exact identical
    output to tail=None, for both K and V -- matching
    `reference.py::attention_on_factors`'s tail-handling convention, on the
    actual Triton path (mirrors the CPU-path check above).
    """

    n_kv, T, head_dim = 2, 50, 16
    r_t, r_d = 4, 5
    slot = 0
    g = torch.Generator().manual_seed(73)
    X_k = torch.randn(1, n_kv, T, head_dim, generator=g, dtype=torch.float32)
    X_v = torch.randn(1, n_kv, T, head_dim, generator=g, dtype=torch.float32)
    approx_k = Tucker2Partial().fit(X_k, (1, n_kv, r_t, r_d))
    approx_v = Tucker2Partial().fit(X_v, (1, n_kv, r_t, r_d))
    tucker_k = canonicalize_tucker_factors(approx_k.core, approx_k.factors[2], approx_k.factors[3])
    tucker_v = canonicalize_tucker_factors(approx_v.core, approx_v.factors[2], approx_v.factors[3])
    cos, sin = _rotary_table(T, head_dim)

    tucker_k_cuda = _tucker_to_device(tucker_k, "cuda")
    tucker_v_cuda = _tucker_to_device(tucker_v, "cuda")
    cos_cuda, sin_cuda = cos.to("cuda"), sin.to("cuda")

    zero_tail_k = torch.empty(n_kv, 0, head_dim, dtype=torch.float32, device="cuda")
    zero_tail_v = torch.empty(n_kv, 0, head_dim, dtype=torch.float32, device="cuda")

    out_none_k = kernel.reconstruct_dense_k_post_rope_with_tail(tucker_k_cuda, None, slot, cos_cuda, sin_cuda)
    out_zero_k = kernel.reconstruct_dense_k_post_rope_with_tail(
        tucker_k_cuda, None, slot, cos_cuda, sin_cuda, tail_k=zero_tail_k
    )
    assert torch.equal(out_none_k, out_zero_k)

    out_none_v = kernel.reconstruct_dense_v_with_tail(tucker_v_cuda, None, slot)
    out_zero_v = kernel.reconstruct_dense_v_with_tail(tucker_v_cuda, None, slot, tail_v=zero_tail_v)
    assert torch.equal(out_none_v, out_zero_v)


# ------------------------------------------------------------- coverage gaps
# Four gaps identified by an external review (Codex xhigh) alongside bug 1
# (masked-lane decode) and bug 2 (the global-max tolerance): none of the
# existing CUDA-gated tests used a dimension below the kernel's 16-lane
# floor, exercised bits=0 via a genuine (non-None) ResidualPayload, crossed
# a power-of-two rank boundary, or proved the dispatcher actually ran the
# Triton kernel rather than silently falling back to the CPU oracle.


@requires_cuda
@pytest.mark.parametrize("bits", [2, 4, 8])
def test_triton_kernel_head_dim_below_16_lane_floor(bits):
    """Every reconstruction test elsewhere in this file uses head_dim=47,
    37, or 16 -- all >= BLOCK_D's floor of 16 (`BLOCK_D = max(16,
    next_power_of_2(head_dim))`, kernel.py's `reconstruct_dense_triton`) --
    so the masked/padded lanes at the tail of BLOCK_D (`d_offsets >=
    head_dim`) were never actually exercised: BLOCK_D is exactly 16
    whenever head_dim <= 16, so head_dim < 16 is the only way to get
    padding WITHIN BLOCK_D itself (as opposed to head_dim exceeding a
    16-multiple, which the existing head_dim=47/37 tests do cover for a
    different reason). This is exactly bug 1's masked-lane path
    (`_decode_lane` returning a nonzero code for a masked/padded lane, then
    getting scaled and hitting `tl.dot` before any mask zeroes it out) --
    head_dim=7 with bits in {2, 4, 8} exercises it end to end through the
    real kernel, not the isolated reproducer below.
    """

    n_layers, n_kv, T, head_dim = 2, 2, 40, 7  # head_dim=7 < BLOCK_D's 16-lane floor
    r_t, r_d = 2, 3
    slot = 1
    g = torch.Generator().manual_seed(83)
    X = torch.randn(n_layers, n_kv, T, head_dim, generator=g, dtype=torch.float32)
    approx = Tucker2Partial().fit(X, (n_layers, n_kv, r_t, r_d))
    tucker = canonicalize_tucker_factors(approx.core, approx.factors[2], approx.factors[3])
    X_recon = approx.reconstruct()

    E = X[slot] - X_recon[slot]
    enc = JLRotatedResidual(bits=bits, seed=slot)
    encoded = enc.encode(E)
    residual = _payload_from_encoded(encoded, enc, tuple(E.shape))
    expected = reconstruct_dense(tucker, residual, slot)

    tucker_cuda = _tucker_to_device(tucker, "cuda")
    residual_cuda = _residual_to_device(residual, "cuda")
    got = kernel.reconstruct_dense(tucker_cuda, residual_cuda, slot).cpu()

    assert not torch.isnan(got).any(), f"bits={bits}: NaN in output -- masked-lane decode bug regressed"
    _assert_close_per_element(got, expected, ulp_mult=48, label=f"head_dim=7 below-16-floor (bits={bits})")


@requires_cuda
@pytest.mark.parametrize("bits,packed_byte,scale_val", [(4, 143, 2.0**125), (2, 11, 2.0**127)])
def test_triton_kernel_masked_lane_overflow_regression(bits, packed_byte, scale_val):
    """Regression test for bug 1 (external review, reproduced on the A100):
    a masked/padded lane used to decode to a nonzero code (-8 at bits=4, -2
    at bits=2 -- see `_decode_lane`'s MASKED-LANE CONTRACT docstring in
    triton_unpack.py) which, scaled by a large enough per-token scale,
    overflowed to +-inf; `inf * 0` (the corresponding zero-masked
    rotation-matrix row) then produced NaN in the residual `tl.dot`, even
    though the padded rotation row should have contributed exactly zero.
    This is the external reviewer's exact counterexample: T=1, n_kv=1,
    head_dim=2, token_rank=feature_rank=1 (an all-zero Tucker core/factors,
    so the residual IS the entire output), num_slots=2, slot=1. BEFORE the
    fix this produced `[[[nan, nan]]]` on orion; AFTER the fix it matches
    the reference bit-exact (confirmed manually on orion during this fix,
    see the task's VERIFY section) -- checked here with `torch.equal`, not
    a tolerance, since this is a from-scratch reconstruction (all inputs
    other than the residual are exactly zero) with no accumulated rounding
    to allow for.
    """

    T, n_kv, head_dim = 1, 1, 2
    token_rank, feature_rank = 1, 1
    num_slots, slot = 2, 1

    core = torch.zeros(num_slots, n_kv, token_rank, feature_rank, dtype=torch.float32)
    token_factor = torch.zeros(T, token_rank, dtype=torch.float32)
    feature_factor = torch.zeros(head_dim, feature_rank, dtype=torch.float32)
    tucker = TuckerGroupFactors(core=core, token_factor=token_factor, feature_factor=feature_factor)

    packed = torch.tensor([packed_byte], dtype=torch.uint8)
    scale = torch.tensor([[scale_val]], dtype=torch.float32)  # (n_kv, T)
    rotation = torch.eye(head_dim, dtype=torch.float32)
    numel = n_kv * T * head_dim
    residual = ResidualPayload(
        packed=packed, scale=scale, bits=bits, numel=numel,
        rotation=rotation, orig_shape=(n_kv, T, head_dim),
    )
    residual.validate()

    expected = reconstruct_dense(tucker, residual, slot)

    tucker_cuda = _tucker_to_device(tucker, "cuda")
    residual_cuda = _residual_to_device(residual, "cuda")
    got = kernel.reconstruct_dense(tucker_cuda, residual_cuda, slot).cpu()

    assert not torch.isnan(got).any(), (
        f"bits={bits}: masked-lane decode regressed -- output contains NaN "
        f"(got={got.tolist()}, expected={expected.tolist()})"
    )
    assert torch.equal(got, expected), f"bits={bits}: triton={got.tolist()} != reference={expected.tolist()}"


@requires_cuda
def test_triton_kernel_bits0_via_explicit_empty_residual_payload():
    """Every bits=0 case elsewhere in this file passes `residual=None`
    outright -- never a genuine `ResidualPayload` instance that itself
    carries `bits=0` with empty `packed`/`scale` tensors (the sentinel
    documented in `layout.py`'s `ResidualPayload` docstring). Prove the
    kernel's `has_residual = residual is not None and residual.bits > 0`
    check (`kernel.py::reconstruct_dense_triton`) correctly treats THIS
    case identically to `residual=None`, not just the `None` case a
    production caller might never actually construct this way.
    """

    n_layers, n_kv, T, head_dim = 2, 2, 20, 8
    r_t, r_d = 3, 4
    g = torch.Generator().manual_seed(81)
    X = torch.randn(n_layers, n_kv, T, head_dim, generator=g, dtype=torch.float32)
    approx = Tucker2Partial().fit(X, (n_layers, n_kv, r_t, r_d))
    tucker = canonicalize_tucker_factors(approx.core, approx.factors[2], approx.factors[3])
    expected = reconstruct_dense(tucker, None, slot=0)

    empty_residual = ResidualPayload(
        packed=torch.empty(0, dtype=torch.uint8),
        scale=torch.empty(0, dtype=torch.float32),
        bits=0,
        numel=n_kv * T * head_dim,
        rotation=torch.eye(head_dim, dtype=torch.float32),
        orig_shape=(n_kv, T, head_dim),
    )
    empty_residual.validate()

    tucker_cuda = _tucker_to_device(tucker, "cuda")
    residual_cuda = _residual_to_device(empty_residual, "cuda")
    got_via_none = kernel.reconstruct_dense(tucker_cuda, None, slot=0).cpu()
    got_via_payload = kernel.reconstruct_dense(tucker_cuda, residual_cuda, slot=0).cpu()

    assert torch.equal(got_via_none, got_via_payload), (
        "bits=0 via an explicit ResidualPayload must be byte-exact identical "
        "to residual=None -- both mean 'no residual term'"
    )
    _assert_close_per_element(got_via_payload, expected, ulp_mult=48, label="bits=0 explicit payload vs reference")


@requires_cuda
def test_triton_kernel_rank_crossing_power_of_two_boundary():
    """Every rank tested elsewhere in this file is <= 16 (e.g. r_t/r_d in
    {2..11}), so `BLOCK_R`/`BLOCK_F` (`max(16, next_power_of_2(rank))`, see
    `kernel.py::reconstruct_dense_triton`) were always exactly 16 -- no test
    so far exercised a BLOCK_R/BLOCK_F larger than that floor.
    token_rank=17, feature_rank=19 both cross the power-of-two transition
    (`next_power_of_2(17) == next_power_of_2(19) == 32`), giving
    BLOCK_R=BLOCK_F=32 here -- more padding lanes in the rank/feature
    dimensions than any other test in this file, exercising Stage 1/2's
    zero-masked `tl.dot` loads at a different block size than the rest of
    the suite.
    """

    n_layers, n_kv, T, head_dim = 2, 2, 60, 24
    r_t, r_d = 17, 19
    slot = 1
    g = torch.Generator().manual_seed(82)
    X = torch.randn(n_layers, n_kv, T, head_dim, generator=g, dtype=torch.float32)
    approx = Tucker2Partial().fit(X, (n_layers, n_kv, r_t, r_d))
    tucker = canonicalize_tucker_factors(approx.core, approx.factors[2], approx.factors[3])
    X_recon = approx.reconstruct()

    bits = 4
    E = X[slot] - X_recon[slot]
    enc = JLRotatedResidual(bits=bits, seed=slot)
    encoded = enc.encode(E)
    residual = _payload_from_encoded(encoded, enc, tuple(E.shape))
    expected = reconstruct_dense(tucker, residual, slot)

    tucker_cuda = _tucker_to_device(tucker, "cuda")
    residual_cuda = _residual_to_device(residual, "cuda")
    got = kernel.reconstruct_dense(tucker_cuda, residual_cuda, slot).cpu()

    _assert_close_per_element(
        got, expected, ulp_mult=48, label="rank=17/19 (crosses power-of-two block boundary)"
    )


@requires_cuda
def test_triton_dispatcher_actually_runs_triton_not_silently_cpu(monkeypatch):
    """Every CUDA-gated test above calls `kernel.reconstruct_dense` (the
    dispatcher) and compares its output against the CPU reference -- but
    the CPU reference IS the numeric oracle those tests use, so a BROKEN
    dispatcher that silently called `reconstruct_dense_cpu` instead of the
    Triton kernel (e.g. `select_backend` always returning "cpu", or the
    "triton" branch quietly delegating to the CPU path) would still pass
    every one of them. Prove the dispatcher actually selects and runs the
    Triton kernel: (a) `select_backend` reports "triton" for a CUDA tensor,
    (b) `reconstruct_dense_cpu` is monkeypatched to explode, so the
    dispatcher call below can only succeed if it never reaches the CPU
    path, and (c) `reconstruct_dense_triton` is also called DIRECTLY
    (bypassing the dispatcher entirely) and checked against the same
    oracle, confirming it is a real, independently-callable kernel path and
    not just a name the dispatcher happens to route through.
    """

    def _explode(*args, **kwargs):
        raise AssertionError("reconstruct_dense_cpu must not be called when CUDA is available")

    monkeypatch.setattr(kernel, "reconstruct_dense_cpu", _explode)

    n_layers, n_kv, T, head_dim = 2, 2, 20, 8
    r_t, r_d = 3, 4
    g = torch.Generator().manual_seed(80)
    X = torch.randn(n_layers, n_kv, T, head_dim, generator=g, dtype=torch.float32)
    approx = Tucker2Partial().fit(X, (n_layers, n_kv, r_t, r_d))
    tucker = canonicalize_tucker_factors(approx.core, approx.factors[2], approx.factors[3])
    expected = reconstruct_dense(tucker, None, slot=0)

    tucker_cuda = _tucker_to_device(tucker, "cuda")
    assert kernel.select_backend(tucker_cuda.core.device) == "triton"

    # Must not raise (proves reconstruct_dense_cpu was never reached) and
    # must match the CPU oracle computed separately, above, before the
    # monkeypatch was installed.
    got = kernel.reconstruct_dense(tucker_cuda, None, slot=0).cpu()
    _assert_close_per_element(got, expected, ulp_mult=48, label="dispatcher triton path (CPU path explodes)")

    # Direct call to the Triton entry point, bypassing the dispatcher
    # entirely -- confirms it is independently correct, not just reachable.
    got_direct = kernel.reconstruct_dense_triton(tucker_cuda, None, slot=0).cpu()
    _assert_close_per_element(got_direct, expected, ulp_mult=48, label="direct reconstruct_dense_triton call")


# ------------------------------------------------------------- FlashJoLT Step 5
# Fused decode attention (BATCH=1, QUERY LENGTH=1): `kernel.fused_decode_
# attention*`. Parity targets: `reference.attention_on_factors` restricted
# to T_q=1 (the normative online-softmax oracle), and an INDEPENDENT dense
# eager attention reference (`_dense_attention_reference`, already defined
# near the top of this file). The CPU-path test below (no CUDA needed)
# exercises the dispatcher/wrapper logic itself -- query-row layout,
# slot-narrowing, tail handling. The CUDA-gated tests exercise the actual
# fused Triton kernel; they skip on this machine (no CUDA/Triton) and run
# on orion.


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
    """Independent dense-eager oracle for the fused decode kernel: fully
    reconstructs dense post-RoPE K / (never-rotated) V for the compressed
    prefill (+ dense tail if given) via the plain (non-blocked)
    `reconstruct_dense`/`reconstruct_dense_k_post_rope` reference functions,
    then runs `_dense_attention_reference` (a from-scratch SDPA-style
    implementation, independent of both `attention_on_factors` and the
    fused kernel) over T_q=1.
    """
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
    """No CUDA/Triton on this machine -- exercises the CPU-fallback
    dispatcher (`kernel.fused_decode_attention`, backend="cpu") end to end:
    query-row layout, slot-narrowing (`core[slot:slot+1]`), and tail
    handling, checked against BOTH `reference.attention_on_factors` (bit-
    exact, since the CPU fallback literally reuses it) and the independent
    dense-eager oracle above.
    """

    n_kv, T, head_dim, n_rep = 2, 70, 16, 3
    n_q = n_kv * n_rep
    group, _X_k, _X_v, _exp_k, _exp_v = _build_group(
        n_layers=3, n_kv=n_kv, T=T, head_dim=head_dim,
        r_t_k=5, r_d_k=6, r_t_v=4, r_d_v=7,
        bits_k=4, bits_v=4, seed=90, n_q=n_q,
    )
    slot = 1  # nonzero slot
    cos, sin = _rotary_table(T, head_dim)
    Q = torch.randn(n_q, head_dim, dtype=torch.float32)
    query_position = T + 3
    scale = 1.0 / (head_dim ** 0.5)
    T_tail = 4  # > 1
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
    """A zero-length tail (T_tail==0) must match tail=None exactly on the
    CPU-fallback path -- mirrors the zero-length-tail convention tested
    elsewhere in this file for `attention_on_factors` /
    `reconstruct_dense_k_post_rope_with_tail`.
    """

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


# --------------------------------------------------------------- CUDA-gated (Step 5)
# Exercise the actual fused Triton decode-attention kernel. Skip on this
# machine (no CUDA/Triton), run on orion.


@requires_cuda
@pytest.mark.parametrize("bits", [0, 2, 4, 8])
def test_triton_fused_decode_matches_both_oracles(bits):
    """Parity between the fused Triton decode-attention kernel and BOTH
    parity targets: `reference.attention_on_factors` (the normative
    online-softmax oracle) and the independent dense-eager oracle
    (`_fused_decode_expected_dense`), across every supported bit width,
    including bits=0 (residual skipped on both K and V). T=150 > BLOCK_T=64
    exercises multiple prefill-block ITERATIONS WITHIN THE SAME PROGRAM
    (the runtime `for` loop inside `_fused_decode_kernel`, not a grid axis
    this time -- a loop-carried-state bug in the online-softmax recurrence
    would only show up past one block). Includes a dense decode tail of
    length > 1 (T_tail=6), folded into the SAME online softmax as the
    prefill, not a second softmax combined afterward.
    """

    n_kv, T, head_dim, n_rep = 2, 150, 16, 3
    n_q = n_kv * n_rep
    group, _X_k, _X_v, _exp_k, _exp_v = _build_group(
        n_layers=3, n_kv=n_kv, T=T, head_dim=head_dim,
        r_t_k=5, r_d_k=6, r_t_v=4, r_d_v=7,
        bits_k=bits, bits_v=bits, seed=91, n_q=n_q,
    )
    slot = 2  # nonzero, last of 3 layers
    cos, sin = _rotary_table(T, head_dim)
    g = torch.Generator().manual_seed(92)
    Q = torch.randn(n_q, head_dim, generator=g, dtype=torch.float32)
    query_position = T + 5
    scale = 1.0 / (head_dim ** 0.5)
    T_tail = 6  # > 1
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

    # ulp_mult=64 measured on orion (A100, torch 2.5.1+cu121, triton 3.1.0),
    # 2026-07-20: a standalone sweep over this file's exact fused-decode
    # scenarios (bits in {0,2,4,8}, zero/nonzero tail, T up to 1000, and
    # production-realistic head_dim=128/n_kv=8) measured a worst-case
    # per-element bound of ~3.6*eps against BOTH oracles (see notes.md's
    # Step 5 entry for the full sweep) -- ulp_mult=64 keeps the project's
    # established "long op chain" headroom (same tier as the RoPE-chained
    # reconstruction tests above, ~18x over the measured worst case here,
    # since this kernel chains reconstruction + RoPE + online softmax +
    # two more matmuls beyond that). NOT rtol=2e-2, banned in this project
    # as a correctness gate (CLAUDE.md), and NOT a global-max bound (see
    # _assert_close_per_element's docstring for why a per-element bound is
    # required).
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
    """T3 (external xhigh review, 2026-07-20): the fused kernel's dense-tail
    loop (`_fused_decode_kernel`'s second `for t0 in range(0, T_tail,
    BLOCK_T):` loop in kernel.py) uses `_BLOCK_T_DECODE = 32` -- but every
    tail length exercised anywhere in this project before this test was
    small enough to fit in ONE block: this file's own
    `test_triton_fused_decode_matches_both_oracles` uses T_tail=6, and
    `tests/test_flashjolt_attention.py`'s adapter test only ever appends 3
    tail tokens (and even that runs the CPU fallback, not this Triton
    kernel, on the dev machine -- see that file's module docstring). A
    kernel that silently processed ONLY THE FIRST TAIL BLOCK (e.g. a
    `program_id`/loop-trip-count bug that stops after one iteration) would
    pass every tail-related test that existed before this one. This is the
    THIRD instance of this exact "oracle vectors all smaller than one
    Triton block" blind-spot class in this project (see `_assert_close_
    per_element`'s docstring for the second instance, a global-max tolerance
    that hid a reference-8.0-vs-kernel-0.0 error).

    `tail_len` sweeps 31 (just under one block), 32 (exactly one block), 33
    (just over -- forces a second, mostly-masked block), and 65 (spans
    THREE full/partial blocks) -- so a kernel that silently truncates the
    tail loop to its first iteration is caught at every one of these
    boundaries, not just one. T=100 > BLOCK_T=64 (the reconstruction
    kernel's own block size) additionally keeps the compressed-prefill loop
    multi-block too, so the whole online-softmax recurrence (prefill THEN
    tail, one running (m, l, acc) state) is exercised end to end, not just
    the tail segment in isolation.

    Manually verified this test actually discriminates the described defect
    (see notes.md's T3 entry, 2026-07-20): on orion, temporarily truncating
    `_fused_decode_kernel`'s tail loop to `range(0, min(T_tail, BLOCK_T),
    BLOCK_T)` (processing only the first tail block) made every
    `tail_len >= 33` case in this test FAIL with large per-element diffs
    (tail_len=31/32 still passed, as expected -- they fit in one block, so
    truncating to "one block" is a no-op for them); reverting the kernel
    made all four cases pass again.
    """

    n_kv, T, head_dim, n_rep = 2, 100, 16, 3
    n_q = n_kv * n_rep
    group, _X_k, _X_v, _exp_k, _exp_v = _build_group(
        n_layers=2, n_kv=n_kv, T=T, head_dim=head_dim,
        r_t_k=5, r_d_k=6, r_t_v=4, r_d_v=7,
        bits_k=4, bits_v=4, seed=101, n_q=n_q,
    )
    slot = 1  # nonzero slot
    cos, sin = _rotary_table(T, head_dim)
    g = torch.Generator().manual_seed(102)
    Q = torch.randn(n_q, head_dim, generator=g, dtype=torch.float32)
    scale = 1.0 / (head_dim ** 0.5)
    tail_k = torch.randn(n_kv, tail_len, head_dim, generator=g, dtype=torch.float32)
    tail_v = torch.randn(n_kv, tail_len, head_dim, generator=g, dtype=torch.float32)
    query_position = T + tail_len - 1  # last tail position: attends to everything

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

    # ulp_mult=64: same tier as `test_triton_fused_decode_matches_both_oracles`
    # (see that test's comment for the orion measurement this is based on).
    # Per-element bound (`_assert_close_per_element`), NOT a global-max bound
    # and NOT rtol=2e-2 -- both banned in this project as correctness gates.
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
    """T4 (external xhigh review, 2026-07-20): every real Triton fused-decode
    parity test in this file before this one used n_rep=3
    (`test_triton_fused_decode_matches_both_oracles`,
    `test_triton_fused_decode_tail_spans_multiple_blocks` above) or n_rep=2
    (`test_triton_fused_decode_zero_length_tail_equals_no_tail`,
    `test_triton_fused_decode_large_scores_require_online_max`) -- but
    Llama-3.2-1B (this project's actual target model, `models/llama-3.2-1b`)
    is 32 query heads / 8 kv heads, i.e. n_rep=4, the ACTUAL production GQA
    ratio. `tests/test_flashjolt_attention.py`'s adapter test does exercise
    n_rep=4 (its `gqa_n_rep_4` parametrization), but only against the CPU
    fallback (`fused_decode_attention_cpu`, itself a thin wrapper around
    `attention_on_factors` -- the SAME reference the Triton kernel's `_BLOCK_H`
    query-row-count logic could plausibly get wrong specifically at a
    non-power-of-two-adjacent `n_rep` boundary), never against the real
    Triton kernel, and never against an INDEPENDENT oracle.

    This test closes both gaps at once: real Triton kernel, n_rep=4, n_kv=8
    (matching Llama-3.2-1B's kv-head count exactly), checked primarily
    against `_fused_decode_expected_dense` -- a from-scratch dense-eager
    SDPA-style implementation (`_dense_attention_reference`), independent of
    both `attention_on_factors` and the Triton kernel under test, so a
    `BLOCK_H`/`n_rep` head-routing bug specific to this kernel cannot also be
    baked into the oracle it is checked against. Also checked against
    `attention_on_factors` for a second, cheaper cross-check.
    """

    n_kv, T, head_dim, n_rep = 8, 100, 16, 4  # Llama-3.2-1B's exact GQA ratio
    n_q = n_kv * n_rep
    group, _X_k, _X_v, _exp_k, _exp_v = _build_group(
        n_layers=2, n_kv=n_kv, T=T, head_dim=head_dim,
        r_t_k=6, r_d_k=7, r_t_v=5, r_d_v=8,
        bits_k=4, bits_v=4, seed=111, n_q=n_q,
    )
    slot = 1  # nonzero slot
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
    """A zero-length tail (T_tail==0) must produce bit-exact identical
    output to tail=None on the REAL Triton path (mirrors the CPU-path check
    above), and both must match `attention_on_factors` with no tail at all.
    """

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
    """Scale Q large enough that the RAW (pre-max-subtraction) scores
    overflow fp32's `exp()` -- proving the kernel's running max is actually
    load-bearing, not merely present. Discriminator: `exp(raw_scores).sum()`
    over the SAME scores a naive non-online softmax would compute (no max
    subtraction) is asserted to be +inf FIRST, so a naive implementation
    provably fails on this exact input; the fused kernel and the normative
    oracle (which also subtracts a running max internally) must still
    produce a finite, correct result. A test that a naive implementation
    also passes would prove nothing here (per the task spec) -- this one
    would not.
    """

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
    # Deliberately huge Q magnitude -- reconstructed K is O(1)-ish (Tucker
    # fit of standard-normal data), so scaling Q by 400x pushes raw dot
    # products (pre-max-subtraction) well past fp32's exp() overflow
    # threshold (~88).
    Q = torch.randn(n_q, head_dim, generator=g, dtype=torch.float32) * 400.0
    query_position = T - 1  # within the prefill only, keeps the setup simple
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
    """Peak GPU memory allocated by the fused decode KERNEL CALL ITSELF --
    not by the (legitimately T-scaled) input tensors that already exist
    before the call -- must not scale with the compressed prefill length T,
    proving no dense (kv_heads, T, head_dim) K or V buffer is ever
    materialized inside the kernel. Isolates the call's OWN incremental
    allocation by taking `torch.cuda.memory_allocated()` as a baseline
    immediately before the measured call (so already-resident, T-scaled
    inputs are excluded) and `torch.cuda.max_memory_allocated()` (reset just
    before the call) for the peak during it; `incremental = peak - baseline`
    is then compared across T values 16x apart, mirroring `test_attention_
    on_factors_peak_memory_is_block_bounded`'s T-independence methodology.
    A warmup call precedes every measurement so one-time CUDA/Triton JIT
    context overhead does not skew the comparison (the compiled kernel
    itself does not depend on T -- T is a plain runtime argument, not a
    `tl.constexpr` -- so no recompilation happens between T values).
    """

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
        _call()  # warmup: compiles/caches the Triton kernel, excluded from the measurement
        torch.cuda.synchronize()

        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        _call()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()
        return max(peak - baseline, 0)

    T_small, T_large = 200, 3200  # 16x apart
    peak_small = _incremental_peak(T_small)
    peak_large = _incremental_peak(T_large)

    BLOCK_T = kernel._BLOCK_T_DECODE
    BYTES_CEILING = 8  # generous, dtype-independent (fp64/int64)
    SAFETY = 64
    bound = SAFETY * (BLOCK_T + n_q) * head_dim * BYTES_CEILING  # deliberately has NO T term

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


# ----------------------------------------------- CUDA-gated (production ranks)
# Blocker-1 regression coverage (adversarial pre-launch review, 2026-07-20):
# every Triton test above uses token/feature ranks 4-19, all at or below the
# 16-lane block floor / the _BLOCK_RANK chunk cap, so the whole-rank
# BLOCK_R*/BLOCK_F* tiles those tests compiled were structurally incapable of
# exceeding shared memory -- while the real Mistral sweep's allocator drives
# token ranks up to 256 (q_cap schedule at ctx 8192) and feature ranks up to
# head_dim=128, where the pre-fix kernels raised triton OutOfResources at 18
# of 20 real grid points (192512-696320 bytes required vs. the A100's 166912
# limit). The launchability test below reproduces that envelope directly and
# FAILS on the pre-fix kernels; the parity test checks the chunked-rank code
# path against the unchunked CPU reference at the same production ranks.


def _production_rank_payload(
    n_kv: int, T: int, head_dim: int, bits: int, seed: int, device: str
) -> ResidualPayload:
    """Contract-conformant residual payload at production shapes, built
    directly (random codes, real orthogonal rotation) -- launchability and
    block-size selection depend only on shapes/bits, never on code values."""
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
    """LAUNCHABILITY at the production envelope: n_kv=8, T=8192,
    head_dim=128 (Mistral-7B-v0.3 geometry), token_rank=256 (the allocator's
    q_cap schedule at ctx 8192), feature_rank=head_dim=128, 4-bit residuals
    on both K and V. Both the fused decode kernel and the reconstruction
    kernels must LAUNCH (no triton OutOfResources) and produce finite,
    correctly-shaped output. This test fails on the pre-fix whole-rank-tile
    kernels -- it is the unit-level guard for the 20-point real-K/V
    launchability acceptance gate run on orion.

    Factors are built directly at the target shapes (scaled randn -- rank/
    shape, not values, determine block sizes and shared-memory footprint);
    numerical parity at production ranks is covered by the companion test
    below, where the CPU reference is affordable.
    """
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

    # Explicitly the Triton entry points (not the dispatcher) so a silent
    # CPU fallback can never make this pass.
    out = kernel.fused_decode_attention_triton(
        tucker, residual_k, tucker, residual_v, 0, cos, sin, Q,
        query_position=T, n_rep=n_rep, sm_scale=scale, causal=True,
    )
    assert out.shape == (n_q, head_dim)
    assert torch.isfinite(out).all()

    k_post = kernel.reconstruct_dense_k_post_rope_triton(tucker, residual_k, 0, cos, sin)
    assert k_post.shape == (n_kv, T, head_dim)
    assert torch.isfinite(k_post).all()

    v_dense = kernel.reconstruct_dense_triton(tucker, residual_v, 0)
    assert v_dense.shape == (n_kv, T, head_dim)
    assert torch.isfinite(v_dense).all()


@requires_cuda
def test_triton_kernels_production_ranks_match_cpu_reference():
    """PARITY on the chunked-rank code path: token_rank=256 (8 chunks of
    _BLOCK_RANK=32) and feature_rank=128 (4 chunks) exercise genuine
    multi-chunk fp32 accumulation, which every earlier parity test's rank
    4-19 (single chunk) could not reach. T=320 keeps the pure-fp32 CPU
    reference affordable while spanning 10 fused-kernel token blocks and
    requiring T >= token_rank.

    ulp_mult=256 (vs. 48/64 elsewhere in this file): the contraction length
    here is 256 -- 13x the longest rank any other Triton parity test
    contracts over -- and fp32 dot-product rounding error grows with
    contraction length (sqrt(n)*eps typical, n*eps worst case), while
    chunked accumulation reassociates the same sums the CPU einsum computes
    in one pass. 256*eps ~ 3.1e-5 per element (atol AND rtol), still three
    orders of magnitude tighter than the banned rtol=2e-2, and the check
    stays strictly PER-ELEMENT (`_assert_close_per_element`), never a
    global-max bound.
    """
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
    expected_recon_k = reconstruct_dense_k_post_rope(
        group.tucker_k, group.residual_k[slot], slot, cos, sin
    )
    expected_recon_v = reconstruct_dense(group.tucker_v, group.residual_v[slot], slot)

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

    got_k = kernel.reconstruct_dense_k_post_rope_triton(
        tucker_k_cuda, residual_k_cuda, slot, cos_cuda, sin_cuda
    ).cpu()
    _assert_close_per_element(
        got_k, expected_recon_k, ulp_mult=256,
        label="reconstruct K post-RoPE triton production ranks (256/128) vs reference",
    )

    got_v = kernel.reconstruct_dense_triton(tucker_v_cuda, residual_v_cuda, slot).cpu()
    _assert_close_per_element(
        got_v, expected_recon_v, ulp_mult=256,
        label="reconstruct V triton production ranks (256/128) vs reference",
    )


# ------------------------------------------- overflow rejection (M6 follow-up)
# External xhigh review, 2026-07-20: the +/-inf `new_max_safe` guard in the
# fused kernels avoids `inf - inf` but, for POSITIVE-infinite scores (a finite
# Q,K dot product overflowing fp32), then computes `exp(+inf)` -- `l`/`acc` go
# infinite and the final `acc / l` silently emits inf/NaN. The normative
# reference REJECTS a nonfinite denominator
# (`reference._assert_softmax_denominator_invariants`); the Triton wrapper
# must mirror that rejection, never silently return nonfinite output.


def _overflow_scores_setup(device: str = "cpu"):
    """A group + query whose RAW attention scores provably overflow fp32 to
    +inf from FINITE inputs: every query row is `sign(K_row0) * 1e38`, so its
    dot with post-RoPE key 0 is `sum(|K_row0|) * 1e38` -- a sum of ~16
    positive ~1e38-scale terms, well past fp32's ~3.4e38 max. All inputs
    (Q, factors, residual) are finite; only the dot overflows. Returns
    `(group, slot, cos, sin, Q, query_position, scale, n_rep)` with the
    overflow asserted (discriminator), so a future change that stops the
    overflow makes the test fail loudly as vacuous instead of silently
    passing."""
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
    k_row0 = K_dense[0, 0]  # (head_dim,)
    sign = torch.where(k_row0 >= 0, torch.ones_like(k_row0), -torch.ones_like(k_row0))
    q_row = sign * 1e38  # finite (< fp32 max ~3.4e38) per element
    assert torch.isfinite(q_row).all(), "test setup broken: Q itself must be finite"
    Q = q_row.unsqueeze(0).expand(n_q, head_dim).contiguous()
    query_position = T - 1  # all prefill keys causally visible
    scale = 1.0  # keep the overflow in the raw dot itself, not the scaling

    # Discriminator: the raw fp32 dot with key 0 must ACTUALLY be +inf.
    raw0 = (q_row * k_row0).sum()
    assert torch.isinf(raw0) and raw0 > 0, (
        f"discriminator is vacuous -- the Q,K dot did not overflow fp32 to +inf "
        f"(got {raw0.item()}); the rejection path is not exercised"
    )
    return group, slot, cos, sin, Q, query_position, scale, n_rep


def test_attention_on_factors_rejects_overflowing_scores():
    """Normative behaviour, pinned: finite Q,K whose dot product overflows
    fp32 to +inf must be REJECTED by the reference (its denominator
    invariant), never silently normalized into nonfinite output. This is the
    CPU half of the M6 follow-up pair -- the CUDA test below requires the
    Triton path to mirror exactly this rejection."""
    group, slot, cos, sin, Q, query_position, scale, _n_rep = _overflow_scores_setup()
    attn = AttentionInputs(
        query=Q.unsqueeze(1), query_positions=torch.tensor([query_position]),
        cos=cos, sin=sin, scale=scale, causal=True,
    )
    with pytest.raises(AssertionError, match="denominator"):
        attention_on_factors(group, slot, attn)


@requires_cuda
def test_triton_fused_decode_rejects_overflowing_scores():
    """FAILS without the M6 follow-up fix: the pre-fix Triton wrapper
    silently RETURNED nonfinite output for finite Q,K whose fp32 dot
    overflows to +inf (`new_max_safe=0` then `exp(+inf)` makes `l`/`acc`
    infinite; `acc / l` emits inf/NaN), so `pytest.raises` gets no exception
    and this test fails. With the fix, the wrapper mirrors the reference's
    nonfinite-denominator rejection (see the CPU companion test above) by
    raising instead of returning."""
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


# ------------------------------------- multi-block-per-split parity (T5 gap)
# External xhigh review, 2026-07-20: every fused CUDA parity test above runs
# with ONE virtual block per split (T small enough that n_blocks_total <=
# n_splits_alloc), while the production ctx-8192 configuration runs
# blocks_per_split=5 -- and the only test at that envelope
# (`test_triton_kernels_launch_at_production_ranks_ctx8192`) asserts shape
# and finiteness only. The split kernel's per-split ONLINE-SOFTMAX LOOP
# CARRY across multiple blocks within one split therefore had no numerical
# parity coverage at all. The tests below derive T from the device's own
# split geometry so blocks_per_split >= 2 is guaranteed by construction on
# whatever GPU runs them, then check REAL per-element parity
# (`_assert_close_per_element`, never a global-max bound, never rtol=2e-2),
# plus the fully-masked-split and all-splits-masked cases.


def _multi_block_split_geometry() -> tuple[int, int, int]:
    """`(T, n_splits, blocks_per_split)` for n_kv=8 on THIS device such that
    the launched fused-decode grid has blocks_per_split >= 2 with a mix of
    2-block splits, one 1-block (partial) split, and EMPTY splits (b_lo >=
    b_hi): n_blocks_total = n_splits_alloc + 1 forces cdiv to 2 while
    leaving the upper splits empty -- the exact merge shapes the reduce
    kernel sees in production. Mirrors the wrapper's own arithmetic
    (`fused_decode_attention_triton`); asserted, not assumed, so a future
    change to the split sizing makes these tests fail loudly rather than
    silently degrade back to one-block-per-split coverage."""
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
    """One production-geometry group (n_kv=8, head_dim=128, n_rep=4 --
    Mistral-7B-v0.3's GQA shape) + query/rotary inputs at prefill length
    `T`, shared by the three multi-block-per-split tests below."""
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
    # Explicitly the Triton entry point (not the dispatcher) so a silent CPU
    # fallback can never make these pass.
    return kernel.fused_decode_attention_triton(
        tucker_k_cuda, residual_k_cuda, tucker_v_cuda, residual_v_cuda, slot,
        cos.to("cuda"), sin.to("cuda"), Q.to("cuda"), query_position, n_rep,
        sm_scale=scale, causal=True,
    ).cpu()


@requires_cuda
def test_triton_fused_decode_multi_block_per_split_parity():
    """Per-element parity at a geometry where each launched split's online-
    softmax state is CARRIED ACROSS >= 2 virtual blocks (and the reduce
    kernel additionally merges one partial split and empty splits) --
    quantifying the post-split numerical drift the production-envelope
    launchability test never checked. Checked against BOTH the normative
    online-softmax oracle and the independent dense-eager oracle."""
    T, _n_splits, _bps = _multi_block_split_geometry()
    group, slot, cos, sin, Q, scale, n_rep = _build_multi_block_case(T)
    query_position = T  # first decode position: attends to the whole prefill

    attn = AttentionInputs(
        query=Q.unsqueeze(1), query_positions=torch.tensor([query_position]),
        cos=cos, sin=sin, scale=scale, causal=True,
    )
    expected_ref = attention_on_factors(group, slot, attn).squeeze(1)
    expected_dense = _fused_decode_expected_dense(
        group, slot, cos, sin, Q, query_position, scale, True,
    )

    got = _run_triton_fused(group, slot, cos, sin, Q, query_position, scale, n_rep)

    # ulp_mult=64: same tier as every other RoPE-chained fused parity test in
    # this file (small single-chunk ranks; the multi-block loop reassociates
    # the same exact-identity online-softmax merge). Per-element bound, NOT a
    # global-max bound and NOT rtol=2e-2 -- both banned as correctness gates.
    _assert_close_per_element(
        got, expected_ref, ulp_mult=64,
        label=f"fused decode multi-block-per-split (T={T}) vs attention_on_factors",
    )
    _assert_close_per_element(
        got, expected_dense, ulp_mult=64,
        label=f"fused decode multi-block-per-split (T={T}) vs dense eager oracle",
    )


def _launched_partial_views(partials):
    """(m, l, acc, s) views over the LAUNCHED splits only -- entries in
    [n_splits, n_splits_alloc) are never written (torch.empty garbage) and
    never read by the reduce, so they must be excluded from any assertion."""
    n_kv, alloc, n_rep, hd = (
        partials.n_kv, partials.n_splits_alloc, partials.n_rep, partials.head_dim,
    )
    m = partials.m_partial.view(n_kv, alloc, n_rep)[:, : partials.n_splits]
    l = partials.l_partial.view(n_kv, alloc, n_rep)[:, : partials.n_splits]
    acc = partials.acc_partial.view(n_kv, alloc, n_rep, hd)[:, : partials.n_splits]
    s = partials.s_partial.view(n_kv, alloc, n_rep, partials.rv_pad)[:, : partials.n_splits]
    return m, l, acc, s


def _assert_masked_splits_store_true_neutral_state(partials, first_masked_split, label):
    """FIX for the review finding 'the fully-masked-split test cannot detect
    the bug it guards': a broken split kernel that stores m=0 instead of
    m=-inf (while still storing l=0, acc=0) merges to the SAME final
    `acc / l` ratio -- numerator and denominator rescale by the identical
    factor -- so merged-OUTPUT parity passes no matter what. The true-
    running-max invariant is therefore asserted on the stored PARTIAL STATE
    itself: every fully-masked launched split must store exactly
    (m=-inf, l=0, acc=0), the neutral element of the associative merge."""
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
    """Fully-masked-split coverage, in THREE layers (the first is what the
    external review added -- output parity alone was blind, see
    `_assert_masked_splits_store_true_neutral_state`):

    1. PARTIAL-STATE assertion: query_position=40 leaves only virtual
       blocks 0 (fully valid) and 1 (partially valid) unmasked; with
       blocks_per_split >= 2 (asserted by the geometry helper) split 0
       carries all the mass and every later launched split is fully masked
       and must store exactly (m=-inf, l=0, acc=0).
    2. DEFECT SIMULATION: inject the m=0 defect into the masked splits'
       stored partials, re-run the reduce, and confirm (a) the merged
       output is UNCHANGED (proving output parity cannot catch it) and
       (b) the partial-state assertion from layer 1 fails on it.
    3. Per-element output parity against BOTH oracles (unchanged): no
       output row is fully masked overall (41 keys stay visible), so the
       independent dense-eager oracle applies too."""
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

    # ---- layer 1: the stored partial state itself.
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

    # ---- layer 2: simulate the m=0 defect and prove the discrimination.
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

    # ---- layer 3: per-element output parity against both oracles.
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
    """EVERY split empty of mass: query_position=-1 causally masks every key
    in every block of every split, so every partial is (m=-inf, l=0, acc=0)
    and the documented all-zeros convention (reference.py: a row masked for
    its entire length returns zeros, not NaN) must survive the split+reduce
    path bit-exactly. The dense-eager oracle does NOT apply here (a plain
    softmax over an all--inf row is NaN by construction); the normative
    reference defines the convention and is compared bit-exactly."""
    T, _n_splits, _bps = _multi_block_split_geometry()
    group, slot, cos, sin, Q, scale, n_rep = _build_multi_block_case(T)
    query_position = -1  # causal: no key position satisfies qpos >= key_pos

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
