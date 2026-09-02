"""FlashJoLT Steps 3-5: Triton kernels reproducing `reference.reconstruct_dense`,
`reference.reconstruct_dense_k_post_rope`, and `reference.attention_on_factors`
(restricted to batch=1/query-length=1 decode) on GPU, plus an automatic CPU
fallback for each.

Target math (frozen contract, `layout.py`, restated):

    K_low[h,t,:] = U_T[t,:] @ G_K[slot,h,:,:] @ U_D_K.T
    K_res[h,t,:] = (unpack(codes_K[h,t,:]) * scale_K[h,t]) @ R_K
    K[h,t,:]     = RoPE(K_low[h,t,:] + K_res[h,t,:])

V is identical, MINUS the RoPE step -- V is never rotated anywhere in this
file, at any point (see the "RoPE (Step 4)" section below for the K-only
RoPE kernel and its CRITICAL INVARIANT comment). This file is PURE DEVICE
MATH: it knows only plain tensors and the `layout.py` dataclasses -- no
transformers, no LLaMA/Mistral, no `Cache` class.

One Triton program per (kv_head, token block): the whole per-block
computation happens in registers, with no intermediate `(kv_heads, T,
head_dim)`-sized buffer ever materialized, and no decoded-codes array ever
written to global memory -- the residual codes are decoded inline via
`triton_unpack._decode_lane`, the SAME device function `_unpack_block_kernel`
uses, extracted there rather than duplicated (calling
`triton_unpack.unpack_block_triton` from here was rejected for exactly the
reason its own module docstring gives: that would materialize a
`total_numel`-sized decoded array in global memory, defeating the point of a
fused kernel).

Two small matmuls happen per block, both via `tl.dot`:
  1. `mid = U_T_blk @ core[slot, kv_head]`           -- (BLOCK_T, BLOCK_R) @ (BLOCK_R, BLOCK_F)
  2. `low = mid @ feature_factor.T`                  -- (BLOCK_T, BLOCK_F) @ (BLOCK_F, BLOCK_D)
  3. (residual only) `res = rotated @ rotation`       -- (BLOCK_T, BLOCK_D) @ (BLOCK_D, BLOCK_D)
Block sizes for the rank/feature axes are `max(16, next_power_of_2(actual))`
CAPPED at `_BLOCK_RANK` (see that constant's comment: production token ranks
reach 256 and feature ranks reach head_dim=128, so an UNCAPPED whole-rank
tile overflows the A100's shared-memory limit -- measured OutOfResources at
18 of 20 real Mistral grid points, 2026-07-20), padded with zero-masked
loads. Rank axes larger than the cap are TILED: the token-rank axis is a
chunked CONTRACTION loop accumulating `mid` in fp32, and the feature-rank
axis is a chunked outer loop accumulating `low` in fp32 -- the same
technique `BLOCK_DI` already applies to the residual rotation matmul's
head_dim axis. This keeps every `tl.dot` operand a power-of-two multiple of
16 (the shape `tl.dot` wants) regardless of how small or "ragged"
(non-power-of-two) the real token_rank/feature_rank/head_dim happen to be;
the zero padding contributes nothing to the sums, so correctness does not
depend on the real sizes being any particular shape, and fp32 accumulation
with `input_precision="ieee"` is preserved on every partial product.

TF32 decision: Ampere (A100) tensor cores default to rounding fp32 `tl.dot`
operands through TF32 (10 mantissa bits instead of fp32's 23) unless told
otherwise -- silently losing precision relative to `reference.py`'s pure
fp32 einsum, which is exactly the tight-tolerance oracle this kernel must
match. Every `tl.dot` call below passes `input_precision="ieee"` explicitly,
which forces the full-precision (non-tensor-core) IEEE fp32 path. Verified
on orion (A100, triton 3.1.0): a synthetic parity check against the fp32
CPU reference came back with max abs diff ~2e-5 against reconstructed values
with abs max ~126 (see notes.md) -- consistent with ordinary fp32
summation-order noise, not TF32's ~1e-3-relative-scale rounding.

Dtype policy: fp32 COMPUTE throughout, matching `layout.py`/`reference.py`.
`TuckerGroupFactors.core`/`.token_factor`/`.feature_factor` are bf16 STORAGE
(2026-07 bf16 batch, `layout.py`'s Dtype policy section) -- every `tl.load`
of one of these three pointers below is already immediately followed by
`.to(tl.float32)` (Triton infers the pointer's element type from the actual
tensor object passed at kernel launch, so a bf16 tensor loads as bf16 lanes
and upcasts on that `.to(tl.float32)` exactly like an fp32 tensor's load is a
no-op cast); no kernel-body change was needed for the bf16 storage cast to
be safe here. `input_precision="ieee"` and fp32 accumulation are unaffected
-- only the resting storage of these three tensors is smaller. Residual
`scale`/`rotation` and the dense decode tail stay fp32, unchanged. NOT
exercised on this CPU-only Mac session (Triton requires CUDA); the A100 pass
must confirm the Triton dispatch path end-to-end with real bf16 factor
tensors (see this batch's verification report).

Dependency note: same as `triton_unpack.py` -- `triton` ships with the
CUDA torch wheel on orion; do not add it to requirements.txt/pyproject.toml
(would break the Mac dev machine's install). `import triton` is guarded by
`try/except ImportError` at module scope.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import torch

from . import launch_config
from . import reference as _reference
from .layout import (
    AttentionInputs,
    FactorizedKVGroup,
    GroupLayout,
    HeadMap,
    ResidualPayload,
    TuckerGroupFactors,
)
from .triton_unpack import TRITON_AVAILABLE, select_backend

logger = logging.getLogger(__name__)

if TRITON_AVAILABLE:
    import triton
    import triton.language as tl

    from .triton_unpack import _decode_lane

    @triton.jit
    def _reconstruct_kernel(
        token_factor_ptr, core_ptr, feature_factor_ptr,
        packed_ptr, scale_ptr, rotation_ptr,
        out_ptr,
        T, token_rank, feature_rank, head_dim, n_kv, slot,
        bits: tl.constexpr, vpb: tl.constexpr, HAS_RESIDUAL: tl.constexpr,
        BLOCK_T: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_F: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        """One program reconstructs `(BLOCK_T, head_dim)` fp32 elements for
        ONE kv head and ONE token block -- the same block granularity as
        `reference._reconstruct_block`, computed via `tl.dot` matmuls
        entirely in registers. The token-rank and feature-rank axes are
        TILED in `BLOCK_R`/`BLOCK_F`-sized chunks (see the module docstring's
        shared-memory note): the token-rank axis is a contraction axis for
        stage 1 (partial `mid` products accumulate in fp32), and the
        feature-rank axis chunks stage 2's `low` accumulation the same way,
        so no whole-rank tile ever has to fit in shared memory at production
        ranks (token rank up to 256, feature rank up to head_dim=128).
        """
        pid_h = tl.program_id(0)
        pid_t = tl.program_id(1)

        t0 = pid_t * BLOCK_T
        t_offsets = t0 + tl.arange(0, BLOCK_T)
        t_mask = t_offsets < T

        d_offsets = tl.arange(0, BLOCK_D)
        d_mask = d_offsets < head_dim
        core_head_base = (slot * n_kv + pid_h) * token_rank * feature_rank

        # low = (U_T_blk @ core[slot, kv_head]) @ feature_factor.T, with the
        # feature-rank axis chunked (outer loop, accumulating `low`) and the
        # token-rank axis chunked (inner loop, a contraction accumulating
        # `mid`) -- fp32 accumulation and input_precision="ieee" on every
        # partial tl.dot, so only the (associativity-level) summation order
        # differs from an unchunked matmul; a single-chunk rank collapses to
        # exactly the old whole-rank tl.dot with zero-masked padding.
        low = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)
        for f0 in range(0, feature_rank, BLOCK_F):
            f_offsets = f0 + tl.arange(0, BLOCK_F)
            f_mask = f_offsets < feature_rank
            # Stage 1: mid = U_T_blk @ core[slot, kv_head]  -- (BLOCK_T, BLOCK_F)
            mid = tl.zeros((BLOCK_T, BLOCK_F), dtype=tl.float32)
            for r0 in range(0, token_rank, BLOCK_R):
                r_offsets = r0 + tl.arange(0, BLOCK_R)
                r_mask = r_offsets < token_rank
                u_blk = tl.load(
                    token_factor_ptr + t_offsets[:, None] * token_rank + r_offsets[None, :],
                    mask=t_mask[:, None] & r_mask[None, :], other=0.0,
                ).to(tl.float32)
                core_blk = tl.load(
                    core_ptr + core_head_base + r_offsets[:, None] * feature_rank + f_offsets[None, :],
                    mask=r_mask[:, None] & f_mask[None, :], other=0.0,
                ).to(tl.float32)
                mid += tl.dot(u_blk, core_blk, input_precision="ieee")

            # Stage 2: low += mid @ feature_factor[:, f_chunk].T  -- (BLOCK_T, BLOCK_D)
            ff_blk = tl.load(
                feature_factor_ptr + d_offsets[:, None] * feature_rank + f_offsets[None, :],
                mask=d_mask[:, None] & f_mask[None, :], other=0.0,
            ).to(tl.float32)
            low += tl.dot(mid, tl.trans(ff_blk), input_precision="ieee")

        if HAS_RESIDUAL:
            # Absolute flat index matches reference._reconstruct_block's
            # elem_start = kv_head*T*head_dim + t*head_dim + d layout.
            idx = (pid_h * T + t_offsets[:, None]) * head_dim + d_offsets[None, :]
            lane_mask = t_mask[:, None] & d_mask[None, :]
            codes = _decode_lane(packed_ptr, idx, lane_mask, bits, vpb).to(tl.float32)
            scale_blk = tl.load(scale_ptr + pid_h * T + t_offsets, mask=t_mask, other=0.0).to(tl.float32)
            rotated = codes * scale_blk[:, None]
            rot_blk = tl.load(
                rotation_ptr + d_offsets[:, None] * head_dim + d_offsets[None, :],
                mask=d_mask[:, None] & d_mask[None, :], other=0.0,
            ).to(tl.float32)
            res = tl.dot(rotated, rot_blk, input_precision="ieee")
            low = low + res

        out_offsets = (pid_h * T + t_offsets[:, None]) * head_dim + d_offsets[None, :]
        tl.store(out_ptr + out_offsets, low, mask=t_mask[:, None] & d_mask[None, :])


_BLOCK_T = 64  # fixed token-block size; T > 64 exercises multiple program launches along axis 1
# Chunk cap for the token-rank / feature-rank axes of EVERY kernel in this
# file (see module docstring): production ranks (token rank up to 256 from
# the allocator's q_cap schedule at ctx 8192, feature rank up to
# head_dim=128) made whole-rank `max(16, next_power_of_2(rank))` tiles
# overflow the A100's 166912-byte shared-memory limit (measured
# OutOfResources, 192512-696320 bytes required, orion 2026-07-20). Ranks at
# or below the cap keep their exact old single-tile path; larger ranks are
# tiled in `_BLOCK_RANK`-sized chunks with fp32 accumulation across chunks.
_BLOCK_RANK = 32


def _rank_block(rank: int) -> int:
    """Power-of-two `tl.dot`-compatible block size for a rank axis: at least
    16 (tl.dot's lane floor), at most `_BLOCK_RANK` (shared-memory cap --
    larger ranks loop over chunks instead of widening the tile)."""
    return min(_BLOCK_RANK, max(16, triton.next_power_of_2(rank)))


def reconstruct_dense_triton(
    tucker: TuckerGroupFactors,
    residual: ResidualPayload | None,
    slot: int,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Triton implementation of `reference.reconstruct_dense`'s exact
    signature and semantics. Requires `tucker`'s tensors to already be on a
    CUDA device with Triton available; use `reconstruct_dense()` below for
    automatic dispatch instead of calling this directly.

    `out_dtype` (Step 4, "attention dtype conversion"): the kernel itself is
    unchanged and still accumulates and stores in fp32 -- `out_dtype` only
    controls a cast APPLIED AFTER that fp32 result is complete, so
    "accumulate in fp32, then cast to the attention compute dtype" holds
    literally regardless of which dtype is requested. Defaults to fp32 so
    every existing caller (and the Step 3 test suite) is unaffected.
    """
    if not TRITON_AVAILABLE:
        raise RuntimeError(
            "reconstruct_dense_triton() called but `triton` is not importable in "
            "this environment -- use reconstruct_dense() for automatic CPU "
            "fallback, or run this on a host with a CUDA Triton install."
        )
    if not torch.cuda.is_available() or not tucker.core.is_cuda:
        raise RuntimeError(
            "reconstruct_dense_triton() requires tucker tensors on a CUDA device "
            f"with CUDA available; got tucker.core.device={tucker.core.device}, "
            f"torch.cuda.is_available()={torch.cuda.is_available()}. Use "
            "reconstruct_dense() for automatic CPU fallback."
        )

    n_kv = tucker.num_kv_heads
    T = tucker.seq_len
    head_dim = tucker.head_dim
    token_rank = tucker.token_rank
    feature_rank = tucker.feature_rank
    device = tucker.core.device

    core = tucker.core.contiguous()
    token_factor = tucker.token_factor.contiguous()
    feature_factor = tucker.feature_factor.contiguous()

    has_residual = residual is not None and residual.bits > 0
    if has_residual:
        packed = residual.packed.contiguous()
        scale = residual.scale.contiguous()
        rotation = residual.rotation.contiguous()
        bits = residual.bits
        vpb = 1 if bits == 8 else 8 // bits
    else:
        # bits=0 sentinel (see layout.py's ResidualPayload docstring): skip
        # the residual add entirely. Dummy 1-element placeholders satisfy
        # the kernel's pointer-argument signature; HAS_RESIDUAL=False means
        # the compiled kernel never dereferences them.
        packed = torch.empty(1, dtype=torch.uint8, device=device)
        scale = torch.empty(1, dtype=torch.float32, device=device)
        rotation = torch.empty(1, dtype=torch.float32, device=device)
        bits, vpb = 8, 1

    out = torch.empty(n_kv, T, head_dim, dtype=torch.float32, device=device)

    BLOCK_R = _rank_block(token_rank)
    BLOCK_F = _rank_block(feature_rank)
    BLOCK_D = max(16, triton.next_power_of_2(head_dim))
    grid = (n_kv, triton.cdiv(T, _BLOCK_T))
    _reconstruct_kernel[grid](
        token_factor, core, feature_factor,
        packed, scale, rotation,
        out,
        T, token_rank, feature_rank, head_dim, n_kv, slot,
        bits=bits, vpb=vpb, HAS_RESIDUAL=has_residual,
        BLOCK_T=_BLOCK_T, BLOCK_R=BLOCK_R, BLOCK_F=BLOCK_F, BLOCK_D=BLOCK_D,
    )
    return out if out_dtype == torch.float32 else out.to(out_dtype)


# ------------------------------------------------------------- CPU fallback
# Re-exported (not reimplemented) so the fallback is bit-for-bit the same
# code already validated by `tests/test_flashjolt_reference.py`.

reconstruct_dense_cpu = _reference.reconstruct_dense


# ------------------------------------------------------------------ dispatch


def reconstruct_dense(
    tucker: TuckerGroupFactors,
    residual: ResidualPayload | None,
    slot: int,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Drop-in replacement for `reference.reconstruct_dense` with the
    identical signature and semantics: dispatches to the Triton kernel when
    a supported CUDA device is available, else automatically falls back to
    `reference.reconstruct_dense`. Backend selection is reused verbatim from
    `triton_unpack.select_backend` (not reimplemented).

    `out_dtype` (Step 4): both backends compute the full fp32 result first
    and cast only at the end (see `reconstruct_dense_triton`'s docstring);
    defaults to fp32 so this matches `reference.reconstruct_dense` bit-for-
    bit unless a caller explicitly opts into a lower-precision output.
    """
    backend = select_backend(tucker.core.device)
    logger.info(
        "reconstruct_dense dispatch: backend=%s device=%s slot=%s",
        backend, tucker.core.device, slot,
    )
    if backend == "triton":
        return reconstruct_dense_triton(tucker, residual, slot, out_dtype=out_dtype)
    dense = reconstruct_dense_cpu(tucker, residual, slot)
    return dense if out_dtype == torch.float32 else dense.to(out_dtype)


# --------------------------------------------------------------- RoPE (Step 4)
# In-kernel RoPE for reconstructed K. CRITICAL INVARIANT: compressed K is
# stored PRE-RoPE (see layout.py's target-math docstring) and MUST have RoPE
# applied during reconstruction; V is NEVER rotated, at any point, by
# anything in this file. cos/sin are the MODEL-SUPPLIED tables (same
# contract as `AttentionInputs.cos`/`.sin`) -- never regenerated from theta,
# so scaled/dynamic RoPE variants are reproduced exactly instead of silently
# diverging from the model.

if TRITON_AVAILABLE:

    @triton.jit
    def _rope_kernel(
        k_ptr, cos_ptr, sin_ptr, out_ptr,
        T, head_dim, half,
        BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        """One program applies RoPE to ONE kv head's `(BLOCK_T, head_dim)`
        slice of an already-reconstructed, PRE-RoPE dense K tensor, matching
        `reference._rope_block` / `pre_rope_capture.apply_rope_to_k` exactly:

            out = k * cos + rotate_half(k) * sin
            rotate_half(k)[d] = -k[d + half]   for d < half
            rotate_half(k)[d] =  k[d - half]   for d >= half
            (half = head_dim // 2)

        Triton has no intra-tile lane-shuffle primitive to permute an
        already-computed register tile, but arbitrary-address global loads
        ARE native -- so `k_shift` simply re-reads `k_ptr` a second time at
        the shifted column offset (a plain memory gather via address
        arithmetic, not a register permute) instead of trying to reindex `k`
        in registers. Same block granularity (BLOCK_T token rows, one kv
        head per program) as `_reconstruct_kernel` above, so a caller that
        chains this after `_reconstruct_kernel`'s output launches the same
        grid shape.
        """
        pid_h = tl.program_id(0)
        pid_t = tl.program_id(1)
        t0 = pid_t * BLOCK_T
        t_offsets = t0 + tl.arange(0, BLOCK_T)
        t_mask = t_offsets < T
        d_offsets = tl.arange(0, BLOCK_D)
        d_mask = d_offsets < head_dim
        mask2d = t_mask[:, None] & d_mask[None, :]

        d_shifted = tl.where(d_offsets < half, d_offsets + half, d_offsets - half)
        sign = tl.where(d_offsets < half, -1.0, 1.0).to(tl.float32)

        base = pid_h * T * head_dim
        k = tl.load(
            k_ptr + base + t_offsets[:, None] * head_dim + d_offsets[None, :],
            mask=mask2d, other=0.0,
        ).to(tl.float32)
        k_shift = tl.load(
            k_ptr + base + t_offsets[:, None] * head_dim + d_shifted[None, :],
            mask=mask2d, other=0.0,
        ).to(tl.float32)
        cos = tl.load(
            cos_ptr + t_offsets[:, None] * head_dim + d_offsets[None, :],
            mask=mask2d, other=0.0,
        ).to(tl.float32)
        sin = tl.load(
            sin_ptr + t_offsets[:, None] * head_dim + d_offsets[None, :],
            mask=mask2d, other=0.0,
        ).to(tl.float32)

        out = k * cos + sign[None, :] * k_shift * sin
        tl.store(
            out_ptr + base + t_offsets[:, None] * head_dim + d_offsets[None, :],
            out, mask=mask2d,
        )


def _apply_rope_triton(k_pre: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply RoPE (Triton, in-kernel) to a dense `(n_kv, T, head_dim)`
    pre-RoPE K tensor. Internal helper for `reconstruct_dense_k_post_rope_triton`
    only -- always fp32 in, fp32 out (the caller casts to the attention
    compute dtype AFTER this returns, if requested; see that function).
    """
    if not TRITON_AVAILABLE:
        raise RuntimeError(
            "_apply_rope_triton() called but `triton` is not importable in this environment."
        )
    if not torch.cuda.is_available() or not k_pre.is_cuda:
        raise RuntimeError(
            "_apply_rope_triton() requires k_pre on a CUDA device with CUDA available; "
            f"got k_pre.device={k_pre.device}, torch.cuda.is_available()={torch.cuda.is_available()}."
        )
    n_kv, T, head_dim = k_pre.shape
    if head_dim % 2 != 0:
        # rotate_half's chunk(2, dim=-1) is only an exact even split for even
        # head_dim; every real RoPE head_dim (Mistral/LLaMA: 128) is even, so
        # this rejects a case the kernel was never designed for instead of
        # silently mis-rotating it.
        raise ValueError(f"_apply_rope_triton: head_dim must be even for RoPE, got {head_dim}")
    k_pre = k_pre.contiguous()
    cos = cos.contiguous()
    sin = sin.contiguous()
    out = torch.empty_like(k_pre)
    BLOCK_D = max(16, triton.next_power_of_2(head_dim))
    grid = (n_kv, triton.cdiv(T, _BLOCK_T))
    _rope_kernel[grid](
        k_pre, cos, sin, out,
        T, head_dim, head_dim // 2,
        BLOCK_T=_BLOCK_T, BLOCK_D=BLOCK_D,
    )
    return out


def reconstruct_dense_k_post_rope_triton(
    tucker_k: TuckerGroupFactors,
    residual_k: ResidualPayload | None,
    slot: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Triton implementation of `reference.reconstruct_dense_k_post_rope`:
    reconstruct pre-RoPE K via `reconstruct_dense_triton` (fp32), apply RoPE
    in-kernel via `_apply_rope_triton` (fp32), then cast the finished result
    to `out_dtype` -- accumulate in fp32 throughout, cast only at the very
    end (Step 4's "attention dtype conversion" requirement). `out_dtype`
    defaults to fp32 so this matches `reference.reconstruct_dense_k_post_rope`
    bit-for-bit unless a caller explicitly asks for the attention compute
    dtype (e.g. bf16, for a future fused attention kernel).
    """
    k_pre = reconstruct_dense_triton(tucker_k, residual_k, slot)
    k_post = _apply_rope_triton(k_pre, cos, sin)
    return k_post if out_dtype == torch.float32 else k_post.to(out_dtype)


reconstruct_dense_k_post_rope_cpu = _reference.reconstruct_dense_k_post_rope


def reconstruct_dense_k_post_rope(
    tucker_k: TuckerGroupFactors,
    residual_k: ResidualPayload | None,
    slot: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Drop-in replacement for `reference.reconstruct_dense_k_post_rope`,
    dispatching triton/cpu exactly like `reconstruct_dense` above.
    """
    backend = select_backend(tucker_k.core.device)
    logger.info(
        "reconstruct_dense_k_post_rope dispatch: backend=%s device=%s slot=%s",
        backend, tucker_k.core.device, slot,
    )
    if backend == "triton":
        return reconstruct_dense_k_post_rope_triton(
            tucker_k, residual_k, slot, cos, sin, out_dtype=out_dtype
        )
    k_post = reconstruct_dense_k_post_rope_cpu(tucker_k, residual_k, slot, cos, sin)
    return k_post if out_dtype == torch.float32 else k_post.to(out_dtype)


# ------------------------------------------------------ dense decode tail (Step 4)
# Plumbing only -- carries the ALREADY POST-RoPE dense decode tail alongside
# the compressed-prefill reconstruction so a future fused attention kernel
# (Step 5) can fold both through one online softmax. No softmax logic lives
# here (that is Step 5's job, not this file's). A tail of None or
# T_tail == 0 is treated as EXACTLY equivalent to no tail at all, matching
# `reference.py::attention_on_factors`'s tail-handling guard.


def reconstruct_dense_k_post_rope_with_tail(
    tucker_k: TuckerGroupFactors,
    residual_k: ResidualPayload | None,
    slot: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
    tail_k: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Compressed-prefill K (reconstructed + RoPE'd via
    `reconstruct_dense_k_post_rope`) concatenated with the dense decode tail
    K. `tail_k` is ALREADY POST-RoPE and is passed through completely
    untouched -- no RoPE call anywhere near it -- since rotating it again
    here would double-rotate positions the model already rotated once during
    real generation.
    """
    prefill = reconstruct_dense_k_post_rope(tucker_k, residual_k, slot, cos, sin, out_dtype=out_dtype)
    if tail_k is None or tail_k.shape[1] == 0:
        return prefill
    return torch.cat([prefill, tail_k.to(out_dtype)], dim=1)


def reconstruct_dense_v_with_tail(
    tucker_v: TuckerGroupFactors,
    residual_v: ResidualPayload | None,
    slot: int,
    tail_v: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Compressed-prefill V (reconstructed via `reconstruct_dense`, no RoPE
    ever, for either the prefill or the tail) concatenated with the dense
    decode tail V. Same None/zero-length tail-equivalence as
    `reconstruct_dense_k_post_rope_with_tail`.
    """
    prefill = reconstruct_dense(tucker_v, residual_v, slot, out_dtype=out_dtype)
    if tail_v is None or tail_v.shape[1] == 0:
        return prefill
    return torch.cat([prefill, tail_v.to(out_dtype)], dim=1)


# ------------------------------------------------------- fused decode attention (Step 5)
# ONE Triton kernel computing the full attention output for a BATCH=1,
# QUERY-LENGTH=1 decode step, folding the compressed prefill AND the dense
# decode tail through a SINGLE online-softmax pass -- never materializing a
# dense (kv_heads, T, head_dim) K or V anywhere. Parity target:
# `reference.attention_on_factors` restricted to T_q=1 (its exact
# online-softmax recurrence, including the "store the TRUE running max, use
# a separate safe value only for the local exp()" fix and the
# zero-denominator guard -- see reference.py's `_step`/`_assert_softmax_
# denominator_invariants` docstrings -- is mirrored here verbatim).
#
# Grid: flash-decoding style `grid=(n_kv, n_splits)` -- axis 0 is the
# kv_head (same convention as `_reconstruct_kernel`/`_rope_kernel` above),
# axis 1 SPLITS the key/token axis across programs. The original
# `grid=(n_kv,)` launch was a severe occupancy bug: with Mistral's n_kv=8 it
# put EIGHT programs on a 108-SM A100 (~7% of the device) and serialized the
# entire T-token loop inside each program (measured 37.4ms at ctx 8192 r2 vs
# 15.2ms for reconstruct-then-attend, despite doing strictly less work). At
# query length 1 there is no query axis to parallelize over, so the key axis
# is the only remaining source of parallelism: the prefill's token blocks
# and the dense tail's token blocks are numbered on ONE VIRTUAL BLOCK AXIS
# (blocks [0, cdiv(T, BLOCK_T)) are prefill, the remaining
# cdiv(T_tail, BLOCK_T) blocks are tail -- so the tail maps onto the
# TRAILING split(s), and a short production tail lands entirely in the last
# non-empty split), each program owns a contiguous range of virtual blocks
# and computes a PARTIAL online-softmax state (m, l, acc) over exactly that
# range, and a second tiny reduce kernel (`_fused_decode_reduce_kernel`)
# merges the partial states per kv_head. The merge is EXACT because the
# online-softmax state is associative:
#     m   = max(m1, m2)
#     l   = l1*exp(m1 - m) + l2*exp(m2 - m)
#     acc = acc1*exp(m1 - m) + acc2*exp(m2 - m)
# (with the same +/-inf `new_max_safe` guard as `reference.py`'s `_step`, so
# the -inf "no mass yet" and +inf overflow conventions are preserved
# verbatim). The split count is derived from the device and the shapes, not
# hardcoded: `n_splits = min(cdiv(_SPLIT_WAVES * num_SMs, n_kv),
# n_blocks_total)` -- enough programs to fill the machine (432 at n_kv=8 on
# a 108-SM A100), never more programs than there are token blocks, and the
# per-call scratch is allocated at the T-INDEPENDENT cap `n_splits_alloc`
# so peak decode memory stays independent of prefill length (the acceptance
# test asserting exactly that still passes).
#
# Each program owns `n_rep` query rows -- the GQA group sharing this
# kv_head, laid out by the caller in the CONSECUTIVE-BLOCK convention
# `HeadMap` itself documents (kv_head g serves query rows
# `[g*n_rep, (g+1)*n_rep)`). This file contains no `HeadMap`/GQA class or
# `Cache`-integration logic -- only that one arithmetic offset; real GQA
# head-mapping/cache integration is Step 6, not this file, per the task
# spec ("assume the caller passes the right head indices").
#
# Register-resident RoPE for the streamed K blocks (the whole point of this
# step): rather than reconstructing pre-RoPE K into a buffer and then
# rotating it (which would need an intra-tile lane permutation Triton has no
# primitive for -- see `_rope_kernel`'s docstring, which dodges this by
# re-reading a MATERIALIZED dense K a second time from global memory at a
# shifted offset), this kernel instead reads `feature_factor`/`rotation` --
# both small O(head_dim x rank) factor matrices already resident in global
# memory, NOT T-scaled -- a SECOND time at row/column-shifted offsets, and
# forms `rotate_half(K_blk)` via a second small matmul against those shifted
# factors. Algebraically, for the low-rank term:
#   K_pre[:, d]         = mid_k @ feature_factor_k[d, :].T
#   K_pre[:, d_shifted]  = mid_k @ feature_factor_k[d_shifted, :].T
# so `rotate_half(K_pre)` is exactly the SAME small matmul, just against a
# row-shifted VIEW of the same tiny feature-factor matrix; the residual term
# gets the identical treatment against `rotation`'s COLUMN-shifted view
# (`res[:, d] = rotated @ rotation[:, d]`, so `res[:, d_shifted] = rotated @
# rotation[:, d_shifted]`). No dense K tile is ever read back from memory,
# no lane shuffle is needed, and nothing T-sized is materialized at any
# point -- K/V blocks live only in registers for the duration of one loop
# iteration. V needs no RoPE at all (never rotated, matching every other
# kernel in this file).
#
# V-SIDE ABSORPTION (Step 5.5 optimisation): because V is never rotated,
# the attention-weighted sum over V's LOW-RANK part factors exactly:
#     sum_t p[t] * V_low[t,:] = (sum_t p[t] * U_T_v[t,:]) @ G_v @ U_D_v^T
# so the split kernel never reconstructs a (BLOCK_T, head_dim) low-rank V
# tile at all -- it accumulates the RANK-SIZED vector `s = sum p @ U_T_v`
# per split (rescaled by the same online-softmax correction as `acc`), and
# the reduce kernel expands the merged `s` through core_v / feature_factor_v
# exactly ONCE per kv head. Exact, not an approximation (the same absorption
# as PALU Eq. (5) / ReCalKV's W_O fusion). `acc` carries only what cannot be
# absorbed: the full-rank-per-token V RESIDUAL (still decoded per block) and
# the dense decode tail; the reduce combines `(acc + expand(s)) / l`
# linearly. Per-head factor-slice bookkeeping note: `s` is contracted
# against `core_v[slot, pid_h]` in the reduce using the SAME
# `(slot * n_kv + pid_h)` base offset the split kernel previously used, so
# the per-head slice mapping is unchanged.


if TRITON_AVAILABLE:

    @triton.jit
    def _fused_decode_kernel(
        q_ptr,
        token_factor_k_ptr, core_k_ptr, feature_factor_k_ptr,
        packed_k_ptr, scale_k_ptr, rotation_k_ptr,
        token_factor_v_ptr,
        packed_v_ptr, scale_v_ptr, rotation_v_ptr,
        cos_ptr, sin_ptr,
        tail_k_ptr, tail_v_ptr,
        m_partial_ptr, l_partial_ptr, acc_partial_ptr, s_partial_ptr,
        T, T_tail,
        token_rank_k, feature_rank_k, token_rank_v,
        head_dim, n_kv, n_rep, slot, query_position,
        sm_scale,
        n_splits_alloc, blocks_per_split, n_blocks_prefill, n_blocks_total,
        bits_k: tl.constexpr, vpb_k: tl.constexpr, HAS_RESIDUAL_K: tl.constexpr,
        bits_v: tl.constexpr, vpb_v: tl.constexpr, HAS_RESIDUAL_V: tl.constexpr,
        CAUSAL: tl.constexpr,
        BLOCK_T: tl.constexpr, BLOCK_H: tl.constexpr,
        BLOCK_RK: tl.constexpr, BLOCK_FK: tl.constexpr,
        BLOCK_RV_FULL: tl.constexpr,
        BLOCK_D: tl.constexpr, BLOCK_DI: tl.constexpr,
    ):
        """One program == one kv_head's PARTIAL online-softmax state (m, l,
        acc) over ONE contiguous range of virtual token blocks (see the
        section comment above: blocks [0, n_blocks_prefill) are compressed
        prefill, the rest are the dense tail; program (pid_h, pid_s) owns
        virtual blocks [pid_s*blocks_per_split, min((pid_s+1)*
        blocks_per_split, n_blocks_total))). Both segments fold through the
        SAME (m, l, acc) recurrence within a split -- one softmax state, not
        two -- and `_fused_decode_reduce_kernel` merges the per-split states
        exactly (associative online-softmax merge). Nothing here scales with
        T beyond the fixed BLOCK_T tile live in registers at any instant --
        the per-block K reconstruction is the SAME two/three `tl.dot`s as
        `_reconstruct_kernel` above, just consumed immediately by the
        attention math instead of being stored; V's low-rank part is never
        reconstructed at all (V-side absorption -- see the section comment
        and the prefill loop's comment), only its full-rank residual is
        decoded per block.

        The residual's `rotated @ rotation` matmul is the one place this
        kernel's per-block working set scales with `head_dim` SQUARED
        (`rotation` is `(head_dim, head_dim)`, needed twice for K -- normal
        and RoPE-shifted -- and once for V): at production head_dim=128
        (Mistral/LLaMA), loading all three full `(128, 128)` fp32 tiles at
        once overflowed the A100's shared memory (measured on orion,
        2026-07-20: 479232 bytes required vs. a 166912-byte hardware limit).
        Fixed by K-DIMENSION TILING that one matmul's CONTRACTION axis
        (`BLOCK_DI`-sized chunks of the rotation matrix's input dimension,
        accumulated across chunks) -- the same standard technique used to
        bound any big matmul's working set. The Tucker ranks turned out NOT
        to be small at production settings (token rank up to 256, feature
        rank up to head_dim=128 on real Mistral K/V -- measured
        OutOfResources at 18 of 20 real grid points, orion 2026-07-20), so
        the low-rank reconstruction matmuls now tile their token-rank
        (contraction) and feature-rank (outer) axes the same way, capped at
        `_BLOCK_RANK` -- see the prefill loop's comment below.
        """
        pid_h = tl.program_id(0)  # kv_head index
        pid_s = tl.program_id(1)  # split index along the virtual block axis

        # This split's contiguous range of virtual token blocks. A trailing
        # split whose range is empty (b_lo >= b_hi) runs zero loop
        # iterations and stores the neutral partial state (m=-inf, l=0,
        # acc=0), which the reduce kernel treats as zero mass.
        b_lo = pid_s * blocks_per_split
        b_hi = tl.minimum(b_lo + blocks_per_split, n_blocks_total)

        half = head_dim // 2
        d_offsets = tl.arange(0, BLOCK_D)
        d_mask = d_offsets < head_dim
        d_shifted = tl.where(d_offsets < half, d_offsets + half, d_offsets - half)
        sign = tl.where(d_offsets < half, -1.0, 1.0).to(tl.float32)

        h_offsets = tl.arange(0, BLOCK_H)
        h_mask = h_offsets < n_rep
        q_rows = pid_h * n_rep + h_offsets

        q = tl.load(
            q_ptr + q_rows[:, None] * head_dim + d_offsets[None, :],
            mask=h_mask[:, None] & d_mask[None, :], other=0.0,
        ).to(tl.float32)  # (BLOCK_H, BLOCK_D)

        # Online-softmax running state -- mirrors reference.py's `_step`
        # exactly: `m` stores the TRUE running max (may be -inf), `l`/`acc`
        # are the running denominator/numerator. `s` is the V-side
        # ABSORPTION accumulator (see the prefill loop's comment): the
        # rank-sized running sum p @ U_T_v, rescaled by the same correction
        # as `acc`; `acc` itself carries only the V residual + dense tail
        # contributions -- the low-rank V part is expanded from `s` once per
        # head in the reduce kernel, never reconstructed here.
        m = tl.full((BLOCK_H,), float("-inf"), dtype=tl.float32)
        l = tl.zeros((BLOCK_H,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_H, BLOCK_D), dtype=tl.float32)
        rv_offsets = tl.arange(0, BLOCK_RV_FULL)
        rv_mask = rv_offsets < token_rank_v
        s = tl.zeros((BLOCK_H, BLOCK_RV_FULL), dtype=tl.float32)

        core_k_base = (slot * n_kv + pid_h) * token_rank_k * feature_rank_k

        # ---- compressed prefill: stream THIS SPLIT's prefill blocks through
        # the SAME online-softmax state (m, l, acc) as the dense-tail loop
        # below -- ONE softmax state per split, not two computed separately
        # and blended (the cross-SPLIT merge in the reduce kernel is the
        # exact associative online-softmax merge, not a blend).
        #
        # The low-rank reconstruction matmuls tile BOTH rank axes (see the
        # module docstring's shared-memory note and `_BLOCK_RANK`): the
        # token-rank axis is a chunked CONTRACTION accumulating `mid_*` in
        # fp32, the feature-rank axis is a chunked outer loop accumulating
        # `low_*`/`v_blk` in fp32 -- the same technique BLOCK_DI already
        # applies to the residual rotation matmul below. At production ranks
        # (token rank up to 256, feature rank up to head_dim=128) the old
        # whole-rank tiles overflowed the A100's shared-memory limit at 18
        # of 20 real grid points. input_precision="ieee" is retained on
        # every partial tl.dot; a single-chunk rank collapses to exactly the
        # old whole-rank dot with zero-masked padding.
        p_hi = tl.minimum(b_hi, n_blocks_prefill)
        for b in range(b_lo, p_hi):
            t0 = b * BLOCK_T
            t_offsets = t0 + tl.arange(0, BLOCK_T)
            t_mask = t_offsets < T

            low_k = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)
            low_k_shift = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)
            for f0 in range(0, feature_rank_k, BLOCK_FK):
                f_offsets_k = f0 + tl.arange(0, BLOCK_FK)
                f_mask_k = f_offsets_k < feature_rank_k
                mid_k = tl.zeros((BLOCK_T, BLOCK_FK), dtype=tl.float32)
                for r0 in range(0, token_rank_k, BLOCK_RK):
                    r_offsets_k = r0 + tl.arange(0, BLOCK_RK)
                    r_mask_k = r_offsets_k < token_rank_k
                    u_k_blk = tl.load(
                        token_factor_k_ptr + t_offsets[:, None] * token_rank_k + r_offsets_k[None, :],
                        mask=t_mask[:, None] & r_mask_k[None, :], other=0.0,
                    ).to(tl.float32)
                    core_k_blk = tl.load(
                        core_k_ptr + core_k_base + r_offsets_k[:, None] * feature_rank_k + f_offsets_k[None, :],
                        mask=r_mask_k[:, None] & f_mask_k[None, :], other=0.0,
                    ).to(tl.float32)
                    mid_k += tl.dot(u_k_blk, core_k_blk, input_precision="ieee")
                ff_k_blk = tl.load(
                    feature_factor_k_ptr + d_offsets[:, None] * feature_rank_k + f_offsets_k[None, :],
                    mask=d_mask[:, None] & f_mask_k[None, :], other=0.0,
                ).to(tl.float32)
                ff_k_shift_blk = tl.load(
                    feature_factor_k_ptr + d_shifted[:, None] * feature_rank_k + f_offsets_k[None, :],
                    mask=d_mask[:, None] & f_mask_k[None, :], other=0.0,
                ).to(tl.float32)
                low_k += tl.dot(mid_k, tl.trans(ff_k_blk), input_precision="ieee")
                low_k_shift += tl.dot(mid_k, tl.trans(ff_k_shift_blk), input_precision="ieee")

            if HAS_RESIDUAL_K:
                scale_k_blk = tl.load(scale_k_ptr + pid_h * T + t_offsets, mask=t_mask, other=0.0).to(tl.float32)
                res_k = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)
                res_k_shift = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)
                # K-dimension tiling over the residual's (head_dim, head_dim)
                # rotation matmul contraction axis -- see the kernel
                # docstring's shared-memory note above; every other tile in
                # this loop stays fixed-size regardless of head_dim.
                for di0 in range(0, head_dim, BLOCK_DI):
                    di_offsets = di0 + tl.arange(0, BLOCK_DI)
                    di_mask = di_offsets < head_dim
                    idx_k = (pid_h * T + t_offsets[:, None]) * head_dim + di_offsets[None, :]
                    lane_mask_k = t_mask[:, None] & di_mask[None, :]
                    codes_k = _decode_lane(packed_k_ptr, idx_k, lane_mask_k, bits_k, vpb_k).to(tl.float32)
                    rotated_k = codes_k * scale_k_blk[:, None]  # (BLOCK_T, BLOCK_DI)
                    rot_k_chunk = tl.load(
                        rotation_k_ptr + di_offsets[:, None] * head_dim + d_offsets[None, :],
                        mask=di_mask[:, None] & d_mask[None, :], other=0.0,
                    ).to(tl.float32)
                    rot_k_shift_chunk = tl.load(
                        rotation_k_ptr + di_offsets[:, None] * head_dim + d_shifted[None, :],
                        mask=di_mask[:, None] & d_mask[None, :], other=0.0,
                    ).to(tl.float32)
                    res_k += tl.dot(rotated_k, rot_k_chunk, input_precision="ieee")
                    res_k_shift += tl.dot(rotated_k, rot_k_shift_chunk, input_precision="ieee")
                low_k = low_k + res_k
                low_k_shift = low_k_shift + res_k_shift

            cos_blk = tl.load(
                cos_ptr + t_offsets[:, None] * head_dim + d_offsets[None, :],
                mask=t_mask[:, None] & d_mask[None, :], other=0.0,
            ).to(tl.float32)
            sin_blk = tl.load(
                sin_ptr + t_offsets[:, None] * head_dim + d_offsets[None, :],
                mask=t_mask[:, None] & d_mask[None, :], other=0.0,
            ).to(tl.float32)
            # RoPE applied entirely in registers to the just-reconstructed
            # (pre-RoPE) low_k/low_k_shift tile -- CRITICAL INVARIANT
            # mirrored from `_rope_kernel` above: compressed K is PRE-RoPE
            # and must be rotated exactly once, here.
            k_blk = low_k * cos_blk + sign[None, :] * low_k_shift * sin_blk

            # ---- V-side ABSORPTION (the Step 5.5 optimisation): V carries
            # no RoPE, so by linearity of attention-weighted sums
            #   sum_t p[t] * V_low[t, :]
            #     = (sum_t p[t] * U_T_v[t, :]) @ G_v @ U_D_v^T
            # -- the low-rank part of V is NEVER reconstructed per block.
            # Instead `s` accumulates the RANK-SIZED vector p @ U_T_v across
            # token blocks (rescaled by the same online-softmax correction
            # as `acc` below), and `_fused_decode_reduce_kernel` expands the
            # merged `s` through core_v / feature_factor_v^T exactly ONCE
            # per kv head. This is EXACT (an associativity-level reordering
            # of the same fp32 `input_precision="ieee"` sums), not an
            # approximation -- the same absorption as PALU Eq. (5) and
            # ReCalKV's W_O fusion. The RESIDUAL is full-rank per token and
            # cannot be absorbed: it is still decoded per block below and
            # accumulated into `acc` the old way; the dense decode tail
            # (next loop) likewise stays in `acc`. Final output =
            # (acc + expand(s)) / l, combined linearly in the reduce.
            u_v_blk = tl.load(
                token_factor_v_ptr + t_offsets[:, None] * token_rank_v + rv_offsets[None, :],
                mask=t_mask[:, None] & rv_mask[None, :], other=0.0,
            ).to(tl.float32)  # (BLOCK_T, BLOCK_RV_FULL)
            if HAS_RESIDUAL_V:
                scale_v_blk = tl.load(scale_v_ptr + pid_h * T + t_offsets, mask=t_mask, other=0.0).to(tl.float32)
                res_v = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)
                for di0 in range(0, head_dim, BLOCK_DI):
                    di_offsets = di0 + tl.arange(0, BLOCK_DI)
                    di_mask = di_offsets < head_dim
                    idx_v = (pid_h * T + t_offsets[:, None]) * head_dim + di_offsets[None, :]
                    lane_mask_v = t_mask[:, None] & di_mask[None, :]
                    codes_v = _decode_lane(packed_v_ptr, idx_v, lane_mask_v, bits_v, vpb_v).to(tl.float32)
                    rotated_v = codes_v * scale_v_blk[:, None]  # (BLOCK_T, BLOCK_DI)
                    rot_v_chunk = tl.load(
                        rotation_v_ptr + di_offsets[:, None] * head_dim + d_offsets[None, :],
                        mask=di_mask[:, None] & d_mask[None, :], other=0.0,
                    ).to(tl.float32)
                    res_v += tl.dot(rotated_v, rot_v_chunk, input_precision="ieee")

            scores = tl.dot(q, tl.trans(k_blk), input_precision="ieee") * sm_scale
            valid = h_mask[:, None] & t_mask[None, :]
            if CAUSAL:
                valid = valid & (query_position >= t_offsets)[None, :]
            scores = tl.where(valid, scores, float("-inf"))

            block_max = tl.max(scores, axis=1)
            new_max = tl.maximum(m, block_max)
            # Guard the -inf - (-inf) = NaN case for the LOCAL exponent only
            # -- mirrors reference.py's `_step` exactly, including the
            # comment that this substitute must never be written back into
            # `m` itself (done below: `m = new_max`, the TRUE value). Guards
            # ANY infinite new_max, not just -inf: a finite Q/K whose fp32
            # dot product overflows to +inf produces scores/block_max/new_max
            # == +inf, and +inf - +inf is ALSO NaN (M6 fix, mirrors
            # reference.py's `torch.isinf(new_max)` exactly).
            new_max_safe = tl.where(
                (new_max == float("-inf")) | (new_max == float("inf")), 0.0, new_max
            )
            correction = tl.exp(m - new_max_safe)
            p = tl.exp(scores - new_max_safe[:, None])
            l = l * correction + tl.sum(p, axis=1)
            # `acc` carries ONLY the V residual (+ tail, next loop); the
            # low-rank V contribution accumulates rank-sized in `s` (V-side
            # absorption -- see the comment above u_v_blk). Both rescale by
            # the SAME correction, preserving the exact online-softmax
            # recurrence.
            acc = acc * correction[:, None]
            if HAS_RESIDUAL_V:
                acc += tl.dot(p, res_v, input_precision="ieee")
            s = s * correction[:, None] + tl.dot(p, u_v_blk, input_precision="ieee")
            m = new_max

        # ---- dense decode tail: ALREADY post-RoPE, never rotated here --
        # folded through the SAME (m, l, acc) state as the loop above, not a
        # second softmax combined afterward. Tail blocks are the virtual
        # blocks at indices [n_blocks_prefill, n_blocks_total), so this
        # split processes only the tail blocks inside its own range -- with
        # a zero-length tail (T_tail==0, n_blocks_total==n_blocks_prefill)
        # every split's tail range is empty and `tail_k_ptr`/`tail_v_ptr`
        # are never dereferenced.
        tail_lo = tl.maximum(b_lo, n_blocks_prefill)
        for b in range(tail_lo, b_hi):
            t0 = (b - n_blocks_prefill) * BLOCK_T
            t_offsets = t0 + tl.arange(0, BLOCK_T)
            t_mask = t_offsets < T_tail
            base = (pid_h * T_tail + t_offsets[:, None]) * head_dim + d_offsets[None, :]
            mask2d = t_mask[:, None] & d_mask[None, :]
            k_blk = tl.load(tail_k_ptr + base, mask=mask2d, other=0.0).to(tl.float32)
            v_blk = tl.load(tail_v_ptr + base, mask=mask2d, other=0.0).to(tl.float32)
            key_positions = T + t_offsets

            scores = tl.dot(q, tl.trans(k_blk), input_precision="ieee") * sm_scale
            valid = h_mask[:, None] & t_mask[None, :]
            if CAUSAL:
                valid = valid & (query_position >= key_positions)[None, :]
            scores = tl.where(valid, scores, float("-inf"))

            block_max = tl.max(scores, axis=1)
            new_max = tl.maximum(m, block_max)
            # Same +inf/-inf guard as the prefill loop above (M6 fix).
            new_max_safe = tl.where(
                (new_max == float("-inf")) | (new_max == float("inf")), 0.0, new_max
            )
            correction = tl.exp(m - new_max_safe)
            p = tl.exp(scores - new_max_safe[:, None])
            l = l * correction + tl.sum(p, axis=1)
            # Dense-tail V is already materialized, so it accumulates into
            # `acc` directly -- but `s` (the absorbed low-rank V state) must
            # STILL rescale by the same correction, or the prefill's
            # absorbed mass would be mis-weighted relative to the tail's.
            acc = acc * correction[:, None] + tl.dot(p, v_blk, input_precision="ieee")
            s = s * correction[:, None]
            m = new_max

        # Store this split's PARTIAL state -- the TRUE running max `m`
        # (possibly -inf for an empty/fully-masked split, never the
        # 0-substituted safe value), the raw denominator `l`, the raw
        # residual+tail numerator `acc`, and the absorbed rank-sized V
        # numerator `s`. No division happens here: the zero-denominator
        # guard, the V-side expansion of `s`, and the final
        # `(acc + expand(s)) / l` belong to the reduce kernel, AFTER all
        # splits are merged (dividing per split would break the exact
        # associative merge).
        base_ml = (pid_h * n_splits_alloc + pid_s) * n_rep
        tl.store(m_partial_ptr + base_ml + h_offsets, m, mask=h_mask)
        tl.store(l_partial_ptr + base_ml + h_offsets, l, mask=h_mask)
        tl.store(
            acc_partial_ptr + (base_ml + h_offsets[:, None]) * head_dim + d_offsets[None, :],
            acc, mask=h_mask[:, None] & d_mask[None, :],
        )
        # Full padded width: columns >= token_rank_v are exact zeros by
        # construction (masked u_v loads), and the reduce masks them out on
        # load anyway.
        tl.store(
            s_partial_ptr + (base_ml + h_offsets[:, None]) * BLOCK_RV_FULL + rv_offsets[None, :],
            s, mask=h_mask[:, None],
        )

    @triton.jit
    def _fused_decode_reduce_kernel(
        m_partial_ptr, l_partial_ptr, acc_partial_ptr, s_partial_ptr,
        core_v_ptr, feature_factor_v_ptr,
        out_ptr,
        n_splits, n_splits_alloc, n_rep, head_dim,
        token_rank_v, feature_rank_v, n_kv, slot,
        BLOCK_H: tl.constexpr, BLOCK_D: tl.constexpr,
        BLOCK_FV: tl.constexpr, BLOCK_RV_FULL: tl.constexpr,
    ):
        """One program merges ONE kv_head's per-split partial online-softmax
        states (written by `_fused_decode_kernel` above) into the final
        attention output rows, and performs the V-side absorption EXPANSION
        exactly once per kv head.

        The merge is the exact associative online-softmax combination (see
        the Step 5 section comment), evaluated in DIRECT-COEFFICIENT form:
        pass 1 finds the true final running max `m` across splits, pass 2
        weighs every split by `exp(m_s - m_safe)` -- algebraically identical
        to the previous sequential pairwise merge (each split's final
        coefficient is exp(m_s - m_final) either way), and it lets `l`,
        `acc` (residual + dense tail), and the absorbed rank-sized V state
        `s` all merge under the SAME coefficients. The +/-inf `m_safe` guard
        matches `reference.py`'s `_step`: `m` always carries the TRUE
        running max (possibly -inf), the safe substitute is used only inside
        exp() -- an empty split (m_s = -inf) gets coefficient exp(-inf) = 0
        exactly.

        V-side absorption expansion: `out_low = ((sum_s c_s * s_s) @
        core_v[slot, pid_h]) @ feature_factor_v^T`, chunked at the same
        `_BLOCK_RANK` cap as every other rank-axis matmul in this file, all
        fp32 with input_precision="ieee". The zero-denominator convention is
        preserved bit-exactly: a row that accumulated no mass anywhere has
        every coefficient 0, so l == 0, acc == 0, merged s == 0, the
        expansion is exact zeros, and the guarded division returns all-zeros
        rather than NaN. Work here is O(n_splits * n_rep * (head_dim +
        token_rank_v) + token_rank_v * feature_rank_v * (n_rep + head_dim))
        per kv_head -- still trivial next to the main kernel.
        """
        pid_h = tl.program_id(0)
        h_offsets = tl.arange(0, BLOCK_H)
        h_mask = h_offsets < n_rep
        d_offsets = tl.arange(0, BLOCK_D)
        d_mask = d_offsets < head_dim

        # ---- pass 1: the TRUE final running max across launched splits.
        m = tl.full((BLOCK_H,), float("-inf"), dtype=tl.float32)
        for s_i in range(0, n_splits):
            base_ml = (pid_h * n_splits_alloc + s_i) * n_rep
            m_s = tl.load(m_partial_ptr + base_ml + h_offsets, mask=h_mask, other=float("-inf"))
            m = tl.maximum(m, m_s)
        # Same +inf/-inf guard as `_fused_decode_kernel`'s loops (M6):
        # substitute 0 ONLY inside exp(), never into `m`.
        m_safe = tl.where((m == float("-inf")) | (m == float("inf")), 0.0, m)

        # ---- pass 2: direct-coefficient merge of l, acc (residual+tail),
        # and the absorbed rank-sized V state s -- ONE loop over splits, all
        # three under the SAME coefficients. `s` is merged at its full
        # padded width (BLOCK_RV_FULL, a compile-time power of two) rather
        # than in _BLOCK_RANK chunks: a chunked merge re-walks the split
        # axis once per chunk (measured on orion 2026-07-20: at ctx8192 r2,
        # token_rank_v=202 -> 7 chunks x 256 splits = 1792 sequential
        # iterations in this 8-program grid, which made the fused decode 41%
        # SLOWER than the pre-absorption kernel; merging full-width restores
        # a single 256-iteration split walk).
        l = tl.zeros((BLOCK_H,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_H, BLOCK_D), dtype=tl.float32)
        rv_offsets = tl.arange(0, BLOCK_RV_FULL)
        rv_mask = rv_offsets < token_rank_v
        s_merged = tl.zeros((BLOCK_H, BLOCK_RV_FULL), dtype=tl.float32)
        for s_i in range(0, n_splits):
            base_ml = (pid_h * n_splits_alloc + s_i) * n_rep
            m_s = tl.load(m_partial_ptr + base_ml + h_offsets, mask=h_mask, other=float("-inf"))
            c_s = tl.exp(m_s - m_safe)  # exactly 0 for an empty (-inf) split
            l_s = tl.load(l_partial_ptr + base_ml + h_offsets, mask=h_mask, other=0.0)
            acc_s = tl.load(
                acc_partial_ptr + (base_ml + h_offsets[:, None]) * head_dim + d_offsets[None, :],
                mask=h_mask[:, None] & d_mask[None, :], other=0.0,
            )
            s_s = tl.load(
                s_partial_ptr + (base_ml + h_offsets[:, None]) * BLOCK_RV_FULL + rv_offsets[None, :],
                mask=h_mask[:, None] & rv_mask[None, :], other=0.0,
            )
            l += l_s * c_s
            acc += acc_s * c_s[:, None]
            s_merged += s_s * c_s[:, None]

        # ---- V-side absorption expansion, ONCE per kv head: expand the
        # merged rank vector through core_v[slot, pid_h] and
        # feature_factor_v^T. The contraction runs over the full padded
        # token-rank axis in one tl.dot per feature chunk (padding rows of
        # s_merged are exact zeros and core loads are rv-masked, so they
        # contribute nothing); only the feature axis stays chunked.
        core_v_base = (slot * n_kv + pid_h) * token_rank_v * feature_rank_v
        for f0 in range(0, feature_rank_v, BLOCK_FV):
            f_offsets = f0 + tl.arange(0, BLOCK_FV)
            f_mask = f_offsets < feature_rank_v
            core_blk = tl.load(
                core_v_ptr + core_v_base + rv_offsets[:, None] * feature_rank_v + f_offsets[None, :],
                mask=rv_mask[:, None] & f_mask[None, :], other=0.0,
            ).to(tl.float32)
            mid = tl.dot(s_merged, core_blk, input_precision="ieee")  # (BLOCK_H, BLOCK_FV)
            ff_blk = tl.load(
                feature_factor_v_ptr + d_offsets[:, None] * feature_rank_v + f_offsets[None, :],
                mask=d_mask[:, None] & f_mask[None, :], other=0.0,
            ).to(tl.float32)
            acc += tl.dot(mid, tl.trans(ff_blk), input_precision="ieee")

        # Zero-denominator guard -- mirrors reference.py's documented
        # convention exactly: a row masked for its entire length never
        # accumulates mass (l stays exactly 0, acc stays exactly 0, every
        # merged s chunk is exactly 0 so the expansion adds exact zeros),
        # and returns all-zeros rather than NaN.
        l_safe = tl.where(l == 0.0, 1.0, l)
        out = acc / l_safe[:, None]
        q_rows = pid_h * n_rep + h_offsets
        tl.store(
            out_ptr + q_rows[:, None] * head_dim + d_offsets[None, :],
            out, mask=h_mask[:, None] & d_mask[None, :],
        )


# Separate (smaller) token-block size from the reconstruction kernel's
# `_BLOCK_T`=64: the fused decode kernel keeps several more BLOCK_T x
# BLOCK_D tiles live at once per iteration (K, V, scores, ...), so a
# smaller BLOCK_T leaves more shared-memory headroom at large head_dim.
#
# This is also rung 0's `block_t` in `launch_config.py`'s ladder (see that
# module's `_PRODUCTION_BLOCK_T`) -- the actual per-call BLOCK_T used by
# `_fused_decode_split_partials` now comes from `select_launch_config`, not
# from this constant directly, and only equals it when rung 0 is selected.
# The CUDA-gated geometry tests in tests/test_flashjolt_reference.py that
# read `kernel._BLOCK_T_DECODE` (e.g. the multi-block-split and tail-span
# tests) all use small/toy ranks, which stay on rung 0 (see
# test_flashjolt_launch_config.py's small-shape regression test) -- they
# implicitly assume rung-0 selection for their shapes; a test using
# production-scale ranks would need to read the actually-selected config
# instead of this constant.
_BLOCK_T_DECODE = 32
# Chunk size for the residual rotation matmul's contraction axis (see
# `_fused_decode_kernel`'s docstring) -- bounds that matmul's shared-memory
# footprint to O(BLOCK_DI x head_dim) instead of O(head_dim^2), independent
# of how large head_dim is.
_BLOCK_DI = 32
# Flash-decoding split sizing (see the Step 5 section comment): target
# `_SPLIT_WAVES * num_SMs` total programs so the key-axis split fills the
# device with a few waves of work per SM (4 * 108 = 432 on the A100; the
# pre-split grid=(n_kv,) launch put 8 programs on 108 SMs). The launched
# split count is additionally capped at the number of token blocks, so tiny
# T never spawns empty-heavy grids; the scratch ALLOCATION always uses the
# uncapped (T-independent) `n_splits_alloc` so peak decode memory does not
# vary with prefill length.
_SPLIT_WAVES = 4
_SM_COUNT_CACHE: dict[int, int] = {}


def _num_sms(device: torch.device) -> int:
    """Streaming-multiprocessor count for `device`, cached per device index
    (`torch.cuda.get_device_properties` is a driver call; this runs on every
    decode step)."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _SM_COUNT_CACHE:
        _SM_COUNT_CACHE[idx] = torch.cuda.get_device_properties(idx).multi_processor_count
    return _SM_COUNT_CACHE[idx]


def fused_decode_attention_cpu(
    tucker_k: TuckerGroupFactors,
    residual_k: ResidualPayload | None,
    tucker_v: TuckerGroupFactors,
    residual_v: ResidualPayload | None,
    slot: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
    query: torch.Tensor,
    query_position: int,
    n_rep: int,
    tail_k: torch.Tensor | None = None,
    tail_v: torch.Tensor | None = None,
    sm_scale: float = 1.0,
    causal: bool = True,
    block_size: int = 128,
) -> torch.Tensor:
    """CPU fallback for `fused_decode_attention_triton` below. Reuses
    `reference.attention_on_factors` UNCHANGED (not reimplemented) as the
    actual computation, so the CPU path and the normative oracle are
    bit-for-bit the SAME recurrence -- including its exact running-max and
    zero-denominator handling -- by narrowing `tucker_k`/`tucker_v` to a
    single-slot view (`core[slot:slot+1]`, a value-preserving slice of dim 0
    that stays contiguous, see layout.py's contiguity discussion) and
    wrapping it in an ephemeral single-slot `FactorizedKVGroup`/
    `AttentionInputs` pair. `query` is `(n_q, head_dim)`, already POST-RoPE,
    laid out in the same consecutive-block-per-kv_head convention the
    Triton kernel above assumes.
    """
    n_kv = tucker_k.num_kv_heads
    n_q = query.shape[0]
    if n_q != n_kv * n_rep:
        raise ValueError(
            f"fused_decode_attention_cpu: query has {n_q} rows, expected n_kv*n_rep={n_kv * n_rep}"
        )
    tucker_k_slot = TuckerGroupFactors(
        core=tucker_k.core[slot:slot + 1],
        token_factor=tucker_k.token_factor,
        feature_factor=tucker_k.feature_factor,
    )
    tucker_v_slot = TuckerGroupFactors(
        core=tucker_v.core[slot:slot + 1],
        token_factor=tucker_v.token_factor,
        feature_factor=tucker_v.feature_factor,
    )
    layout = GroupLayout(groups=[[0]])
    head_map = HeadMap(num_query_heads=n_q, num_kv_heads=n_kv)
    group = FactorizedKVGroup(
        layout=layout, tucker_k=tucker_k_slot, tucker_v=tucker_v_slot,
        residual_k={0: residual_k}, residual_v={0: residual_v}, head_map=head_map,
    )
    group.validate()
    attn = AttentionInputs(
        query=query.unsqueeze(1),
        query_positions=torch.tensor([query_position], dtype=torch.int64, device=query.device),
        cos=cos, sin=sin, scale=sm_scale, causal=causal,
        tail_k=tail_k, tail_v=tail_v,
    )
    out = _reference.attention_on_factors(group, 0, attn, block_size=block_size)
    return out.squeeze(1)


@dataclass
class _FusedDecodePartials:
    """Per-split online-softmax partial state written by
    `_fused_decode_kernel`, plus the launch geometry needed to merge it.

    Internal, but deliberately a SEPARATE step from the reduce (instead of
    being buried inside `fused_decode_attention_triton`) so tests can assert
    on the PARTIAL STATE ITSELF -- external review, 2026-07-20: merged-output
    parity alone cannot catch a broken split that stores m=0 instead of
    m=-inf while still storing l=0/acc=0, because numerator and denominator
    rescale identically in the associative merge, so the final `acc / l`
    ratio is unchanged. The fully-masked-split test therefore asserts
    m == -inf / l == 0 / acc == 0 on the stored partials directly (see
    tests/test_flashjolt_reference.py).
    """

    m_partial: torch.Tensor    # (n_kv * n_splits_alloc * n_rep,) fp32, TRUE running max
    l_partial: torch.Tensor    # (n_kv * n_splits_alloc * n_rep,) fp32, raw denominator
    acc_partial: torch.Tensor  # (n_kv * n_splits_alloc * n_rep * head_dim,) fp32; V residual + dense tail
    s_partial: torch.Tensor    # (n_kv * n_splits_alloc * n_rep * rv_pad,) fp32; absorbed rank-sized V state
    n_splits: int              # launched split count (only these entries are valid)
    n_splits_alloc: int        # T-independent scratch cap (row stride)
    n_kv: int
    n_rep: int
    n_q: int
    head_dim: int
    block_h: int
    block_d: int
    device: torch.device
    # V-side absorption expansion inputs (consumed by the reduce kernel):
    core_v: torch.Tensor           # contiguous (n_slots, n_kv, r_t_v, r_f_v)
    feature_factor_v: torch.Tensor  # contiguous (head_dim, r_f_v)
    token_rank_v: int
    feature_rank_v: int
    slot: int
    rv_pad: int    # padded s row width == BLOCK_RV_FULL (power of two >= 16)


def _fused_decode_split_partials(
    tucker_k: TuckerGroupFactors,
    residual_k: ResidualPayload | None,
    tucker_v: TuckerGroupFactors,
    residual_v: ResidualPayload | None,
    slot: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
    query: torch.Tensor,
    query_position: int,
    n_rep: int,
    tail_k: torch.Tensor | None = None,
    tail_v: torch.Tensor | None = None,
    sm_scale: float = 1.0,
    causal: bool = True,
) -> _FusedDecodePartials:
    """Validate inputs, derive the flash-decoding split geometry, launch
    `_fused_decode_kernel`, and return the raw per-split partial state (see
    `_FusedDecodePartials` for why this is a separate, test-visible step).
    `fused_decode_attention_triton` is exactly this + `_fused_decode_reduce`
    + the nonfinite-denominator rejection.
    """
    if not TRITON_AVAILABLE:
        raise RuntimeError(
            "fused_decode_attention_triton() called but `triton` is not importable "
            "in this environment -- use fused_decode_attention() for automatic CPU "
            "fallback, or run this on a host with a CUDA Triton install."
        )
    if not torch.cuda.is_available() or not tucker_k.core.is_cuda:
        raise RuntimeError(
            "fused_decode_attention_triton() requires tucker tensors on a CUDA "
            f"device with CUDA available; got tucker_k.core.device={tucker_k.core.device}, "
            f"torch.cuda.is_available()={torch.cuda.is_available()}. Use "
            "fused_decode_attention() for automatic CPU fallback."
        )
    head_dim = tucker_k.head_dim
    if head_dim % 2 != 0:
        raise ValueError(f"fused_decode_attention_triton: head_dim must be even for RoPE, got {head_dim}")

    n_kv = tucker_k.num_kv_heads
    T = tucker_k.seq_len
    n_q = query.shape[0]
    if n_q != n_kv * n_rep:
        raise ValueError(
            f"fused_decode_attention_triton: query has {n_q} rows, expected n_kv*n_rep={n_kv * n_rep}"
        )
    device = tucker_k.core.device

    token_factor_k = tucker_k.token_factor.contiguous()
    core_k = tucker_k.core.contiguous()
    feature_factor_k = tucker_k.feature_factor.contiguous()
    token_factor_v = tucker_v.token_factor.contiguous()
    core_v = tucker_v.core.contiguous()
    feature_factor_v = tucker_v.feature_factor.contiguous()
    query = query.contiguous()
    cos = cos.contiguous()
    sin = sin.contiguous()

    has_residual_k = residual_k is not None and residual_k.bits > 0
    if has_residual_k:
        packed_k = residual_k.packed.contiguous()
        scale_k = residual_k.scale.contiguous()
        rotation_k = residual_k.rotation.contiguous()
        bits_k = residual_k.bits
        vpb_k = 1 if bits_k == 8 else 8 // bits_k
    else:
        packed_k = torch.empty(1, dtype=torch.uint8, device=device)
        scale_k = torch.empty(1, dtype=torch.float32, device=device)
        rotation_k = torch.empty(1, dtype=torch.float32, device=device)
        bits_k, vpb_k = 8, 1

    has_residual_v = residual_v is not None and residual_v.bits > 0
    if has_residual_v:
        packed_v = residual_v.packed.contiguous()
        scale_v = residual_v.scale.contiguous()
        rotation_v = residual_v.rotation.contiguous()
        bits_v = residual_v.bits
        vpb_v = 1 if bits_v == 8 else 8 // bits_v
    else:
        packed_v = torch.empty(1, dtype=torch.uint8, device=device)
        scale_v = torch.empty(1, dtype=torch.float32, device=device)
        rotation_v = torch.empty(1, dtype=torch.float32, device=device)
        bits_v, vpb_v = 8, 1

    has_tail = tail_k is not None and tail_k.shape[1] > 0
    if has_tail:
        T_tail = tail_k.shape[1]
        tail_k_c = tail_k.contiguous()
        tail_v_c = tail_v.contiguous()
    else:
        T_tail = 0
        # Dummy 1-element placeholders (never dereferenced -- the tail loop's
        # runtime trip count is zero when T_tail==0, see the kernel's tail
        # loop comment).
        tail_k_c = torch.empty(1, dtype=torch.float32, device=device)
        tail_v_c = torch.empty(1, dtype=torch.float32, device=device)

    # Shared-memory-aware launch configuration (see launch_config.py's
    # module docstring for the full design): estimate this launch's dynamic
    # shared-memory requirement BEFORE calling into Triton, query the
    # device's real limit, and step down through a fixed, documented ladder
    # of smaller (num_stages, rank-block cap, BLOCK_DI, BLOCK_T) rungs until
    # one fits -- deterministic, same shape always picks the same rung. Only
    # tile/stage SIZING varies across rungs; the kernel's math is unchanged
    # (see that module's num_stages/associativity note). If no rung fits,
    # `select_launch_config` raises rather than silently falling back to a
    # different attention path (that decision belongs to
    # `integration/flashjolt_attention.py`'s preflight gate, per the
    # project's no-silent-fallback policy). Fixes the ported OutOfResources
    # launch failure at R3 (tucker2_partial_lowrank, q_cap=512) +
    # ctx_len=32768: BLOCK_RV_FULL (derived below from the fit's own
    # token_rank_v, NOT capped by _BLOCK_RANK -- see LaunchConfig.
    # block_rv_full's docstring) grows with q_cap and crossed the A100's
    # per-SM shared-memory ceiling only at that combination.
    _shape = launch_config.KernelShapeParams(
        token_rank_k=tucker_k.token_rank,
        feature_rank_k=tucker_k.feature_rank,
        token_rank_v=tucker_v.token_rank,
        head_dim=head_dim,
        n_rep=n_rep,
    )
    _limit_bytes = launch_config.query_device_shared_mem_limit(device)
    _selected = launch_config.select_launch_config(_shape, _limit_bytes)
    _cfg = _selected.config
    logger.info(
        "fused_decode_attention_triton: launch-config rung %d selected "
        "(num_stages=%d, rank_cap=%d, block_di=%d, block_t=%d), estimated "
        "%d bytes <= device limit %d bytes",
        _selected.rung_index, _cfg.num_stages, _cfg.rank_cap, _cfg.block_di,
        _cfg.block_t, _selected.estimated_bytes, _selected.limit_bytes,
    )

    BLOCK_RK = _cfg.block_rk
    BLOCK_FK = _cfg.block_fk
    BLOCK_D = _cfg.block_d
    BLOCK_H = _cfg.block_h
    BLOCK_DI = _cfg.block_di_eff
    BLOCK_T_DECODE = _cfg.block_t

    # Flash-decoding split along the key/token axis (see the Step 5 section
    # comment): the prefill's and tail's token blocks form one virtual block
    # axis; `n_splits` programs per kv_head each own a contiguous range of
    # `blocks_per_split` virtual blocks. `n_splits_alloc` (device-derived,
    # T-INDEPENDENT) sizes the partial-state scratch so peak decode memory
    # never varies with prefill length; the LAUNCHED split count is capped
    # at the total block count so tiny T never launches empty-heavy grids.
    n_blocks_prefill = triton.cdiv(T, BLOCK_T_DECODE)
    n_blocks_total = n_blocks_prefill + triton.cdiv(T_tail, BLOCK_T_DECODE)
    n_splits_alloc = max(1, triton.cdiv(_SPLIT_WAVES * _num_sms(device), n_kv))
    n_splits = max(1, min(n_splits_alloc, n_blocks_total))
    blocks_per_split = triton.cdiv(n_blocks_total, n_splits)

    # Per-split partial online-softmax state (fp32, matching the kernel's
    # accumulation dtype). Splits in [n_splits, n_splits_alloc) are never
    # launched and never read -- the reduce kernel iterates exactly
    # `n_splits` entries with row stride `n_splits_alloc`. `s_partial` (the
    # absorbed rank-sized V state, padded to the power-of-two BLOCK_RV_FULL
    # row width) is, like the others, sized by the T-INDEPENDENT
    # `n_splits_alloc` and the fit's token_rank_v -- peak decode memory
    # still never varies with prefill length.
    BLOCK_RV_FULL = _cfg.block_rv_full
    m_partial = torch.empty(n_kv * n_splits_alloc * n_rep, dtype=torch.float32, device=device)
    l_partial = torch.empty(n_kv * n_splits_alloc * n_rep, dtype=torch.float32, device=device)
    acc_partial = torch.empty(
        n_kv * n_splits_alloc * n_rep * head_dim, dtype=torch.float32, device=device
    )
    s_partial = torch.empty(
        n_kv * n_splits_alloc * n_rep * BLOCK_RV_FULL, dtype=torch.float32, device=device
    )

    grid = (n_kv, n_splits)
    _fused_decode_kernel[grid](
        query,
        token_factor_k, core_k, feature_factor_k,
        packed_k, scale_k, rotation_k,
        token_factor_v,
        packed_v, scale_v, rotation_v,
        cos, sin,
        tail_k_c, tail_v_c,
        m_partial, l_partial, acc_partial, s_partial,
        T, T_tail,
        tucker_k.token_rank, tucker_k.feature_rank, tucker_v.token_rank,
        head_dim, n_kv, n_rep, slot, query_position,
        sm_scale,
        n_splits_alloc, blocks_per_split, n_blocks_prefill, n_blocks_total,
        bits_k=bits_k, vpb_k=vpb_k, HAS_RESIDUAL_K=has_residual_k,
        bits_v=bits_v, vpb_v=vpb_v, HAS_RESIDUAL_V=has_residual_v,
        CAUSAL=causal,
        BLOCK_T=BLOCK_T_DECODE, BLOCK_H=BLOCK_H,
        BLOCK_RK=BLOCK_RK, BLOCK_FK=BLOCK_FK,
        BLOCK_RV_FULL=BLOCK_RV_FULL,
        BLOCK_D=BLOCK_D, BLOCK_DI=BLOCK_DI,
        num_stages=_cfg.num_stages,
    )
    return _FusedDecodePartials(
        m_partial=m_partial, l_partial=l_partial, acc_partial=acc_partial,
        s_partial=s_partial,
        n_splits=n_splits, n_splits_alloc=n_splits_alloc,
        n_kv=n_kv, n_rep=n_rep, n_q=n_q, head_dim=head_dim,
        block_h=BLOCK_H, block_d=BLOCK_D, device=device,
        core_v=core_v, feature_factor_v=feature_factor_v,
        token_rank_v=tucker_v.token_rank, feature_rank_v=tucker_v.feature_rank,
        slot=slot, rv_pad=BLOCK_RV_FULL,
    )


def _fused_decode_reduce(partials: _FusedDecodePartials) -> torch.Tensor:
    """Launch `_fused_decode_reduce_kernel` over the per-split partial state
    (merge + V-side absorption expansion) and return the merged fp32
    attention output `(n_q, head_dim)`. Internal counterpart of
    `_fused_decode_split_partials` (see `_FusedDecodePartials` for why the
    two steps are separately callable)."""
    out = torch.empty(
        partials.n_q, partials.head_dim, dtype=torch.float32, device=partials.device
    )

    # Select a deterministic shared-memory-safe reduce configuration.
    _reduce_shape = launch_config.ReduceKernelShapeParams(
        token_rank_v=partials.token_rank_v,
        feature_rank_v=partials.feature_rank_v,
        head_dim=partials.head_dim,
        n_rep=partials.n_rep,
    )
    _limit_bytes = launch_config.query_device_shared_mem_limit(partials.device)
    _selected = launch_config.select_reduce_launch_config(_reduce_shape, _limit_bytes)
    _cfg = _selected.config
    logger.info(
        "fused_decode_reduce: launch-config rung %d selected (num_stages=%d, "
        "block_fv=%d), estimated %d bytes <= device limit %d bytes",
        _selected.rung_index, _cfg.num_stages, _cfg.block_fv,
        _selected.estimated_bytes, _selected.limit_bytes,
    )

    if _cfg.block_rv_full != partials.rv_pad:
        raise RuntimeError(
            "fused_decode_reduce: launch-config's block_rv_full "
            f"({_cfg.block_rv_full}, recomputed from partials.token_rank_v) "
            f"disagrees with partials.rv_pad ({partials.rv_pad}, the actual "
            "s_partial row width the split kernel allocated) -- this should "
            "never happen since both derive from the same token_rank_v; a "
            "silent mismatch would make the reduce estimate model the wrong "
            "tile."
        )
    _fused_decode_reduce_kernel[(partials.n_kv,)](
        partials.m_partial, partials.l_partial, partials.acc_partial,
        partials.s_partial,
        partials.core_v, partials.feature_factor_v,
        out,
        partials.n_splits, partials.n_splits_alloc, partials.n_rep, partials.head_dim,
        partials.token_rank_v, partials.feature_rank_v, partials.n_kv, partials.slot,
        BLOCK_H=partials.block_h, BLOCK_D=partials.block_d,
        BLOCK_FV=_cfg.block_fv, BLOCK_RV_FULL=partials.rv_pad,
        num_stages=_cfg.num_stages,
    )
    return out


def fused_decode_attention_triton(
    tucker_k: TuckerGroupFactors,
    residual_k: ResidualPayload | None,
    tucker_v: TuckerGroupFactors,
    residual_v: ResidualPayload | None,
    slot: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
    query: torch.Tensor,
    query_position: int,
    n_rep: int,
    tail_k: torch.Tensor | None = None,
    tail_v: torch.Tensor | None = None,
    sm_scale: float = 1.0,
    causal: bool = True,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Triton fused decode-attention kernel wrapper (Step 5). Requires
    CUDA/Triton and all tensors already on a CUDA device; use
    `fused_decode_attention()` for automatic CPU fallback. Computes
    attention output for a BATCH=1, QUERY-LENGTH=1 decode step directly from
    the compressed-prefill Tucker factors + residual (K RoPE'd in-kernel;
    see module docstring) and the dense, already-post-RoPE decode tail,
    folding BOTH through one online softmax pass, with K/V reconstructed
    block-by-block entirely in registers -- no dense (kv_heads, T, head_dim)
    buffer is ever written to global memory.
    """
    partials = _fused_decode_split_partials(
        tucker_k, residual_k, tucker_v, residual_v, slot, cos, sin, query,
        query_position, n_rep, tail_k=tail_k, tail_v=tail_v, sm_scale=sm_scale,
        causal=causal,
    )
    out = _fused_decode_reduce(partials)
    n_kv = partials.n_kv
    n_splits = partials.n_splits
    n_splits_alloc = partials.n_splits_alloc
    n_rep = partials.n_rep
    l_partial = partials.l_partial

    # Nonfinite-denominator rejection -- mirrors the normative reference's
    # `_assert_softmax_denominator_invariants` (reference.py), which REJECTS
    # a NaN/inf online-softmax denominator rather than dividing by it (M6
    # follow-up, external xhigh review 2026-07-20): for POSITIVE-infinite
    # scores (a finite Q,K dot product overflowing fp32), the `new_max_safe`
    # substitution in `_fused_decode_kernel` avoids `inf - inf` but then
    # computes `exp(+inf)`, so `l`/`acc` go infinite and the reduce kernel's
    # final `acc / l` silently emits inf/NaN. Triton kernels cannot raise, so
    # the rejection lives here, on the wrapper's own scratch: `l_partial`
    # covers BOTH kernels' failure modes at once -- (a) the split kernel: a
    # +inf (or NaN) score makes that split's stored `l` nonfinite directly
    # (`p = exp(score - 0)` with `score = +inf`), and `m == +inf` ALWAYS
    # implies `l == +inf` in the same split, so no separate `m_partial` check
    # is needed; (b) the reduce kernel: with all partial `l` finite, every
    # merged max is finite, so `new_max_safe == new_max`, both correction
    # factors are `exp(<= 0) <= 1`, and the merged `l` (a nonnegative
    # combination of finite partials) stays finite -- the reduce step cannot
    # CREATE a nonfinite denominator from finite partials. Only the launched
    # splits `[0, n_splits)` are checked; `[n_splits, n_splits_alloc)` is
    # never written (torch.empty garbage) and never read by the reduce.
    l_launched = l_partial.view(n_kv, n_splits_alloc, n_rep)[:, :n_splits, :]
    if not bool(torch.isfinite(l_launched).all()):
        raise FloatingPointError(
            "fused_decode_attention_triton: online-softmax denominator contains "
            "NaN/inf -- attention scores are not finite (e.g. a finite Q,K dot "
            "product overflowed fp32 to +inf). The normative reference "
            "(reference.py::_assert_softmax_denominator_invariants) rejects this "
            "state rather than emitting nonfinite output; this wrapper mirrors "
            "that rejection for the Triton path."
        )
    return out if out_dtype == torch.float32 else out.to(out_dtype)


def fused_decode_attention(
    tucker_k: TuckerGroupFactors,
    residual_k: ResidualPayload | None,
    tucker_v: TuckerGroupFactors,
    residual_v: ResidualPayload | None,
    slot: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
    query: torch.Tensor,
    query_position: int,
    n_rep: int,
    tail_k: torch.Tensor | None = None,
    tail_v: torch.Tensor | None = None,
    sm_scale: float = 1.0,
    causal: bool = True,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Drop-in dispatcher for the fused decode-attention kernel: Triton when
    a supported CUDA device is available, else the CPU fallback -- same
    `select_backend` decision as every other entry point in this file.
    """
    backend = select_backend(tucker_k.core.device)
    logger.info(
        "fused_decode_attention dispatch: backend=%s device=%s slot=%s n_rep=%s",
        backend, tucker_k.core.device, slot, n_rep,
    )
    if backend == "triton":
        return fused_decode_attention_triton(
            tucker_k, residual_k, tucker_v, residual_v, slot, cos, sin, query,
            query_position, n_rep, tail_k=tail_k, tail_v=tail_v, sm_scale=sm_scale,
            causal=causal, out_dtype=out_dtype,
        )
    out = fused_decode_attention_cpu(
        tucker_k, residual_k, tucker_v, residual_v, slot, cos, sin, query,
        query_position, n_rep, tail_k=tail_k, tail_v=tail_v, sm_scale=sm_scale, causal=causal,
    )
    return out if out_dtype == torch.float32 else out.to(out_dtype)
