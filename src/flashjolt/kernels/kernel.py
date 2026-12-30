from __future__ import annotations

import functools
import logging
import os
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
        pid_h = tl.program_id(0)
        pid_t = tl.program_id(1)

        t0 = pid_t * BLOCK_T
        t_offsets = t0 + tl.arange(0, BLOCK_T)
        t_mask = t_offsets < T

        d_offsets = tl.arange(0, BLOCK_D)
        d_mask = d_offsets < head_dim
        core_head_base = (slot * n_kv + pid_h) * token_rank * feature_rank

        low = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)
        for f0 in range(0, feature_rank, BLOCK_F):
            f_offsets = f0 + tl.arange(0, BLOCK_F)
            f_mask = f_offsets < feature_rank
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

            ff_blk = tl.load(
                feature_factor_ptr + d_offsets[:, None] * feature_rank + f_offsets[None, :],
                mask=d_mask[:, None] & f_mask[None, :], other=0.0,
            ).to(tl.float32)
            low += tl.dot(mid, tl.trans(ff_blk), input_precision="ieee")

        if HAS_RESIDUAL:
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


_BLOCK_T = 64
_BLOCK_RANK = 32


def _rank_block(rank: int) -> int:
    return min(_BLOCK_RANK, max(16, triton.next_power_of_2(rank)))


def reconstruct_dense_triton(
    tucker: TuckerGroupFactors,
    residual: ResidualPayload | None,
    slot: int,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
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


reconstruct_dense_cpu = _reference.reconstruct_dense


def reconstruct_dense(
    tucker: TuckerGroupFactors,
    residual: ResidualPayload | None,
    slot: int,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    backend = select_backend(tucker.core.device)
    logger.info(
        "reconstruct_dense dispatch: backend=%s device=%s slot=%s",
        backend, tucker.core.device, slot,
    )
    if backend == "triton":
        return reconstruct_dense_triton(tucker, residual, slot, out_dtype=out_dtype)
    dense = reconstruct_dense_cpu(tucker, residual, slot)
    return dense if out_dtype == torch.float32 else dense.to(out_dtype)


if TRITON_AVAILABLE:

    @triton.jit
    def _rope_kernel(
        k_ptr, cos_ptr, sin_ptr, out_ptr,
        T, head_dim, half,
        BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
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


def reconstruct_dense_k_post_rope_with_tail(
    tucker_k: TuckerGroupFactors,
    residual_k: ResidualPayload | None,
    slot: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
    tail_k: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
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
    prefill = reconstruct_dense(tucker_v, residual_v, slot, out_dtype=out_dtype)
    if tail_v is None or tail_v.shape[1] == 0:
        return prefill
    return torch.cat([prefill, tail_v.to(out_dtype)], dim=1)


if TRITON_AVAILABLE:

    @triton.jit
    def _dot(a, b, PRECISION: tl.constexpr):
        if PRECISION == "bf16":
            out = tl.dot(a.to(tl.bfloat16), b.to(tl.bfloat16))
        else:
            out = tl.dot(a, b, input_precision=PRECISION)
        return out

    @triton.jit
    def _split3(x):
        hi = x.to(tl.bfloat16)
        rest = x - hi.to(tl.float32)
        mid = rest.to(tl.bfloat16)
        lo = (rest - mid.to(tl.float32)).to(tl.bfloat16)
        return hi, mid, lo

    @triton.jit
    def _dot_split_rhs(a, b):
        hi, mid, lo = _split3(b)
        acc = tl.dot(a, lo)
        acc = tl.dot(a, mid, acc)
        return tl.dot(a, hi, acc)

    @triton.jit
    def _dot_split_lhs(a, b):
        hi, mid, lo = _split3(a)
        acc = tl.dot(lo, b)
        acc = tl.dot(mid, b, acc)
        return tl.dot(hi, b, acc)

    @triton.jit
    def _dot_residual_k(a, b, PRECISION: tl.constexpr):
        if PRECISION == "tf32":
            out = _dot(a, b, "ieee")
        else:
            out = _dot(a, b, PRECISION)
        return out

    @triton.jit
    def _fused_decode_kernel(
        q_ptr,
        token_factor_k_ptr, absorbed_k_ptr,
        packed_k_ptr, scale_k_ptr, rotation_k_ptr,
        token_factor_v_ptr,
        packed_v_ptr, scale_v_ptr,
        cos_ptr, sin_ptr,
        tail_k_ptr, tail_v_ptr,
        m_partial_ptr, l_partial_ptr, acc_partial_ptr, acc_rot_partial_ptr, s_partial_ptr,
        desc_ptr,
        T, T_tail,
        token_rank_k, token_rank_v,
        head_dim, n_kv, n_rep, slot, query_position,
        sm_scale,
        n_splits_alloc, blocks_per_split, n_blocks_prefill, n_blocks_total,
        bits_k: tl.constexpr, vpb_k: tl.constexpr, HAS_RESIDUAL_K: tl.constexpr,
        bits_v: tl.constexpr, vpb_v: tl.constexpr, HAS_RESIDUAL_V: tl.constexpr,
        CAUSAL: tl.constexpr, PRECISION: tl.constexpr, BATCHED: tl.constexpr,
        DESC_WIDTH: tl.constexpr,
        BLOCK_T: tl.constexpr, BLOCK_H: tl.constexpr,
        BLOCK_RK: tl.constexpr,
        BLOCK_RV_FULL: tl.constexpr,
        BLOCK_D: tl.constexpr, BLOCK_E: tl.constexpr, BLOCK_DI: tl.constexpr,
        EXACT_BF16: tl.constexpr = False, Q_BF16: tl.constexpr = False,
    ):
        pid_h = tl.program_id(0)
        pid_s = tl.program_id(1)

        if BATCHED:
            pid_b = tl.program_id(2)
            desc = desc_ptr + pid_b * DESC_WIDTH
            q_ptr = tl.multiple_of(tl.load(desc + 0).to(q_ptr.dtype), 16)
            token_factor_k_ptr = tl.multiple_of(tl.load(desc + 1).to(token_factor_k_ptr.dtype), 16)
            absorbed_k_ptr = tl.multiple_of(tl.load(desc + 2).to(absorbed_k_ptr.dtype), 16)
            packed_k_ptr = tl.multiple_of(tl.load(desc + 3).to(packed_k_ptr.dtype), 16)
            scale_k_ptr = tl.multiple_of(tl.load(desc + 4).to(scale_k_ptr.dtype), 16)
            rotation_k_ptr = tl.multiple_of(tl.load(desc + 5).to(rotation_k_ptr.dtype), 16)
            token_factor_v_ptr = tl.multiple_of(tl.load(desc + 6).to(token_factor_v_ptr.dtype), 16)
            packed_v_ptr = tl.multiple_of(tl.load(desc + 7).to(packed_v_ptr.dtype), 16)
            scale_v_ptr = tl.multiple_of(tl.load(desc + 8).to(scale_v_ptr.dtype), 16)
            cos_ptr = tl.multiple_of(tl.load(desc + 9).to(cos_ptr.dtype), 16)
            sin_ptr = tl.multiple_of(tl.load(desc + 10).to(sin_ptr.dtype), 16)
            tail_k_ptr = tl.multiple_of(tl.load(desc + 11).to(tail_k_ptr.dtype), 16)
            tail_v_ptr = tl.multiple_of(tl.load(desc + 12).to(tail_v_ptr.dtype), 16)
            T = tl.load(desc + 13).to(tl.int32)
            T_tail = tl.load(desc + 14).to(tl.int32)
            token_rank_k = tl.load(desc + 15).to(tl.int32)
            token_rank_v = tl.load(desc + 16).to(tl.int32)
            slot = tl.load(desc + 17).to(tl.int32)
            query_position = tl.load(desc + 18).to(tl.int32)
            blocks_per_split = tl.load(desc + 19).to(tl.int32)
            n_blocks_prefill = tl.load(desc + 20).to(tl.int32)
            n_blocks_total = tl.load(desc + 21).to(tl.int32)
            rows = pid_b * n_kv * n_splits_alloc * n_rep
            m_partial_ptr += rows
            l_partial_ptr += rows
            acc_partial_ptr += rows * head_dim
            acc_rot_partial_ptr += rows * head_dim
            s_partial_ptr += rows * BLOCK_RV_FULL

        b_lo = pid_s * blocks_per_split
        b_hi = tl.minimum(b_lo + blocks_per_split, n_blocks_total)

        half = head_dim // 2
        d_offsets = tl.arange(0, BLOCK_D)
        d_mask = d_offsets < head_dim
        e_offsets = tl.arange(0, BLOCK_E)
        e_mask = e_offsets < half

        h_offsets = tl.arange(0, BLOCK_H)
        h_mask = h_offsets < n_rep
        q_rows = pid_h * n_rep + h_offsets

        q_lo = tl.load(
            q_ptr + q_rows[:, None] * head_dim + e_offsets[None, :],
            mask=h_mask[:, None] & e_mask[None, :], other=0.0,
        ).to(tl.float32)
        q_hi = tl.load(
            q_ptr + q_rows[:, None] * head_dim + half + e_offsets[None, :],
            mask=h_mask[:, None] & e_mask[None, :], other=0.0,
        ).to(tl.float32)

        m = tl.full((BLOCK_H,), float("-inf"), dtype=tl.float32)
        l = tl.zeros((BLOCK_H,), dtype=tl.float32)
        acc_rot = tl.zeros((BLOCK_H, BLOCK_D), dtype=tl.float32)
        rv_offsets = tl.arange(0, BLOCK_RV_FULL)
        rv_mask = rv_offsets < token_rank_v
        s = tl.zeros((BLOCK_H, BLOCK_RV_FULL), dtype=tl.float32)

        absorbed_k_base = (slot * n_kv + pid_h) * token_rank_k * head_dim

        p_hi = tl.minimum(b_hi, n_blocks_prefill)
        for b in range(b_lo, p_hi):
            t0 = b * BLOCK_T
            t_offsets = t0 + tl.arange(0, BLOCK_T)
            t_mask = t_offsets < T
            te_mask = t_mask[:, None] & e_mask[None, :]

            k_lo = tl.zeros((BLOCK_T, BLOCK_E), dtype=tl.float32)
            k_hi = tl.zeros((BLOCK_T, BLOCK_E), dtype=tl.float32)
            for r0 in range(0, token_rank_k, BLOCK_RK):
                r_offsets_k = r0 + tl.arange(0, BLOCK_RK)
                r_mask_k = r_offsets_k < token_rank_k
                u_k_blk = tl.load(
                    token_factor_k_ptr + t_offsets[:, None] * token_rank_k + r_offsets_k[None, :],
                    mask=t_mask[:, None] & r_mask_k[None, :], other=0.0,
                )
                absorbed_offsets = absorbed_k_base + r_offsets_k[:, None] * head_dim + e_offsets[None, :]
                re_mask = r_mask_k[:, None] & e_mask[None, :]
                absorbed_lo = tl.load(absorbed_k_ptr + absorbed_offsets, mask=re_mask, other=0.0)
                absorbed_hi = tl.load(absorbed_k_ptr + absorbed_offsets + half, mask=re_mask, other=0.0)
                if EXACT_BF16:
                    k_lo += tl.dot(u_k_blk, absorbed_lo)
                    k_hi += tl.dot(u_k_blk, absorbed_hi)
                else:
                    k_lo += _dot(u_k_blk.to(tl.float32), absorbed_lo.to(tl.float32), PRECISION)
                    k_hi += _dot(u_k_blk.to(tl.float32), absorbed_hi.to(tl.float32), PRECISION)

            if HAS_RESIDUAL_K:
                scale_k_blk = tl.load(scale_k_ptr + pid_h * T + t_offsets, mask=t_mask, other=0.0).to(tl.float32)
                res_lo = tl.zeros((BLOCK_T, BLOCK_E), dtype=tl.float32)
                res_hi = tl.zeros((BLOCK_T, BLOCK_E), dtype=tl.float32)
                for di0 in range(0, head_dim, BLOCK_DI):
                    di_offsets = di0 + tl.arange(0, BLOCK_DI)
                    di_mask = di_offsets < head_dim
                    idx_k = (pid_h * T + t_offsets[:, None]) * head_dim + di_offsets[None, :]
                    lane_mask_k = t_mask[:, None] & di_mask[None, :]
                    codes_k = _decode_lane(packed_k_ptr, idx_k, lane_mask_k, bits_k, vpb_k).to(tl.float32)
                    rot_offsets = di_offsets[:, None] * head_dim + e_offsets[None, :]
                    rot_mask = di_mask[:, None] & e_mask[None, :]
                    rot_lo = tl.load(rotation_k_ptr + rot_offsets, mask=rot_mask, other=0.0).to(tl.float32)
                    rot_hi = tl.load(rotation_k_ptr + rot_offsets + half, mask=rot_mask, other=0.0).to(tl.float32)
                    if EXACT_BF16:
                        res_lo += _dot_split_rhs(codes_k.to(tl.bfloat16), rot_lo)
                        res_hi += _dot_split_rhs(codes_k.to(tl.bfloat16), rot_hi)
                    else:
                        res_lo += _dot_residual_k(codes_k, rot_lo, PRECISION)
                        res_hi += _dot_residual_k(codes_k, rot_hi, PRECISION)
                k_lo += res_lo * scale_k_blk[:, None]
                k_hi += res_hi * scale_k_blk[:, None]

            rope_offsets = t_offsets[:, None] * head_dim + e_offsets[None, :]
            cos_lo = tl.load(cos_ptr + rope_offsets, mask=te_mask, other=0.0).to(tl.float32)
            cos_hi = tl.load(cos_ptr + rope_offsets + half, mask=te_mask, other=0.0).to(tl.float32)
            sin_lo = tl.load(sin_ptr + rope_offsets, mask=te_mask, other=0.0).to(tl.float32)
            sin_hi = tl.load(sin_ptr + rope_offsets + half, mask=te_mask, other=0.0).to(tl.float32)
            rope_lo = k_lo * cos_lo - k_hi * sin_lo
            rope_hi = k_hi * cos_hi + k_lo * sin_hi

            u_v_blk = tl.load(
                token_factor_v_ptr + t_offsets[:, None] * token_rank_v + rv_offsets[None, :],
                mask=t_mask[:, None] & rv_mask[None, :], other=0.0,
            )

            if Q_BF16:
                scores = (
                    _dot_split_rhs(q_lo.to(tl.bfloat16), tl.trans(rope_lo))
                    + _dot_split_rhs(q_hi.to(tl.bfloat16), tl.trans(rope_hi))
                ) * sm_scale
            else:
                scores = (
                    _dot(q_lo, tl.trans(rope_lo), PRECISION) + _dot(q_hi, tl.trans(rope_hi), PRECISION)
                ) * sm_scale
            valid = h_mask[:, None] & t_mask[None, :]
            if CAUSAL:
                valid = valid & (query_position >= t_offsets)[None, :]
            scores = tl.where(valid, scores, float("-inf"))

            block_max = tl.max(scores, axis=1)
            new_max = tl.maximum(m, block_max)
            new_max_safe = tl.where(
                (new_max == float("-inf")) | (new_max == float("inf")), 0.0, new_max
            )
            correction = tl.exp(m - new_max_safe)
            p = tl.exp(scores - new_max_safe[:, None])
            l = l * correction + tl.sum(p, axis=1)
            if HAS_RESIDUAL_V:
                scale_v_blk = tl.load(scale_v_ptr + pid_h * T + t_offsets, mask=t_mask, other=0.0).to(tl.float32)
                idx_v = (pid_h * T + t_offsets[:, None]) * head_dim + d_offsets[None, :]
                codes_v = _decode_lane(
                    packed_v_ptr, idx_v, t_mask[:, None] & d_mask[None, :], bits_v, vpb_v
                ).to(tl.float32)
                if EXACT_BF16 and BLOCK_RV_FULL >= 64:
                    acc_rot = acc_rot * correction[:, None] + _dot_split_lhs(
                        p * scale_v_blk[None, :], codes_v.to(tl.bfloat16)
                    )
                else:
                    acc_rot = acc_rot * correction[:, None] + _dot(p * scale_v_blk[None, :], codes_v, PRECISION)
            if EXACT_BF16 and BLOCK_RV_FULL >= 64:
                s = s * correction[:, None] + _dot_split_lhs(p, u_v_blk)
            else:
                s = s * correction[:, None] + _dot(p, u_v_blk.to(tl.float32), PRECISION)
            m = new_max

        q = tl.load(
            q_ptr + q_rows[:, None] * head_dim + d_offsets[None, :],
            mask=h_mask[:, None] & d_mask[None, :], other=0.0,
        ).to(tl.float32)
        acc = tl.zeros((BLOCK_H, BLOCK_D), dtype=tl.float32)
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

            scores = _dot(q, tl.trans(k_blk), PRECISION) * sm_scale
            valid = h_mask[:, None] & t_mask[None, :]
            if CAUSAL:
                valid = valid & (query_position >= key_positions)[None, :]
            scores = tl.where(valid, scores, float("-inf"))

            block_max = tl.max(scores, axis=1)
            new_max = tl.maximum(m, block_max)
            new_max_safe = tl.where(
                (new_max == float("-inf")) | (new_max == float("inf")), 0.0, new_max
            )
            correction = tl.exp(m - new_max_safe)
            p = tl.exp(scores - new_max_safe[:, None])
            l = l * correction + tl.sum(p, axis=1)
            acc = acc * correction[:, None] + _dot(p, v_blk, PRECISION)
            if HAS_RESIDUAL_V:
                acc_rot = acc_rot * correction[:, None]
            s = s * correction[:, None]
            m = new_max

        base_ml = (pid_h * n_splits_alloc + pid_s) * n_rep
        tl.store(m_partial_ptr + base_ml + h_offsets, m, mask=h_mask)
        tl.store(l_partial_ptr + base_ml + h_offsets, l, mask=h_mask)
        tl.store(
            acc_partial_ptr + (base_ml + h_offsets[:, None]) * head_dim + d_offsets[None, :],
            acc, mask=h_mask[:, None] & d_mask[None, :],
        )
        if HAS_RESIDUAL_V:
            tl.store(
                acc_rot_partial_ptr + (base_ml + h_offsets[:, None]) * head_dim + d_offsets[None, :],
                acc_rot, mask=h_mask[:, None] & d_mask[None, :],
            )
        tl.store(
            s_partial_ptr + (base_ml + h_offsets[:, None]) * BLOCK_RV_FULL + rv_offsets[None, :],
            s, mask=h_mask[:, None],
        )

    @triton.jit(do_not_specialize=["n_splits"])
    def _fused_decode_reduce_kernel(
        m_partial_ptr, l_partial_ptr, acc_partial_ptr, acc_rot_partial_ptr, s_partial_ptr,
        absorbed_v_ptr, rotation_v_ptr,
        out_ptr, nonfinite_ptr, desc_ptr,
        n_splits, n_splits_alloc, n_rep, head_dim,
        token_rank_v, n_kv, slot,
        HAS_RESIDUAL_V: tl.constexpr, BATCHED: tl.constexpr, DESC_WIDTH: tl.constexpr,
        BLOCK_S: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_DC: tl.constexpr, BLOCK_DI: tl.constexpr,
        BLOCK_RV_FULL: tl.constexpr, BLOCK_RVC: tl.constexpr,
    ):
        pid_h = tl.program_id(0)
        pid_r = tl.program_id(1)

        if BATCHED:
            pid_b = tl.program_id(2)
            desc = desc_ptr + pid_b * DESC_WIDTH
            token_rank_v = tl.load(desc + 16).to(tl.int32)
            slot = tl.load(desc + 17).to(tl.int32)
            absorbed_v_ptr = tl.multiple_of(tl.load(desc + 22).to(absorbed_v_ptr.dtype), 16)
            rotation_v_ptr = tl.multiple_of(tl.load(desc + 23).to(rotation_v_ptr.dtype), 16)
            rows = pid_b * n_kv * n_splits_alloc * n_rep
            m_partial_ptr += rows
            l_partial_ptr += rows
            acc_partial_ptr += rows * head_dim
            acc_rot_partial_ptr += rows * head_dim
            s_partial_ptr += rows * BLOCK_RV_FULL
            out_ptr += pid_b * n_kv * n_rep * head_dim

        s_offsets = tl.arange(0, BLOCK_S)
        row_base = pid_h * n_splits_alloc * n_rep + pid_r

        m_run = tl.full((BLOCK_S,), float("-inf"), dtype=tl.float32)
        for s0 in range(0, n_splits, BLOCK_S):
            s_idx = s0 + s_offsets
            s_mask = s_idx < n_splits
            m_s = tl.load(m_partial_ptr + row_base + s_idx * n_rep, mask=s_mask, other=float("-inf"))
            m_run = tl.maximum(m_run, m_s)
        m = tl.max(m_run, axis=0)
        m_safe = tl.where((m == float("-inf")) | (m == float("inf")), 0.0, m)

        l = tl.zeros((BLOCK_S,), dtype=tl.float32)
        nonfinite = s_offsets < 0
        for s0 in range(0, n_splits, BLOCK_S):
            s_idx = s0 + s_offsets
            s_mask = s_idx < n_splits
            split_rows = row_base + s_idx * n_rep
            c_s = tl.exp(tl.load(m_partial_ptr + split_rows, mask=s_mask, other=float("-inf")) - m_safe)
            l_s = tl.load(l_partial_ptr + split_rows, mask=s_mask, other=0.0)
            nonfinite = nonfinite | (l_s != l_s) | (tl.abs(l_s) == float("inf"))
            l += l_s * c_s
        tl.store(
            nonfinite_ptr + s_offsets * 0, tl.full((BLOCK_S,), 1, dtype=tl.int32), mask=nonfinite,
        )
        l_total = tl.sum(l, axis=0)
        l_safe = tl.where(l_total == 0.0, 1.0, l_total)

        absorbed_base = (slot * n_kv + pid_h) * token_rank_v * head_dim
        out_row = out_ptr + (pid_h * n_rep + pid_r) * head_dim
        for d0 in tl.static_range(0, BLOCK_D, BLOCK_DC):
            dc = d0 + tl.arange(0, BLOCK_DC)
            dc_mask = dc < head_dim
            acc = tl.zeros((BLOCK_DC,), dtype=tl.float32)
            for s0 in range(0, n_splits, BLOCK_S):
                s_idx = s0 + s_offsets
                s_mask = s_idx < n_splits
                split_rows = row_base + s_idx * n_rep
                c_s = tl.exp(tl.load(m_partial_ptr + split_rows, mask=s_mask, other=float("-inf")) - m_safe)
                acc_s = tl.load(
                    acc_partial_ptr + split_rows[:, None] * head_dim + dc[None, :],
                    mask=s_mask[:, None] & dc_mask[None, :], other=0.0,
                )
                acc += tl.sum(acc_s * c_s[:, None], axis=0)
            if HAS_RESIDUAL_V:
                for di0 in tl.static_range(0, BLOCK_D, BLOCK_DI):
                    di = di0 + tl.arange(0, BLOCK_DI)
                    di_mask = di < head_dim
                    rot_c = tl.zeros((BLOCK_DI,), dtype=tl.float32)
                    for s0 in range(0, n_splits, BLOCK_S):
                        s_idx = s0 + s_offsets
                        s_mask = s_idx < n_splits
                        split_rows = row_base + s_idx * n_rep
                        c_s = tl.exp(tl.load(m_partial_ptr + split_rows, mask=s_mask, other=float("-inf")) - m_safe)
                        rot_s = tl.load(
                            acc_rot_partial_ptr + split_rows[:, None] * head_dim + di[None, :],
                            mask=s_mask[:, None] & di_mask[None, :], other=0.0,
                        )
                        rot_c += tl.sum(rot_s * c_s[:, None], axis=0)
                    rot_blk = tl.load(
                        rotation_v_ptr + di[:, None] * head_dim + dc[None, :],
                        mask=di_mask[:, None] & dc_mask[None, :], other=0.0,
                    ).to(tl.float32)
                    acc += tl.sum(rot_c[:, None] * rot_blk, axis=0)
            for rv0 in tl.static_range(0, BLOCK_RV_FULL, BLOCK_RVC):
                rv = rv0 + tl.arange(0, BLOCK_RVC)
                rv_mask = rv < token_rank_v
                s_c = tl.zeros((BLOCK_RVC,), dtype=tl.float32)
                for s0 in range(0, n_splits, BLOCK_S):
                    s_idx = s0 + s_offsets
                    s_mask = s_idx < n_splits
                    split_rows = row_base + s_idx * n_rep
                    c_s = tl.exp(tl.load(m_partial_ptr + split_rows, mask=s_mask, other=float("-inf")) - m_safe)
                    s_s = tl.load(
                        s_partial_ptr + split_rows[:, None] * BLOCK_RV_FULL + rv[None, :],
                        mask=s_mask[:, None] & rv_mask[None, :], other=0.0,
                    )
                    s_c += tl.sum(s_s * c_s[:, None], axis=0)
                absorbed_blk = tl.load(
                    absorbed_v_ptr + absorbed_base + rv[:, None] * head_dim + dc[None, :],
                    mask=rv_mask[:, None] & dc_mask[None, :], other=0.0,
                ).to(tl.float32)
                acc += tl.sum(s_c[:, None] * absorbed_blk, axis=0)
            tl.store(out_row + dc, acc / l_safe, mask=dc_mask)


if TRITON_AVAILABLE:

    @triton.jit
    def _fused_decode_qrope_kernel(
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
        BLOCK_T: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_HT: tl.constexpr,
        BLOCK_RK: tl.constexpr, BLOCK_FK: tl.constexpr,
        BLOCK_RV_FULL: tl.constexpr,
        BLOCK_D: tl.constexpr, BLOCK_DI: tl.constexpr,
    ):
        pid_h = tl.program_id(0)
        pid_s = tl.program_id(1)
        pid_q = tl.program_id(2)

        b_lo = pid_s * blocks_per_split
        b_hi = tl.minimum(b_lo + blocks_per_split, n_blocks_total)

        half = head_dim // 2
        d_offsets = tl.arange(0, BLOCK_D)
        d_mask = d_offsets < head_dim
        d_shifted = tl.where(d_offsets < half, d_offsets + half, d_offsets - half)
        sign = tl.where(d_offsets < half, -1.0, 1.0).to(tl.float32)

        h_offsets = tl.arange(0, BLOCK_H)
        h_mask = h_offsets < n_rep
        q_rows = pid_h * n_rep + pid_q + h_offsets
        q = tl.load(
            q_ptr + q_rows[:, None] * head_dim + d_offsets[None, :],
            mask=h_mask[:, None] & d_mask[None, :], other=0.0,
        ).to(tl.float32)
        q_shift = tl.load(
            q_ptr + q_rows[:, None] * head_dim + d_shifted[None, :],
            mask=h_mask[:, None] & d_mask[None, :], other=0.0,
        ).to(tl.float32)
        q_rot = sign[None, :] * q_shift

        ht_offsets = tl.arange(0, BLOCK_HT)
        ht_t_local = ht_offsets % BLOCK_T

        m = tl.full((BLOCK_H,), float("-inf"), dtype=tl.float32)
        l = tl.zeros((BLOCK_H,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_H, BLOCK_D), dtype=tl.float32)
        rv_offsets = tl.arange(0, BLOCK_RV_FULL)
        rv_mask = rv_offsets < token_rank_v
        s = tl.zeros((BLOCK_H, BLOCK_RV_FULL), dtype=tl.float32)

        core_k_base = (slot * n_kv + pid_h) * token_rank_k * feature_rank_k

        p_hi = tl.minimum(b_hi, n_blocks_prefill)
        for b in range(b_lo, p_hi):
            t0 = b * BLOCK_T
            t_offsets = t0 + tl.arange(0, BLOCK_T)
            t_mask = t_offsets < T

            cos_blk = tl.load(
                cos_ptr + t_offsets[:, None] * head_dim + d_offsets[None, :],
                mask=t_mask[:, None] & d_mask[None, :], other=0.0,
            ).to(tl.float32)
            sin_blk = tl.load(
                sin_ptr + t_offsets[:, None] * head_dim + d_offsets[None, :],
                mask=t_mask[:, None] & d_mask[None, :], other=0.0,
            ).to(tl.float32)
            w_blk = (
                q[:, None, :] * cos_blk[None, :, :]
                - q_rot[:, None, :] * sin_blk[None, :, :]
            )
            w_flat = tl.reshape(w_blk, (BLOCK_HT, BLOCK_D))

            scores_low_flat = tl.zeros((BLOCK_HT,), dtype=tl.float32)
            for f0 in range(0, feature_rank_k, BLOCK_FK):
                f_offsets = f0 + tl.arange(0, BLOCK_FK)
                f_mask = f_offsets < feature_rank_k
                z = tl.dot(
                    w_flat,
                    tl.load(
                        feature_factor_k_ptr
                        + d_offsets[:, None] * feature_rank_k
                        + f_offsets[None, :],
                        mask=d_mask[:, None] & f_mask[None, :], other=0.0,
                    ).to(tl.float32),
                    input_precision="ieee",
                )
                for r0 in range(0, token_rank_k, BLOCK_RK):
                    r_offsets = r0 + tl.arange(0, BLOCK_RK)
                    r_mask = r_offsets < token_rank_k
                    core_rf = tl.load(
                        core_k_ptr
                        + core_k_base
                        + r_offsets[:, None] * feature_rank_k
                        + f_offsets[None, :],
                        mask=r_mask[:, None] & f_mask[None, :], other=0.0,
                    ).to(tl.float32)
                    h_chunk = tl.dot(z, tl.trans(core_rf), input_precision="ieee")
                    u_t_flat = tl.load(
                        token_factor_k_ptr
                        + (t0 + ht_t_local)[:, None] * token_rank_k
                        + r_offsets[None, :],
                        mask=((t0 + ht_t_local)[:, None] < T) & r_mask[None, :], other=0.0,
                    ).to(tl.float32)
                    scores_low_flat += tl.sum(h_chunk * u_t_flat, axis=1)

            scores_res_flat = tl.zeros((BLOCK_HT,), dtype=tl.float32)
            if HAS_RESIDUAL_K:
                scale_flat = tl.load(
                    scale_k_ptr + pid_h * T + (t0 + ht_t_local),
                    mask=(t0 + ht_t_local) < T, other=0.0,
                ).to(tl.float32)
                res_w_flat = tl.zeros((BLOCK_HT, BLOCK_D), dtype=tl.float32)
                for di0 in range(0, head_dim, BLOCK_DI):
                    di_offsets = di0 + tl.arange(0, BLOCK_DI)
                    di_mask = di_offsets < head_dim
                    d_shifted_chunk = tl.where(
                        di_offsets < half, di_offsets + half, di_offsets - half
                    )
                    sign_chunk = tl.where(di_offsets < half, -1.0, 1.0).to(tl.float32)
                    q_chunk = tl.load(
                        q_ptr + q_rows[:, None] * head_dim + di_offsets[None, :],
                        mask=h_mask[:, None] & di_mask[None, :], other=0.0,
                    ).to(tl.float32)
                    q_shift_chunk = tl.load(
                        q_ptr + q_rows[:, None] * head_dim + d_shifted_chunk[None, :],
                        mask=h_mask[:, None] & di_mask[None, :], other=0.0,
                    ).to(tl.float32)
                    cos_chunk = tl.load(
                        cos_ptr + t_offsets[:, None] * head_dim + di_offsets[None, :],
                        mask=t_mask[:, None] & di_mask[None, :], other=0.0,
                    ).to(tl.float32)
                    sin_chunk = tl.load(
                        sin_ptr + t_offsets[:, None] * head_dim + di_offsets[None, :],
                        mask=t_mask[:, None] & di_mask[None, :], other=0.0,
                    ).to(tl.float32)
                    w_chunk = (
                        q_chunk[:, None, :] * cos_chunk[None, :, :]
                        - (sign_chunk[None, :] * q_shift_chunk)[:, None, :]
                        * sin_chunk[None, :, :]
                    )
                    w_chunk_flat = tl.reshape(w_chunk, (BLOCK_HT, BLOCK_DI))
                    rot_k_chunk = tl.load(
                        rotation_k_ptr
                        + d_offsets[:, None] * head_dim
                        + di_offsets[None, :],
                        mask=d_mask[:, None] & di_mask[None, :], other=0.0,
                    ).to(tl.float32)
                    res_w_chunk = tl.dot(
                        w_chunk_flat,
                        tl.trans(rot_k_chunk),
                        input_precision="ieee",
                    )
                    res_w_flat += res_w_chunk
                idx_k = (
                    pid_h * T + (t0 + ht_t_local)[:, None]
                ) * head_dim + d_offsets[None, :]
                lane_mask_k = ((t0 + ht_t_local)[:, None] < T) & d_mask[None, :]
                codes_k = _decode_lane(
                    packed_k_ptr, idx_k, lane_mask_k, bits_k, vpb_k
                ).to(tl.float32)
                scores_res_flat += tl.sum(
                    res_w_flat * codes_k * scale_flat[:, None], axis=1
                )

            u_v_blk = tl.load(
                token_factor_v_ptr + t_offsets[:, None] * token_rank_v + rv_offsets[None, :],
                mask=t_mask[:, None] & rv_mask[None, :], other=0.0,
            ).to(tl.float32)
            if HAS_RESIDUAL_V:
                scale_v_blk = tl.load(
                    scale_v_ptr + pid_h * T + t_offsets, mask=t_mask, other=0.0
                ).to(tl.float32)
                res_v = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)
                for di0 in range(0, head_dim, BLOCK_DI):
                    di_offsets = di0 + tl.arange(0, BLOCK_DI)
                    di_mask = di_offsets < head_dim
                    idx_v = (pid_h * T + t_offsets[:, None]) * head_dim + di_offsets[None, :]
                    lane_mask_v = t_mask[:, None] & di_mask[None, :]
                    codes_v = _decode_lane(
                        packed_v_ptr, idx_v, lane_mask_v, bits_v, vpb_v
                    ).to(tl.float32)
                    rotated_v = codes_v * scale_v_blk[:, None]
                    rot_v_chunk = tl.load(
                        rotation_v_ptr
                        + di_offsets[:, None] * head_dim
                        + d_offsets[None, :],
                        mask=di_mask[:, None] & d_mask[None, :], other=0.0,
                    ).to(tl.float32)
                    res_v += tl.dot(rotated_v, rot_v_chunk, input_precision="ieee")

            scores = tl.reshape(
                (scores_low_flat + scores_res_flat) * sm_scale,
                (BLOCK_H, BLOCK_T),
            )
            valid = h_mask[:, None] & t_mask[None, :]
            if CAUSAL:
                valid = valid & (query_position >= t_offsets)[None, :]
            scores = tl.where(valid, scores, float("-inf"))

            block_max = tl.max(scores, axis=1)
            new_max = tl.maximum(m, block_max)
            new_max_safe = tl.where(
                (new_max == float("-inf")) | (new_max == float("inf")), 0.0, new_max
            )
            correction = tl.exp(m - new_max_safe)
            p = tl.exp(scores - new_max_safe[:, None])
            l = l * correction + tl.sum(p, axis=1)
            acc = acc * correction[:, None]
            if HAS_RESIDUAL_V:
                acc += tl.sum(p[:, :, None] * res_v[None, :, :], axis=1)
            s = s * correction[:, None] + tl.sum(
                p[:, :, None] * u_v_blk[None, :, :], axis=1
            )
            m = new_max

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

            scores = tl.sum(
                q[:, None, :] * k_blk[None, :, :], axis=2
            ) * sm_scale
            valid = h_mask[:, None] & t_mask[None, :]
            if CAUSAL:
                valid = valid & (query_position >= key_positions)[None, :]
            scores = tl.where(valid, scores, float("-inf"))

            block_max = tl.max(scores, axis=1)
            new_max = tl.maximum(m, block_max)
            new_max_safe = tl.where(
                (new_max == float("-inf")) | (new_max == float("inf")), 0.0, new_max
            )
            correction = tl.exp(m - new_max_safe)
            p = tl.exp(scores - new_max_safe[:, None])
            l = l * correction + tl.sum(p, axis=1)
            acc = acc * correction[:, None] + tl.sum(
                p[:, :, None] * v_blk[None, :, :], axis=1
            )
            s = s * correction[:, None]
            m = new_max

        base_ml = (pid_h * n_splits_alloc + pid_s) * n_rep + pid_q
        tl.store(m_partial_ptr + base_ml + h_offsets, m, mask=h_mask)
        tl.store(l_partial_ptr + base_ml + h_offsets, l, mask=h_mask)
        tl.store(
            acc_partial_ptr + (base_ml + h_offsets[:, None]) * head_dim + d_offsets[None, :],
            acc, mask=h_mask[:, None] & d_mask[None, :],
        )
        tl.store(
            s_partial_ptr + (base_ml + h_offsets[:, None]) * BLOCK_RV_FULL + rv_offsets[None, :],
            s, mask=h_mask[:, None],
        )


_BLOCK_T_DECODE = 32
_BLOCK_DI = 32
_REDUCE_BLOCK_DC = 64
_REDUCE_BLOCK_RVC = 64
_REDUCE_BLOCK_S_CAP = 64
_SPLIT_WAVES = 4
_SM_COUNT_CACHE: dict[int, int] = {}
_DESC_WIDTH = 24
_DESC_POINTER_COLUMNS = list(range(13)) + [22, 23]
_DESC_POINTER_ALIGNMENT = 16
_CTAS_PER_SM = 2
_BATCHED_SCRATCH_ROWS = 16384
_PRECISIONS = ("ieee", "tf32", "bf16")


def _exact_bf16(precision: str, *factors: torch.Tensor) -> bool:
    return precision == "ieee" and all(f.dtype == torch.bfloat16 for f in factors)


def k_residual_precision(precision: str) -> str:
    return "ieee" if precision == "tf32" else precision


_NONFINITE_FLAGS: dict[tuple[torch.device, int], torch.Tensor] = {}
_select_launch_config = functools.lru_cache(maxsize=None)(launch_config.select_launch_config)
_shared_mem_limit = functools.lru_cache(maxsize=None)(launch_config.query_device_shared_mem_limit)


def _split_cost(n_blocks: int, splits: int, programs_per_split: int, slots: int) -> int:
    if n_blocks == 0:
        return 0
    blocks_per_split = -(-n_blocks // splits)
    used = -(-n_blocks // blocks_per_split)
    return -(-(programs_per_split * used) // slots) * blocks_per_split


@functools.lru_cache(maxsize=None)
def _best_split_count(n_blocks: int, programs_per_split: int, slots: int, cap: int) -> int:
    return min(
        range(1, max(1, min(cap, n_blocks)) + 1),
        key=lambda splits: (_split_cost(n_blocks, splits, programs_per_split, slots), splits),
    )


def _reduce_block_s(n_splits: int) -> int:
    return min(_REDUCE_BLOCK_S_CAP, max(2, triton.next_power_of_2(n_splits)))


def _num_sms(device: torch.device) -> int:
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


def fused_decode_attention_qrope_cpu(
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
    n_kv = tucker_k.num_kv_heads
    n_q = query.shape[0]
    if n_q != n_kv * n_rep:
        raise ValueError(
            f"fused_decode_attention_qrope_cpu: query has {n_q} rows, "
            f"expected n_kv*n_rep={n_kv * n_rep}"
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
    out = _reference.attention_on_factors_qrope(group, 0, attn, block_size=block_size)
    return out.squeeze(1)


def _flag_key(device: torch.device) -> tuple[torch.device, int]:
    if device.type != "cuda":
        return device, 0
    index = torch.cuda.current_device() if device.index is None else device.index
    return torch.device("cuda", index), torch.cuda.current_stream(index).cuda_stream


def _nonfinite_flag(device: torch.device) -> torch.Tensor:
    key = _flag_key(device)
    flag = _NONFINITE_FLAGS.get(key)
    if flag is None:
        flag = _NONFINITE_FLAGS[key] = torch.zeros(1, dtype=torch.int32, device=key[0])
    return flag


ENGINE_ENV = "FLASHJOLT_ENGINE"
BACKEND_ENV = "FLASHJOLT_BACKEND"
ROT_MODE_ENV = "FLASHJOLT_ROT_MODE"
ENGINES = ("twopass", "legacy")
_TWOPASS_MOD = None
_TWOPASS_TRIED = False
_TWOPASS_ERROR: str | None = None


def active_engine() -> str:
    engine = os.environ.get(ENGINE_ENV, "twopass").strip().lower()
    if engine not in ENGINES:
        raise ValueError(f"{ENGINE_ENV} must be one of {ENGINES}, got {engine!r}")
    return engine


def _get_twopass_module():
    global _TWOPASS_MOD, _TWOPASS_TRIED, _TWOPASS_ERROR
    if not _TWOPASS_TRIED:
        _TWOPASS_TRIED = True
        try:
            from . import twopass as _tp
            _TWOPASS_MOD = _tp
        except ImportError as exc:
            _TWOPASS_ERROR = f"{type(exc).__name__}: {exc}"
            logger.warning("FlashJoLT two-pass engine unavailable, using the legacy kernel: %s", _TWOPASS_ERROR)
    return _TWOPASS_MOD


def _twopass_for(device: torch.device):
    if device.type != "cuda" or active_engine() != "twopass":
        return None
    return _get_twopass_module()


def _bf16_factors(tucker_k: TuckerGroupFactors, tucker_v: TuckerGroupFactors) -> bool:
    return all(
        t.dtype == torch.bfloat16 for t in (tucker_k.token_factor, tucker_k.absorbed_core(), tucker_v.token_factor)
    )


def _twopass_dispatch_kwargs(
    precision: str, tucker_k: TuckerGroupFactors, tucker_v: TuckerGroupFactors,
) -> dict[str, str | None]:
    backend = os.environ.get(BACKEND_ENV, "auto")
    rot_mode = os.environ.get(ROT_MODE_ENV) or None
    if rot_mode is None and precision == "ieee" and _bf16_factors(tucker_k, tucker_v):
        rot_mode = "int8x3"
    return {"backend": backend, "rot_mode": rot_mode}


def plan_engine(plan: "LayerDecodePlan") -> str:
    if plan.twopass_plan is not None:
        return _get_twopass_module().plan_engine(plan.twopass_plan)
    return "legacy_triton" if select_backend(plan.device) == "triton" else "reference_cpu"


def clear_nonfinite(device: torch.device) -> None:
    flag = _NONFINITE_FLAGS.get(_flag_key(device))
    if flag is not None:
        flag.zero_()
    if _TWOPASS_MOD is not None:
        _TWOPASS_MOD.clear_nonfinite(device)


def raise_if_nonfinite(device: torch.device) -> None:
    flag = _NONFINITE_FLAGS.get(_flag_key(device))
    if flag is not None and bool(flag):
        flag.zero_()
        raise FloatingPointError(
            "fused decode attention: online-softmax denominator contains NaN/inf, "
            "so attention scores are not finite (for example a finite Q,K dot "
            "product overflowed fp32 to +inf). The reference rejects this state "
            "rather than emitting nonfinite output."
        )
    if _TWOPASS_MOD is not None:
        _TWOPASS_MOD.raise_if_nonfinite(device)


def _require_cuda(tucker_k: TuckerGroupFactors) -> None:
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


@functools.lru_cache(maxsize=None)
def _launch_dummy_tail(device: torch.device) -> torch.Tensor:
    return torch.empty(1, dtype=torch.float32, device=device)


@functools.lru_cache(maxsize=None)
def _no_residual_args(device: torch.device) -> tuple:
    return (
        torch.empty(1, dtype=torch.uint8, device=device),
        torch.empty(1, dtype=torch.float32, device=device),
        torch.empty(1, dtype=torch.float32, device=device),
        8, 1, False,
    )


def _residual_args(residual: ResidualPayload | None, device: torch.device) -> tuple:
    if residual is not None and residual.bits > 0:
        bits = residual.bits
        return (
            residual.packed.contiguous(), residual.scale.contiguous(), residual.rotation.contiguous(),
            bits, 1 if bits == 8 else 8 // bits, True,
        )
    return _no_residual_args(device)


@dataclass
class _FusedDecodePartials:

    m_partial: torch.Tensor
    l_partial: torch.Tensor
    acc_partial: torch.Tensor
    s_partial: torch.Tensor
    acc_rot_partial: torch.Tensor
    rotation_v: torch.Tensor
    has_residual_v: bool
    n_splits: int
    n_splits_alloc: int
    n_kv: int
    n_rep: int
    n_q: int
    head_dim: int
    block_d: int
    device: torch.device
    absorbed_v: torch.Tensor
    token_rank_v: int
    slot: int
    rv_pad: int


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
    precision: str = "ieee",
) -> _FusedDecodePartials:
    _require_cuda(tucker_k)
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
    absorbed_k = tucker_k.absorbed_core()
    token_factor_v = tucker_v.token_factor.contiguous()
    absorbed_v = tucker_v.absorbed_core()
    query = query.contiguous()
    cos = cos.contiguous()
    sin = sin.contiguous()

    packed_k, scale_k, rotation_k, bits_k, vpb_k, has_residual_k = _residual_args(residual_k, device)
    packed_v, scale_v, rotation_v, bits_v, vpb_v, has_residual_v = _residual_args(residual_v, device)

    has_tail = tail_k is not None and tail_k.shape[1] > 0
    if has_tail:
        T_tail = tail_k.shape[1]
        tail_k_c = tail_k.contiguous()
        tail_v_c = tail_v.contiguous()
    else:
        T_tail = 0
        tail_k_c = torch.empty(1, dtype=torch.float32, device=device)
        tail_v_c = torch.empty(1, dtype=torch.float32, device=device)

    _shape = launch_config.KernelShapeParams(
        token_rank_k=tucker_k.token_rank,
        feature_rank_k=tucker_k.feature_rank,
        token_rank_v=tucker_v.token_rank,
        head_dim=head_dim,
        n_rep=n_rep,
    )
    _cfg = _select_launch_config(_shape, _shared_mem_limit(device)).config

    BLOCK_T_DECODE = _cfg.block_t
    n_blocks_prefill = triton.cdiv(T, BLOCK_T_DECODE)
    n_blocks_total = n_blocks_prefill + triton.cdiv(T_tail, BLOCK_T_DECODE)
    n_splits_alloc = max(1, triton.cdiv(_SPLIT_WAVES * _num_sms(device), n_kv))
    n_splits = _best_split_count(n_blocks_total, n_kv, _CTAS_PER_SM * _num_sms(device), n_splits_alloc)
    blocks_per_split = triton.cdiv(n_blocks_total, n_splits)

    BLOCK_RV_FULL = _cfg.block_rv_full
    rows = n_kv * n_splits_alloc * n_rep
    m_partial = torch.empty(rows, dtype=torch.float32, device=device)
    l_partial = torch.empty(rows, dtype=torch.float32, device=device)
    acc_partial = torch.empty(rows * head_dim, dtype=torch.float32, device=device)
    acc_rot_partial = torch.empty(rows * head_dim if has_residual_v else 1, dtype=torch.float32, device=device)
    s_partial = torch.empty(rows * BLOCK_RV_FULL, dtype=torch.float32, device=device)

    exact = _exact_bf16(precision, token_factor_k, absorbed_k, token_factor_v)
    _fused_decode_kernel[(n_kv, n_splits)](
        query,
        token_factor_k, absorbed_k,
        packed_k, scale_k, rotation_k,
        token_factor_v,
        packed_v, scale_v,
        cos, sin,
        tail_k_c, tail_v_c,
        m_partial, l_partial, acc_partial, acc_rot_partial, s_partial,
        m_partial,
        T, T_tail,
        tucker_k.token_rank, tucker_v.token_rank,
        head_dim, n_kv, n_rep, slot, query_position,
        sm_scale,
        n_splits_alloc, blocks_per_split, n_blocks_prefill, n_blocks_total,
        bits_k=bits_k, vpb_k=vpb_k, HAS_RESIDUAL_K=has_residual_k,
        bits_v=bits_v, vpb_v=vpb_v, HAS_RESIDUAL_V=has_residual_v,
        CAUSAL=causal, PRECISION=precision, BATCHED=False, DESC_WIDTH=_DESC_WIDTH,
        BLOCK_T=BLOCK_T_DECODE, BLOCK_H=_cfg.block_h,
        BLOCK_RK=_cfg.block_rk,
        BLOCK_RV_FULL=BLOCK_RV_FULL,
        BLOCK_D=_cfg.block_d, BLOCK_E=_cfg.block_e, BLOCK_DI=_cfg.block_di_eff,
        EXACT_BF16=exact,
        Q_BF16=exact and query.dtype == torch.bfloat16,
        num_stages=_cfg.num_stages,
    )
    return _FusedDecodePartials(
        m_partial=m_partial, l_partial=l_partial, acc_partial=acc_partial,
        s_partial=s_partial, acc_rot_partial=acc_rot_partial,
        rotation_v=rotation_v, has_residual_v=has_residual_v,
        n_splits=n_splits, n_splits_alloc=n_splits_alloc,
        n_kv=n_kv, n_rep=n_rep, n_q=n_q, head_dim=head_dim,
        block_d=_cfg.block_d, device=device,
        absorbed_v=absorbed_v, token_rank_v=tucker_v.token_rank,
        slot=slot, rv_pad=BLOCK_RV_FULL,
    )


def _fused_decode_qrope_split_partials(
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
    _require_cuda(tucker_k)
    head_dim = tucker_k.head_dim
    if head_dim % 2 != 0:
        raise ValueError(
            "fused_decode_attention_qrope_triton: head_dim must be even for RoPE, "
            f"got {head_dim}"
        )

    n_kv = tucker_k.num_kv_heads
    T = tucker_k.seq_len
    n_q = query.shape[0]
    if n_q != n_kv * n_rep:
        raise ValueError(
            f"fused_decode_attention_qrope_triton: query has {n_q} rows, "
            f"expected n_kv*n_rep={n_kv * n_rep}"
        )
    device = tucker_k.core.device

    token_factor_k = tucker_k.token_factor.contiguous()
    core_k = tucker_k.core.contiguous()
    feature_factor_k = tucker_k.feature_factor.contiguous()
    token_factor_v = tucker_v.token_factor.contiguous()
    absorbed_v = tucker_v.absorbed_core()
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
        tail_k_c = torch.empty(1, dtype=torch.float32, device=device)
        tail_v_c = torch.empty(1, dtype=torch.float32, device=device)

    _shape = launch_config.KernelShapeParams(
        token_rank_k=tucker_k.token_rank,
        feature_rank_k=tucker_k.feature_rank,
        token_rank_v=tucker_v.token_rank,
        head_dim=head_dim,
        n_rep=n_rep,
    )
    _cfg = _select_launch_config(_shape, _shared_mem_limit(device)).config

    BLOCK_RK = min(_cfg.block_rk, 16)
    BLOCK_FK = min(_cfg.block_fk, 16)
    BLOCK_D = _cfg.block_d
    BLOCK_H = 1
    if BLOCK_H != 1:
        raise RuntimeError(
            "fused_decode_attention_qrope_triton: BLOCK_H must remain 1 "
            "because the third grid axis owns one query row per program"
        )
    BLOCK_DI = min(_cfg.block_di_eff, 16)
    BLOCK_T_DECODE = min(_cfg.block_t, 16)
    QROPE_NUM_STAGES = 1

    n_blocks_prefill = triton.cdiv(T, BLOCK_T_DECODE)
    n_blocks_total = n_blocks_prefill + triton.cdiv(T_tail, BLOCK_T_DECODE)
    n_splits_alloc = max(1, triton.cdiv(_SPLIT_WAVES * _num_sms(device), n_kv))
    n_splits = _best_split_count(n_blocks_total, n_kv * n_rep, _CTAS_PER_SM * _num_sms(device), n_splits_alloc)
    blocks_per_split = triton.cdiv(n_blocks_total, n_splits)

    BLOCK_RV_FULL = _cfg.block_rv_full
    m_partial = torch.empty(n_kv * n_splits_alloc * n_rep, dtype=torch.float32, device=device)
    l_partial = torch.empty(n_kv * n_splits_alloc * n_rep, dtype=torch.float32, device=device)
    acc_partial = torch.empty(
        n_kv * n_splits_alloc * n_rep * head_dim, dtype=torch.float32, device=device
    )
    s_partial = torch.empty(
        n_kv * n_splits_alloc * n_rep * BLOCK_RV_FULL, dtype=torch.float32, device=device
    )

    grid = (n_kv, n_splits, n_rep)
    _fused_decode_qrope_kernel[grid](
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
        BLOCK_T=BLOCK_T_DECODE, BLOCK_H=BLOCK_H, BLOCK_HT=BLOCK_T_DECODE,
        BLOCK_RK=BLOCK_RK, BLOCK_FK=BLOCK_FK,
        BLOCK_RV_FULL=BLOCK_RV_FULL,
        BLOCK_D=BLOCK_D, BLOCK_DI=BLOCK_DI,
        num_stages=QROPE_NUM_STAGES,
    )
    return _FusedDecodePartials(
        m_partial=m_partial, l_partial=l_partial, acc_partial=acc_partial,
        s_partial=s_partial, acc_rot_partial=m_partial,
        rotation_v=rotation_v, has_residual_v=False,
        n_splits=n_splits, n_splits_alloc=n_splits_alloc,
        n_kv=n_kv, n_rep=n_rep, n_q=n_q, head_dim=head_dim,
        block_d=BLOCK_D, device=device,
        absorbed_v=absorbed_v, token_rank_v=tucker_v.token_rank,
        slot=slot, rv_pad=BLOCK_RV_FULL,
    )


def _fused_decode_reduce(partials: _FusedDecodePartials) -> torch.Tensor:
    out = torch.empty(
        partials.n_q, partials.head_dim, dtype=torch.float32, device=partials.device
    )
    _fused_decode_reduce_kernel[(partials.n_kv, partials.n_rep)](
        partials.m_partial, partials.l_partial, partials.acc_partial,
        partials.acc_rot_partial, partials.s_partial,
        partials.absorbed_v, partials.rotation_v,
        out, _nonfinite_flag(partials.device), partials.m_partial,
        partials.n_splits, partials.n_splits_alloc, partials.n_rep, partials.head_dim,
        partials.token_rank_v, partials.n_kv, partials.slot,
        HAS_RESIDUAL_V=partials.has_residual_v, BATCHED=False, DESC_WIDTH=_DESC_WIDTH,
        BLOCK_S=_reduce_block_s(partials.n_splits_alloc), BLOCK_D=partials.block_d,
        BLOCK_DC=min(_REDUCE_BLOCK_DC, partials.block_d), BLOCK_DI=min(_BLOCK_DI, partials.block_d),
        BLOCK_RV_FULL=partials.rv_pad, BLOCK_RVC=min(_REDUCE_BLOCK_RVC, partials.rv_pad),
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
    *,
    precision: str = "ieee",
    defer_nonfinite_check: bool = False,
) -> torch.Tensor:
    if not defer_nonfinite_check:
        clear_nonfinite(tucker_k.core.device)
    partials = _fused_decode_split_partials(
        tucker_k, residual_k, tucker_v, residual_v, slot, cos, sin, query,
        query_position, n_rep, tail_k=tail_k, tail_v=tail_v, sm_scale=sm_scale,
        causal=causal, precision=precision,
    )
    out = _fused_decode_reduce(partials)
    if not defer_nonfinite_check:
        raise_if_nonfinite(partials.device)
    return out if out_dtype == torch.float32 else out.to(out_dtype)


def fused_decode_attention_qrope_triton(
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
    *,
    defer_nonfinite_check: bool = False,
) -> torch.Tensor:
    if not defer_nonfinite_check:
        clear_nonfinite(tucker_k.core.device)
    partials = _fused_decode_qrope_split_partials(
        tucker_k, residual_k, tucker_v, residual_v, slot, cos, sin, query,
        query_position, n_rep, tail_k=tail_k, tail_v=tail_v, sm_scale=sm_scale,
        causal=causal,
    )
    out = _fused_decode_reduce(partials)
    if not defer_nonfinite_check:
        raise_if_nonfinite(partials.device)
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
    *,
    use_qrope_transfer: bool = False,
    precision: str = "ieee",
    defer_nonfinite_check: bool = False,
) -> torch.Tensor:
    backend = select_backend(tucker_k.core.device)
    logger.info(
        "fused_decode_attention dispatch: backend=%s device=%s slot=%s n_rep=%s",
        backend, tucker_k.core.device, slot, n_rep,
    )
    _check_precision(precision, backend, use_qrope_transfer)
    if backend == "triton":
        if use_qrope_transfer:
            return fused_decode_attention_qrope_triton(
                tucker_k, residual_k, tucker_v, residual_v, slot, cos, sin, query,
                query_position, n_rep, tail_k=tail_k, tail_v=tail_v, sm_scale=sm_scale,
                causal=causal, out_dtype=out_dtype, defer_nonfinite_check=defer_nonfinite_check,
            )
        tp = _twopass_for(tucker_k.core.device)
        if tp is not None:
            kw = _twopass_dispatch_kwargs(precision, tucker_k, tucker_v)
            return tp.twopass_decode_attention(
                tucker_k, residual_k, tucker_v, residual_v, slot, cos, sin, query,
                query_position, n_rep, tail_k=tail_k, tail_v=tail_v, sm_scale=sm_scale,
                causal=causal, out_dtype=out_dtype, precision=precision,
                rot_mode=kw["rot_mode"], backend=kw["backend"],
                defer_nonfinite_check=defer_nonfinite_check,
            )
        return fused_decode_attention_triton(
            tucker_k, residual_k, tucker_v, residual_v, slot, cos, sin, query,
            query_position, n_rep, tail_k=tail_k, tail_v=tail_v, sm_scale=sm_scale,
            causal=causal, out_dtype=out_dtype, precision=precision,
            defer_nonfinite_check=defer_nonfinite_check,
        )
    if use_qrope_transfer:
        out = fused_decode_attention_qrope_cpu(
            tucker_k, residual_k, tucker_v, residual_v, slot, cos, sin, query,
            query_position, n_rep, tail_k=tail_k, tail_v=tail_v, sm_scale=sm_scale,
            causal=causal,
        )
    else:
        out = fused_decode_attention_cpu(
            tucker_k, residual_k, tucker_v, residual_v, slot, cos, sin, query,
            query_position, n_rep, tail_k=tail_k, tail_v=tail_v, sm_scale=sm_scale, causal=causal,
        )
    return out if out_dtype == torch.float32 else out.to(out_dtype)


def _check_precision(precision: str, backend: str, use_qrope_transfer: bool = False) -> None:
    if precision not in _PRECISIONS:
        raise ValueError(f"precision must be one of {_PRECISIONS}, got {precision!r}")
    if precision != "ieee" and (backend != "triton" or use_qrope_transfer):
        raise ValueError(
            f"precision={precision!r} needs the Triton non-Q-RoPE path; "
            f"got backend={backend}, use_qrope_transfer={use_qrope_transfer}"
        )


@dataclass
class FusedDecodeCall:
    tucker_k: TuckerGroupFactors
    residual_k: ResidualPayload | None
    tucker_v: TuckerGroupFactors
    residual_v: ResidualPayload | None
    slot: int
    cos: torch.Tensor
    sin: torch.Tensor
    query: torch.Tensor
    query_position: int
    tail_k: torch.Tensor | None = None
    tail_v: torch.Tensor | None = None


def _uniform_fields(c: FusedDecodeCall) -> list[tuple[str, object]]:
    tensors = [
        ("query", c.query), ("cos", c.cos), ("sin", c.sin),
        ("token_factor_k", c.tucker_k.token_factor), ("absorbed_k", c.tucker_k.absorbed_core()),
        ("token_factor_v", c.tucker_v.token_factor), ("absorbed_v", c.tucker_v.absorbed_core()),
    ]
    if c.tail_k is not None and c.tail_k.shape[1] > 0:
        tensors += [("tail", c.tail_k), ("tail", c.tail_v)]
    for name, t in tensors:
        if not t.is_contiguous():
            raise ValueError(f"fused batch: {name} must be contiguous")
    for name, residual in (("k", c.residual_k), ("v", c.residual_v)):
        if residual is not None and residual.bits > 0:
            tensors += [
                (f"packed_{name}", residual.packed), (f"scale_{name}", residual.scale),
                (f"rotation_{name}", residual.rotation),
            ]
    return [(name, (t.dtype, t.device)) for name, t in tensors] + [
        ("head_dim", c.tucker_k.head_dim), ("head_dim", c.tucker_v.head_dim), ("head_dim", c.query.shape[-1]),
        ("n_kv", c.tucker_k.num_kv_heads), ("n_kv", c.tucker_v.num_kv_heads),
        ("query_rows", c.query.shape[0]),
    ]


def _check_uniform_calls(calls: list[FusedDecodeCall]) -> None:
    seen: dict[str, object] = {}
    for c in calls:
        for name, value in _uniform_fields(c):
            if seen.setdefault(name, value) != value:
                raise ValueError(f"fused batch: mixed {name}, {seen[name]} and {value}")


def _launch_bucket(
    calls: list[FusedDecodeCall],
    n_rep: int,
    sm_scale: float,
    causal: bool,
    precision: str,
) -> torch.Tensor:
    first = calls[0]
    _require_cuda(first.tucker_k)
    device = first.tucker_k.core.device
    head_dim = first.tucker_k.head_dim
    if head_dim % 2 != 0:
        raise ValueError(f"fused_decode_attention_batched: head_dim must be even for RoPE, got {head_dim}")
    n_kv = first.tucker_k.num_kv_heads
    n_q = n_kv * n_rep
    batch = len(calls)

    max_rank_k = max(c.tucker_k.token_rank for c in calls)
    max_rank_v = max(c.tucker_v.token_rank for c in calls)
    cfg = _select_launch_config(
        launch_config.KernelShapeParams(
            token_rank_k=max_rank_k,
            feature_rank_k=max(c.tucker_k.feature_rank for c in calls),
            token_rank_v=max_rank_v,
            head_dim=head_dim,
            n_rep=n_rep,
        ),
        _shared_mem_limit(device),
    ).config
    block_t = cfg.block_t
    rv_pad = cfg.block_rv_full

    residuals_k = [_residual_args(c.residual_k, device) for c in calls]
    residuals_v = [_residual_args(c.residual_v, device) for c in calls]
    dummy_tail = _launch_dummy_tail(device)
    desc_rows = []
    block_counts = []
    for c, res_k, res_v in zip(calls, residuals_k, residuals_v):
        if c.query.shape[0] != n_q:
            raise ValueError(f"fused batch: query has {c.query.shape[0]} rows, expected {n_q}")
        T = c.tucker_k.seq_len
        has_tail = c.tail_k is not None and c.tail_k.shape[1] > 0
        T_tail = c.tail_k.shape[1] if has_tail else 0
        n_blocks_prefill = triton.cdiv(T, block_t)
        n_blocks_total = n_blocks_prefill + triton.cdiv(T_tail, block_t)
        block_counts.append(n_blocks_total)
        desc_rows.append([
            c.query.data_ptr(),
            c.tucker_k.token_factor.data_ptr(), c.tucker_k.absorbed_core().data_ptr(),
            res_k[0].data_ptr(), res_k[1].data_ptr(), res_k[2].data_ptr(),
            c.tucker_v.token_factor.data_ptr(),
            res_v[0].data_ptr(), res_v[1].data_ptr(),
            c.cos.data_ptr(), c.sin.data_ptr(),
            c.tail_k.data_ptr() if has_tail else dummy_tail.data_ptr(),
            c.tail_v.data_ptr() if has_tail else dummy_tail.data_ptr(),
            T, T_tail, c.tucker_k.token_rank, c.tucker_v.token_rank, c.slot, c.query_position,
            0, n_blocks_prefill, n_blocks_total,
            c.tucker_v.absorbed_core().data_ptr(), res_v[2].data_ptr(),
        ])
    split_cap = max(1, min(
        triton.cdiv(_SPLIT_WAVES * _num_sms(device), n_kv),
        triton.cdiv(_BATCHED_SCRATCH_ROWS, batch * n_kv * n_rep),
    ))
    n_splits = _best_split_count(max(block_counts), n_kv * batch, _CTAS_PER_SM * _num_sms(device), split_cap)
    for row, n_blocks in zip(desc_rows, block_counts):
        row[19] = triton.cdiv(n_blocks, n_splits)
    desc_host = torch.tensor(desc_rows, dtype=torch.int64)
    if (desc_host[:, _DESC_POINTER_COLUMNS] % _DESC_POINTER_ALIGNMENT).any():
        raise ValueError(f"fused batch: every pointer must be {_DESC_POINTER_ALIGNMENT}-byte aligned")
    desc = desc_host.to(device, non_blocking=True)

    rows = batch * n_kv * n_splits * n_rep
    has_residual_k = residuals_k[0][5]
    has_residual_v = residuals_v[0][5]
    m_partial = torch.empty(rows, dtype=torch.float32, device=device)
    l_partial = torch.empty(rows, dtype=torch.float32, device=device)
    acc_partial = torch.empty(rows * head_dim, dtype=torch.float32, device=device)
    acc_rot_partial = torch.empty(rows * head_dim if has_residual_v else 1, dtype=torch.float32, device=device)
    s_partial = torch.empty(rows * rv_pad, dtype=torch.float32, device=device)
    out = torch.empty(batch, n_q, head_dim, dtype=torch.float32, device=device)

    exact = _exact_bf16(
        precision, first.tucker_k.token_factor, first.tucker_k.absorbed_core(), first.tucker_v.token_factor,
    )
    first_tail_k = next((c.tail_k for c in calls if c.tail_k is not None and c.tail_k.shape[1] > 0), dummy_tail)
    _fused_decode_kernel[(n_kv, n_splits, batch)](
        first.query,
        first.tucker_k.token_factor, first.tucker_k.absorbed_core(),
        residuals_k[0][0], residuals_k[0][1], residuals_k[0][2],
        first.tucker_v.token_factor,
        residuals_v[0][0], residuals_v[0][1],
        first.cos, first.sin,
        first_tail_k, first_tail_k,
        m_partial, l_partial, acc_partial, acc_rot_partial, s_partial,
        desc,
        0, 0,
        0, 0,
        head_dim, n_kv, n_rep, 0, 0,
        sm_scale,
        n_splits, 0, 0, 0,
        bits_k=residuals_k[0][3], vpb_k=residuals_k[0][4], HAS_RESIDUAL_K=has_residual_k,
        bits_v=residuals_v[0][3], vpb_v=residuals_v[0][4], HAS_RESIDUAL_V=has_residual_v,
        CAUSAL=causal, PRECISION=precision, BATCHED=True, DESC_WIDTH=_DESC_WIDTH,
        BLOCK_T=block_t, BLOCK_H=cfg.block_h,
        BLOCK_RK=cfg.block_rk,
        BLOCK_RV_FULL=rv_pad,
        BLOCK_D=cfg.block_d, BLOCK_E=cfg.block_e, BLOCK_DI=cfg.block_di_eff,
        EXACT_BF16=exact,
        Q_BF16=exact and first.query.dtype == torch.bfloat16,
        num_stages=cfg.num_stages,
    )
    _fused_decode_reduce_kernel[(n_kv, n_rep, batch)](
        m_partial, l_partial, acc_partial, acc_rot_partial, s_partial,
        first.tucker_v.absorbed_core(), residuals_v[0][2],
        out, _nonfinite_flag(device), desc,
        n_splits, n_splits, n_rep, head_dim,
        0, n_kv, 0,
        HAS_RESIDUAL_V=has_residual_v, BATCHED=True, DESC_WIDTH=_DESC_WIDTH,
        BLOCK_S=_reduce_block_s(n_splits), BLOCK_D=cfg.block_d,
        BLOCK_DC=min(_REDUCE_BLOCK_DC, cfg.block_d), BLOCK_DI=min(_BLOCK_DI, cfg.block_d),
        BLOCK_RV_FULL=rv_pad, BLOCK_RVC=min(_REDUCE_BLOCK_RVC, rv_pad),
    )
    return out


def fused_decode_attention_batched(
    calls: list[FusedDecodeCall],
    n_rep: int,
    sm_scale: float = 1.0,
    causal: bool = True,
    out_dtype: torch.dtype = torch.float32,
    *,
    precision: str = "ieee",
    defer_nonfinite_check: bool = False,
) -> torch.Tensor:
    device = calls[0].tucker_k.core.device
    backend = select_backend(device)
    _check_precision(precision, backend)
    if backend != "triton":
        return torch.stack([
            fused_decode_attention(
                c.tucker_k, c.residual_k, c.tucker_v, c.residual_v, c.slot, c.cos, c.sin, c.query,
                c.query_position, n_rep, tail_k=c.tail_k, tail_v=c.tail_v, sm_scale=sm_scale,
                causal=causal, out_dtype=out_dtype,
            )
            for c in calls
        ])
    tp = _twopass_for(device)
    if tp is not None:
        kw = _twopass_dispatch_kwargs(precision, calls[0].tucker_k, calls[0].tucker_v)
        return tp.twopass_decode_attention_batched(
            calls, n_rep, sm_scale=sm_scale, causal=causal, out_dtype=out_dtype,
            precision=precision, rot_mode=kw["rot_mode"], backend=kw["backend"],
            defer_nonfinite_check=defer_nonfinite_check,
        )
    _check_uniform_calls(calls)
    if not defer_nonfinite_check:
        clear_nonfinite(device)
    buckets: dict[tuple[int, int], list[int]] = {}
    for i, c in enumerate(calls):
        key = (c.residual_k.bits if c.residual_k else 0, c.residual_v.bits if c.residual_v else 0)
        buckets.setdefault(key, []).append(i)
    head_dim = calls[0].tucker_k.head_dim
    if len(buckets) == 1:
        out = _launch_bucket(calls, n_rep, sm_scale, causal, precision).to(out_dtype)
        if not defer_nonfinite_check:
            raise_if_nonfinite(device)
        return out
    out = torch.empty(len(calls), calls[0].query.shape[0], head_dim, dtype=out_dtype, device=device)
    for idx in buckets.values():
        rows = torch.tensor(idx).to(device, non_blocking=True)
        bucket = _launch_bucket([calls[i] for i in idx], n_rep, sm_scale, causal, precision)
        out.index_copy_(0, rows, bucket.to(out_dtype))
    if not defer_nonfinite_check:
        raise_if_nonfinite(device)
    return out


@dataclass
class LayerDecodePlan:
    calls_template: list[FusedDecodeCall]
    n_rep: int
    precision: str
    causal: bool
    out_dtype: torch.dtype
    device: torch.device
    twopass_plan: object | None = None


def prepare_layer_plan(
    calls: list[FusedDecodeCall],
    n_rep: int,
    *,
    precision: str = "ieee",
    causal: bool = True,
    out_dtype: torch.dtype = torch.float32,
) -> LayerDecodePlan:
    device = calls[0].tucker_k.core.device
    backend = select_backend(device)
    tp_plan = None
    tp = _twopass_for(device) if backend == "triton" else None
    if tp is not None:
        kw = _twopass_dispatch_kwargs(precision, calls[0].tucker_k, calls[0].tucker_v)
        tp_plan = tp.prepare_twopass_plan(
            calls,
            n_rep,
            precision=precision,
            rot_mode=kw["rot_mode"],
            backend=kw["backend"],
            causal=causal,
            out_dtype=out_dtype,
        )
    return LayerDecodePlan(
        calls_template=list(calls),
        n_rep=n_rep,
        precision=precision,
        causal=causal,
        out_dtype=out_dtype,
        device=device,
        twopass_plan=tp_plan,
    )


def fused_decode_attention_planned(
    plan: LayerDecodePlan,
    queries: torch.Tensor,
    query_positions: list[int] | int,
    tail_k: torch.Tensor | None = None,
    tail_v: torch.Tensor | None = None,
    *,
    sm_scale: float = 1.0,
    out: torch.Tensor | None = None,
    defer_nonfinite_check: bool = False,
    step_meta: torch.Tensor | None = None,
) -> torch.Tensor:
    if plan.twopass_plan is not None:
        tp = _get_twopass_module()
        if tp is not None:
            return tp.twopass_decode_attention_planned(
                plan.twopass_plan,
                queries,
                query_positions,
                tail_k,
                tail_v,
                sm_scale=sm_scale,
                out=out,
                step_meta=step_meta,
                defer_nonfinite_check=defer_nonfinite_check,
            )
    bsz = len(plan.calls_template)
    if step_meta is not None:
        t_tail = int(step_meta[0])
        pos_list = [int(step_meta[1])] * bsz
    else:
        t_tail = None if tail_k is None else int(tail_k.shape[2])
        pos_list = [int(query_positions)] * bsz if isinstance(query_positions, int) else [int(p) for p in query_positions]
    calls = []
    for i, tmpl in enumerate(plan.calls_template):
        tk_i = None if tail_k is None else tail_k[i, :, :t_tail, :].contiguous()
        tv_i = None if tail_v is None else tail_v[i, :, :t_tail, :].contiguous()
        calls.append(FusedDecodeCall(
            tmpl.tucker_k, tmpl.residual_k, tmpl.tucker_v, tmpl.residual_v,
            tmpl.slot, tmpl.cos, tmpl.sin, queries[i], pos_list[i], tk_i, tv_i,
        ))
    res = fused_decode_attention_batched(
        calls, plan.n_rep, sm_scale=sm_scale, causal=plan.causal, out_dtype=plan.out_dtype,
        precision=plan.precision, defer_nonfinite_check=defer_nonfinite_check,
    )
    if out is not None:
        out.copy_(res)
        return out
    return res
