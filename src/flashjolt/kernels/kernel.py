from __future__ import annotations

import logging
import os
from dataclasses import dataclass

import torch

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


_BLOCK_T = 64
_BLOCK_RANK = 32
_PRECISIONS = ("ieee", "tf32", "bf16")
BACKEND_ENV = "FLASHJOLT_BACKEND"
ROT_MODE_ENV = "FLASHJOLT_ROT_MODE"
_TWOPASS_MOD = None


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
            "this environment -- use reconstruct_dense() for automatic CPU fallback."
        )
    if not torch.cuda.is_available() or not tucker.core.is_cuda:
        raise RuntimeError(
            "reconstruct_dense_triton() requires tucker tensors on a CUDA device "
            f"with CUDA available; got tucker.core.device={tucker.core.device}, "
            f"torch.cuda.is_available()={torch.cuda.is_available()}."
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


def k_residual_precision(precision: str) -> str:
    return "ieee" if precision == "tf32" else precision


def _get_twopass_module():
    global _TWOPASS_MOD
    if _TWOPASS_MOD is None:
        from . import twopass as _tp
        _TWOPASS_MOD = _tp
    return _TWOPASS_MOD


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


def _check_precision(precision: str, backend: str) -> None:
    if precision not in _PRECISIONS:
        raise ValueError(f"precision must be one of {_PRECISIONS}, got {precision!r}")
    if precision != "ieee" and backend != "triton":
        raise ValueError(f"precision={precision!r} requires CUDA; got backend={backend}")


def plan_engine(plan: "LayerDecodePlan") -> str:
    if plan.twopass_plan is not None:
        return _get_twopass_module().plan_engine(plan.twopass_plan)
    return "reference_cpu"


def clear_nonfinite(device: torch.device) -> None:
    if _TWOPASS_MOD is not None:
        _TWOPASS_MOD.clear_nonfinite(device)


def raise_if_nonfinite(device: torch.device) -> None:
    if _TWOPASS_MOD is not None:
        _TWOPASS_MOD.raise_if_nonfinite(device)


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
    if not TRITON_AVAILABLE:
        raise RuntimeError(
            "fused_decode_attention_triton() called but `triton` is not importable in "
            "this environment -- use fused_decode_attention() for automatic CPU fallback."
        )
    if not torch.cuda.is_available() or not tucker_k.core.is_cuda:
        raise RuntimeError(
            "fused_decode_attention_triton() requires tucker tensors on a CUDA "
            f"device with CUDA available; got tucker_k.core.device={tucker_k.core.device}, "
            f"torch.cuda.is_available()={torch.cuda.is_available()}."
        )
    kw = _twopass_dispatch_kwargs(precision, tucker_k, tucker_v)
    return _get_twopass_module().twopass_decode_attention(
        tucker_k, residual_k, tucker_v, residual_v, slot, cos, sin, query,
        query_position, n_rep, tail_k=tail_k, tail_v=tail_v, sm_scale=sm_scale,
        causal=causal, out_dtype=out_dtype, precision=precision,
        rot_mode=kw["rot_mode"], backend=kw["backend"],
        defer_nonfinite_check=defer_nonfinite_check,
    )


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
    precision: str = "ieee",
    defer_nonfinite_check: bool = False,
) -> torch.Tensor:
    backend = select_backend(tucker_k.core.device)
    logger.info(
        "fused_decode_attention dispatch: backend=%s device=%s slot=%s n_rep=%s",
        backend, tucker_k.core.device, slot, n_rep,
    )
    _check_precision(precision, backend)
    if backend == "triton":
        kw = _twopass_dispatch_kwargs(precision, tucker_k, tucker_v)
        return _get_twopass_module().twopass_decode_attention(
            tucker_k, residual_k, tucker_v, residual_v, slot, cos, sin, query,
            query_position, n_rep, tail_k=tail_k, tail_v=tail_v, sm_scale=sm_scale,
            causal=causal, out_dtype=out_dtype, precision=precision,
            rot_mode=kw["rot_mode"], backend=kw["backend"],
            defer_nonfinite_check=defer_nonfinite_check,
        )
    out = fused_decode_attention_cpu(
        tucker_k, residual_k, tucker_v, residual_v, slot, cos, sin, query,
        query_position, n_rep, tail_k=tail_k, tail_v=tail_v, sm_scale=sm_scale, causal=causal,
    )
    return out if out_dtype == torch.float32 else out.to(out_dtype)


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
    kw = _twopass_dispatch_kwargs(precision, calls[0].tucker_k, calls[0].tucker_v)
    return _get_twopass_module().twopass_decode_attention_batched(
        calls, n_rep, sm_scale=sm_scale, causal=causal, out_dtype=out_dtype,
        precision=precision, rot_mode=kw["rot_mode"], backend=kw["backend"],
        defer_nonfinite_check=defer_nonfinite_check,
    )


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
    if backend == "triton":
        kw = _twopass_dispatch_kwargs(precision, calls[0].tucker_k, calls[0].tucker_v)
        tp_plan = _get_twopass_module().prepare_twopass_plan(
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
        return _get_twopass_module().twopass_decode_attention_planned(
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
