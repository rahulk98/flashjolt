from __future__ import annotations

from contextlib import contextmanager

import torch

from ..integration.pre_rope_capture import apply_rope_to_k
from ..residuals._quant import unpack
from .layout import ResidualPayload, TuckerGroupFactors
from .store import tensor_identity


@contextmanager
def _matmul_tf32(enabled: bool):
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = enabled
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


def _as_fp32(tucker: TuckerGroupFactors) -> TuckerGroupFactors:
    if tucker.core.dtype == torch.float32 and tucker.token_factor.dtype == torch.float32 \
            and tucker.feature_factor.dtype == torch.float32:
        return tucker
    return TuckerGroupFactors(tucker.core.float(), tucker.token_factor.float(), tucker.feature_factor.float())


def _pre_rope(tucker: TuckerGroupFactors, residual: ResidualPayload | None, slot: int) -> torch.Tensor:
    n_kv, T, head_dim = tucker.num_kv_heads, tucker.seq_len, tucker.head_dim
    token_rank, feature_rank = tucker.token_rank, tucker.feature_rank
    absorbed = (
        tucker.core[slot].reshape(n_kv * token_rank, feature_rank) @ tucker.feature_factor.T
    ).reshape(n_kv, token_rank, head_dim).permute(1, 0, 2).reshape(token_rank, n_kv * head_dim)
    low = (tucker.token_factor @ absorbed).reshape(T, n_kv, head_dim).permute(1, 0, 2)
    if residual is not None and residual.bits > 0:
        codes = unpack(residual.packed, residual.bits, residual.numel).to(torch.float32)
        scaled = codes.reshape(n_kv, T, head_dim) * residual.scale.unsqueeze(-1)
        low = low + scaled @ residual.rotation
    return low


def _contiguous_as(x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    if x.dtype == dtype and x.is_contiguous():
        return x
    out = torch.empty(x.shape, dtype=dtype, device=x.device)
    return out.copy_(x)


def rebuild_v(
    tucker: TuckerGroupFactors,
    residual: ResidualPayload | None,
    slot: int,
    out_dtype: torch.dtype,
    tf32: bool = False,
) -> torch.Tensor:
    with _matmul_tf32(tf32):
        return _contiguous_as(_pre_rope(_as_fp32(tucker), residual, slot), out_dtype)


def rebuild_k(
    tucker: TuckerGroupFactors,
    residual: ResidualPayload | None,
    slot: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
    out_dtype: torch.dtype,
    tf32: bool = False,
) -> torch.Tensor:
    T = tucker.seq_len
    with _matmul_tf32(tf32):
        pre = _pre_rope(_as_fp32(tucker), residual, slot)
    post = apply_rope_to_k(pre.unsqueeze(0), cos[:T].unsqueeze(0), sin[:T].unsqueeze(0), unsqueeze_dim=1)
    return _contiguous_as(post.squeeze(0), out_dtype)


def rebuild_all(
    handles, cos: torch.Tensor, sin: torch.Tensor, out_dtype: torch.dtype, tf32: bool = False
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    keys = [(tensor_identity(h.tucker_k.core), tensor_identity(h.tucker_v.core)) for h in handles]
    last_use = {key: i for i, pair in enumerate(keys) for key in pair}
    upcast: dict[tuple, TuckerGroupFactors] = {}

    def fp32(t: TuckerGroupFactors, key: tuple) -> TuckerGroupFactors:
        if key not in upcast:
            upcast[key] = _as_fp32(t)
        return upcast[key]

    out = []
    for i, (h, (key_k, key_v)) in enumerate(zip(handles, keys)):
        out.append((
            rebuild_k(fp32(h.tucker_k, key_k), h.residual_k, h.slot, cos, sin, out_dtype, tf32),
            rebuild_v(fp32(h.tucker_v, key_v), h.residual_v, h.slot, out_dtype, tf32),
        ))
        for key in (key_k, key_v):
            if last_use[key] == i:
                upcast.pop(key, None)
    return out
