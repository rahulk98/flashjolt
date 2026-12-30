from __future__ import annotations

import contextvars
import ctypes
import functools
import math
import os
import weakref
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Sequence

import torch

from flashjolt.kernels import sm80 as _sm80
from flashjolt.kernels.kernel import FusedDecodeCall, k_residual_precision
from flashjolt.kernels.layout import ResidualPayload, TuckerGroupFactors
from flashjolt.kernels.triton_unpack import TRITON_AVAILABLE, select_backend

if TRITON_AVAILABLE:
    import triton
    import triton.language as tl
    from flashjolt.kernels.triton_unpack import _decode_lane

_PRECISIONS = ("ieee", "tf32", "bf16")
_ROT_MODES = ("fp16x2", "int8x3", "int8x2", "int8x1", "fp16x1", "bf16x1", "ieee")
_BACKENDS = ("triton", "sm80", "auto")
_NONFINITE_FLAGS: dict[tuple[torch.device, int], torch.Tensor] = {}
_ROT_CACHE: OrderedDict[tuple, tuple] = OrderedDict()
_ROT_CANON: OrderedDict[int, dict] = OrderedDict()
_ROT_CANON_NEXT = 0
_SYM_CACHE: OrderedDict[tuple, tuple] = OrderedDict()
_PLAN_CACHE: dict[int, OrderedDict[tuple, TwoPassLayerPlan]] = {}
_SCRATCH_CACHE: dict[tuple[torch.device, int, str, torch.dtype], torch.Tensor] = {}
_ACTIVE_SCRATCH: contextvars.ContextVar[dict[tuple[torch.device, str, torch.dtype], torch.Tensor] | None] = (
    contextvars.ContextVar("flashjolt_active_scratch", default=None)
)
_ROT_CACHE_MAX = 16
_SYM_CACHE_MAX = 32
_PLAN_CACHE_MAX = 256
_DESC_ALIGN = 16
_K_DESC_WIDTH = 16
_K_DESC_PTR_COLS = list(range(10))
_SM_DESC_WIDTH = 7
_SM_DESC_PTR_COLS = [0, 1, 2]
_VRK_DESC_WIDTH = 4
_VRK_DESC_PTR_COLS = [0]
_VRS_DESC_WIDTH = 6
_VRS_DESC_PTR_COLS = [0, 1]
_EPI_DESC_WIDTH = 7
_EPI_DESC_PTR_COLS = [0, 1]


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


def clear_nonfinite(device: torch.device) -> None:
    flag = _NONFINITE_FLAGS.get(_flag_key(device))
    if flag is not None:
        flag.zero_()


def raise_if_nonfinite(device: torch.device) -> None:
    flag = _NONFINITE_FLAGS.get(_flag_key(device))
    if flag is not None and bool(flag):
        flag.zero_()
        raise FloatingPointError(
            "fused decode attention: online-softmax denominator contains NaN/inf, "
            "so attention scores are not finite."
        )


def _require_cuda(tucker_k: TuckerGroupFactors) -> None:
    if not TRITON_AVAILABLE:
        raise RuntimeError("twopass_decode_attention requires triton")
    if not torch.cuda.is_available() or not tucker_k.core.is_cuda:
        raise RuntimeError("twopass_decode_attention requires CUDA tensors")


@functools.lru_cache(maxsize=None)
def _num_sms(device: torch.device) -> int:
    if device.type != "cuda":
        return 4
    return int(torch.cuda.get_device_properties(device).multi_processor_count)


@functools.lru_cache(maxsize=None)
def _dummy_tensor(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return torch.zeros(1, dtype=dtype, device=device)


@contextmanager
def use_scratch_pool(pool: dict[tuple[torch.device, str, torch.dtype], torch.Tensor]):
    token = _ACTIVE_SCRATCH.set(pool)
    try:
        yield pool
    finally:
        _ACTIVE_SCRATCH.reset(token)


def _is_inference_tensor(t: object) -> bool:
    return isinstance(t, torch.Tensor) and t.is_inference()


def _tensor_version(t: torch.Tensor) -> int | None:
    if _is_inference_tensor(t):
        return None
    return int(t._version)


def _align_tail_pair(
    tk: torch.Tensor, tv: torch.Tensor, *, batched: bool
) -> tuple[torch.Tensor, torch.Tensor, int]:
    h_dim = 1 if batched else 0
    sh_k = int(tk.stride(h_dim))
    sh_v = int(tv.stride(h_dim))
    if int(tk.shape[h_dim]) > 1 and sh_k != sh_v:
        tk = tk.contiguous()
        tv = tv.contiguous()
        sh_k = int(tk.stride(h_dim))
    return tk, tv, sh_k


def _scratch(
    device: torch.device,
    name: str,
    numel: int,
    dtype: torch.dtype,
    *,
    retain: list[torch.Tensor] | None = None,
) -> torch.Tensor:
    need = max(1, numel)
    active = _ACTIVE_SCRATCH.get()
    if active is not None:
        key_a = (device, name, dtype)
        buf = active.get(key_a)
        if buf is None or buf.numel() < need:
            buf = torch.empty(need, dtype=dtype, device=device)
            active[key_a] = buf
        if retain is not None:
            retain.append(buf)
        return buf[:need]
    stream_id = int(torch.cuda.current_stream(device).cuda_stream) if device.type == "cuda" else 0
    key = (device, stream_id, name, dtype)
    buf = _SCRATCH_CACHE.get(key)
    if buf is None or buf.numel() < need:
        buf = torch.empty(need, dtype=dtype, device=device)
        _SCRATCH_CACHE[key] = buf
    if retain is not None:
        retain.append(buf)
    return buf[:need]


def _chunk_size(batch: int, max_t: int) -> int:
    return max(1, min(batch, (16 * 8192) // max(1, max_t)))


def _split_cost(n_work: int, splits: int, progs_per_split: int, slots: int) -> int:
    waves = -(-(progs_per_split * splits) // slots)
    return waves * -(-n_work // splits)


def _best_split_count(n_work: int, progs_per_split: int, slots: int, cap: int) -> int:
    hi = max(1, min(n_work, cap))
    return min(range(1, hi + 1), key=lambda s: (_split_cost(n_work, s, progs_per_split, slots), s))


def _get_rot_entry(rotation: torch.Tensor) -> dict:
    global _ROT_CANON_NEXT
    ver = _tensor_version(rotation)
    key = (id(rotation), rotation.data_ptr(), tuple(rotation.shape), ver, rotation.device) if ver is not None else None
    if key is not None:
        cached = _ROT_CACHE.get(key)
        if cached is not None and cached[0]() is rotation:
            _ROT_CACHE.move_to_end(key)
            return cached[1]
    r = rotation.contiguous()
    for cid, existing in list(_ROT_CANON.items()):
        er = existing["r"]
        if er.device == r.device and er.shape == r.shape and torch.equal(er, r):
            _ROT_CANON.move_to_end(cid)
            if key is not None:
                _ROT_CACHE[key] = (weakref.ref(rotation), existing)
                while len(_ROT_CACHE) > _ROT_CACHE_MAX * 16:
                    _ROT_CACHE.popitem(last=False)
            return existing
    max_abs = float(r.abs().max())
    if 0.0 < max_abs <= 128.0:
        rot_scale = 256.0
    elif max_abs > 128.0:
        rot_scale = 2.0 ** math.floor(math.log2(128.0 / max_abs))
    else:
        rot_scale = 1.0
    inv_rot_scale = 1.0 / rot_scale
    rs = r * rot_scale
    fp16_hi = rs.to(torch.float16).contiguous()
    fp16_lo = (rs - fp16_hi.float()).to(torch.float16).contiguous()
    r_eo = torch.cat([r[0::2, :], r[1::2, :]], dim=0).contiguous()
    rs_eo = r_eo * rot_scale
    fp16_eo_hi = rs_eo.to(torch.float16).contiguous()
    fp16_eo_lo = (rs_eo - fp16_eo_hi.float()).to(torch.float16).contiguous()
    entry = {
        "r": r,
        "r_eo": r_eo,
        "max_abs": max_abs,
        "inv_rot_scale": inv_rot_scale,
        "fp16_hi": fp16_hi,
        "fp16_lo": fp16_lo,
        "fp16_eo_hi": fp16_eo_hi,
        "fp16_eo_lo": fp16_eo_lo,
        "fp16_1": r.to(torch.float16).contiguous(),
        "fp16_eo_1": r_eo.to(torch.float16).contiguous(),
        "bf16_1": r.to(torch.bfloat16).contiguous(),
        "bf16_eo_1": r_eo.to(torch.bfloat16).contiguous(),
        "int8": None,
    }
    cid = _ROT_CANON_NEXT
    _ROT_CANON_NEXT += 1
    _ROT_CANON[cid] = entry
    while len(_ROT_CANON) > _ROT_CACHE_MAX:
        _ROT_CANON.popitem(last=False)
    if key is not None:
        _ROT_CACHE[key] = (weakref.ref(rotation), entry)
        while len(_ROT_CACHE) > _ROT_CACHE_MAX * 16:
            _ROT_CACHE.popitem(last=False)
    return entry


def _ensure_int8_rot(entry: dict) -> dict:
    if entry["int8"] is not None:
        return entry["int8"]
    r = entry["r"]
    max_abs = entry["max_abs"]
    s1 = max_abs / 127.0 if max_abs > 0.0 else 1.0
    q1 = torch.round(r / s1).clamp(-127, 127).to(torch.int8).contiguous()
    rem1 = r - q1.float() * s1
    m2 = float(rem1.abs().max())
    s2 = m2 / 127.0 if m2 > 0.0 else 1.0
    q2 = torch.round(rem1 / s2).clamp(-127, 127).to(torch.int8).contiguous()
    rem2 = rem1 - q2.float() * s2
    m3 = float(rem2.abs().max())
    s3 = m3 / 127.0 if m3 > 0.0 else 1.0
    q3 = torch.round(rem2 / s3).clamp(-127, 127).to(torch.int8).contiguous()
    q1_eo = torch.cat([q1[0::2, :], q1[1::2, :]], dim=0).contiguous()
    q2_eo = torch.cat([q2[0::2, :], q2[1::2, :]], dim=0).contiguous()
    q3_eo = torch.cat([q3[0::2, :], q3[1::2, :]], dim=0).contiguous()
    entry["int8"] = {
        "q1": q1, "q2": q2, "q3": q3,
        "q1_eo": q1_eo, "q2_eo": q2_eo, "q3_eo": q3_eo,
        "s1": s1, "s2": s2, "s3": s3,
    }
    return entry["int8"]


def _is_cos_sym(cos: torch.Tensor, sin: torch.Tensor) -> bool:
    if cos.shape[0] == 0:
        return True
    vc = _tensor_version(cos)
    vs = _tensor_version(sin)
    key = (id(cos), id(sin), cos.data_ptr(), sin.data_ptr(), vc, vs) if (vc is not None and vs is not None) else None
    if key is not None:
        cached = _SYM_CACHE.get(key)
        if cached is not None and cached[0]() is cos and cached[1]() is sin:
            _SYM_CACHE.move_to_end(key)
            return cached[2]
    half = cos.shape[-1] // 2
    val = bool(torch.equal(cos[:, :half], cos[:, half:]) and torch.equal(sin[:, :half], sin[:, half:]))
    if key is not None:
        _SYM_CACHE[key] = (weakref.ref(cos), weakref.ref(sin), val)
        while len(_SYM_CACHE) > _SYM_CACHE_MAX:
            _SYM_CACHE.popitem(last=False)
    return val


def _get_sm80():
    return _sm80


def _resolve_backend(backend: str | None) -> str:
    if backend is None:
        backend = os.environ.get("FLASHJOLT_BACKEND", "triton")
    if backend not in _BACKENDS:
        raise ValueError(f"backend must be one of {_BACKENDS}, got {backend!r}")
    return backend


def _perm4_T(t: torch.Tensor) -> torch.Tensor:
    return torch.cat([t[0::4, :], t[1::4, :], t[2::4, :], t[3::4, :]], dim=0).T.contiguous()


def _ensure_sm80_rot(entry: dict, is_int8: bool) -> dict:
    if is_int8:
        i8 = _ensure_int8_rot(entry)
        if "q1_T" not in i8:
            i8["q1_T"] = i8["q1"].T.contiguous()
            i8["q2_T"] = i8["q2"].T.contiguous()
            i8["q3_T"] = i8["q3"].T.contiguous()
            i8["q1_eo_T"] = i8["q1_eo"].T.contiguous()
            i8["q2_eo_T"] = i8["q2_eo"].T.contiguous()
            i8["q3_eo_T"] = i8["q3_eo"].T.contiguous()
            i8["q1_p4_T"] = _perm4_T(i8["q1"])
            i8["q2_p4_T"] = _perm4_T(i8["q2"])
            i8["q3_p4_T"] = _perm4_T(i8["q3"])
        return i8
    if "fp16_hi_T" not in entry:
        entry["fp16_hi_T"] = entry["fp16_hi"].T.contiguous()
        entry["fp16_lo_T"] = entry["fp16_lo"].T.contiguous()
        entry["fp16_eo_hi_T"] = entry["fp16_eo_hi"].T.contiguous()
        entry["fp16_eo_lo_T"] = entry["fp16_eo_lo"].T.contiguous()
        entry["fp16_p4_hi_T"] = _perm4_T(entry["fp16_hi"])
        entry["fp16_p4_lo_T"] = _perm4_T(entry["fp16_lo"])
        entry["fp16_1_T"] = entry["fp16_1"].T.contiguous()
        entry["fp16_eo_1_T"] = entry["fp16_eo_1"].T.contiguous()
        entry["fp16_p4_1_T"] = _perm4_T(entry["fp16_1"])
    return entry


def _sm80_rot_tensors_and_scales(
    rotation: torch.Tensor, bits_k: int, rot_mode: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[float, float, float, float]]:
    entry = _get_rot_entry(rotation)
    suffix = "_eo_T" if bits_k == 4 else ("_p4_T" if bits_k == 2 else "_T")
    if rot_mode in ("int8x3", "int8x2", "int8x1"):
        i8 = _ensure_sm80_rot(entry, True)
        return i8[f"q1{suffix}"], i8[f"q2{suffix}"], i8[f"q3{suffix}"], (i8["s1"], i8["s2"], i8["s3"], 1.0)
    _ensure_sm80_rot(entry, False)
    prefix = "fp16_eo" if bits_k == 4 else ("fp16_p4" if bits_k == 2 else "fp16")
    if rot_mode == "fp16x2":
        r0 = entry[f"{prefix}_hi_T"]
        r1 = entry[f"{prefix}_lo_T"]
        return r0, r1, r0, (1.0, 0.0, 0.0, entry["inv_rot_scale"])
    r0 = entry[f"{prefix}_1_T"]
    return r0, r0, r0, (1.0, 0.0, 0.0, 1.0)


def _rot_tensors_and_scales(rotation: torch.Tensor, bits_k: int, rot_mode: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[float, float, float]]:
    entry = _get_rot_entry(rotation)
    eo = bits_k == 4
    if rot_mode == "fp16x2":
        r0 = entry["fp16_eo_hi"] if eo else entry["fp16_hi"]
        r1 = entry["fp16_eo_lo"] if eo else entry["fp16_lo"]
        return r0, r1, r0, (entry["inv_rot_scale"], 0.0, 0.0)
    if rot_mode == "fp16x1":
        r0 = entry["fp16_eo_1"] if eo else entry["fp16_1"]
        return r0, r0, r0, (1.0, 0.0, 0.0)
    if rot_mode == "bf16x1":
        r0 = entry["bf16_eo_1"] if eo else entry["bf16_1"]
        return r0, r0, r0, (1.0, 0.0, 0.0)
    if rot_mode in ("int8x3", "int8x2", "int8x1"):
        i8 = _ensure_int8_rot(entry)
        q1 = i8["q1_eo"] if eo else i8["q1"]
        q2 = i8["q2_eo"] if eo else i8["q2"]
        q3 = i8["q3_eo"] if eo else i8["q3"]
        return q1, q2, q3, (i8["s1"], i8["s2"], i8["s3"])
    r0 = entry["r_eo"] if eo else entry["r"]
    return r0, r0, r0, (1.0, 0.0, 0.0)


def _resolve_rot_mode(precision: str, rot_mode: str | None, exact_bf16: bool) -> str:
    if rot_mode is None:
        env = os.environ.get("FLASHJOLT_ROT_MODE")
        if env:
            rot_mode = env
    if rot_mode is not None:
        if rot_mode not in _ROT_MODES:
            raise ValueError(f"rot_mode must be one of {_ROT_MODES}, got {rot_mode!r}")
        return rot_mode
    if precision == "bf16":
        return "bf16x1"
    if precision == "tf32":
        return "fp16x2"
    return "fp16x2" if exact_bf16 else "ieee"


def _exact_bf16(precision: str, *factors: torch.Tensor) -> bool:
    return precision == "ieee" and all(t.dtype == torch.bfloat16 for t in factors)


def _check_precision(precision: str, backend: str) -> None:
    if precision not in _PRECISIONS:
        raise ValueError(f"precision must be one of {_PRECISIONS}, got {precision!r}")
    if precision != "ieee" and backend != "triton":
        raise ValueError(f"precision={precision!r} requires triton backend")


def _make_desc(rows: list[list[int]], ptr_cols: list[int], device: torch.device) -> torch.Tensor:
    host = torch.tensor(rows, dtype=torch.int64)
    if ptr_cols and (host[:, ptr_cols] % _DESC_ALIGN).any():
        raise ValueError(f"descriptor pointers must be {_DESC_ALIGN}-byte aligned")
    return host.to(device, non_blocking=True)


if TRITON_AVAILABLE:

    @triton.jit
    def _split3(x):
        hi = x.to(tl.bfloat16)
        rest = x - hi.to(tl.float32)
        mid = rest.to(tl.bfloat16)
        lo = (rest - mid.to(tl.float32)).to(tl.bfloat16)
        return hi, mid, lo

    @triton.jit
    def _dot_split_lhs(a, b):
        hi, mid, lo = _split3(a)
        acc = tl.dot(lo, b)
        acc = tl.dot(mid, b, acc)
        return tl.dot(hi, b, acc)

    @triton.jit
    def _twopass_k_scores_kernel(
        q_ptr, uk_ptr, absorbed_k_ptr, packed_k_ptr, scale_k_ptr,
        rot0_ptr, rot1_ptr, rot2_ptr, cos_ptr, sin_ptr,
        logits_ptr, desc_ptr,
        head_dim, n_kv, max_T,
        sm_scale, s1, s2, s3,
        N_REP: tl.constexpr,
        BITS_K: tl.constexpr, VPB_K: tl.constexpr, HAS_RESIDUAL_K: tl.constexpr,
        CAUSAL: tl.constexpr, PRECISION: tl.constexpr, ROT_MODE: tl.constexpr,
        IS_INT8_ROT: tl.constexpr,
        EXACT_BF16: tl.constexpr, COS_SYM: tl.constexpr,
        BLOCK_T: tl.constexpr, BLOCK_E: tl.constexpr, BLOCK_D: tl.constexpr,
        BLOCK_RK: tl.constexpr, BLOCK_DI: tl.constexpr,
        BLOCK_H_FALLBACK: tl.constexpr,
        DESC_WIDTH: tl.constexpr,
    ):
        pid_h = tl.program_id(0)
        pid_s = tl.program_id(1)
        pid_b = tl.program_id(2)

        desc = desc_ptr + pid_b * DESC_WIDTH
        q_ptr = tl.multiple_of(tl.load(desc + 0).to(q_ptr.dtype), 16)
        uk_ptr = tl.multiple_of(tl.load(desc + 1).to(uk_ptr.dtype), 16)
        absorbed_k_ptr = tl.multiple_of(tl.load(desc + 2).to(absorbed_k_ptr.dtype), 16)
        packed_k_ptr = tl.multiple_of(tl.load(desc + 3).to(packed_k_ptr.dtype), 16)
        scale_k_ptr = tl.multiple_of(tl.load(desc + 4).to(scale_k_ptr.dtype), 16)
        rot0_ptr = tl.multiple_of(tl.load(desc + 5).to(rot0_ptr.dtype), 16)
        rot1_ptr = tl.multiple_of(tl.load(desc + 6).to(rot1_ptr.dtype), 16)
        rot2_ptr = tl.multiple_of(tl.load(desc + 7).to(rot2_ptr.dtype), 16)
        cos_ptr = tl.multiple_of(tl.load(desc + 8).to(cos_ptr.dtype), 16)
        sin_ptr = tl.multiple_of(tl.load(desc + 9).to(sin_ptr.dtype), 16)
        T = tl.load(desc + 10).to(tl.int32)
        token_rank_k = tl.load(desc + 11).to(tl.int32)
        slot = tl.load(desc + 12).to(tl.int32)
        query_position = tl.load(desc + 13).to(tl.int32)
        blocks_per_split = tl.load(desc + 14).to(tl.int32)
        out_seq_idx = tl.load(desc + 15).to(tl.int64)

        n_blocks = (T + BLOCK_T - 1) // BLOCK_T
        b_lo = pid_s * blocks_per_split
        b_hi = tl.minimum(b_lo + blocks_per_split, n_blocks)

        half = head_dim // 2
        e_offsets = tl.arange(0, BLOCK_E)
        e_mask = e_offsets < half
        absorbed_k_base = (slot * n_kv + pid_h) * token_rank_k * head_dim

        for blk in range(b_lo, b_hi):
            t0 = blk * BLOCK_T
            t_offsets = t0 + tl.arange(0, BLOCK_T)
            t_mask = t_offsets < T
            te_mask = t_mask[:, None] & e_mask[None, :]

            k_lo = tl.zeros((BLOCK_T, BLOCK_E), dtype=tl.float32)
            k_hi = tl.zeros((BLOCK_T, BLOCK_E), dtype=tl.float32)

            for r0 in range(0, token_rank_k, BLOCK_RK):
                r_offsets = r0 + tl.arange(0, BLOCK_RK)
                r_mask = r_offsets < token_rank_k
                u_k = tl.load(
                    uk_ptr + t_offsets[:, None] * token_rank_k + r_offsets[None, :],
                    mask=t_mask[:, None] & r_mask[None, :], other=0.0,
                )
                abs_off = absorbed_k_base + r_offsets[:, None] * head_dim + e_offsets[None, :]
                re_mask = r_mask[:, None] & e_mask[None, :]
                abs_lo = tl.load(absorbed_k_ptr + abs_off, mask=re_mask, other=0.0)
                abs_hi = tl.load(absorbed_k_ptr + abs_off + half, mask=re_mask, other=0.0)
                if EXACT_BF16:
                    k_lo = tl.dot(u_k, abs_lo, k_lo)
                    k_hi = tl.dot(u_k, abs_hi, k_hi)
                elif PRECISION == "bf16":
                    k_lo = tl.dot(u_k.to(tl.bfloat16), abs_lo.to(tl.bfloat16), k_lo)
                    k_hi = tl.dot(u_k.to(tl.bfloat16), abs_hi.to(tl.bfloat16), k_hi)
                else:
                    k_lo = tl.dot(u_k.to(tl.float32), abs_lo.to(tl.float32), k_lo, input_precision=PRECISION)
                    k_hi = tl.dot(u_k.to(tl.float32), abs_hi.to(tl.float32), k_hi, input_precision=PRECISION)

            if HAS_RESIDUAL_K:
                scale_k = tl.load(scale_k_ptr + pid_h * T + t_offsets, mask=t_mask, other=0.0).to(tl.float32)
                if BITS_K == 4:
                    if IS_INT8_ROT:
                        res_lo = tl.zeros((BLOCK_T, BLOCK_E), dtype=tl.float32)
                        res_hi = tl.zeros((BLOCK_T, BLOCK_E), dtype=tl.float32)
                        for di0 in tl.static_range(0, BLOCK_E, BLOCK_DI):
                            di = di0 + tl.arange(0, BLOCK_DI)
                            di_mask = di < half
                            lane_mask = t_mask[:, None] & di_mask[None, :]
                            pb = tl.load(
                                packed_k_ptr + (pid_h * T + t_offsets[:, None]) * half + di[None, :],
                                mask=lane_mask, other=0,
                            ).to(tl.int32)
                            ce = tl.where(lane_mask, (pb & 15) - 8, 0).to(tl.int8)
                            co = tl.where(lane_mask, ((pb >> 4) & 15) - 8, 0).to(tl.int8)
                            rm = di_mask[:, None] & e_mask[None, :]
                            off_e = di[:, None] * head_dim + e_offsets[None, :]
                            off_o = (half + di)[:, None] * head_dim + e_offsets[None, :]
                            if ROT_MODE == "int8x3":
                                a = tl.dot(ce, tl.load(rot2_ptr + off_e, mask=rm, other=0), out_dtype=tl.int32)
                                a = tl.dot(co, tl.load(rot2_ptr + off_o, mask=rm, other=0), a, out_dtype=tl.int32)
                                res_lo += a.to(tl.float32) * s3
                                a = tl.dot(ce, tl.load(rot2_ptr + off_e + half, mask=rm, other=0), out_dtype=tl.int32)
                                a = tl.dot(co, tl.load(rot2_ptr + off_o + half, mask=rm, other=0), a, out_dtype=tl.int32)
                                res_hi += a.to(tl.float32) * s3
                            if ROT_MODE == "int8x3" or ROT_MODE == "int8x2":
                                a = tl.dot(ce, tl.load(rot1_ptr + off_e, mask=rm, other=0), out_dtype=tl.int32)
                                a = tl.dot(co, tl.load(rot1_ptr + off_o, mask=rm, other=0), a, out_dtype=tl.int32)
                                res_lo += a.to(tl.float32) * s2
                                a = tl.dot(ce, tl.load(rot1_ptr + off_e + half, mask=rm, other=0), out_dtype=tl.int32)
                                a = tl.dot(co, tl.load(rot1_ptr + off_o + half, mask=rm, other=0), a, out_dtype=tl.int32)
                                res_hi += a.to(tl.float32) * s2
                            a = tl.dot(ce, tl.load(rot0_ptr + off_e, mask=rm, other=0), out_dtype=tl.int32)
                            a = tl.dot(co, tl.load(rot0_ptr + off_o, mask=rm, other=0), a, out_dtype=tl.int32)
                            res_lo += a.to(tl.float32) * s1
                            a = tl.dot(ce, tl.load(rot0_ptr + off_e + half, mask=rm, other=0), out_dtype=tl.int32)
                            a = tl.dot(co, tl.load(rot0_ptr + off_o + half, mask=rm, other=0), a, out_dtype=tl.int32)
                            res_hi += a.to(tl.float32) * s1
                        k_lo += res_lo * scale_k[:, None]
                        k_hi += res_hi * scale_k[:, None]
                    else:
                        res_lo = tl.zeros((BLOCK_T, BLOCK_E), dtype=tl.float32)
                        res_hi = tl.zeros((BLOCK_T, BLOCK_E), dtype=tl.float32)
                        for di0 in tl.static_range(0, BLOCK_E, BLOCK_DI):
                            di = di0 + tl.arange(0, BLOCK_DI)
                            di_mask = di < half
                            lane_mask = t_mask[:, None] & di_mask[None, :]
                            pb = tl.load(
                                packed_k_ptr + (pid_h * T + t_offsets[:, None]) * half + di[None, :],
                                mask=lane_mask, other=0,
                            ).to(tl.int32)
                            ce_i = tl.where(lane_mask, (pb & 15) - 8, 0)
                            co_i = tl.where(lane_mask, ((pb >> 4) & 15) - 8, 0)
                            rm = di_mask[:, None] & e_mask[None, :]
                            off_e = di[:, None] * head_dim + e_offsets[None, :]
                            off_o = (half + di)[:, None] * head_dim + e_offsets[None, :]
                            if ROT_MODE == "fp16x2":
                                ce = ce_i.to(tl.float16)
                                co = co_i.to(tl.float16)
                                t_lo = tl.dot(ce, tl.load(rot1_ptr + off_e, mask=rm, other=0.0))
                                t_lo = tl.dot(co, tl.load(rot1_ptr + off_o, mask=rm, other=0.0), t_lo)
                                t_lo = tl.dot(ce, tl.load(rot0_ptr + off_e, mask=rm, other=0.0), t_lo)
                                t_lo = tl.dot(co, tl.load(rot0_ptr + off_o, mask=rm, other=0.0), t_lo)
                                res_lo += t_lo
                                t_hi = tl.dot(ce, tl.load(rot1_ptr + off_e + half, mask=rm, other=0.0))
                                t_hi = tl.dot(co, tl.load(rot1_ptr + off_o + half, mask=rm, other=0.0), t_hi)
                                t_hi = tl.dot(ce, tl.load(rot0_ptr + off_e + half, mask=rm, other=0.0), t_hi)
                                t_hi = tl.dot(co, tl.load(rot0_ptr + off_o + half, mask=rm, other=0.0), t_hi)
                                res_hi += t_hi
                            elif ROT_MODE == "fp16x1":
                                ce = ce_i.to(tl.float16)
                                co = co_i.to(tl.float16)
                                res_lo = tl.dot(ce, tl.load(rot0_ptr + off_e, mask=rm, other=0.0), res_lo)
                                res_lo = tl.dot(co, tl.load(rot0_ptr + off_o, mask=rm, other=0.0), res_lo)
                                res_hi = tl.dot(ce, tl.load(rot0_ptr + off_e + half, mask=rm, other=0.0), res_hi)
                                res_hi = tl.dot(co, tl.load(rot0_ptr + off_o + half, mask=rm, other=0.0), res_hi)
                            elif ROT_MODE == "bf16x1":
                                ce = ce_i.to(tl.bfloat16)
                                co = co_i.to(tl.bfloat16)
                                res_lo = tl.dot(ce, tl.load(rot0_ptr + off_e, mask=rm, other=0.0), res_lo)
                                res_lo = tl.dot(co, tl.load(rot0_ptr + off_o, mask=rm, other=0.0), res_lo)
                                res_hi = tl.dot(ce, tl.load(rot0_ptr + off_e + half, mask=rm, other=0.0), res_hi)
                                res_hi = tl.dot(co, tl.load(rot0_ptr + off_o + half, mask=rm, other=0.0), res_hi)
                            else:
                                ce = ce_i.to(tl.float32)
                                co = co_i.to(tl.float32)
                                res_lo = tl.dot(ce, tl.load(rot0_ptr + off_e, mask=rm, other=0.0), res_lo, input_precision="ieee")
                                res_lo = tl.dot(co, tl.load(rot0_ptr + off_o, mask=rm, other=0.0), res_lo, input_precision="ieee")
                                res_hi = tl.dot(ce, tl.load(rot0_ptr + off_e + half, mask=rm, other=0.0), res_hi, input_precision="ieee")
                                res_hi = tl.dot(co, tl.load(rot0_ptr + off_o + half, mask=rm, other=0.0), res_hi, input_precision="ieee")
                        s_eff = scale_k * s1
                        k_lo += res_lo * s_eff[:, None]
                        k_hi += res_hi * s_eff[:, None]
                else:
                    if IS_INT8_ROT:
                        res_lo = tl.zeros((BLOCK_T, BLOCK_E), dtype=tl.float32)
                        res_hi = tl.zeros((BLOCK_T, BLOCK_E), dtype=tl.float32)
                        for di0 in tl.static_range(0, BLOCK_D, BLOCK_DI):
                            di = di0 + tl.arange(0, BLOCK_DI)
                            di_mask = di < head_dim
                            lane_mask = t_mask[:, None] & di_mask[None, :]
                            idx_k = (pid_h * T + t_offsets[:, None]) * head_dim + di[None, :]
                            if BITS_K == 8:
                                c_i8 = tl.load(packed_k_ptr + idx_k, mask=lane_mask, other=0)
                            else:
                                c_i8 = _decode_lane(packed_k_ptr, idx_k, lane_mask, BITS_K, VPB_K).to(tl.int8)
                            rm = di_mask[:, None] & e_mask[None, :]
                            off = di[:, None] * head_dim + e_offsets[None, :]
                            if ROT_MODE == "int8x3":
                                res_lo += tl.dot(c_i8, tl.load(rot2_ptr + off, mask=rm, other=0), out_dtype=tl.int32).to(tl.float32) * s3
                                res_hi += tl.dot(c_i8, tl.load(rot2_ptr + off + half, mask=rm, other=0), out_dtype=tl.int32).to(tl.float32) * s3
                            if ROT_MODE == "int8x3" or ROT_MODE == "int8x2":
                                res_lo += tl.dot(c_i8, tl.load(rot1_ptr + off, mask=rm, other=0), out_dtype=tl.int32).to(tl.float32) * s2
                                res_hi += tl.dot(c_i8, tl.load(rot1_ptr + off + half, mask=rm, other=0), out_dtype=tl.int32).to(tl.float32) * s2
                            res_lo += tl.dot(c_i8, tl.load(rot0_ptr + off, mask=rm, other=0), out_dtype=tl.int32).to(tl.float32) * s1
                            res_hi += tl.dot(c_i8, tl.load(rot0_ptr + off + half, mask=rm, other=0), out_dtype=tl.int32).to(tl.float32) * s1
                        k_lo += res_lo * scale_k[:, None]
                        k_hi += res_hi * scale_k[:, None]
                    else:
                        res_lo = tl.zeros((BLOCK_T, BLOCK_E), dtype=tl.float32)
                        res_hi = tl.zeros((BLOCK_T, BLOCK_E), dtype=tl.float32)
                        for di0 in tl.static_range(0, BLOCK_D, BLOCK_DI):
                            di = di0 + tl.arange(0, BLOCK_DI)
                            di_mask = di < head_dim
                            lane_mask = t_mask[:, None] & di_mask[None, :]
                            idx_k = (pid_h * T + t_offsets[:, None]) * head_dim + di[None, :]
                            if BITS_K == 8:
                                c_raw = tl.load(packed_k_ptr + idx_k, mask=lane_mask, other=0)
                            else:
                                c_raw = _decode_lane(packed_k_ptr, idx_k, lane_mask, BITS_K, VPB_K)
                            rm = di_mask[:, None] & e_mask[None, :]
                            off = di[:, None] * head_dim + e_offsets[None, :]
                            if ROT_MODE == "fp16x2":
                                c_f16 = c_raw.to(tl.float16)
                                t_lo = tl.dot(c_f16, tl.load(rot1_ptr + off, mask=rm, other=0.0))
                                t_lo = tl.dot(c_f16, tl.load(rot0_ptr + off, mask=rm, other=0.0), t_lo)
                                res_lo += t_lo
                                t_hi = tl.dot(c_f16, tl.load(rot1_ptr + off + half, mask=rm, other=0.0))
                                t_hi = tl.dot(c_f16, tl.load(rot0_ptr + off + half, mask=rm, other=0.0), t_hi)
                                res_hi += t_hi
                            elif ROT_MODE == "fp16x1":
                                c_f16 = c_raw.to(tl.float16)
                                res_lo = tl.dot(c_f16, tl.load(rot0_ptr + off, mask=rm, other=0.0), res_lo)
                                res_hi = tl.dot(c_f16, tl.load(rot0_ptr + off + half, mask=rm, other=0.0), res_hi)
                            elif ROT_MODE == "bf16x1":
                                c_bf16 = c_raw.to(tl.bfloat16)
                                res_lo = tl.dot(c_bf16, tl.load(rot0_ptr + off, mask=rm, other=0.0), res_lo)
                                res_hi = tl.dot(c_bf16, tl.load(rot0_ptr + off + half, mask=rm, other=0.0), res_hi)
                            else:
                                c_f32 = c_raw.to(tl.float32)
                                res_lo = tl.dot(c_f32, tl.load(rot0_ptr + off, mask=rm, other=0.0), res_lo, input_precision="ieee")
                                res_hi = tl.dot(c_f32, tl.load(rot0_ptr + off + half, mask=rm, other=0.0), res_hi, input_precision="ieee")
                        s_eff = scale_k * s1
                        k_lo += res_lo * s_eff[:, None]
                        k_hi += res_hi * s_eff[:, None]

            rope_off = t_offsets[:, None] * head_dim + e_offsets[None, :]
            cos_lo = tl.load(cos_ptr + rope_off, mask=te_mask, other=0.0).to(tl.float32)
            sin_lo = tl.load(sin_ptr + rope_off, mask=te_mask, other=0.0).to(tl.float32)
            rope_lo = k_lo * cos_lo - k_hi * sin_lo
            if COS_SYM:
                rope_hi = k_hi * cos_lo + k_lo * sin_lo
            else:
                cos_hi = tl.load(cos_ptr + rope_off + half, mask=te_mask, other=0.0).to(tl.float32)
                sin_hi = tl.load(sin_ptr + rope_off + half, mask=te_mask, other=0.0).to(tl.float32)
                rope_hi = k_hi * cos_hi + k_lo * sin_hi

            if CAUSAL:
                valid_t = t_mask & (query_position >= t_offsets)
            else:
                valid_t = t_mask
            if N_REP <= 8:
                for r in tl.static_range(N_REP):
                    q_row = pid_h * N_REP + r
                    q_lo_r = tl.load(q_ptr + q_row * head_dim + e_offsets, mask=e_mask, other=0.0).to(tl.float32)
                    q_hi_r = tl.load(q_ptr + q_row * head_dim + half + e_offsets, mask=e_mask, other=0.0).to(tl.float32)
                    sc = tl.sum(rope_lo * q_lo_r[None, :] + rope_hi * q_hi_r[None, :], axis=1) * sm_scale
                    sc = tl.where(valid_t, sc, float("-inf"))
                    row_idx = (out_seq_idx * n_kv + pid_h) * N_REP + r
                    tl.store(logits_ptr + row_idx * max_T + t_offsets, sc, mask=t_mask)
            else:
                h_offs = tl.arange(0, BLOCK_H_FALLBACK)
                h_mask = h_offs < N_REP
                q_rows = pid_h * N_REP + h_offs
                q_lo = tl.load(q_ptr + q_rows[:, None] * head_dim + e_offsets[None, :], mask=h_mask[:, None] & e_mask[None, :], other=0.0).to(tl.float32)
                q_hi = tl.load(q_ptr + q_rows[:, None] * head_dim + half + e_offsets[None, :], mask=h_mask[:, None] & e_mask[None, :], other=0.0).to(tl.float32)
                sc = (tl.dot(q_lo, tl.trans(rope_lo), input_precision="ieee") + tl.dot(q_hi, tl.trans(rope_hi), input_precision="ieee")) * sm_scale
                sc = tl.where(h_mask[:, None] & valid_t[None, :], sc, float("-inf"))
                row_idx = (out_seq_idx * n_kv + pid_h) * N_REP + h_offs
                tl.store(logits_ptr + row_idx[:, None] * max_T + t_offsets[None, :], sc, mask=h_mask[:, None] & t_mask[None, :])

    @triton.jit
    def _twopass_softmax_tail_kernel(
        q_ptr, tail_k_ptr, tail_v_ptr,
        logits_ptr, l_safe_ptr, out_tail_ptr, nonfinite_ptr, desc_ptr, step_meta_ptr,
        head_dim, n_kv, n_rep, max_T, sm_scale,
        CAUSAL: tl.constexpr, HAS_STEP_META: tl.constexpr,
        BLOCK_S: tl.constexpr, BLOCK_TAIL: tl.constexpr, BLOCK_D: tl.constexpr,
        DESC_WIDTH: tl.constexpr,
    ):
        pid_q = tl.program_id(0)
        pid_b = tl.program_id(1)
        pid_h = pid_q // n_rep
        n_q = n_kv * n_rep

        desc = desc_ptr + pid_b * DESC_WIDTH
        q_ptr = tl.multiple_of(tl.load(desc + 0).to(q_ptr.dtype), 16)
        tail_k_ptr = tl.multiple_of(tl.load(desc + 1).to(tail_k_ptr.dtype), 16)
        tail_v_ptr = tl.multiple_of(tl.load(desc + 2).to(tail_v_ptr.dtype), 16)
        T = tl.load(desc + 3).to(tl.int32)
        T_tail = tl.load(desc + 4).to(tl.int32)
        query_position = tl.load(desc + 5).to(tl.int32)
        tail_stride_h = tl.load(desc + 6).to(tl.int64)
        if HAS_STEP_META:
            T_tail = tl.load(step_meta_ptr + 0).to(tl.int32)
            query_position = tl.load(step_meta_ptr + 1).to(tl.int32)

        row_id = pid_b.to(tl.int64) * n_q + pid_q
        logits_row = logits_ptr + row_id * max_T
        s_offs = tl.arange(0, BLOCK_S)
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < head_dim

        m_vec = tl.full((BLOCK_S,), float("-inf"), dtype=tl.float32)
        for t0 in range(0, T, BLOCK_S):
            t_idx = t0 + s_offs
            t_mask = t_idx < T
            x = tl.load(logits_row + t_idx, mask=t_mask, other=float("-inf"))
            m_vec = tl.maximum(m_vec, x)
        m = tl.max(m_vec, axis=0)

        if T_tail > 0:
            q_vec = tl.load(q_ptr + pid_q * head_dim + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            tt_offs_base = tl.arange(0, BLOCK_TAIL)
            for tt0 in range(0, T_tail, BLOCK_TAIL):
                tt = tt0 + tt_offs_base
                tt_mask = tt < T_tail
                k_t = tl.load(
                    tail_k_ptr + pid_h * tail_stride_h + tt[:, None] * head_dim + d_offs[None, :],
                    mask=tt_mask[:, None] & d_mask[None, :], other=0.0,
                ).to(tl.float32)
                sc_t = tl.sum(k_t * q_vec[None, :], axis=1) * sm_scale
                if CAUSAL:
                    valid_tt = tt_mask & (query_position >= T + tt)
                else:
                    valid_tt = tt_mask
                sc_t = tl.where(valid_tt, sc_t, float("-inf"))
                m = tl.maximum(m, tl.max(sc_t, axis=0))

        m_safe = tl.where((m == float("-inf")) | (m == float("inf")), 0.0, m)

        l_vec = tl.zeros((BLOCK_S,), dtype=tl.float32)
        for t0 in range(0, T, BLOCK_S):
            t_idx = t0 + s_offs
            t_mask = t_idx < T
            x = tl.load(logits_row + t_idx, mask=t_mask, other=float("-inf"))
            p = tl.exp(x - m_safe)
            p = tl.where(t_mask, p, 0.0)
            l_vec += p
            tl.store(logits_row + t_idx, p, mask=t_mask)
        l = tl.sum(l_vec, axis=0)

        out_tail = tl.zeros((BLOCK_D,), dtype=tl.float32)
        if T_tail > 0:
            q_vec = tl.load(q_ptr + pid_q * head_dim + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            tt_offs_base = tl.arange(0, BLOCK_TAIL)
            for tt0 in range(0, T_tail, BLOCK_TAIL):
                tt = tt0 + tt_offs_base
                tt_mask = tt < T_tail
                base_t = pid_h * tail_stride_h + tt[:, None] * head_dim + d_offs[None, :]
                m2d = tt_mask[:, None] & d_mask[None, :]
                k_t = tl.load(tail_k_ptr + base_t, mask=m2d, other=0.0).to(tl.float32)
                v_t = tl.load(tail_v_ptr + base_t, mask=m2d, other=0.0).to(tl.float32)
                sc_t = tl.sum(k_t * q_vec[None, :], axis=1) * sm_scale
                if CAUSAL:
                    valid_tt = tt_mask & (query_position >= T + tt)
                else:
                    valid_tt = tt_mask
                sc_t = tl.where(valid_tt, sc_t, float("-inf"))
                p_t = tl.exp(sc_t - m_safe)
                p_t = tl.where(valid_tt, p_t, 0.0)
                l += tl.sum(p_t, axis=0)
                out_tail += tl.sum(p_t[:, None] * v_t, axis=0)

        is_nf = (l != l) | (tl.abs(l) == float("inf")) | (m != m) | (m == float("inf"))
        nf_mask = (s_offs == 0) & is_nf
        tl.store(nonfinite_ptr + s_offs, tl.full((BLOCK_S,), 1, dtype=tl.int32), mask=nf_mask)

        l_safe = tl.where(l == 0.0, 1.0, l)
        tl.store(l_safe_ptr + row_id, l_safe)
        tl.store(out_tail_ptr + row_id * head_dim + d_offs, out_tail, mask=d_mask)

    @triton.jit
    def _twopass_v_rank_kernel(
        uv_ptr, p_ptr, s_partial_ptr, desc_ptr,
        n_q, max_T, rv_pad, n_splits_v,
        PRECISION: tl.constexpr, EXACT_BF16: tl.constexpr,
        BLOCK_Q: tl.constexpr, BLOCK_RV: tl.constexpr, BLOCK_T: tl.constexpr,
        DESC_WIDTH: tl.constexpr,
    ):
        pid_rv = tl.program_id(0)
        pid_s = tl.program_id(1)
        pid_bz = tl.program_id(2).to(tl.int64)
        n_q_tiles = (n_q + BLOCK_Q - 1) // BLOCK_Q
        pid_b = pid_bz // n_q_tiles
        pid_qt = pid_bz % n_q_tiles

        desc = desc_ptr + pid_b * DESC_WIDTH
        uv_ptr = tl.multiple_of(tl.load(desc + 0).to(uv_ptr.dtype), 16)
        T = tl.load(desc + 1).to(tl.int32)
        token_rank_v = tl.load(desc + 2).to(tl.int32)
        blocks_per_split = tl.load(desc + 3).to(tl.int32)

        rv0 = pid_rv * BLOCK_RV
        if rv0 < token_rank_v:
            rv_offs = rv0 + tl.arange(0, BLOCK_RV)
            rv_mask = rv_offs < token_rank_v
            q_offs = pid_qt * BLOCK_Q + tl.arange(0, BLOCK_Q)
            q_mask = q_offs < n_q

            n_blocks = (T + BLOCK_T - 1) // BLOCK_T
            b_lo = pid_s * blocks_per_split
            b_hi = tl.minimum(b_lo + blocks_per_split, n_blocks)

            acc = tl.zeros((BLOCK_Q, BLOCK_RV), dtype=tl.float32)
            p_base = pid_b * n_q * max_T
            for blk in range(b_lo, b_hi):
                t_offs = blk * BLOCK_T + tl.arange(0, BLOCK_T)
                t_mask = t_offs < T
                p_blk = tl.load(
                    p_ptr + p_base + q_offs[:, None] * max_T + t_offs[None, :],
                    mask=q_mask[:, None] & t_mask[None, :], other=0.0,
                )
                uv_blk = tl.load(
                    uv_ptr + t_offs[:, None] * token_rank_v + rv_offs[None, :],
                    mask=t_mask[:, None] & rv_mask[None, :], other=0.0,
                )
                if EXACT_BF16:
                    acc += _dot_split_lhs(p_blk, uv_blk)
                elif PRECISION == "bf16":
                    acc = tl.dot(p_blk.to(tl.bfloat16), uv_blk.to(tl.bfloat16), acc)
                else:
                    acc = tl.dot(p_blk, uv_blk.to(tl.float32), acc, input_precision=PRECISION)

            s_base = (pid_b * n_splits_v + pid_s) * n_q * rv_pad
            tl.store(
                s_partial_ptr + s_base + q_offs[:, None] * rv_pad + rv_offs[None, :],
                acc, mask=q_mask[:, None] & rv_mask[None, :],
            )

    @triton.jit
    def _twopass_v_res_4h_kernel(
        packed_v_ptr, scale_v_ptr, p_ptr, acc_rot_partial_ptr, desc_ptr,
        head_dim, n_kv, max_T, n_splits_vr,
        BITS_V: tl.constexpr, VPB_V: tl.constexpr,
        BLOCK_T_VR: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_HALF: tl.constexpr,
        DESC_WIDTH: tl.constexpr,
    ):
        pid_h = tl.program_id(0)
        pid_s = tl.program_id(1)
        pid_b = tl.program_id(2)

        desc = desc_ptr + pid_b * DESC_WIDTH
        packed_v_ptr = tl.multiple_of(tl.load(desc + 0).to(packed_v_ptr.dtype), 16)
        scale_v_ptr = tl.multiple_of(tl.load(desc + 1).to(scale_v_ptr.dtype), 16)
        T = tl.load(desc + 2).to(tl.int32)
        blocks_per_split = tl.load(desc + 3).to(tl.int32)
        out_seq_idx = tl.load(desc + 4).to(tl.int64)

        n_blocks = (T + BLOCK_T_VR - 1) // BLOCK_T_VR
        b_lo = pid_s * blocks_per_split
        b_hi = tl.minimum(b_lo + blocks_per_split, n_blocks)
        n_q = n_kv * 4
        q0 = pid_h * 4
        p_seq_base = out_seq_idx * n_q * max_T
        out_base = ((out_seq_idx * n_splits_vr + pid_s) * n_q + q0) * head_dim

        if BITS_V == 4:
            half = head_dim // 2
            e_offs = tl.arange(0, BLOCK_HALF)
            e_mask = e_offs < half
            ae0 = tl.zeros((BLOCK_T_VR, BLOCK_HALF), dtype=tl.float32)
            ae1 = tl.zeros((BLOCK_T_VR, BLOCK_HALF), dtype=tl.float32)
            ae2 = tl.zeros((BLOCK_T_VR, BLOCK_HALF), dtype=tl.float32)
            ae3 = tl.zeros((BLOCK_T_VR, BLOCK_HALF), dtype=tl.float32)
            ao0 = tl.zeros((BLOCK_T_VR, BLOCK_HALF), dtype=tl.float32)
            ao1 = tl.zeros((BLOCK_T_VR, BLOCK_HALF), dtype=tl.float32)
            ao2 = tl.zeros((BLOCK_T_VR, BLOCK_HALF), dtype=tl.float32)
            ao3 = tl.zeros((BLOCK_T_VR, BLOCK_HALF), dtype=tl.float32)
            for blk in range(b_lo, b_hi):
                t_offs = blk * BLOCK_T_VR + tl.arange(0, BLOCK_T_VR)
                t_mask = t_offs < T
                sc_v = tl.load(scale_v_ptr + pid_h * T + t_offs, mask=t_mask, other=0.0).to(tl.float32)
                w0 = tl.load(p_ptr + p_seq_base + (q0 + 0) * max_T + t_offs, mask=t_mask, other=0.0) * sc_v
                w1 = tl.load(p_ptr + p_seq_base + (q0 + 1) * max_T + t_offs, mask=t_mask, other=0.0) * sc_v
                w2 = tl.load(p_ptr + p_seq_base + (q0 + 2) * max_T + t_offs, mask=t_mask, other=0.0) * sc_v
                w3 = tl.load(p_ptr + p_seq_base + (q0 + 3) * max_T + t_offs, mask=t_mask, other=0.0) * sc_v
                lane_mask = t_mask[:, None] & e_mask[None, :]
                pb = tl.load(
                    packed_v_ptr + (pid_h * T + t_offs[:, None]) * half + e_offs[None, :],
                    mask=lane_mask, other=0,
                ).to(tl.int32)
                ce = tl.where(lane_mask, (pb & 15) - 8, 0).to(tl.float32)
                co = tl.where(lane_mask, ((pb >> 4) & 15) - 8, 0).to(tl.float32)
                ae0 += w0[:, None] * ce
                ae1 += w1[:, None] * ce
                ae2 += w2[:, None] * ce
                ae3 += w3[:, None] * ce
                ao0 += w0[:, None] * co
                ao1 += w1[:, None] * co
                ao2 += w2[:, None] * co
                ao3 += w3[:, None] * co
            tl.store(acc_rot_partial_ptr + out_base + 0 * head_dim + e_offs, tl.sum(ae0, axis=0), mask=e_mask)
            tl.store(acc_rot_partial_ptr + out_base + 0 * head_dim + half + e_offs, tl.sum(ao0, axis=0), mask=e_mask)
            tl.store(acc_rot_partial_ptr + out_base + 1 * head_dim + e_offs, tl.sum(ae1, axis=0), mask=e_mask)
            tl.store(acc_rot_partial_ptr + out_base + 1 * head_dim + half + e_offs, tl.sum(ao1, axis=0), mask=e_mask)
            tl.store(acc_rot_partial_ptr + out_base + 2 * head_dim + e_offs, tl.sum(ae2, axis=0), mask=e_mask)
            tl.store(acc_rot_partial_ptr + out_base + 2 * head_dim + half + e_offs, tl.sum(ao2, axis=0), mask=e_mask)
            tl.store(acc_rot_partial_ptr + out_base + 3 * head_dim + e_offs, tl.sum(ae3, axis=0), mask=e_mask)
            tl.store(acc_rot_partial_ptr + out_base + 3 * head_dim + half + e_offs, tl.sum(ao3, axis=0), mask=e_mask)
        else:
            d_offs = tl.arange(0, BLOCK_D)
            d_mask = d_offs < head_dim
            a0 = tl.zeros((BLOCK_T_VR, BLOCK_D), dtype=tl.float32)
            a1 = tl.zeros((BLOCK_T_VR, BLOCK_D), dtype=tl.float32)
            a2 = tl.zeros((BLOCK_T_VR, BLOCK_D), dtype=tl.float32)
            a3 = tl.zeros((BLOCK_T_VR, BLOCK_D), dtype=tl.float32)
            for blk in range(b_lo, b_hi):
                t_offs = blk * BLOCK_T_VR + tl.arange(0, BLOCK_T_VR)
                t_mask = t_offs < T
                sc_v = tl.load(scale_v_ptr + pid_h * T + t_offs, mask=t_mask, other=0.0).to(tl.float32)
                w0 = tl.load(p_ptr + p_seq_base + (q0 + 0) * max_T + t_offs, mask=t_mask, other=0.0) * sc_v
                w1 = tl.load(p_ptr + p_seq_base + (q0 + 1) * max_T + t_offs, mask=t_mask, other=0.0) * sc_v
                w2 = tl.load(p_ptr + p_seq_base + (q0 + 2) * max_T + t_offs, mask=t_mask, other=0.0) * sc_v
                w3 = tl.load(p_ptr + p_seq_base + (q0 + 3) * max_T + t_offs, mask=t_mask, other=0.0) * sc_v
                lane_mask = t_mask[:, None] & d_mask[None, :]
                idx_v = (pid_h * T + t_offs[:, None]) * head_dim + d_offs[None, :]
                if BITS_V == 8:
                    cv = tl.load(packed_v_ptr + idx_v, mask=lane_mask, other=0).to(tl.float32)
                else:
                    cv = _decode_lane(packed_v_ptr, idx_v, lane_mask, BITS_V, VPB_V).to(tl.float32)
                a0 += w0[:, None] * cv
                a1 += w1[:, None] * cv
                a2 += w2[:, None] * cv
                a3 += w3[:, None] * cv
            tl.store(acc_rot_partial_ptr + out_base + 0 * head_dim + d_offs, tl.sum(a0, axis=0), mask=d_mask)
            tl.store(acc_rot_partial_ptr + out_base + 1 * head_dim + d_offs, tl.sum(a1, axis=0), mask=d_mask)
            tl.store(acc_rot_partial_ptr + out_base + 2 * head_dim + d_offs, tl.sum(a2, axis=0), mask=d_mask)
            tl.store(acc_rot_partial_ptr + out_base + 3 * head_dim + d_offs, tl.sum(a3, axis=0), mask=d_mask)

    @triton.jit
    def _twopass_v_res_1h_kernel(
        packed_v_ptr, scale_v_ptr, p_ptr, acc_rot_partial_ptr, desc_ptr,
        head_dim, n_kv, n_rep, max_T, n_splits_vr,
        BITS_V: tl.constexpr, VPB_V: tl.constexpr,
        BLOCK_T_VR: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_HALF: tl.constexpr,
        DESC_WIDTH: tl.constexpr,
    ):
        pid_q = tl.program_id(0)
        pid_s = tl.program_id(1)
        pid_b = tl.program_id(2)
        pid_h = pid_q // n_rep
        n_q = n_kv * n_rep

        desc = desc_ptr + pid_b * DESC_WIDTH
        packed_v_ptr = tl.multiple_of(tl.load(desc + 0).to(packed_v_ptr.dtype), 16)
        scale_v_ptr = tl.multiple_of(tl.load(desc + 1).to(scale_v_ptr.dtype), 16)
        T = tl.load(desc + 2).to(tl.int32)
        blocks_per_split = tl.load(desc + 3).to(tl.int32)
        out_seq_idx = tl.load(desc + 4).to(tl.int64)

        n_blocks = (T + BLOCK_T_VR - 1) // BLOCK_T_VR
        b_lo = pid_s * blocks_per_split
        b_hi = tl.minimum(b_lo + blocks_per_split, n_blocks)
        p_row = (out_seq_idx * n_q + pid_q) * max_T
        out_base = ((out_seq_idx * n_splits_vr + pid_s) * n_q + pid_q) * head_dim

        if BITS_V == 4:
            half = head_dim // 2
            e_offs = tl.arange(0, BLOCK_HALF)
            e_mask = e_offs < half
            ae = tl.zeros((BLOCK_T_VR, BLOCK_HALF), dtype=tl.float32)
            ao = tl.zeros((BLOCK_T_VR, BLOCK_HALF), dtype=tl.float32)
            for blk in range(b_lo, b_hi):
                t_offs = blk * BLOCK_T_VR + tl.arange(0, BLOCK_T_VR)
                t_mask = t_offs < T
                sc_v = tl.load(scale_v_ptr + pid_h * T + t_offs, mask=t_mask, other=0.0).to(tl.float32)
                w = tl.load(p_ptr + p_row + t_offs, mask=t_mask, other=0.0) * sc_v
                lane_mask = t_mask[:, None] & e_mask[None, :]
                pb = tl.load(
                    packed_v_ptr + (pid_h * T + t_offs[:, None]) * half + e_offs[None, :],
                    mask=lane_mask, other=0,
                ).to(tl.int32)
                ce = tl.where(lane_mask, (pb & 15) - 8, 0).to(tl.float32)
                co = tl.where(lane_mask, ((pb >> 4) & 15) - 8, 0).to(tl.float32)
                ae += w[:, None] * ce
                ao += w[:, None] * co
            tl.store(acc_rot_partial_ptr + out_base + e_offs, tl.sum(ae, axis=0), mask=e_mask)
            tl.store(acc_rot_partial_ptr + out_base + half + e_offs, tl.sum(ao, axis=0), mask=e_mask)
        else:
            d_offs = tl.arange(0, BLOCK_D)
            d_mask = d_offs < head_dim
            acc = tl.zeros((BLOCK_T_VR, BLOCK_D), dtype=tl.float32)
            for blk in range(b_lo, b_hi):
                t_offs = blk * BLOCK_T_VR + tl.arange(0, BLOCK_T_VR)
                t_mask = t_offs < T
                sc_v = tl.load(scale_v_ptr + pid_h * T + t_offs, mask=t_mask, other=0.0).to(tl.float32)
                w = tl.load(p_ptr + p_row + t_offs, mask=t_mask, other=0.0) * sc_v
                lane_mask = t_mask[:, None] & d_mask[None, :]
                idx_v = (pid_h * T + t_offs[:, None]) * head_dim + d_offs[None, :]
                if BITS_V == 8:
                    cv = tl.load(packed_v_ptr + idx_v, mask=lane_mask, other=0).to(tl.float32)
                else:
                    cv = _decode_lane(packed_v_ptr, idx_v, lane_mask, BITS_V, VPB_V).to(tl.float32)
                acc += w[:, None] * cv
            tl.store(acc_rot_partial_ptr + out_base + d_offs, tl.sum(acc, axis=0), mask=d_mask)

    @triton.jit
    def _twopass_epilogue_kernel(
        absorbed_v_ptr, rotation_v_ptr,
        out_tail_ptr, l_safe_ptr, s_partial_ptr, acc_rot_partial_ptr,
        out_ptr, desc_ptr,
        head_dim, n_kv, n_rep, rv_pad, n_splits_v, n_splits_vr,
        BLOCK_D: tl.constexpr, BLOCK_DC: tl.constexpr, BLOCK_RVC: tl.constexpr,
        BLOCK_DI: tl.constexpr, BLOCK_S_EPI: tl.constexpr,
        DESC_WIDTH: tl.constexpr,
    ):
        pid_h = tl.program_id(0)
        pid_r = tl.program_id(1)
        pid_b = tl.program_id(2)
        n_q = n_kv * n_rep
        q_idx = pid_h * n_rep + pid_r

        desc = desc_ptr + pid_b * DESC_WIDTH
        absorbed_v_ptr = tl.multiple_of(tl.load(desc + 0).to(absorbed_v_ptr.dtype), 16)
        rotation_v_ptr = tl.multiple_of(tl.load(desc + 1).to(rotation_v_ptr.dtype), 16)
        T = tl.load(desc + 2).to(tl.int32)
        token_rank_v = tl.load(desc + 3).to(tl.int32)
        slot = tl.load(desc + 4).to(tl.int32)
        has_res_v = tl.load(desc + 5).to(tl.int32)
        splits_vr_seq = tl.load(desc + 6).to(tl.int32)

        row_id = pid_b.to(tl.int64) * n_q + q_idx
        l_safe = tl.load(l_safe_ptr + row_id)
        absorbed_base = (slot * n_kv + pid_h) * token_rank_v * head_dim
        s_seq_base = pid_b.to(tl.int64) * n_splits_v * n_q * rv_pad + q_idx * rv_pad
        vr_seq_base = pid_b.to(tl.int64) * n_splits_vr * n_q * head_dim + q_idx * head_dim
        sp_offs = tl.arange(0, BLOCK_S_EPI)

        for d0 in tl.static_range(0, BLOCK_D, BLOCK_DC):
            dc = d0 + tl.arange(0, BLOCK_DC)
            dc_mask = dc < head_dim
            acc = tl.load(out_tail_ptr + row_id * head_dim + dc, mask=dc_mask, other=0.0)
            if T > 0:
                for rv0 in range(0, token_rank_v, BLOCK_RVC):
                    rv = rv0 + tl.arange(0, BLOCK_RVC)
                    rv_mask = rv < token_rank_v
                    s_c = tl.zeros((BLOCK_RVC,), dtype=tl.float32)
                    for sp0 in range(0, n_splits_v, BLOCK_S_EPI):
                        sp = sp0 + sp_offs
                        sp_mask = sp < n_splits_v
                        s_blk = tl.load(
                            s_partial_ptr + s_seq_base + sp[:, None] * (n_q * rv_pad) + rv[None, :],
                            mask=sp_mask[:, None] & rv_mask[None, :], other=0.0,
                        )
                        s_c += tl.sum(s_blk, axis=0)
                    abs_blk = tl.load(
                        absorbed_v_ptr + absorbed_base + rv[:, None] * head_dim + dc[None, :],
                        mask=rv_mask[:, None] & dc_mask[None, :], other=0.0,
                    ).to(tl.float32)
                    acc += tl.sum(s_c[:, None] * abs_blk, axis=0)
                if has_res_v > 0:
                    for di0 in tl.static_range(0, BLOCK_D, BLOCK_DI):
                        di = di0 + tl.arange(0, BLOCK_DI)
                        di_mask = di < head_dim
                        rot_c = tl.zeros((BLOCK_DI,), dtype=tl.float32)
                        for sp0 in range(0, splits_vr_seq, BLOCK_S_EPI):
                            sp = sp0 + sp_offs
                            sp_mask = sp < splits_vr_seq
                            r_blk = tl.load(
                                acc_rot_partial_ptr + vr_seq_base + sp[:, None] * (n_q * head_dim) + di[None, :],
                                mask=sp_mask[:, None] & di_mask[None, :], other=0.0,
                            )
                            rot_c += tl.sum(r_blk, axis=0)
                        rot_blk = tl.load(
                            rotation_v_ptr + di[:, None] * head_dim + dc[None, :],
                            mask=di_mask[:, None] & dc_mask[None, :], other=0.0,
                        ).to(tl.float32)
                        acc += tl.sum(rot_c[:, None] * rot_blk, axis=0)
            tl.store(out_ptr + row_id * head_dim + dc, acc / l_safe, mask=dc_mask)


def _tail_layout_ok(t: torch.Tensor) -> bool:
    return (
        t.ndim == 3
        and (t.shape[-1] <= 1 or t.stride(-1) == 1)
        and (t.shape[-2] <= 1 or t.stride(-2) == t.shape[-1])
    )


def _uniform_fields(c: FusedDecodeCall) -> list[tuple[str, object]]:
    tensors = [
        ("query", c.query), ("cos", c.cos), ("sin", c.sin),
        ("token_factor_k", c.tucker_k.token_factor), ("absorbed_k", c.tucker_k.absorbed_core()),
        ("token_factor_v", c.tucker_v.token_factor), ("absorbed_v", c.tucker_v.absorbed_core()),
    ]
    for name, t in tensors:
        if not t.is_contiguous():
            raise ValueError(f"fused batch: {name} must be contiguous")
    if c.tail_k is not None and c.tail_k.shape[1] > 0:
        for name, t in (("tail", c.tail_k), ("tail", c.tail_v)):
            if not _tail_layout_ok(t):
                raise ValueError(f"fused batch: {name} must be row-major per head")
            tensors.append((name, t))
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


def _sm80_supported_nreps(sm80) -> tuple[int, ...]:
    return tuple(getattr(sm80, "SUPPORTED_N_REPS", (1, 4)))


@functools.lru_cache(maxsize=None)
def _sm80_arch_ok(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    major, _ = torch.cuda.get_device_capability(device)
    return major >= 8


def _can_sm80_k(
    sm80,
    device: torch.device,
    head_dim: int,
    n_rep: int,
    bk: int,
    rot_mode: str,
    exact: bool,
    c0: FusedDecodeCall,
) -> bool:
    if sm80 is None or not _sm80_arch_ok(device):
        return False
    if head_dim != 128 or n_rep not in _sm80_supported_nreps(sm80) or bk not in (0, 2, 4, 8) or not exact:
        return False
    if bk > 0 and rot_mode not in sm80.ROT_MODE_MAP:
        return False
    if c0.query.dtype not in (torch.bfloat16, torch.float32):
        return False
    if c0.cos.dtype not in (torch.bfloat16, torch.float32) or c0.cos.dtype != c0.sin.dtype:
        return False
    if bk > 0 and c0.residual_k.scale.dtype != torch.float32:
        return False
    return sm80.prepare_k(bk, rot_mode, n_rep, device)


def _can_sm80_v(
    sm80,
    device: torch.device,
    head_dim: int,
    n_rep: int,
    bv: int,
    c0: FusedDecodeCall,
) -> bool:
    if sm80 is None or not _sm80_arch_ok(device):
        return False
    if head_dim != 128 or n_rep not in _sm80_supported_nreps(sm80) or bv not in (2, 4, 8):
        return False
    return c0.residual_v.scale.dtype == torch.float32 and sm80.prepare_v_res(bv, n_rep, device)


class _PinnedI64:
    def __init__(self, rows: list[list[int]], ptr_cols: list[int], device: torch.device, slots: int = 4):
        n = len(rows)
        w = len(rows[0])
        pin = device.type == "cuda"
        self.device = device
        self.slots = slots if pin else 1
        self.slot = 0
        self.hosts = [torch.empty((n, w), dtype=torch.int64, pin_memory=pin) for _ in range(self.slots)]
        self.events = [torch.cuda.Event() if pin else None for _ in range(self.slots)]
        self.pending = [False] * self.slots
        self.hosts[0].numpy()[:] = rows
        if ptr_cols and (self.hosts[0][:, ptr_cols] % _DESC_ALIGN).any():
            raise ValueError(f"descriptor pointers must be {_DESC_ALIGN}-byte aligned")
        if pin:
            for s in range(1, self.slots):
                self.hosts[s].copy_(self.hosts[0])
            self.dev = torch.empty((n, w), dtype=torch.int64, device=device)
            self.dev.copy_(self.hosts[0], non_blocking=True)
            if not torch.cuda.is_current_stream_capturing():
                self.events[0].record(torch.cuda.current_stream(device))
                self.pending[0] = True
        else:
            self.dev = self.hosts[0]

    def _wait_slot(self, slot: int) -> None:
        if self.pending[slot]:
            if self.device.type == "cuda" and not torch.cuda.is_current_stream_capturing():
                ev = self.events[slot]
                if ev is not None:
                    ev.synchronize()
            self.pending[slot] = False

    def next_host(self) -> torch.Tensor:
        self.slot = (self.slot + 1) % self.slots
        self._wait_slot(self.slot)
        return self.hosts[self.slot]

    def sync_dev(self) -> torch.Tensor:
        if self.device.type == "cuda":
            self.dev.copy_(self.hosts[self.slot], non_blocking=True)
            if not torch.cuda.is_current_stream_capturing():
                ev = self.events[self.slot]
                if ev is not None:
                    ev.record(torch.cuda.current_stream(self.device))
                    self.pending[self.slot] = True
        return self.dev


class _PinnedBytes:
    def __init__(self, cbuf, device: torch.device, slots: int = 4):
        self.cbuf = cbuf
        self.device = device
        nbytes = ctypes.sizeof(cbuf)
        pin = device.type == "cuda"
        self.slots = slots if pin else 1
        self.slot = 0
        self.hosts = [torch.empty(nbytes, dtype=torch.uint8, pin_memory=pin) for _ in range(self.slots)]
        self.events = [torch.cuda.Event() if pin else None for _ in range(self.slots)]
        self.pending = [False] * self.slots
        self.hosts[0].numpy()[:] = memoryview(cbuf).cast("B")
        if pin:
            self.dev = torch.empty(nbytes, dtype=torch.uint8, device=device)
            self.dev.copy_(self.hosts[0], non_blocking=True)
            if not torch.cuda.is_current_stream_capturing():
                self.events[0].record(torch.cuda.current_stream(device))
                self.pending[0] = True
        else:
            self.dev = self.hosts[0]

    def _wait_slot(self, slot: int) -> None:
        if self.pending[slot]:
            if self.device.type == "cuda" and not torch.cuda.is_current_stream_capturing():
                ev = self.events[slot]
                if ev is not None:
                    ev.synchronize()
            self.pending[slot] = False

    def sync_dev(self) -> torch.Tensor:
        self.slot = (self.slot + 1) % self.slots
        self._wait_slot(self.slot)
        self.hosts[self.slot].numpy()[:] = memoryview(self.cbuf).cast("B")
        if self.device.type == "cuda":
            self.dev.copy_(self.hosts[self.slot], non_blocking=True)
            if not torch.cuda.is_current_stream_capturing():
                ev = self.events[self.slot]
                if ev is not None:
                    ev.record(torch.cuda.current_stream(self.device))
                    self.pending[self.slot] = True
        return self.dev


def _pack_pinned_sm80_k(sm80, rows: list[tuple], device: torch.device) -> _PinnedBytes:
    cbuf = (sm80.KDesc * len(rows))()
    for i, r in enumerate(rows):
        cbuf[i] = sm80.KDesc(*r)
    return _PinnedBytes(cbuf, device)


def _pack_pinned_sm80_v(sm80, rows: list[tuple], device: torch.device) -> _PinnedBytes:
    cbuf = (sm80.VResDesc * len(rows))()
    for i, r in enumerate(rows):
        cbuf[i] = sm80.VResDesc(*r, 0)
    return _PinnedBytes(cbuf, device, slots=1)


@dataclass
class _SM80KLaunch:
    bk: int
    sm80_rm: str
    r0_ptr: int
    r1_ptr: int
    r2_ptr: int
    sc4: tuple[float, float, float, float]
    n_splits_k: int
    b_sz: int
    q_is_bf16: bool
    cos_is_bf16: bool
    local_indices: tuple[int, ...]
    pinned: _PinnedBytes
    last_dyn: tuple | None = None


@dataclass
class _TritonKLaunch:
    bk: int
    scales: tuple[float, float, float]
    n_splits_k: int
    b_sz: int
    block_t: int
    block_rk: int
    block_di: int
    block_h_fb: int
    num_warps: int
    local_indices: tuple[int, ...]
    pinned: _PinnedI64
    proto_tensors: tuple
    last_dyn: tuple | None = None


@dataclass
class _VResLaunch:
    use_sm80: bool
    bv: int
    ns: int
    b_sz: int
    desc_dev: torch.Tensor
    proto_pv: torch.Tensor
    proto_sv: torch.Tensor
    block_t_vr: int
    block_half_vr: int


@dataclass
class _ChunkPlan:
    offset: int
    size: int
    device: torch.device
    head_dim: int
    n_kv: int
    n_rep: int
    n_q: int
    max_T: int
    max_rv: int
    causal: bool
    out_dtype: torch.dtype
    precision: str
    rot_mode: str
    is_int8_rot: bool
    exact: bool
    cos_sym: bool
    block_d: int
    block_d_plain: int
    block_e: int
    sm80: object
    q_dtype: torch.dtype
    proto_q: torch.Tensor
    dummy_tail: torch.Tensor
    sm80_k_launches: list[_SM80KLaunch]
    triton_k_launches: list[_TritonKLaunch]
    sm_pinned: _PinnedI64
    sm_block_s: int
    sm_num_warps: int
    vrk_desc_dev: torch.Tensor | None
    vrk_grid: tuple[int, int, int]
    vrk_proto_uv: torch.Tensor | None
    vrk_block_q: int
    vrk_block_rv: int
    vrk_block_t: int
    rv_pad: int
    n_splits_v: int
    vr_launches: list[_VResLaunch]
    n_splits_vr_max: int
    epi_desc_dev: torch.Tensor
    epi_proto_mv: torch.Tensor
    epi_proto_rotv: torch.Tensor
    keepalive: tuple
    last_sm_dyn: tuple | None = None
    last_tail_dtype: torch.dtype | None = None
    vrk_sm80: bool = False
    vrk_n_rv_tiles: int = 0
    epi_sm80: bool = False
    retained_scratch: list[torch.Tensor] = field(default_factory=list)


@dataclass
class TwoPassLayerPlan:
    batch_size: int
    n_kv: int
    n_rep: int
    n_q: int
    head_dim: int
    device: torch.device
    out_dtype: torch.dtype
    precision: str
    rot_mode: str | None
    backend: str | None
    causal: bool
    chunks: list[_ChunkPlan]
    refs: tuple
    static_sig: tuple


def _static_signature(calls: list[FusedDecodeCall]) -> tuple:
    sig = []
    for c in calls:
        rk = c.residual_k
        rv = c.residual_v
        sig.append((
            c.tucker_k.token_factor.data_ptr(), c.tucker_k.absorbed_core().data_ptr(),
            c.tucker_v.token_factor.data_ptr(), c.tucker_v.absorbed_core().data_ptr(),
            c.cos.data_ptr(), c.sin.data_ptr(), _tensor_version(c.cos), _tensor_version(c.sin),
            c.tucker_k.seq_len, c.tucker_k.token_rank, c.tucker_v.token_rank, c.slot,
            c.query.dtype,
            rk.bits if rk is not None else 0,
            rk.packed.data_ptr() if rk is not None and rk.bits > 0 else 0,
            rk.scale.data_ptr() if rk is not None and rk.bits > 0 else 0,
            rk.rotation.data_ptr() if rk is not None and rk.bits > 0 else 0,
            rv.bits if rv is not None else 0,
            rv.packed.data_ptr() if rv is not None and rv.bits > 0 else 0,
            rv.scale.data_ptr() if rv is not None and rv.bits > 0 else 0,
            rv.rotation.data_ptr() if rv is not None and rv.bits > 0 else 0,
        ))
    return tuple(sig)


def _call_refs(calls: list[FusedDecodeCall]) -> tuple:
    out = []
    for c in calls:
        out.append((
            weakref.ref(c.tucker_k), weakref.ref(c.tucker_v),
            weakref.ref(c.residual_k) if c.residual_k is not None else None,
            weakref.ref(c.residual_v) if c.residual_v is not None else None,
            weakref.ref(c.cos), weakref.ref(c.sin),
        ))
    return tuple(out)


def _refs_match(refs: tuple, calls: list[FusedDecodeCall]) -> bool:
    if len(refs) != len(calls):
        return False
    for (rk_ref, rv_ref, resk_ref, resv_ref, cos_ref, sin_ref), c in zip(refs, calls):
        if rk_ref() is not c.tucker_k or rv_ref() is not c.tucker_v:
            return False
        if (resk_ref() if resk_ref is not None else None) is not c.residual_k:
            return False
        if (resv_ref() if resv_ref is not None else None) is not c.residual_v:
            return False
        if cos_ref() is not c.cos or sin_ref() is not c.sin:
            return False
    return True


def _build_chunk_plan(
    calls: list[FusedDecodeCall],
    offset: int,
    n_rep: int,
    causal: bool,
    out_dtype: torch.dtype,
    precision: str,
    rot_mode_arg: str | None,
    backend_arg: str | None,
) -> _ChunkPlan:
    first = calls[0]
    _require_cuda(first.tucker_k)
    device = first.tucker_k.core.device
    head_dim = first.tucker_k.head_dim
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
    n_kv = first.tucker_k.num_kv_heads
    n_q = n_kv * n_rep
    B_c = len(calls)
    for c in calls:
        if c.query.shape[0] != n_q:
            raise ValueError(f"query has {c.query.shape[0]} rows, expected {n_q}")

    max_T = max(c.tucker_k.seq_len for c in calls)
    n_sms = _num_sms(device)
    req_backend = _resolve_backend(backend_arg)
    sm80 = _get_sm80() if req_backend in ("sm80", "auto") and device.type == "cuda" else None
    exact = _exact_bf16(
        precision, first.tucker_k.token_factor, first.tucker_k.absorbed_core(), first.tucker_v.token_factor,
    )
    rot_mode = _resolve_rot_mode(precision, rot_mode_arg, exact)
    is_int8_rot = rot_mode in ("int8x3", "int8x2", "int8x1")
    half = head_dim // 2
    block_d = max(32 if is_int8_rot else 16, triton.next_power_of_2(head_dim))
    block_d_plain = max(16, triton.next_power_of_2(head_dim))
    block_e = max(16, triton.next_power_of_2(half))

    dummy_f32 = _dummy_tensor(device, torch.float32)
    dummy_u8 = _dummy_tensor(device, torch.uint8)
    dummy_tail = _dummy_tensor(device, first.query.dtype)
    keepalive = []

    cos_sym = all(_is_cos_sym(c.cos, c.sin) for c in calls) if max_T > 0 else True
    sm80_k_launches: list[_SM80KLaunch] = []
    triton_k_launches: list[_TritonKLaunch] = []

    if max_T > 0:
        k_buckets: dict[tuple, list[tuple[int, FusedDecodeCall, tuple | None]]] = {}
        sm80_k_buckets: dict[tuple, list[tuple[int, FusedDecodeCall, tuple | None]]] = {}
        for idx, c in enumerate(calls):
            if c.tucker_k.seq_len == 0:
                continue
            rk = c.residual_k
            bk = rk.bits if rk is not None and rk.bits > 0 else 0
            if _can_sm80_k(sm80, device, head_dim, n_rep, bk, rot_mode, exact, c):
                if bk > 0:
                    r0, r1, r2, sc4 = _sm80_rot_tensors_and_scales(rk.rotation, bk, rot_mode)
                    keepalive.extend((r0, r1, r2))
                    key = (bk, r0.data_ptr(), r1.data_ptr(), r2.data_ptr(), sc4)
                    sm80_k_buckets.setdefault(key, []).append((idx, c, (r0, r1, r2, sc4)))
                else:
                    sm80_k_buckets.setdefault((0, 0, 0, 0, (1.0, 0.0, 0.0, 1.0)), []).append((idx, c, None))
            elif bk > 0:
                r0, r1, r2, scales = _rot_tensors_and_scales(rk.rotation, bk, rot_mode)
                keepalive.extend((r0, r1, r2))
                key = (bk, scales)
                k_buckets.setdefault(key, []).append((idx, c, (r0, r1, r2, scales)))
            else:
                k_buckets.setdefault((0, (1.0, 0.0, 0.0)), []).append((idx, c, None))

        for (bk, r0_ptr, r1_ptr, r2_ptr, sc4), items in sm80_k_buckets.items():
            b_sz = len(items)
            max_t_b = max(triton.cdiv(c.tucker_k.seq_len, 64) for _, c, _ in items)
            k_cap = max(1, triton.cdiv(4 * n_sms, n_kv * b_sz))
            n_splits_k = _best_split_count(max_t_b, n_kv * b_sz, 2 * n_sms, k_cap)
            desc_rows = []
            local_indices = []
            for out_idx, c, _ in items:
                T_i = c.tucker_k.seq_len
                nb = triton.cdiv(T_i, 64)
                bps = triton.cdiv(nb, n_splits_k)
                if bk > 0:
                    pk = c.residual_k.packed.contiguous()
                    sk = c.residual_k.scale.contiguous()
                    keepalive.extend((pk, sk))
                    pk_ptr, sk_ptr = pk.data_ptr(), sk.data_ptr()
                else:
                    pk_ptr, sk_ptr = dummy_u8.data_ptr(), dummy_f32.data_ptr()
                desc_rows.append((
                    c.query.data_ptr(), c.tucker_k.token_factor.data_ptr(), c.tucker_k.absorbed_core().data_ptr(),
                    pk_ptr, sk_ptr, c.cos.data_ptr(), c.sin.data_ptr(),
                    T_i, c.tucker_k.token_rank, c.slot, c.query_position, bps, out_idx,
                ))
                local_indices.append(out_idx)
            pinned = _pack_pinned_sm80_k(sm80, desc_rows, device)
            c0 = items[0][1]
            sm80_rm = rot_mode if rot_mode in sm80.ROT_MODE_MAP else "int8x3"
            init_dyn = tuple((calls[idx].query.data_ptr(), calls[idx].query_position) for idx in local_indices)
            sm80_k_launches.append(_SM80KLaunch(
                bk=bk, sm80_rm=sm80_rm, r0_ptr=r0_ptr, r1_ptr=r1_ptr, r2_ptr=r2_ptr, sc4=sc4,
                n_splits_k=n_splits_k, b_sz=b_sz, q_is_bf16=c0.query.dtype == torch.bfloat16,
                cos_is_bf16=c0.cos.dtype == torch.bfloat16, local_indices=tuple(local_indices),
                pinned=pinned, last_dyn=init_dyn,
            ))

        block_t_k = 64 if head_dim >= 64 else 32
        block_h_fb = triton.next_power_of_2(max(16, n_rep))
        for (bk, scales), items in k_buckets.items():
            b_sz = len(items)
            max_rk = max(c.tucker_k.token_rank for _, c, _ in items)
            block_rk = min(32, max(16, triton.next_power_of_2(max(1, max_rk))))
            if bk == 4:
                block_di = min(64, max(32 if is_int8_rot else 16, triton.next_power_of_2(half)))
            else:
                block_di = min(64, block_d)
            max_t_b = max(triton.cdiv(c.tucker_k.seq_len, block_t_k) for _, c, _ in items)
            k_cap = max(1, triton.cdiv(4 * n_sms, n_kv * b_sz))
            n_splits_k = _best_split_count(max_t_b, n_kv * b_sz, 2 * n_sms, k_cap)
            rows = []
            local_indices = []
            for out_idx, c, rot_pack in items:
                T_i = c.tucker_k.seq_len
                nb = triton.cdiv(T_i, block_t_k)
                bps = triton.cdiv(nb, n_splits_k)
                if bk > 0:
                    pk = c.residual_k.packed.contiguous()
                    if bk == 8:
                        pk = pk.view(torch.int8)
                    sk = c.residual_k.scale.contiguous()
                    keepalive.extend((pk, sk))
                    r0, r1, r2, _ = rot_pack
                else:
                    pk, sk, r0, r1, r2 = dummy_u8, dummy_f32, dummy_f32, dummy_f32, dummy_f32
                rows.append([
                    c.query.data_ptr(), c.tucker_k.token_factor.data_ptr(), c.tucker_k.absorbed_core().data_ptr(),
                    pk.data_ptr(), sk.data_ptr(), r0.data_ptr(), r1.data_ptr(), r2.data_ptr(),
                    c.cos.data_ptr(), c.sin.data_ptr(),
                    T_i, c.tucker_k.token_rank, c.slot, c.query_position, bps, out_idx,
                ])
                local_indices.append(out_idx)
            pinned = _PinnedI64(rows, _K_DESC_PTR_COLS, device)
            c0 = items[0][1]
            if bk > 0:
                pk0 = c0.residual_k.packed.contiguous()
                if bk == 8:
                    pk0 = pk0.view(torch.int8)
                sk0 = c0.residual_k.scale.contiguous()
                r0_0, r1_0, r2_0, _ = items[0][2]
            else:
                pk0, sk0, r0_0, r1_0, r2_0 = dummy_u8, dummy_f32, dummy_f32, dummy_f32, dummy_f32
            proto = (c0.query, c0.tucker_k.token_factor, c0.tucker_k.absorbed_core(), pk0, sk0, r0_0, r1_0, r2_0, c0.cos, c0.sin)
            num_warps_k = 8 if (bk > 0 and block_t_k == 64) else 4
            init_dyn = tuple((calls[idx].query.data_ptr(), calls[idx].query_position) for idx in local_indices)
            triton_k_launches.append(_TritonKLaunch(
                bk=bk, scales=scales, n_splits_k=n_splits_k, b_sz=b_sz,
                block_t=block_t_k, block_rk=block_rk, block_di=block_di, block_h_fb=block_h_fb,
                num_warps=num_warps_k, local_indices=tuple(local_indices), pinned=pinned,
                proto_tensors=proto, last_dyn=init_dyn,
            ))

    sm_rows = []
    sm_dyn = []
    for c in calls:
        has_tail = c.tail_k is not None and c.tail_k.shape[1] > 0
        if has_tail:
            tk, tv, t_sh = _align_tail_pair(c.tail_k, c.tail_v, batched=False)
            keepalive.extend((tk, tv))
            t_tail = tk.shape[1]
        else:
            tk = dummy_tail
            tv = dummy_tail
            t_tail = 0
            t_sh = 0
        sm_rows.append([
            c.query.data_ptr(), tk.data_ptr(), tv.data_ptr(),
            c.tucker_k.seq_len, t_tail, c.query_position, t_sh,
        ])
        sm_dyn.append((c.query.data_ptr(), tk.data_ptr(), tv.data_ptr(), t_tail, c.query_position, t_sh))
    sm_pinned = _PinnedI64(sm_rows, _SM_DESC_PTR_COLS, device)
    sm_block_s = 2048 if max_T >= 2048 else (1024 if max_T >= 512 else 256)
    sm_num_warps = 8 if sm_block_s >= 2048 else 4

    max_rv = max(c.tucker_v.token_rank for c in calls) if max_T > 0 else 0
    vrk_sm80 = (
        sm80 is not None and exact and _sm80_arch_ok(device) and sm80.prepare_v_rank(device)
        and all(c.tucker_v.token_factor.dtype == torch.bfloat16 for c in calls)
    )
    vrk_n_rv_tiles = 0
    if max_T > 0 and max_rv > 0 and vrk_sm80:
        block_q_v, block_rv, block_t_v = 32, 64, 64
        n_q_tiles = triton.cdiv(n_q, 32)
        rv_pad = triton.cdiv(max_rv, 64) * 64
        vrk_n_rv_tiles = triton.cdiv(max_rv, 64)
        max_tb_v = triton.cdiv(max_T, 64)
        progs = vrk_n_rv_tiles * B_c * n_q_tiles
        v_cap = min(64, max(1, triton.cdiv(8 * n_sms, progs)))
        n_splits_v = _best_split_count(max_tb_v, progs, 8 * n_sms, v_cap)
        vrows = []
        for c in calls:
            T_i = c.tucker_v.seq_len
            nb = triton.cdiv(T_i, 64)
            uv = c.tucker_v.token_factor.contiguous()
            keepalive.append(uv)
            vrows.append((uv.data_ptr(), T_i, c.tucker_v.token_rank, triton.cdiv(nb, n_splits_v) if nb > 0 else 0))
        vrk_desc_dev = sm80.pack_vrank_descs(vrows, device)
        keepalive.append(vrk_desc_dev)
        vrk_grid = (vrk_n_rv_tiles, n_splits_v, B_c * n_q_tiles)
        vrk_proto_uv = first.tucker_v.token_factor
    elif max_T > 0 and max_rv > 0:
        vrk_sm80 = False
        block_q_v = 32 if n_q >= 32 else max(16, triton.next_power_of_2(n_q))
        n_q_tiles = triton.cdiv(n_q, block_q_v)
        block_rv = min(64, max(16, triton.next_power_of_2(max_rv)))
        rv_pad = triton.cdiv(max_rv, block_rv) * block_rv
        n_rv_tiles = triton.cdiv(max_rv, block_rv)
        block_t_v = 128 if max_T >= 512 else 64
        max_tb_v = triton.cdiv(max_T, block_t_v)
        v_cap = min(64, max(1, triton.cdiv(4 * n_sms, n_rv_tiles * B_c * n_q_tiles)))
        n_splits_v = _best_split_count(max_tb_v, n_rv_tiles * B_c * n_q_tiles, 2 * n_sms, v_cap)
        vrk_rows = []
        for c in calls:
            T_i = c.tucker_v.seq_len
            nb = triton.cdiv(T_i, block_t_v)
            vrk_rows.append([
                c.tucker_v.token_factor.data_ptr(), T_i, c.tucker_v.token_rank,
                triton.cdiv(nb, n_splits_v) if nb > 0 else 0,
            ])
        vrk_pinned = _PinnedI64(vrk_rows, _VRK_DESC_PTR_COLS, device, slots=1)
        keepalive.append(vrk_pinned)
        vrk_desc_dev = vrk_pinned.dev
        vrk_grid = (n_rv_tiles, n_splits_v, B_c * n_q_tiles)
        vrk_proto_uv = first.tucker_v.token_factor
    else:
        block_q_v, block_rv, block_t_v = 16, 16, 64
        rv_pad, n_splits_v = 16, 1
        vrk_desc_dev, vrk_grid, vrk_proto_uv = None, (0, 0, 0), None

    vr_buckets: dict[int, list[tuple[int, FusedDecodeCall]]] = {}
    if max_T > 0:
        for idx, c in enumerate(calls):
            if c.tucker_v.seq_len > 0 and c.residual_v is not None and c.residual_v.bits > 0:
                vr_buckets.setdefault(c.residual_v.bits, []).append((idx, c))

    splits_vr_per_seq = [0] * B_c
    n_splits_vr_max = 1
    vr_launches: list[_VResLaunch] = []
    if vr_buckets:
        block_t_vr = 8 if n_rep == 4 else 16
        progs_per_split = n_kv if n_rep == 4 else n_q
        bucket_splits: dict[int, int] = {}
        for bv, items in vr_buckets.items():
            max_tb = max(triton.cdiv(c.tucker_v.seq_len, block_t_vr) for _, c in items)
            vr_cap = min(64, max(1, triton.cdiv(4 * n_sms, progs_per_split * len(items))))
            ns = _best_split_count(max_tb, progs_per_split * len(items), 4 * n_sms, vr_cap)
            bucket_splits[bv] = ns
            n_splits_vr_max = max(n_splits_vr_max, ns)
        block_half_vr = max(4, triton.next_power_of_2(half))
        for bv, items in vr_buckets.items():
            c0 = items[0][1]
            if _can_sm80_v(sm80, device, head_dim, n_rep, bv, c0):
                ns = n_splits_vr_max
                vrows = []
                for out_idx, c in items:
                    splits_vr_per_seq[out_idx] = ns
                    T_i = c.tucker_v.seq_len
                    pv = c.residual_v.packed.contiguous()
                    sv = c.residual_v.scale.contiguous()
                    keepalive.extend((pv, sv))
                    vrows.append((pv.data_ptr(), sv.data_ptr(), T_i, triton.cdiv(T_i, ns), out_idx))
                vr_pinned = _pack_pinned_sm80_v(sm80, vrows, device)
                keepalive.append(vr_pinned)
                desc_vr = vr_pinned.dev
                vr_launches.append(_VResLaunch(
                    use_sm80=True, bv=bv, ns=ns, b_sz=len(items), desc_dev=desc_vr,
                    proto_pv=dummy_u8, proto_sv=dummy_f32, block_t_vr=block_t_vr, block_half_vr=block_half_vr,
                ))
            else:
                ns = bucket_splits[bv]
                rows = []
                for out_idx, c in items:
                    splits_vr_per_seq[out_idx] = ns
                    T_i = c.tucker_v.seq_len
                    nb = triton.cdiv(T_i, block_t_vr)
                    pv = c.residual_v.packed.contiguous()
                    if bv == 8:
                        pv = pv.view(torch.int8)
                    sv = c.residual_v.scale.contiguous()
                    keepalive.extend((pv, sv))
                    rows.append([pv.data_ptr(), sv.data_ptr(), T_i, triton.cdiv(nb, ns), out_idx, 0])
                vr_pinned = _PinnedI64(rows, _VRS_DESC_PTR_COLS, device, slots=1)
                keepalive.append(vr_pinned)
                desc_vr = vr_pinned.dev
                pv0 = c0.residual_v.packed.contiguous()
                if bv == 8:
                    pv0 = pv0.view(torch.int8)
                sv0 = c0.residual_v.scale.contiguous()
                vr_launches.append(_VResLaunch(
                    use_sm80=False, bv=bv, ns=ns, b_sz=len(items), desc_dev=desc_vr,
                    proto_pv=pv0, proto_sv=sv0, block_t_vr=block_t_vr, block_half_vr=block_half_vr,
                ))

    epi_rows = []
    first_rot_v = dummy_f32
    epi_sm80 = (
        sm80 is not None and _sm80_arch_ok(device) and sm80.prepare_epilogue(device) and head_dim == 128
        and all(c.tucker_v.absorbed_core().dtype == torch.bfloat16 for c in calls)
        and out_dtype in (torch.float32, torch.bfloat16)
    )
    for idx, c in enumerate(calls):
        has_rv = c.tucker_v.seq_len > 0 and c.residual_v is not None and c.residual_v.bits > 0
        if has_rv:
            entry_v = _get_rot_entry(c.residual_v.rotation)
            rot_v = entry_v["r_eo"] if c.residual_v.bits == 4 else entry_v["r"]
            if rot_v.dtype != torch.float32 or not rot_v.is_contiguous():
                epi_sm80 = False
            keepalive.append(rot_v)
            if first_rot_v is dummy_f32:
                first_rot_v = rot_v
        else:
            rot_v = dummy_f32
        epi_rows.append([
            c.tucker_v.absorbed_core().data_ptr(), rot_v.data_ptr(),
            c.tucker_v.seq_len, c.tucker_v.token_rank, c.slot,
            1 if has_rv else 0, splits_vr_per_seq[idx],
        ])
    epi_pinned = _PinnedI64(epi_rows, _EPI_DESC_PTR_COLS, device, slots=1)
    keepalive.append(epi_pinned)
    epi_desc_dev = epi_pinned.dev

    return _ChunkPlan(
        offset=offset, size=B_c, device=device, head_dim=head_dim, n_kv=n_kv, n_rep=n_rep, n_q=n_q,
        max_T=max_T, max_rv=max_rv, causal=causal, out_dtype=out_dtype, precision=precision,
        rot_mode=rot_mode, is_int8_rot=is_int8_rot, exact=exact, cos_sym=cos_sym,
        block_d=block_d, block_d_plain=block_d_plain, block_e=block_e, sm80=sm80,
        q_dtype=first.query.dtype, proto_q=first.query, dummy_tail=dummy_tail,
        sm80_k_launches=sm80_k_launches, triton_k_launches=triton_k_launches,
        sm_pinned=sm_pinned, sm_block_s=sm_block_s, sm_num_warps=sm_num_warps,
        vrk_desc_dev=vrk_desc_dev, vrk_grid=vrk_grid, vrk_proto_uv=vrk_proto_uv,
        vrk_block_q=block_q_v, vrk_block_rv=block_rv, vrk_block_t=block_t_v,
        rv_pad=rv_pad, n_splits_v=n_splits_v, vr_launches=vr_launches,
        n_splits_vr_max=n_splits_vr_max, epi_desc_dev=epi_desc_dev,
        epi_proto_mv=first.tucker_v.absorbed_core(), epi_proto_rotv=first_rot_v,
        keepalive=tuple(keepalive), last_sm_dyn=tuple(sm_dyn),
        vrk_sm80=vrk_sm80, vrk_n_rv_tiles=vrk_n_rv_tiles, epi_sm80=epi_sm80,
    )


def _execute_chunk_plan(
    cp: _ChunkPlan,
    q_ptrs: list[int],
    q_positions: list[int],
    tk_ptrs: list[int],
    tv_ptrs: list[int],
    t_tails: list[int],
    t_strides_h: list[int],
    tail_proto_k: torch.Tensor,
    tail_proto_v: torch.Tensor,
    sm_scale: float,
    out_slice: torch.Tensor,
    step_meta: torch.Tensor | None = None,
) -> None:
    if cp.max_T == 0 and step_meta is None and max(t_tails) == 0:
        out_slice.zero_()
        return

    device = cp.device
    B_c = cp.size
    n_q = cp.n_q
    head_dim = cp.head_dim
    retain = cp.retained_scratch if (device.type == "cuda" and torch.cuda.is_current_stream_capturing()) else None
    logits = _scratch(device, "logits", B_c * n_q * max(1, cp.max_T), torch.float32, retain=retain)
    l_safe_buf = _scratch(device, "l_safe", B_c * n_q, torch.float32, retain=retain)
    out_tail_buf = _scratch(device, "out_tail", B_c * n_q * head_dim, torch.float32, retain=retain)
    dummy_f32 = _dummy_tensor(device, torch.float32)

    if cp.max_T > 0:
        for kl in cp.sm80_k_launches:
            dyn = tuple((q_ptrs[i], q_positions[i]) for i in kl.local_indices)
            if dyn != kl.last_dyn:
                cbuf = kl.pinned.cbuf
                for j, (qp, qpos) in enumerate(dyn):
                    cbuf[j].q_ptr = qp
                    cbuf[j].query_position = qpos
                kl.pinned.sync_dev()
                kl.last_dyn = dyn
            cp.sm80.launch_k_scores(
                kl.bk, kl.sm80_rm, cp.n_rep, cp.causal, cp.cos_sym,
                kl.pinned.dev, kl.r0_ptr, kl.r1_ptr, kl.r2_ptr, logits,
                cp.n_kv, kl.n_splits_k, kl.b_sz, cp.max_T,
                sm_scale, kl.sc4[0], kl.sc4[1], kl.sc4[2], kl.sc4[3],
                kl.q_is_bf16, kl.cos_is_bf16,
            )

        for kl in cp.triton_k_launches:
            dyn = tuple((q_ptrs[i], q_positions[i]) for i in kl.local_indices)
            if dyn != kl.last_dyn:
                arr = kl.pinned.next_host().numpy()
                for j, (qp, qpos) in enumerate(dyn):
                    arr[j, 0] = qp
                    arr[j, 13] = qpos
                kl.pinned.sync_dev()
                kl.last_dyn = dyn
            pq, puk, pmk, ppk, psk, pr0, pr1, pr2, pcos, psin = kl.proto_tensors
            _twopass_k_scores_kernel[(cp.n_kv, kl.n_splits_k, kl.b_sz)](
                pq, puk, pmk, ppk, psk, pr0, pr1, pr2, pcos, psin,
                logits, kl.pinned.dev,
                head_dim, cp.n_kv, cp.max_T,
                sm_scale, kl.scales[0], kl.scales[1], kl.scales[2],
                N_REP=cp.n_rep,
                BITS_K=kl.bk if kl.bk > 0 else 8, VPB_K=1 if kl.bk in (0, 8) else 8 // kl.bk,
                HAS_RESIDUAL_K=kl.bk > 0,
                CAUSAL=cp.causal, PRECISION=cp.precision, ROT_MODE=cp.rot_mode,
                IS_INT8_ROT=cp.is_int8_rot, EXACT_BF16=cp.exact, COS_SYM=cp.cos_sym,
                BLOCK_T=kl.block_t, BLOCK_E=cp.block_e, BLOCK_D=cp.block_d,
                BLOCK_RK=kl.block_rk, BLOCK_DI=kl.block_di, BLOCK_H_FALLBACK=kl.block_h_fb,
                DESC_WIDTH=_K_DESC_WIDTH,
                num_warps=kl.num_warps, num_stages=2,
            )

    sm_dyn = tuple(zip(q_ptrs, tk_ptrs, tv_ptrs, t_tails, q_positions, t_strides_h))
    if sm_dyn != cp.last_sm_dyn:
        arr = cp.sm_pinned.next_host().numpy()
        for i, (qp, tkp, tvp, tt, qpos, tsh) in enumerate(sm_dyn):
            arr[i, 0] = qp
            arr[i, 1] = tkp
            arr[i, 2] = tvp
            arr[i, 4] = tt
            arr[i, 5] = qpos
            arr[i, 6] = tsh
        cp.sm_pinned.sync_dev()
        cp.last_sm_dyn = sm_dyn

    step_meta_arg = _dummy_tensor(device, torch.int32) if step_meta is None else step_meta
    use_sm_cuda = (
        cp.sm80 is not None and cp.sm80.prepare_softmax(device) and head_dim == 128
        and cp.q_dtype in (torch.bfloat16, torch.float32) and tail_proto_k.dtype == cp.q_dtype
        and tail_proto_v.dtype == cp.q_dtype and _sm80_arch_ok(device)
        and (step_meta is None or step_meta.dtype == torch.int32)
    )
    if use_sm_cuda:
        cp.sm80.launch_softmax(
            cp.sm_pinned.dev, step_meta, logits, l_safe_buf, out_tail_buf, _nonfinite_flag(device),
            cp.n_kv, cp.n_rep, max(1, cp.max_T), sm_scale, cp.causal, cp.q_dtype == torch.bfloat16, B_c,
        )
    else:
        _twopass_softmax_tail_kernel[(n_q, B_c)](
            cp.proto_q, tail_proto_k, tail_proto_v,
            logits, l_safe_buf, out_tail_buf, _nonfinite_flag(device), cp.sm_pinned.dev, step_meta_arg,
            head_dim, cp.n_kv, cp.n_rep, max(1, cp.max_T), sm_scale,
            CAUSAL=cp.causal, HAS_STEP_META=step_meta is not None,
            BLOCK_S=cp.sm_block_s, BLOCK_TAIL=32, BLOCK_D=cp.block_d_plain,
            DESC_WIDTH=_SM_DESC_WIDTH,
            num_warps=cp.sm_num_warps,
        )

    if cp.vrk_desc_dev is not None:
        s_partial = _scratch(device, "s_partial", B_c * cp.n_splits_v * n_q * cp.rv_pad, torch.float32, retain=retain)
    if cp.vrk_desc_dev is not None and cp.vrk_sm80:
        cp.sm80.launch_v_rank(
            cp.vrk_desc_dev, logits, s_partial, n_q, max(1, cp.max_T), cp.rv_pad,
            cp.vrk_n_rv_tiles, cp.n_splits_v, B_c,
        )
    elif cp.vrk_desc_dev is not None:
        _twopass_v_rank_kernel[cp.vrk_grid](
            cp.vrk_proto_uv, logits, s_partial, cp.vrk_desc_dev,
            n_q, cp.max_T, cp.rv_pad, cp.n_splits_v,
            PRECISION=cp.precision, EXACT_BF16=cp.exact,
            BLOCK_Q=cp.vrk_block_q, BLOCK_RV=cp.vrk_block_rv, BLOCK_T=cp.vrk_block_t,
            DESC_WIDTH=_VRK_DESC_WIDTH,
            num_warps=4, num_stages=2,
        )
    else:
        s_partial = dummy_f32

    if cp.vr_launches:
        acc_rot_partial = _scratch(
            device, "acc_rot_partial", B_c * cp.n_splits_vr_max * n_q * head_dim, torch.float32, retain=retain,
        )
        for vl in cp.vr_launches:
            if vl.use_sm80:
                cp.sm80.launch_v_res(
                    vl.bv, cp.n_rep, vl.desc_dev, logits, acc_rot_partial,
                    cp.n_kv, vl.ns, vl.b_sz, cp.max_T,
                )
            elif cp.n_rep == 4:
                _twopass_v_res_4h_kernel[(cp.n_kv, vl.ns, vl.b_sz)](
                    vl.proto_pv, vl.proto_sv, logits, acc_rot_partial, vl.desc_dev,
                    head_dim, cp.n_kv, cp.max_T, cp.n_splits_vr_max,
                    BITS_V=vl.bv, VPB_V=1 if vl.bv == 8 else 8 // vl.bv,
                    BLOCK_T_VR=vl.block_t_vr, BLOCK_D=cp.block_d_plain, BLOCK_HALF=vl.block_half_vr,
                    DESC_WIDTH=_VRS_DESC_WIDTH,
                    num_warps=4,
                )
            else:
                _twopass_v_res_1h_kernel[(n_q, vl.ns, vl.b_sz)](
                    vl.proto_pv, vl.proto_sv, logits, acc_rot_partial, vl.desc_dev,
                    head_dim, cp.n_kv, cp.n_rep, cp.max_T, cp.n_splits_vr_max,
                    BITS_V=vl.bv, VPB_V=1 if vl.bv == 8 else 8 // vl.bv,
                    BLOCK_T_VR=vl.block_t_vr, BLOCK_D=cp.block_d_plain, BLOCK_HALF=vl.block_half_vr,
                    DESC_WIDTH=_VRS_DESC_WIDTH,
                    num_warps=4,
                )
    else:
        acc_rot_partial = dummy_f32

    if cp.epi_sm80 and out_slice.is_contiguous() and out_slice.dtype in (torch.float32, torch.bfloat16):
        cp.sm80.launch_epilogue(
            cp.epi_desc_dev, out_tail_buf, l_safe_buf, s_partial, acc_rot_partial, out_slice,
            cp.n_kv, cp.n_rep, cp.rv_pad, cp.n_splits_v, cp.n_splits_vr_max, B_c,
        )
        return
    _twopass_epilogue_kernel[(cp.n_kv, cp.n_rep, B_c)](
        cp.epi_proto_mv, cp.epi_proto_rotv,
        out_tail_buf, l_safe_buf, s_partial, acc_rot_partial,
        out_slice, cp.epi_desc_dev,
        head_dim, cp.n_kv, cp.n_rep, cp.rv_pad, cp.n_splits_v, cp.n_splits_vr_max,
        BLOCK_D=cp.block_d_plain, BLOCK_DC=min(128, cp.block_d_plain),
        BLOCK_RVC=32, BLOCK_DI=min(32, cp.block_d_plain), BLOCK_S_EPI=16,
        DESC_WIDTH=_EPI_DESC_WIDTH,
        num_warps=4,
    )


def clear_plan_cache() -> None:
    _PLAN_CACHE.clear()


def prepare_twopass_plan(
    calls: list[FusedDecodeCall],
    n_rep: int,
    *,
    precision: str = "ieee",
    rot_mode: str | None = None,
    backend: str | None = None,
    causal: bool = True,
    out_dtype: torch.dtype = torch.float32,
) -> TwoPassLayerPlan:
    device = calls[0].tucker_k.core.device
    exec_backend = select_backend(device)
    _check_precision(precision, exec_backend)
    _check_uniform_calls(calls)
    max_T = max(c.tucker_k.seq_len for c in calls)
    b_chunk = _chunk_size(len(calls), max_T)
    chunks = [
        _build_chunk_plan(calls[i : i + b_chunk], i, n_rep, causal, out_dtype, precision, rot_mode, backend)
        for i in range(0, len(calls), b_chunk)
    ]
    first = calls[0]
    n_kv = first.tucker_k.num_kv_heads
    return TwoPassLayerPlan(
        batch_size=len(calls), n_kv=n_kv, n_rep=n_rep, n_q=n_kv * n_rep,
        head_dim=first.tucker_k.head_dim, device=device, out_dtype=out_dtype,
        precision=precision, rot_mode=rot_mode, backend=backend, causal=causal,
        chunks=chunks, refs=_call_refs(calls), static_sig=_static_signature(calls),
    )


def _anchor_plans(anchor: TuckerGroupFactors) -> OrderedDict:
    aid = id(anchor)
    plans = _PLAN_CACHE.get(aid)
    if plans is None:
        plans = _PLAN_CACHE[aid] = OrderedDict()
        weakref.finalize(anchor, _PLAN_CACHE.pop, aid, None)
    return plans


def _get_or_build_plan(
    calls: list[FusedDecodeCall],
    n_rep: int,
    causal: bool,
    out_dtype: torch.dtype,
    precision: str,
    rot_mode: str | None,
    backend: str | None,
) -> TwoPassLayerPlan:
    has_inf = any(_is_inference_tensor(c.cos) or _is_inference_tensor(c.sin) for c in calls)
    if has_inf:
        return prepare_twopass_plan(
            calls, n_rep, precision=precision, rot_mode=rot_mode, backend=backend,
            causal=causal, out_dtype=out_dtype,
        )
    key = (
        tuple((id(c.tucker_k), id(c.tucker_v), id(c.residual_k), id(c.residual_v), c.slot) for c in calls),
        n_rep, causal, out_dtype, precision, rot_mode, backend,
    )
    plans = _anchor_plans(calls[0].tucker_k)
    plan = plans.get(key)
    if plan is not None and _refs_match(plan.refs, calls) and plan.static_sig == _static_signature(calls):
        plans.move_to_end(key)
        return plan
    plan = prepare_twopass_plan(
        calls, n_rep, precision=precision, rot_mode=rot_mode, backend=backend,
        causal=causal, out_dtype=out_dtype,
    )
    plans[key] = plan
    while len(plans) > _PLAN_CACHE_MAX:
        plans.popitem(last=False)
    return plan


def twopass_decode_attention_planned(
    plan: TwoPassLayerPlan,
    queries: torch.Tensor | Sequence[torch.Tensor],
    query_positions: int | Sequence[int],
    tail_ks: torch.Tensor | Sequence[torch.Tensor | None] | None = None,
    tail_vs: torch.Tensor | Sequence[torch.Tensor | None] | None = None,
    *,
    sm_scale: float = 1.0,
    out: torch.Tensor | None = None,
    step_meta: torch.Tensor | None = None,
    defer_nonfinite_check: bool = False,
) -> torch.Tensor:
    device = plan.device
    B = plan.batch_size
    if not defer_nonfinite_check:
        clear_nonfinite(device)
    if out is None:
        out = torch.empty(B, plan.n_q, plan.head_dim, dtype=plan.out_dtype, device=device)

    if isinstance(queries, torch.Tensor):
        q_base = queries.data_ptr()
        q_step = queries.stride(0) * queries.element_size()
        all_q_ptrs = [q_base + i * q_step for i in range(B)]
    else:
        all_q_ptrs = [q.data_ptr() for q in queries]

    if isinstance(query_positions, int):
        all_qpos = [query_positions] * B
    else:
        all_qpos = list(query_positions)

    dummy_t = plan.chunks[0].dummy_tail
    tail_keepalive: list[torch.Tensor] = []
    if tail_ks is None:
        all_tk_ptrs = [dummy_t.data_ptr()] * B
        all_tv_ptrs = [dummy_t.data_ptr()] * B
        all_t_tails = [0] * B
        all_t_sh = [0] * B
        tail_proto_k = dummy_t
        tail_proto_v = dummy_t
    elif isinstance(tail_ks, torch.Tensor):
        t_len = int(tail_ks.shape[2])
        if t_len > 0:
            tk_use, tv_use, t_sh = _align_tail_pair(tail_ks, tail_vs, batched=True)
            tail_keepalive.extend((tk_use, tv_use))
            tk_base = tk_use.data_ptr()
            tv_base = tv_use.data_ptr()
            tk_step = tk_use.stride(0) * tk_use.element_size()
            tv_step = tv_use.stride(0) * tv_use.element_size()
            all_tk_ptrs = [tk_base + i * tk_step for i in range(B)]
            all_tv_ptrs = [tv_base + i * tv_step for i in range(B)]
            all_t_tails = [t_len] * B
            all_t_sh = [t_sh] * B
            tail_proto_k = tk_use
            tail_proto_v = tv_use
        else:
            all_tk_ptrs = [dummy_t.data_ptr()] * B
            all_tv_ptrs = [dummy_t.data_ptr()] * B
            all_t_tails = [0] * B
            all_t_sh = [0] * B
            tail_proto_k = dummy_t
            tail_proto_v = dummy_t
    else:
        all_tk_ptrs = []
        all_tv_ptrs = []
        all_t_tails = []
        all_t_sh = []
        tail_proto_k = dummy_t
        tail_proto_v = dummy_t
        for tk, tv in zip(tail_ks, tail_vs):
            if tk is not None and tk.shape[1] > 0:
                tk_use, tv_use, t_sh = _align_tail_pair(tk, tv, batched=False)
                tail_keepalive.extend((tk_use, tv_use))
                all_tk_ptrs.append(tk_use.data_ptr())
                all_tv_ptrs.append(tv_use.data_ptr())
                all_t_tails.append(int(tk_use.shape[1]))
                all_t_sh.append(t_sh)
                if tail_proto_k is dummy_t:
                    tail_proto_k = tk_use
                    tail_proto_v = tv_use
            else:
                all_tk_ptrs.append(dummy_t.data_ptr())
                all_tv_ptrs.append(dummy_t.data_ptr())
                all_t_tails.append(0)
                all_t_sh.append(0)

    for cp in plan.chunks:
        lo = cp.offset
        hi = lo + cp.size
        _execute_chunk_plan(
            cp,
            all_q_ptrs[lo:hi], all_qpos[lo:hi],
            all_tk_ptrs[lo:hi], all_tv_ptrs[lo:hi],
            all_t_tails[lo:hi], all_t_sh[lo:hi],
            tail_proto_k, tail_proto_v,
            sm_scale, out[lo:hi],
            step_meta=step_meta,
        )

    if not defer_nonfinite_check:
        raise_if_nonfinite(device)
    return out


def twopass_decode_attention_batched(
    calls: list[FusedDecodeCall],
    n_rep: int,
    sm_scale: float = 1.0,
    causal: bool = True,
    out_dtype: torch.dtype = torch.float32,
    *,
    precision: str = "ieee",
    rot_mode: str | None = None,
    backend: str | None = None,
    plan: TwoPassLayerPlan | None = None,
    defer_nonfinite_check: bool = False,
) -> torch.Tensor:
    if plan is None:
        plan = _get_or_build_plan(calls, n_rep, causal, out_dtype, precision, rot_mode, backend)
    return twopass_decode_attention_planned(
        plan,
        [c.query for c in calls],
        [c.query_position for c in calls],
        [c.tail_k for c in calls],
        [c.tail_v for c in calls],
        sm_scale=sm_scale,
        defer_nonfinite_check=defer_nonfinite_check,
    )


def twopass_decode_attention(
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
    rot_mode: str | None = None,
    backend: str | None = None,
    defer_nonfinite_check: bool = False,
) -> torch.Tensor:
    call = FusedDecodeCall(
        tucker_k=tucker_k, residual_k=residual_k, tucker_v=tucker_v, residual_v=residual_v,
        slot=slot, cos=cos.contiguous(), sin=sin.contiguous(), query=query.contiguous(),
        query_position=query_position,
        tail_k=None if tail_k is None else (tail_k if _tail_layout_ok(tail_k) else tail_k.contiguous()),
        tail_v=None if tail_v is None else (tail_v if _tail_layout_ok(tail_v) else tail_v.contiguous()),
    )
    return twopass_decode_attention_batched(
        [call], n_rep, sm_scale=sm_scale, causal=causal, out_dtype=out_dtype,
        precision=precision, rot_mode=rot_mode, backend=backend,
        defer_nonfinite_check=defer_nonfinite_check,
    )[0]


def plan_engine(plan: TwoPassLayerPlan) -> str:
    sm80_launches = 0
    triton_launches = 0
    for cp in plan.chunks:
        sm80_launches += len(cp.sm80_k_launches) + sum(1 for vl in cp.vr_launches if vl.use_sm80)
        triton_launches += len(cp.triton_k_launches) + sum(1 for vl in cp.vr_launches if not vl.use_sm80)
        if cp.vrk_desc_dev is not None:
            sm80_launches += int(cp.vrk_sm80)
            triton_launches += int(not cp.vrk_sm80)
        if cp.max_T > 0:
            sm80_launches += int(cp.epi_sm80)
            triton_launches += int(not cp.epi_sm80)
    if sm80_launches and not triton_launches:
        return "twopass_sm80"
    if sm80_launches:
        return "twopass_mixed"
    return "twopass_triton"
