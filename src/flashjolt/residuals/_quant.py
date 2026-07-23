from __future__ import annotations

from math import prod

import torch

SCALE_BYTES = 4
SEED_BYTES = 8


def quant_range(bits: int) -> tuple[int, int]:
    qmax = (1 << (bits - 1)) - 1
    return -qmax, qmax


def largest_axis(shape: tuple[int, ...]) -> int:
    """Index of the largest dimension in `shape` (ties -> lowest index).

    Used to pick the block axis for quantizing Tucker/xKV factor matrices:
    those are shaped `(ambient_dim, rank)` with `ambient_dim >> rank` at any
    real compression ratio, so blocking along the rank axis (as the JL
    residual's fixed "last axis" convention does for its `(..., d_h)`
    per-token residual tensors) makes blocks as small as `rank` elements --
    at aggressive compression `rank` can be 1-2, so the one-fp32-scale-per-
    block overhead then EXCEEDS the fp16 baseline it is supposed to beat
    (caught by a real-fit smoke test: a 2-layer/T=64 random Tucker fit at
    ratio=2.0 produced quantized(int8) > native(fp16) under naive last-axis
    blocking). Blocking along the largest axis instead always amortizes the
    per-block overhead over the most possible elements, which is what any
    real per-channel quantization implementation would also do.
    """
    if not shape:
        return 0
    return max(range(len(shape)), key=lambda i: shape[i])


def payload_quant_bytes(shape: tuple[int, ...], bits: int) -> int:
    """Exact bytes `quantize_dequantize_block` reports for a tensor of
    `shape` at `bits` bits/element: tight bit-pack plus one fp32 scale per
    block along `largest_axis(shape)`.

        ceil(numel * bits / 8) + (numel // shape[largest_axis]) * SCALE_BYTES

    Pure integer math (no torch), so rank solvers can price a candidate
    factor shape WITHOUT materializing it. This is the single source of
    truth for the applied quantizer's byte count; it is mirrored by
    `experiments.downstream.byte_accounting.block_quant_bytes(shape, bits,
    seed_bytes=0, block_axis=largest_axis(shape))` and parity-tested against
    it, so the price and the applied scheme can never drift apart.
    """
    if bits not in (2, 4, 8):
        raise ValueError(f"bits must be 2, 4, or 8; got {bits}")
    if not shape:
        return 0
    ax = largest_axis(shape)
    numel = prod(shape)
    block_len = shape[ax]
    n_blocks = numel // block_len if block_len > 0 else 1
    return (numel * bits + 7) // 8 + n_blocks * SCALE_BYTES


def quantize_dequantize_block(x: torch.Tensor, bits: int) -> tuple[torch.Tensor, int]:
    """Quantize-dequantize (Q-DQ) `x`: quantize to `bits`-bit signed integers
    with one fp32 absmax scale per block along `largest_axis(x.shape)` (see
    `largest_axis` for why not the last axis), then immediately dequantize
    back to `x`'s dtype. Symmetric (scale only, no zero-point); no random
    rotation, no seed -- magnitude quantization of a Tucker/xKV factor needs
    neither.

    This is the SAME per-block absmax scheme
    `flashjolt.residuals.jl_rotated.JLRotatedResidual.encode`/`decode`
    implements for the JL residual, minus the rotation and blocked along the
    largest axis instead of the fixed last axis.

    Q-DQ reconstruction (quantize then immediately dequantize, discarding the
    integer codes) is numerically identical to a real int8-storage
    round-trip, so replacing `x` with the returned `x_hat` gives a fully
    valid accuracy measurement without building a true bit-packed storage
    buffer.

    Only bits in {2, 4, 8} are supported, matching `pack`/`unpack` below.
    The codes are held in int8, so a width above 8 would silently WRAP
    (bits=16 gives qmax=32767, far outside int8) and bits=1 gives qmax=0,
    which would silently zero the tensor -- in both cases the accounting
    would still price a payload that the reconstruction does not represent,
    which is exactly the price-vs-accuracy divergence this module exists to
    prevent. Rejected loudly instead (Codex xhigh review, 2026-07-14).

    Returns:
        x_hat: dequantized tensor, same shape/dtype as `x`.
        nbytes: `ceil(numel * bits / 8) + n_blocks * SCALE_BYTES`, matching
            `experiments.downstream.byte_accounting.block_quant_bytes(
            x.shape, bits, seed_bytes=0, block_axis=largest_axis(x.shape))`
            exactly (parity-tested).
    """
    if bits not in (2, 4, 8):
        raise ValueError(f"bits must be 2, 4, or 8; got {bits}")
    shape = tuple(x.shape)
    if not shape:
        return x.clone(), 0

    ax = largest_axis(shape)
    orig_dtype = x.dtype
    x32 = x.to(torch.float32)

    qmin, qmax = quant_range(bits)
    safe_qmax = max(qmax, 1)
    amax = x32.abs().amax(dim=ax, keepdim=True)
    scale = torch.where(amax > 0, amax / safe_qmax, torch.ones_like(amax))
    q = torch.round(x32 / scale).clamp(qmin, qmax).to(torch.int8)
    x_hat = (q.to(torch.float32) * scale).to(orig_dtype)

    return x_hat, payload_quant_bytes(shape, bits)


def pack(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack signed int8 codes into a bit-packed uint8 tensor.

    Shifts to unsigned [0, 2^bits - 1] and packs (8 // bits) values per byte.
    Only bits in {2, 4, 8} are supported.

    Always returns a FLAT (1D) tensor, at every bit width. Previously the
    bits==8 branch returned `codes` unchanged (original ND shape) while 2/4
    bit packing always flattened first -- an inconsistent shape contract
    across bit widths (`unpack`'s `packed[:numel]` slice for bits==8 only
    happened to still be correct because ND `packed.shape[0]` (e.g.
    `kv_heads`) is always far smaller than `numel` for real KV shapes, so
    the slice degenerated to a no-op; see `flashjolt/kernels/layout.py`
    for where this was first flagged). Flattening here is shape-only: total
    element count (and therefore every byte-count formula in this module and
    `experiments/downstream/byte_accounting.py`, all of which price off
    `numel()`/pure integer math, never `packed.shape`) is unchanged.
    """
    if bits == 8:
        return codes.reshape(-1).to(torch.uint8)
    vpb = 8 // bits
    offset = 1 << (bits - 1)
    flat = codes.reshape(-1).to(torch.int32) + offset
    pad = (-flat.numel()) % vpb
    if pad:
        flat = torch.cat([flat, flat.new_zeros(pad)])
    grouped = flat.reshape(-1, vpb)
    shifts = torch.tensor([bits * i for i in range(vpb)], dtype=torch.int32, device=grouped.device)
    return (grouped << shifts).sum(dim=1).to(torch.uint8)


def unpack(packed: torch.Tensor, bits: int, numel: int) -> torch.Tensor:
    """Unpack a bit-packed uint8 tensor back to signed int8 codes."""
    if bits == 8:
        return packed[:numel].to(torch.int8)
    vpb = 8 // bits
    offset = 1 << (bits - 1)
    mask = (1 << bits) - 1
    p = packed.to(torch.int32)
    parts = []
    for i in range(vpb):
        shift = bits * i
        parts.append((p >> shift) & mask)
    flat = torch.stack(parts, dim=1).reshape(-1)
    return (flat[:numel] - offset).to(torch.int8)
