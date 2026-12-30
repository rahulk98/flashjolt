from __future__ import annotations

from math import prod

import torch

SCALE_BYTES = 4
SEED_BYTES = 8


def quant_range(bits: int) -> tuple[int, int]:
    qmax = (1 << (bits - 1)) - 1
    return -qmax, qmax


def largest_axis(shape: tuple[int, ...]) -> int:
    if not shape:
        return 0
    return max(range(len(shape)), key=lambda i: shape[i])


def payload_quant_bytes(shape: tuple[int, ...], bits: int) -> int:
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
    if bits == 8:
        return codes.reshape(-1).to(torch.uint8)
    vpb = 8 // bits
    offset = 1 << (bits - 1)
    flat = (codes.reshape(-1) + offset).to(torch.uint8)
    pad = (-flat.numel()) % vpb
    if pad:
        flat = torch.cat([flat, flat.new_zeros(pad)])
    grouped = flat.reshape(-1, vpb)
    if bits == 4:
        return grouped[:, 0] | (grouped[:, 1] << 4)
    return grouped[:, 0] | (grouped[:, 1] << 2) | (grouped[:, 2] << 4) | (grouped[:, 3] << 6)


def unpack(packed: torch.Tensor, bits: int, numel: int) -> torch.Tensor:
    if bits == 8:
        return packed[:numel].to(torch.int8)
    if bits == 4:
        lo = (packed & 0x0F).to(torch.int8) - 8
        hi = (packed >> 4).to(torch.int8) - 8
        return torch.stack((lo, hi), dim=1).reshape(-1)[:numel]
    b0 = (packed & 0x03).to(torch.int8) - 2
    b1 = ((packed >> 2) & 0x03).to(torch.int8) - 2
    b2 = ((packed >> 4) & 0x03).to(torch.int8) - 2
    b3 = (packed >> 6).to(torch.int8) - 2
    return torch.stack((b0, b1, b2, b3), dim=1).reshape(-1)[:numel]
