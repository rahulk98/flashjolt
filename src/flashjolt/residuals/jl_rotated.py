from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from ._quant import SCALE_BYTES, SEED_BYTES, pack, quant_range, unpack
from .base import EncodedResidual

TWO_BIT_CODEC = "legacy3"

LLOYD_MAX_GAUSSIAN_LEVELS = (-1.5104, -0.4528, 0.4528, 1.5104)
_ROT_CACHE: dict[tuple[int, int, torch.device, torch.dtype], torch.Tensor] = {}
_KERNEL_ROT_CACHE: dict[tuple[int, int, torch.device, torch.dtype], torch.Tensor] = {}


@dataclass
class _JLPayload:
    packed: torch.Tensor
    scale: torch.Tensor
    seed: int
    bits: int
    numel: int
    orig_dtype: torch.dtype


@dataclass
class _CodebookPayload:
    codes: torch.Tensor
    scale: torch.Tensor
    seed: int
    bits: int
    numel: int
    orig_dtype: torch.dtype

    @property
    def packed(self) -> torch.Tensor:
        raise NotImplementedError(
            "the fused FlashJoLT path dequantizes linearly and does not support the 4-level 2-bit "
            "codec; use the reconstruction path."
        )


class JLRotatedResidual:
    def __init__(self, bits: int = 4, seed: int = 0, codec: str | None = None):
        if bits not in (2, 4, 8):
            raise ValueError("bits must be 2, 4, or 8")
        if codec not in (None, "legacy3", "lm4") or (codec and bits != 2):
            raise ValueError(f"codec {codec!r} needs bits=2 and one of legacy3, lm4")
        self.levels = LLOYD_MAX_GAUSSIAN_LEVELS if bits == 2 and (codec or TWO_BIT_CODEC) == "lm4" else None
        self.bits = bits
        self.seed = seed
        self._rot_cache: dict[tuple[int, torch.device, torch.dtype], torch.Tensor] = {}
        self._kernel_rot_cache: dict[tuple[int, torch.device, torch.dtype], torch.Tensor] = {}

    def _rotation(self, d: int, device, dtype) -> torch.Tensor:
        dev = torch.device(device)
        key = (d, dev, dtype)
        cached = self._rot_cache.get(key)
        if cached is not None:
            return cached
        shared_key = (self.seed, d, dev, dtype)
        Q = _ROT_CACHE.get(shared_key)
        if Q is None:
            gen = torch.Generator(device="cpu").manual_seed(self.seed)
            A = torch.randn(d, d, generator=gen)
            Q, _ = torch.linalg.qr(A)
            Q = Q.to(device=dev, dtype=dtype)
            _ROT_CACHE[shared_key] = Q
        self._rot_cache[key] = Q
        return Q

    def _kernel_rotation(self, d: int, device, dtype) -> torch.Tensor:
        dev = torch.device(device)
        key = (d, dev, dtype)
        cached = self._kernel_rot_cache.get(key)
        if cached is not None:
            return cached
        shared_key = (self.seed, d, dev, dtype)
        Q = _KERNEL_ROT_CACHE.get(shared_key)
        if Q is None:
            Q = _KERNEL_ROT_CACHE[shared_key] = self._rotation(d, dev, dtype).contiguous()
        self._kernel_rot_cache[key] = Q
        return Q

    def expected_footprint_bytes(self, shape: tuple[int, ...]) -> int:
        if not shape:
            return SEED_BYTES
        numel = math.prod(shape)
        n_scales = numel // shape[-1] if shape[-1] > 0 else 1
        return math.ceil(numel * self.bits / 8) + n_scales * SCALE_BYTES + SEED_BYTES

    def encode(self, E: torch.Tensor) -> EncodedResidual:
        orig_dtype = E.dtype
        E32 = E.to(torch.float32)
        R = self._rotation(E.shape[-1], E.device, torch.float32)
        rotated = E32 @ R.T
        if self.levels is not None:
            return self._encode_codebook(rotated, orig_dtype)

        qmin, qmax = quant_range(self.bits)
        safe_qmax = max(qmax, 1)
        amax = rotated.abs().amax(dim=-1, keepdim=True)
        scale_vals = torch.where(amax > 0, amax / safe_qmax, torch.ones_like(amax))
        q = torch.round(rotated / scale_vals).clamp(qmin, qmax).to(torch.int8)

        packed = pack(q, self.bits)
        n_scales = scale_vals.numel()
        nbytes = packed.numel() + n_scales * SCALE_BYTES + SEED_BYTES

        payload = _JLPayload(
            packed=packed,
            scale=scale_vals.squeeze(-1).to(torch.float32),
            seed=self.seed,
            bits=self.bits,
            numel=q.numel(),
            orig_dtype=orig_dtype,
        )
        return EncodedResidual(payload=payload, shape=tuple(int(s) for s in E.shape), nbytes=nbytes)

    def _encode_codebook(self, rotated: torch.Tensor, orig_dtype: torch.dtype) -> EncodedResidual:
        levels = torch.tensor(self.levels, device=rotated.device)
        rms = rotated.square().mean(dim=-1, keepdim=True).sqrt()
        edges = (levels[1:] + levels[:-1]) / 2
        z = rotated / torch.where(rms > 0, rms, torch.ones_like(rms))
        q = (torch.bucketize(z.contiguous(), edges) - 2).to(torch.int8)
        packed = pack(q, self.bits)
        payload = _CodebookPayload(
            codes=packed,
            scale=rms.squeeze(-1),
            seed=self.seed,
            bits=self.bits,
            numel=q.numel(),
            orig_dtype=orig_dtype,
        )
        nbytes = packed.numel() + rms.numel() * SCALE_BYTES + SEED_BYTES
        return EncodedResidual(payload=payload, shape=tuple(int(s) for s in rotated.shape), nbytes=nbytes)

    def codes(self, encoded: EncodedResidual) -> torch.Tensor:
        p = encoded.payload
        stored = p.codes if isinstance(p, _CodebookPayload) else p.packed
        return unpack(stored, p.bits, p.numel)

    def decode(self, encoded: EncodedResidual) -> torch.Tensor:
        p = encoded.payload
        q = self.codes(encoded).reshape(encoded.shape)
        if isinstance(p, _CodebookPayload):
            q = torch.tensor(LLOYD_MAX_GAUSSIAN_LEVELS, device=q.device)[q.long() + 2]
        else:
            q = q.to(torch.float32)
        R = self._rotation(encoded.shape[-1], q.device, torch.float32)
        scale = p.scale.to(q.device).reshape(*encoded.shape[:-1], 1)
        rotated = q * scale
        return (rotated @ R).to(p.orig_dtype)
