"""FlashJoLT Step 2: a Triton kernel reproducing `reference.unpack_block`'s
bit-unpacking semantics, plus an automatic CPU fallback and a dispatch
function that picks between them.

The kernel's logic is a direct transcription of `_quant.unpack`'s documented
bit layout (see `unpack_conformance.py`'s module docstring for the layout
spec). The CPU fallback path (`reference.unpack_block`, unchanged, imported
verbatim) already passes the full exhaustive conformance suite -- this file
adds zero new CPU-side unpack logic, only a Triton kernel and a dispatcher.

Semantics reproduced (bits in {2, 4, 8} only, matching `_quant.pack`/
`unpack`):
  - bits=8: no packing. Each output element IS the corresponding packed
    byte, reinterpreted as two's-complement signed int8 (no offset, no
    mask).
  - bits in {2, 4}: vpb = 8 // bits signed codes are packed per byte, code
    `i` of a group occupying bits `[bits*i, bits*i+bits)` (index 0 = least
    significant), each shifted to unsigned via `offset = 1 << (bits - 1)`
    before packing. Unpacking extracts the `bits`-wide field and subtracts
    `offset` back off.

Why the Triton kernel needs no byte-slicing dance (unlike
`reference.unpack_block`'s CPU implementation, which deliberately slices
`packed` down to `[byte_start:byte_end]` before calling `unpack` to avoid
materializing a `total_numel`-sized intermediate): each Triton program
instance computes ONE output element's absolute index directly --
`idx = start + local_offset` -- and derives `byte_idx = idx // vpb` and
`sub_pos = idx % vpb` from that absolute index with no intermediate
tensor. This means a block whose `start` and/or `end` falls mid-byte (the
case this file was commissioned to get right -- the conformance oracle's
`block_slice` category exhaustively covers every intra-byte offset) needs
no special-casing at all: the per-lane `idx // vpb` / `idx % vpb` division
already lands on the correct byte and bit-position for ANY `start`, mid-byte
or not, and reads exactly one byte per output element -- never a byte
outside `[start, end)`'s footprint. The only thing that must hold (and does,
by `unpack_conformance.py`'s vector construction and by
`ResidualPayload.validate()` in production) is `end <= total_numel`, which
guarantees `byte_idx < len(packed)` for every element actually requested
(see the proof in `_unpack_block_triton`'s docstring below); the case
`total_numel` itself not being a multiple of `vpb` (the "padding" category)
is therefore irrelevant to this kernel -- it only ever matters when
decoding AT OR PAST the last real element, which `end <= total_numel` never
does.

Dependency note (do NOT add to requirements.txt/pyproject.toml -- see
project CLAUDE.md): `triton` ships bundled with Linux CUDA PyTorch wheels
(the university server's `torch==2.5.1+cu121` install already includes it).
Adding an explicit `triton` pin would attempt to install a CUDA-only wheel
on this Mac dev machine and break the environment. The `import triton`
below is therefore guarded behind a `try/except ImportError` at module
scope, so importing this module is always safe here.

Dispatch: `unpack_block()` picks the Triton path when `TRITON_AVAILABLE`
and the input tensor lives on a CUDA device, else falls back to
`reference.unpack_block` (imported, not reimplemented) automatically and
logs (at INFO level, logger name `flashjolt.kernels.triton_unpack`)
which backend it used. Call `select_backend(device)` directly to query the
decision without running anything.
"""

from __future__ import annotations

import logging

import torch

from . import reference as _reference

logger = logging.getLogger(__name__)

VALID_UNPACK_BITS = (2, 4, 8)

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ImportError:  # pragma: no cover -- exercised by definition on this Mac dev machine
    TRITON_AVAILABLE = False


# ------------------------------------------------------------- Triton kernel
# Only defined when Triton actually imported -- referencing `triton.jit` at
# module scope when the import failed would itself raise, defeating the
# whole point of the try/except above.

if TRITON_AVAILABLE:

    @triton.jit
    def _decode_lane(packed_ptr, idx, mask, bits: tl.constexpr, vpb: tl.constexpr):
        """Decode packed bit-codes at ABSOLUTE index `idx` (any shape -- 1D
        for the standalone unpack kernel, 2D for `kernel.py`'s fused
        reconstruction kernel) into signed int32 values, entirely in
        registers -- no decoded-codes array is ever written to global
        memory. Mirrors `_quant.pack`/`unpack`'s exact bit layout (see
        module docstring): bits=8 is a direct signed-byte reinterpretation;
        bits in {2, 4} extract a `bits`-wide field at `idx % vpb` within
        byte `idx // vpb` and subtract the pack-time zero-point offset
        `1 << (bits - 1)` back off.

        Extracted here (not duplicated) so `_unpack_block_kernel` below and
        `kernel.py`'s reconstruction kernel share exactly one copy of this
        decode logic -- calling `unpack_block_triton` FROM the
        reconstruction kernel was rejected instead (see `kernel.py`'s module
        docstring) because that would materialize a `total_numel`-sized
        decoded-codes tensor to global memory, defeating the point of a
        fused kernel.

        MASKED-LANE CONTRACT (bug fix, 2026-07-20): a masked-out lane
        (`mask=False`) ALWAYS decodes to exactly 0, regardless of bit width.
        Before this fix, the bits in {2, 4} branch loaded 0 for a masked
        byte (`other=0` in `tl.load`) and then still subtracted the
        pack-time offset (`1 << (bits - 1)`) from it, producing -2 (bits=2)
        or -8 (bits=4) instead of 0 -- a masked lane is never REAL data, so
        that offset subtraction was never meaningful for it, only harmful.
        `_unpack_block_kernel` below never surfaces this (its own `tl.store`
        is masked, so a masked lane's decoded value is computed but never
        written), but `kernel.py`'s fused reconstruction kernel immediately
        multiplies the decoded code by a per-token scale BEFORE any masking
        of that arithmetic happens (`tl.dot` reduces over the padded
        dimension in registers, it does not skip masked lanes) -- so a
        nonzero padded code times a large scale can overflow to +-inf, and
        inf * 0 (from the correspondingly-zero-masked rotation-matrix row)
        is NaN. Applying the mask HERE, at the shared decode primitive,
        fixes both callers uniformly and cannot change behavior for any
        REAL (unmasked) lane -- `tl.where(mask, signed, 0)` is the identity
        whenever `mask` is True. The bits=8 branch already produced 0 for a
        masked lane (`byte_val=0` -> `signed=0`), so this only changes
        behavior for the bits in {2, 4} branch.
        """
        if bits == 8:
            byte_val = tl.load(packed_ptr + idx, mask=mask, other=0).to(tl.int32)
            signed = tl.where(byte_val >= 128, byte_val - 256, byte_val)
        else:
            byte_idx = idx // vpb
            sub_pos = idx % vpb
            shift = bits * sub_pos
            field_mask = (1 << bits) - 1
            offset = 1 << (bits - 1)
            byte_val = tl.load(packed_ptr + byte_idx, mask=mask, other=0).to(tl.int32)
            field = (byte_val >> shift) & field_mask
            signed = field - offset
        return tl.where(mask, signed, 0)

    @triton.jit
    def _unpack_block_kernel(
        packed_ptr,
        out_ptr,
        start,
        n,
        bits: tl.constexpr,
        vpb: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        """One program instance decodes up to `BLOCK_SIZE` output elements.
        `idx = start + local_offset` is each lane's ABSOLUTE index into the
        conceptual `total_numel`-length codes array; `byte_idx = idx // vpb`
        and `sub_pos = idx % vpb` (bits < 8 only) are derived straight from
        that absolute index, which is what makes an arbitrary mid-byte
        `start`/`end` need no special-casing (see module docstring).
        """
        pid = tl.program_id(0)
        local_offset = tl.arange(0, BLOCK_SIZE)  # this program's lane -> output position pid*BLOCK_SIZE + local_offset
        out_pos = pid * BLOCK_SIZE + local_offset
        mask = out_pos < n
        idx = start + out_pos  # absolute index into the conceptual total_numel-length codes array
        signed = _decode_lane(packed_ptr, idx, mask, bits, vpb)
        tl.store(out_ptr + out_pos, signed.to(tl.int8), mask=mask)


def _validate_bits(bits: int) -> None:
    if bits not in VALID_UNPACK_BITS:
        raise ValueError(f"bits must be one of {VALID_UNPACK_BITS}, got {bits}")


def unpack_block_triton(
    packed: torch.Tensor, bits: int, total_numel: int, start: int, end: int
) -> torch.Tensor:
    """Triton implementation of `reference.unpack_block`'s exact signature
    and semantics: unpack elements `[start, end)` of a bit-packed uint8
    tensor to signed int8 codes, for bits in {2, 4, 8}.

    Validated on an A100 against the full conformance oracle (1287/1287,
    every bit width, every padding remainder, multi-block launches). Cannot
    run on a machine without CUDA/Triton: raises
    `RuntimeError` if called where Triton or a CUDA device is unavailable,
    or if `packed` is not itself on a CUDA device (a Triton kernel cannot
    launch against CPU memory); use `unpack_block()` for automatic
    dispatch instead of calling this directly.

    Three input guards, none of which touch the kernel itself:
      - `packed` is made contiguous before its pointer is handed to the
        kernel. The kernel advances `packed_ptr` by plain element offsets
        (`idx`/`byte_idx`), which assumes unit stride; a non-contiguous view
        (e.g. `packed[::2]`) would silently decode the wrong bytes
        otherwise. `.contiguous()` is chosen over raising: it is a no-op
        when the input already is contiguous and keeps the public API total
        for any valid uint8 tensor regardless of its stride.
      - `end` is clamped to `total_numel` up front, matching
        `_quant.unpack(packed, bits, total_numel)[start:end]`'s plain
        Python slice semantics exactly (a request that runs past the end of
        the array is truncated, not read as garbage past the last real
        element).
      - `end` (after the clamp above) is checked against `2**31 - 1` before
        launching the kernel: the kernel's index arithmetic
        (`idx`/`byte_idx`/`sub_pos`) is int32 and would silently wrap past
        that bound. Validating up front was chosen over widening the
        arithmetic to int64: real residual payloads (`n_kv * T * head_dim`
        per tensor) never come close to 2**31 elements, so paying an int64
        index-arithmetic cost on every launch to guard against a case that
        cannot occur in practice is not worth it; a loud `ValueError` here
        costs nothing and is the honest answer if it ever is hit.

    Correctness argument for why `byte_idx < packed.numel()` always holds
    for every element this kernel actually reads (mask=True lanes only):
    for bits < 8, `packed.numel() == ceil(total_numel / vpb)`
    (`ResidualPayload.validate()` / `_quant.pack`'s zero-padding). Every
    requested `idx` satisfies `start <= idx < end <= total_numel` (now
    enforced unconditionally by the `end` clamp above, not just by
    production's `ResidualPayload.validate()`), so `byte_idx = idx // vpb <=
    (total_numel - 1) // vpb < ceil(total_numel / vpb) == packed.numel()`.
    For bits=8, `packed.numel() == total_numel` directly, so `idx < end <=
    total_numel == packed.numel()`. Masked-out lanes (`local_offset >= n`)
    never have their `tl.load` result stored, so an out-of-range `idx`
    computed for a masked lane (which can happen when `n` is not a multiple
    of `BLOCK_SIZE`) is never dereferenced with `other=0` as a safe
    placeholder in any case.
    """
    _validate_bits(bits)
    if not TRITON_AVAILABLE:
        raise RuntimeError(
            "unpack_block_triton() called but `triton` is not importable in this "
            "environment -- use unpack_block() for automatic CPU fallback, or run "
            "this on a host with a CUDA Triton install (see module docstring)."
        )
    if not torch.cuda.is_available() or not packed.is_cuda:
        raise RuntimeError(
            "unpack_block_triton() requires `packed` on a CUDA device with CUDA "
            f"available; got packed.device={packed.device}, "
            f"torch.cuda.is_available()={torch.cuda.is_available()}. Use "
            "unpack_block() for automatic CPU fallback."
        )

    # Guard 1: the kernel assumes `packed` is contiguous (it advances
    # `packed_ptr` by plain element offsets); a strided view would decode
    # silently wrong values. See docstring above for why `.contiguous()`
    # over raising.
    packed = packed.contiguous()

    # Guard 3: clamp `end` to `total_numel` so this matches
    # `_quant.unpack(...)[start:end]`'s Python slice semantics exactly,
    # instead of allocating/reading past the last real element.
    end = min(end, total_numel)
    n = max(end - start, 0)
    out = torch.empty(n, dtype=torch.int8, device=packed.device)
    if n == 0:
        return out

    # Guard 2: int32 index-arithmetic overflow check. See docstring above
    # for why this is validation, not a cast to int64.
    if end > (1 << 31) - 1:
        raise ValueError(
            f"unpack_block_triton: end={end} exceeds 2**31-1; the kernel's "
            "index arithmetic is int32 and would silently overflow past this "
            "bound. Split the request into smaller blocks."
        )

    vpb = 1 if bits == 8 else 8 // bits
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    _unpack_block_kernel[grid](
        packed, out, start, n, bits=bits, vpb=vpb, BLOCK_SIZE=BLOCK_SIZE
    )
    return out


# ------------------------------------------------------------- CPU fallback
# Re-exported (not reimplemented) so the fallback is bit-for-bit the same
# code already validated by `tests/test_unpack_conformance.py`.

unpack_block_cpu = _reference.unpack_block


# ------------------------------------------------------------------ dispatch


def select_backend(device: torch.device | str) -> str:
    """Which backend `unpack_block()` will use for a tensor on `device`,
    without running anything -- `"triton"` when Triton is importable AND a
    CUDA device is available AND `device` itself is CUDA, else `"cpu"`.
    Exposed directly (not just as a log line) so tests and callers can
    assert on the dispatch decision itself.
    """
    device = torch.device(device)
    if TRITON_AVAILABLE and torch.cuda.is_available() and device.type == "cuda":
        return "triton"
    return "cpu"


def unpack_block(
    packed: torch.Tensor, bits: int, total_numel: int, start: int, end: int
) -> torch.Tensor:
    """Drop-in replacement for `reference.unpack_block` with the identical
    signature and semantics: dispatches to the Triton kernel
    (`unpack_block_triton`) when a supported CUDA device is available, else
    automatically falls back to the existing CPU implementation
    (`reference.unpack_block`, unchanged). The chosen backend is logged at
    INFO level and also queryable ahead of time via `select_backend`.
    """
    backend = select_backend(packed.device)
    logger.info(
        "unpack_block dispatch: backend=%s device=%s bits=%s total_numel=%s start=%s end=%s",
        backend, packed.device, bits, total_numel, start, end,
    )
    if backend == "triton":
        return unpack_block_triton(packed, bits, total_numel, start, end)
    return unpack_block_cpu(packed, bits, total_numel, start, end)
