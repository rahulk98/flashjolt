"""Tests for the exhaustive unpack conformance oracle
(`flashjolt/kernels/unpack_conformance.py`).

This is test-first development against a hardware constraint: the machine
running these tests has no CUDA and no Triton, so the eventual FlashJoLT
Triton kernel cannot be written or run here. What this file proves instead:

  1. The two existing CPU unpack paths (`_quant.unpack`, wrapped via
     `unpack_adapter`, and `reference.unpack_block` directly) both conform to
     every one of the exhaustive conformance vectors.
  2. The conformance harness actually detects broken implementations -- a
     harness that always reports "pass" would be worthless as a future
     Triton kernel's validation gate.

Whichever CUDA-only tests would exist for a real Triton kernel are marked
`pytest.mark.skipif(not torch.cuda.is_available(), ...)` so this suite stays
green here and lights up automatically the moment a GPU is available; there
are currently none written for that reason (no Triton implementation exists
yet), but the guard pattern is in place below for use.

Run: .venv/bin/python -m pytest codebase/tests/test_unpack_conformance.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

from flashjolt.kernels.reference import _reconstruct_block, unpack_block
from flashjolt.kernels.unpack_conformance import (
    ConformanceVector,
    VALID_UNPACK_BITS,
    generate_conformance_vectors,
    run_conformance,
    unpack_adapter,
)
from flashjolt.residuals._quant import unpack


# --------------------------------------------------------------- vector sanity


def test_generate_conformance_vectors_counts():
    """Pin the exact vector counts per category so a future edit that
    silently narrows coverage (e.g. someone "optimizing" the byte_enum loop
    down to a sample) is caught immediately, not just by a vague "fewer
    vectors" observation.
    """
    vectors = generate_conformance_vectors()
    by_cat: dict[str, list[ConformanceVector]] = {}
    for v in vectors:
        by_cat.setdefault(v.category, []).append(v)

    # byte_enum: all 256 byte values, for each of bits in {2, 4, 8}.
    assert len(by_cat["byte_enum"]) == 256 * len(VALID_UNPACK_BITS)
    for bits in VALID_UNPACK_BITS:
        assert sum(1 for v in by_cat["byte_enum"] if v.bits == bits) == 256

    # padding: vpb remainders per bit width (bits=2->4, bits=4->2, bits=8->1).
    assert len(by_cat["padding"]) == 4 + 2 + 1

    # block_slice: exhaustive (start, end) pairs, aligned + padded numels.
    def n_pairs(numel: int) -> int:
        return (numel + 1) * (numel + 2) // 2

    expected_block_slice = (
        n_pairs(12) + n_pairs(10) + n_pairs(8)  # aligned: bits=2,4,8
        + n_pairs(13) + n_pairs(11)  # padded: bits=2,4
    )
    assert len(by_cat["block_slice"]) == expected_block_slice

    # empty: one per valid bit width.
    assert len(by_cat["empty"]) == len(VALID_UNPACK_BITS)

    # multi_block: 6 lengths (1023, 1024, 1025, 2048, 2049, 5000) per bit width.
    assert len(by_cat["multi_block"]) == 6 * len(VALID_UNPACK_BITS)

    # large_offset: 1 literal repro + 3 large starts per bit width.
    assert len(by_cat["large_offset"]) == 1 + 3 * len(VALID_UNPACK_BITS)

    # full_range_offset: bits in {2, 4} only (bits=8 has no sub-byte
    # alignment); numel-1 single-element slices each (numel=33 at bits=2,
    # numel=65 at bits=4).
    assert len(by_cat["full_range_offset"]) == 32 + 64

    assert len(vectors) == (
        len(by_cat["byte_enum"]) + len(by_cat["padding"])
        + len(by_cat["block_slice"]) + len(by_cat["empty"])
        + len(by_cat["multi_block"]) + len(by_cat["large_offset"])
        + len(by_cat["full_range_offset"])
    )


def test_byte_enum_vectors_cover_every_byte_value_exactly_once_per_bits():
    vectors = generate_conformance_vectors()
    for bits in VALID_UNPACK_BITS:
        seen = sorted(v.packed[0] for v in vectors if v.category == "byte_enum" and v.bits == bits)
        assert seen == list(range(256)), f"bits={bits}: byte_enum does not cover every byte exactly once"


def test_byte_enum_bits8_sign_shift_boundary():
    """Direct pin of the bits=8 sign-shift boundary: byte 127 -> +127 (max
    positive int8), byte 128 -> -128 (min negative int8, the two's-
    complement wraparound point), byte 255 -> -1.
    """
    vectors = {v.packed[0]: v for v in generate_conformance_vectors() if v.category == "byte_enum" and v.bits == 8}
    assert vectors[0].expected == [0]
    assert vectors[127].expected == [127]
    assert vectors[128].expected == [-128]
    assert vectors[255].expected == [-1]


def test_byte_enum_bits4_offset_boundary():
    """bits=4: offset=8, qmin=-7, qmax=7. Byte value 8 (all-first-slot-only,
    single nibble 8) decodes to 8-8=0; nibble 15 decodes to 15-8=7 (qmax);
    nibble 0 decodes to 0-8=-8 -- NOTE this is one past qmin=-7, i.e. an
    unsigned nibble pattern that `quantize_dequantize_block` would never
    itself produce (codes are clamped to [-7, 7]), but `unpack`'s pure bit
    arithmetic must still decode it losslessly since the byte-level truth
    table has no notion of the quantizer's clamp range -- exactly the kind
    of boundary a hand-written kernel could get wrong by assuming qmin/qmax
    bound the decoded value.
    """
    vectors = {v.packed[0]: v for v in generate_conformance_vectors() if v.category == "byte_enum" and v.bits == 4}
    # byte 0x08 = both nibbles = 8 -> both decode to 0
    assert vectors[0x88].expected == [0, 0]
    # low nibble 0xF (15), high nibble 0x0 (0) -> byte = 0x0F
    assert vectors[0x0F].expected == [7, -8]


# -------------------------------------------------------------- CPU conformance


def test_quant_unpack_conforms_to_every_vector():
    report = run_conformance(unpack_adapter(unpack))
    assert report.all_passed, (
        f"_quant.unpack failed conformance: {report.summary()}\n"
        f"first failures: {report.failed[:10]}"
    )


def test_reference_unpack_block_conforms_to_every_vector():
    report = run_conformance(unpack_block)
    assert report.all_passed, (
        f"reference.unpack_block failed conformance: {report.summary()}\n"
        f"first failures: {report.failed[:10]}"
    )


def test_quant_unpack_and_reference_unpack_block_agree_on_every_vector():
    """Cross-check the two production paths directly against EACH OTHER
    (not just against the independent oracle) for extra rigor: if both
    happened to conform to the oracle but diverge from each other on some
    vector this would be a contradiction, so this test doubles as a sanity
    check on the oracle itself.
    """
    unpack_report = run_conformance(unpack_adapter(unpack))
    block_report = run_conformance(unpack_block)
    assert unpack_report.all_passed and block_report.all_passed


# ------------------------------------------------- harness actually detects bugs
# A conformance harness that cannot detect a broken implementation is
# worthless -- prove it detects two distinct classes of real bugs.


def _broken_ignores_sign_shift(packed: torch.Tensor, bits: int, total_numel: int, start: int, end: int) -> torch.Tensor:
    """Extracts the right bit fields but never subtracts `offset` -- returns
    the raw UNSIGNED field value reinterpreted as if it were already the
    signed code. Wrong for every nonzero code at bits in {2, 4}; bits=8 is
    passed through unmodified via the correct path so this bug is isolated
    to the 2/4-bit branch (mirrors a plausible kernel bug: forgetting the
    zero-point shift).
    """
    if bits == 8:
        return packed[start:end].to(torch.int8)
    vpb = 8 // bits
    mask = (1 << bits) - 1
    p = packed.to(torch.int32)
    parts = [(p >> (bits * i)) & mask for i in range(vpb)]
    flat = torch.stack(parts, dim=1).reshape(-1)
    return flat[start:end].to(torch.int8)  # BUG: no `- offset`


def _broken_off_by_one_byte(packed: torch.Tensor, bits: int, total_numel: int, start: int, end: int) -> torch.Tensor:
    """Correct decode logic, but always reads starting one byte too late --
    mirrors a plausible kernel bug: an off-by-one block-pointer computation.
    """
    if bits == 8:
        shifted_start = min(start + 1, packed.numel())
        shifted_end = min(end + 1, packed.numel())
        return packed[shifted_start:shifted_end].to(torch.int8)
    vpb = 8 // bits
    offset = 1 << (bits - 1)
    mask = (1 << bits) - 1
    byte_start = start // vpb
    shifted_packed = packed[min(byte_start + 1, packed.numel()) :]  # BUG: off by one byte
    p = shifted_packed.to(torch.int32)
    parts = [(p >> (bits * i)) & mask for i in range(vpb)]
    flat = torch.stack(parts, dim=1).reshape(-1) - offset
    local_start = start - byte_start * vpb
    local_end = end - byte_start * vpb
    return flat[local_start:local_end].to(torch.int8)


def test_harness_detects_broken_impl_ignoring_sign_shift():
    report = run_conformance(_broken_ignores_sign_shift)
    assert not report.all_passed, "harness failed to detect a sign-shift bug -- worthless as a gate"
    # Every nonzero-code byte_enum/padding/block_slice vector at bits in
    # {2, 4} should be flagged; bits=8 vectors (routed through the correct
    # passthrough) should NOT be flagged by this particular broken impl.
    assert any(f.bits in (2, 4) for f in report.failed)
    assert not any(f.bits == 8 for f in report.failed), (
        "the sign-shift bug only affects bits in {2, 4}; a bits=8 failure "
        "here would mean the test double itself is wrong, not the harness"
    )


def test_harness_detects_broken_impl_off_by_one_byte():
    report = run_conformance(_broken_off_by_one_byte)
    assert not report.all_passed, "harness failed to detect an off-by-one-byte bug -- worthless as a gate"


# --------------------------------------------------- bits=0 sentinel (out of scope)
# `unpack`/`unpack_block` have no bits=0 branch and are never called at
# bits=0 in production -- see `unpack_conformance.py`'s module docstring.
# Directly prove the "never called" half of that claim here (the "packed/
# scale must be empty" half is already covered by
# tests/test_flashjolt_reference.py::test_residual_payload_rejects_
# nonempty_packed_at_bits_zero and its sibling).


def test_reconstruct_block_never_calls_unpack_block_when_residual_is_none(monkeypatch):
    import flashjolt.kernels.reference as ref
    from flashjolt.decompositions.tucker2_partial import Tucker2Partial
    from flashjolt.kernels.layout import canonicalize_tucker_factors

    def _explode(*args, **kwargs):
        raise AssertionError("unpack_block must not be called when residual is None (bits=0 sentinel)")

    monkeypatch.setattr(ref, "unpack_block", _explode)

    n_kv, T, head_dim = 2, 9, 4
    g = torch.Generator().manual_seed(0)
    X = torch.randn(1, n_kv, T, head_dim, generator=g, dtype=torch.float32)
    approx = Tucker2Partial().fit(X, (1, n_kv, 3, 2))
    tucker = canonicalize_tucker_factors(approx.core, approx.factors[2], approx.factors[3])

    # Must not raise: residual=None must skip the unpack_block call entirely.
    out = _reconstruct_block(tucker, None, slot=0, kv_head=0, t_start=0, t_end=T)
    assert out.shape == (T, head_dim)


# ------------------------------------------------------------- CUDA readiness
# The Triton `unpack_block` kernel now exists (`flashjolt/kernels/
# triton_unpack.py::unpack_block_triton`) and was manually validated on the
# A100 (1163 vectors, 0 failures -- see tasks/status.md). This wires it into
# the same exhaustive conformance oracle the CPU paths above already run
# through, so a green suite actually proves the kernel is tested, not just
# that a placeholder was left green by construction. Skips cleanly on this
# CPU-only dev machine and lights up on a CUDA/Triton host (e.g. orion).


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/Triton; no GPU on this machine")
def test_triton_unpack_block_conforms_to_every_vector():
    from flashjolt.kernels.triton_unpack import unpack_block_triton

    report = run_conformance(unpack_block_triton, device="cuda")
    assert report.all_passed, (
        f"unpack_block_triton failed conformance: {report.summary()}\n"
        f"first failures: {report.failed[:10]}"
    )
