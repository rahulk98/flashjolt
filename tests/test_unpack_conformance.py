from __future__ import annotations

import sys
from pathlib import Path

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


def test_generate_conformance_vectors_counts():
    vectors = generate_conformance_vectors()
    by_cat: dict[str, list[ConformanceVector]] = {}
    for v in vectors:
        by_cat.setdefault(v.category, []).append(v)

    assert len(by_cat["byte_enum"]) == 256 * len(VALID_UNPACK_BITS)
    for bits in VALID_UNPACK_BITS:
        assert sum(1 for v in by_cat["byte_enum"] if v.bits == bits) == 256

    assert len(by_cat["padding"]) == 4 + 2 + 1

    def n_pairs(numel: int) -> int:
        return (numel + 1) * (numel + 2) // 2

    expected_block_slice = (
        n_pairs(12) + n_pairs(10) + n_pairs(8)
        + n_pairs(13) + n_pairs(11)
    )
    assert len(by_cat["block_slice"]) == expected_block_slice

    assert len(by_cat["empty"]) == len(VALID_UNPACK_BITS)

    assert len(by_cat["multi_block"]) == 6 * len(VALID_UNPACK_BITS)

    assert len(by_cat["large_offset"]) == 1 + 3 * len(VALID_UNPACK_BITS)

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
    vectors = {v.packed[0]: v for v in generate_conformance_vectors() if v.category == "byte_enum" and v.bits == 8}
    assert vectors[0].expected == [0]
    assert vectors[127].expected == [127]
    assert vectors[128].expected == [-128]
    assert vectors[255].expected == [-1]


def test_byte_enum_bits4_offset_boundary():
    vectors = {v.packed[0]: v for v in generate_conformance_vectors() if v.category == "byte_enum" and v.bits == 4}
    assert vectors[0x88].expected == [0, 0]
    assert vectors[0x0F].expected == [7, -8]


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
    unpack_report = run_conformance(unpack_adapter(unpack))
    block_report = run_conformance(unpack_block)
    assert unpack_report.all_passed and block_report.all_passed


def _broken_ignores_sign_shift(packed: torch.Tensor, bits: int, total_numel: int, start: int, end: int) -> torch.Tensor:
    if bits == 8:
        return packed[start:end].to(torch.int8)
    vpb = 8 // bits
    mask = (1 << bits) - 1
    p = packed.to(torch.int32)
    parts = [(p >> (bits * i)) & mask for i in range(vpb)]
    flat = torch.stack(parts, dim=1).reshape(-1)
    return flat[start:end].to(torch.int8)


def _broken_off_by_one_byte(packed: torch.Tensor, bits: int, total_numel: int, start: int, end: int) -> torch.Tensor:
    if bits == 8:
        shifted_start = min(start + 1, packed.numel())
        shifted_end = min(end + 1, packed.numel())
        return packed[shifted_start:shifted_end].to(torch.int8)
    vpb = 8 // bits
    offset = 1 << (bits - 1)
    mask = (1 << bits) - 1
    byte_start = start // vpb
    shifted_packed = packed[min(byte_start + 1, packed.numel()) :]
    p = shifted_packed.to(torch.int32)
    parts = [(p >> (bits * i)) & mask for i in range(vpb)]
    flat = torch.stack(parts, dim=1).reshape(-1) - offset
    local_start = start - byte_start * vpb
    local_end = end - byte_start * vpb
    return flat[local_start:local_end].to(torch.int8)


def test_harness_detects_broken_impl_ignoring_sign_shift():
    report = run_conformance(_broken_ignores_sign_shift)
    assert not report.all_passed, "harness failed to detect a sign-shift bug -- worthless as a gate"
    assert any(f.bits in (2, 4) for f in report.failed)
    assert not any(f.bits == 8 for f in report.failed), (
        "the sign-shift bug only affects bits in {2, 4}; a bits=8 failure "
        "here would mean the test double itself is wrong, not the harness"
    )


def test_harness_detects_broken_impl_off_by_one_byte():
    report = run_conformance(_broken_off_by_one_byte)
    assert not report.all_passed, "harness failed to detect an off-by-one-byte bug -- worthless as a gate"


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

    out = _reconstruct_block(tucker, None, slot=0, kv_head=0, t_start=0, t_end=T)
    assert out.shape == (T, head_dim)


