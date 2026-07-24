"""Sanity tests for the residual encoder.

Run directly:  python codebase/tests/test_residuals.py
The bar is intentionally weak (rel_err < 1.0): a residual encoder that destroys
more energy than it stores is strictly worse than `none` and should not exist.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

from flashjolt.residuals import JLRotatedResidual


def _rel_err(E: torch.Tensor, E_hat: torch.Tensor) -> float:
    num = torch.linalg.vector_norm((E - E_hat).to(torch.float32))
    den = torch.linalg.vector_norm(E.to(torch.float32))
    return float(num / den) if float(den) > 0 else 0.0


def _gaussian_residual(shape: tuple[int, ...], seed: int = 0) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(*shape, generator=g, dtype=torch.float32)


def _heavy_tail_residual(shape: tuple[int, ...], seed: int = 0) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    base = torch.randn(*shape, generator=g, dtype=torch.float32)
    spike_mask = (torch.rand(*shape, generator=g) < 0.005).to(torch.float32)
    spikes = torch.randn(*shape, generator=g, dtype=torch.float32) * 20.0
    return base + spike_mask * spikes


def test_default_4bit_round_trip_under_threshold() -> None:
    """Default config is 4-bit; verify it actually compresses without destroying signal."""
    shape = (8, 512, 128)
    for label, E in [("gaussian", _gaussian_residual(shape)),
                     ("heavy_tail", _heavy_tail_residual(shape))]:
        enc = JLRotatedResidual(seed=0)  # default bits=4
        decoded = enc.decode(enc.encode(E))
        assert decoded.shape == E.shape
        err = _rel_err(E, decoded)
        assert err < 0.5, f"default(4b) {label}: rel_err={err:.4f} >= 0.5"
        print(f"  default 4b  {label:11s}  rel_err={err:.4f}")


def test_bits_param_still_works_for_internal_callers() -> None:
    """The encoder ctor still accepts bits ∈ {2, 4, 8} for the future joint allocator."""
    E = _gaussian_residual((8, 512, 128), seed=1)
    errs = {}
    for bits in (2, 4, 8):
        enc = JLRotatedResidual(bits=bits, seed=0)
        errs[bits] = _rel_err(E, enc.decode(enc.encode(E)))
    assert errs[8] < errs[4] < errs[2], f"monotonicity broken: {errs}"
    print(f"  bit-monotonicity: {errs}")


def test_footprint_matches_actual() -> None:
    shape = (8, 512, 128)
    E = _gaussian_residual(shape)
    for bits in (2, 4, 8):
        enc = JLRotatedResidual(bits=bits, seed=0)
        encoded = enc.encode(E)
        expected = enc.expected_footprint_bytes(shape)
        assert encoded.nbytes == expected, (
            f"bits={bits}: actual={encoded.nbytes} expected={expected}"
        )
    print("  footprint matches expected_footprint_bytes")


def main() -> int:
    tests = [
        test_default_4bit_round_trip_under_threshold,
        test_bits_param_still_works_for_internal_callers,
        test_footprint_matches_actual,
    ]
    failed = 0
    for t in tests:
        print(f"\n[{t.__name__}]")
        try:
            t()
        except AssertionError as e:
            failed += 1
            print(f"  FAIL: {e}")
    print(f"\n{'=' * 60}\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
