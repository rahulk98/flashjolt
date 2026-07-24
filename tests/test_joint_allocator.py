"""Tests for the JointTuckerJLAllocator (`tucker+jl_joint`).

Ported from the thesis repo's `tests/test_joint_allocator.py`. That source
file also covered `CompressionConfig`/`compress()` round-trip and
config-validation cases (`test_pipeline_round_trip`, `test_joint_vs_
sequential`, `test_config_validation_blocks_misuse`) -- all three exercised
the offline compression pipeline (`kv_compress.compress`/`CompressionConfig`),
which this library deliberately dropped (flashjolt only ships the runtime
`CompressedKVCache` path). Those three tests have no equivalent here and were
dropped rather than mechanically ported against a pipeline that no longer
exists; the pure-allocator tests below (no pipeline dependency) are ported
unchanged.
"""
from __future__ import annotations

import torch

from flashjolt.allocation import JointTuckerJLAllocator
from flashjolt.allocation.base import BudgetSpec
from flashjolt.decompositions import REGISTRY as DEC_REG


def _decomp():
    return DEC_REG["tucker2_partial"]()


def test_eps2_calibration_monotone() -> None:
    """eps^2(8) < eps^2(4) < eps^2(2) < eps^2(0)=1 on the synthetic Gaussian calibration."""
    alloc = JointTuckerJLAllocator()
    eps2 = alloc._calibrate_eps2(last_dim=64)
    assert eps2[0] == 1.0
    assert eps2[8] < eps2[4] < eps2[2] < eps2[0], f"non-monotone eps^2: {eps2}"


def test_budget_extremes() -> None:
    """Tight budget -> bits=0 everywhere; loose budget -> ranks at active max.

    Note: with Tucker2Partial at full active ranks the decomposition is exact
    (tail=0), so a residual provides no error reduction and the allocator
    correctly leaves b=0 -- adding bits would just waste bytes.
    """
    alloc = JointTuckerJLAllocator()
    g = torch.Generator(device="cpu").manual_seed(0)
    groups = [torch.randn(1, 4, 64, 32, generator=g) for _ in range(2)]
    decomp = _decomp()

    # Very tight budget -- even minimal Tucker barely fits, no room for residual.
    tight = BudgetSpec(mode="ratio", value=20.0, dtype_bytes=2)
    _, bits_tight = alloc._run_joint(groups, tight, decomp)
    assert all(b == 0 for b in bits_tight), f"tight budget should pick b=0; got {bits_tight}"

    # Very loose budget -- allocator should push active ranks to max.
    loose = BudgetSpec(mode="ratio", value=0.5, dtype_bytes=2)
    ranks_loose, _ = alloc._run_joint(groups, loose, decomp)
    for g_idx, ranks in enumerate(ranks_loose):
        max_r = decomp.max_ranks(tuple(groups[g_idx].shape))
        for m in (2, 3):
            assert ranks[m] == max_r[m], (
                f"loose budget group {g_idx} mode {m}: rank={ranks[m]} != max={max_r[m]}"
            )


def test_bit_distribution_sensible() -> None:
    """Heavy-tail group should get more bits than near-rank-1 group at the same budget."""
    alloc = JointTuckerJLAllocator()
    g = torch.Generator(device="cpu").manual_seed(0)
    # Group 0: full-rank Gaussian (heavy tail).
    heavy = torch.randn(1, 4, 64, 32, generator=g)
    # Group 1: rank-1-ish along token mode (mostly recoverable by Tucker).
    u = torch.randn(1, 4, 64, 1, generator=g)
    v = torch.randn(1, 4, 1, 32, generator=g)
    light = u * v
    groups = [heavy, light]

    budget = BudgetSpec(mode="ratio", value=3.0, dtype_bytes=2)
    _, bits = alloc._run_joint(groups, budget, _decomp())
    assert bits[0] >= bits[1], (
        f"heavy-tail group should get >= bits than rank-1 group; got heavy={bits[0]}, light={bits[1]}"
    )
