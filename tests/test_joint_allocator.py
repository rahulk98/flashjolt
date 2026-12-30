from __future__ import annotations

import pytest
import torch

from flashjolt.allocation import DEFAULT_BIT_MENU, JointTuckerJLAllocator
from flashjolt.allocation.base import BudgetSpec
from flashjolt.allocation.memory import mem_tucker4d_compressed
from flashjolt.decompositions import Tucker2Partial


def _decomp():
    return Tucker2Partial()


def test_eps2_calibration_monotone() -> None:
    alloc = JointTuckerJLAllocator()
    eps2 = alloc._calibrate_eps2(last_dim=64)
    assert eps2[0] == 1.0
    assert eps2[8] < eps2[4] < eps2[2] < eps2[0], f"non-monotone eps^2: {eps2}"


def test_default_bit_menu_excludes_zero() -> None:
    assert DEFAULT_BIT_MENU == (2, 4, 8)
    assert JointTuckerJLAllocator().bit_menu == (2, 4, 8)
    with pytest.raises(ValueError):
        JointTuckerJLAllocator(bit_menu=())


def test_budget_extremes() -> None:
    g = torch.Generator(device="cpu").manual_seed(0)
    groups = [torch.randn(1, 4, 64, 32, generator=g) for _ in range(2)]
    decomp = _decomp()

    tight = BudgetSpec(mode="ratio", value=20.0, dtype_bytes=2)
    alloc_withzero = JointTuckerJLAllocator(bit_menu=(0, 2, 4, 8))
    _, bits_tight = alloc_withzero._run_joint(groups, tight, decomp)
    assert all(b == 0 for b in bits_tight), f"tight budget should pick b=0; got {bits_tight}"

    alloc = JointTuckerJLAllocator()
    with pytest.raises(ValueError, match="Budget infeasible"):
        alloc._run_joint(groups, tight, decomp)

    loose = BudgetSpec(mode="ratio", value=0.5, dtype_bytes=2)
    ranks_loose, bits_loose = alloc._run_joint(groups, loose, decomp)
    assert all(b in (2, 4, 8) for b in bits_loose)
    for g_idx, ranks in enumerate(ranks_loose):
        max_r = decomp.max_ranks(tuple(groups[g_idx].shape))
        for m in (2, 3):
            assert ranks[m] == max_r[m], (
                f"loose budget group {g_idx} mode {m}: rank={ranks[m]} != max={max_r[m]}"
            )


def test_bit_distribution_sensible() -> None:
    alloc = JointTuckerJLAllocator()
    g = torch.Generator(device="cpu").manual_seed(0)
    heavy = torch.randn(1, 4, 64, 32, generator=g)
    u = torch.randn(1, 4, 64, 1, generator=g)
    v = torch.randn(1, 4, 1, 32, generator=g)
    light = u * v
    groups = [heavy, light]

    budget = BudgetSpec(mode="ratio", value=3.0, dtype_bytes=2)
    _, bits = alloc._run_joint(groups, budget, _decomp())
    assert bits[0] >= bits[1], (
        f"heavy-tail group should get >= bits than rank-1 group; got heavy={bits[0]}, light={bits[1]}"
    )


def test_joint_bisection_never_exceeds_byte_budget() -> None:
    g = torch.Generator(device="cpu").manual_seed(0)
    groups = [torch.randn(1, 4, 48, 16, generator=g) for _ in range(3)]
    decomp = _decomp()

    alloc = JointTuckerJLAllocator()
    for ratio in (1.5, 2.5, 3.5):
        budget = BudgetSpec(mode="ratio", value=ratio, dtype_bytes=2)
        ranks, bits = alloc._run_joint(groups, budget, decomp)
        assert all(b in (2, 4, 8) for b in bits)
        total = sum(
            mem_tucker4d_compressed(ranks[i], tuple(groups[i].shape), 2)
            + alloc._residual_bytes(bits[i], tuple(groups[i].shape))
            for i in range(len(groups))
        )
        target = int(sum(x.numel() * 2 for x in groups) / ratio)
        assert total <= target, f"ratio {ratio}: {total} > {target}"
