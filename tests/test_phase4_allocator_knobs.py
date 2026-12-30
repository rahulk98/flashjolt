from __future__ import annotations

import torch

from flashjolt.allocation import JointTuckerJLAllocator
from flashjolt.allocation.base import BudgetSpec
from flashjolt.decompositions import Tucker2Partial


def _decomp():
    return Tucker2Partial()


def _kv_groups(seed: int = 0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    k = [torch.randn(1, 4, 64, 32, generator=g) for _ in range(2)]
    v = [torch.randn(1, 4, 64, 32, generator=g) for _ in range(2)]
    return k, v


def _budget(ratio: float = 3.0):
    return BudgetSpec(mode="ratio", value=ratio, dtype_bytes=2)


def test_defaults_byte_identical() -> None:
    k, v = _kv_groups()
    base = JointTuckerJLAllocator()
    explicit = JointTuckerJLAllocator(
        force_bits=None, uniform_rank=False, couple_kv=True
    )
    a = base.allocate_joint_with_bits(k, v, _budget(), _decomp())
    b = explicit.allocate_joint_with_bits(k, v, _budget(), _decomp())
    assert a == b, f"explicit defaults diverge from production path:\n{a}\n{b}"
    print(f"  defaults identical: ranks_k={a[0]} bits_k={a[2]} bits_v={a[3]}")


def test_force_bits_pins_every_group() -> None:
    k, v = _kv_groups()
    for fb in (0, 2, 4, 8):
        alloc = JointTuckerJLAllocator(force_bits=fb)
        budget = _budget(1.5) if fb == 8 else _budget()
        _, _, bits_k, bits_v = alloc.allocate_joint_with_bits(
            k, v, budget, _decomp()
        )
        all_bits = list(bits_k) + list(bits_v)
        assert all(b == fb for b in all_bits), (
            f"force_bits={fb} did not pin bits; got {all_bits}"
        )
    print("  force_bits pins all group bits for 0/2/4/8")


def test_force_bits_validation() -> None:
    for bad in (1, 3, 5, 16):
        try:
            JointTuckerJLAllocator(force_bits=bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for force_bits={bad}")
    print("  force_bits validation OK")


def test_couple_kv_false_decouples_k_from_v() -> None:
    k, v1 = _kv_groups(seed=0)
    _, v2 = _kv_groups(seed=99)

    indep = JointTuckerJLAllocator(couple_kv=False)
    rk1, _, bk1, _ = indep.allocate_joint_with_bits(k, v1, _budget(), _decomp())
    rk2, _, bk2, _ = indep.allocate_joint_with_bits(k, v2, _budget(), _decomp())
    assert rk1 == rk2 and bk1 == bk2, (
        f"couple_kv=False: K allocation changed with V: {rk1}/{bk1} vs {rk2}/{bk2}"
    )
    print(f"  couple_kv=False: K invariant to V (ranks_k={rk1}, bits_k={bk1})")


def test_uniform_rank_shares_profile_across_groups() -> None:
    g = torch.Generator(device="cpu").manual_seed(0)
    heavy = torch.randn(1, 4, 64, 32, generator=g)
    u = torch.randn(1, 4, 64, 1, generator=g)
    w = torch.randn(1, 4, 1, 32, generator=g)
    light = u * w
    groups = [heavy, light]

    alloc = JointTuckerJLAllocator(uniform_rank=True)
    ranks, _ = alloc._run_joint(groups, _budget(), _decomp())
    for m in (2, 3):
        vals = {ranks[g_idx][m] for g_idx in range(len(groups))}
        assert len(vals) == 1, f"uniform_rank mode {m} not shared: {vals}"
    print(f"  uniform_rank shares active-mode ranks: {ranks}")
