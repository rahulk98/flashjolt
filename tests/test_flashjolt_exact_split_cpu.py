import pytest
import torch
from _triton_cpu_shim import shimmed_kernel


@pytest.fixture(scope="module")
def shim():
    with shimmed_kernel() as kernel:
        yield kernel


def _wide_fp32(shape, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=g) * torch.exp2(torch.randint(-30, 30, shape, generator=g).float())


def test_split3_parts_are_bf16_and_sum_exactly(shim):
    x = _wide_fp32((64, 48), 0)
    hi, mid, lo = shim._split3(x)
    assert hi.dtype == mid.dtype == lo.dtype == torch.bfloat16
    assert torch.equal(hi.double() + mid.double() + lo.double(), x.double())


def test_split3_handles_zero_and_exact_bf16(shim):
    x = torch.tensor([[0.0, 1.0, -0.5, 3.0]])
    hi, mid, lo = shim._split3(x)
    assert torch.equal(hi.float(), x)
    assert not mid.float().any() and not lo.float().any()


def test_dot_split_rhs_matches_fp64(shim):
    g = torch.Generator().manual_seed(1)
    a = torch.randint(-128, 128, (32, 64), generator=g).float().to(torch.bfloat16)
    b = torch.randn(64, 48, generator=g)
    got = shim._dot_split_rhs(a, b).double()
    ref = a.double() @ b.double()
    assert ((got - ref).norm() / ref.norm()).item() < 1e-6


def test_dot_split_lhs_matches_fp64(shim):
    g = torch.Generator().manual_seed(2)
    a = torch.rand(16, 64, generator=g)
    b = torch.randn(64, 32, generator=g).to(torch.bfloat16)
    got = shim._dot_split_lhs(a, b).double()
    ref = a.double() @ b.double()
    assert ((got - ref).norm() / ref.norm()).item() < 1e-6
