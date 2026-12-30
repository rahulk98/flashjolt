import pytest
import torch
from _triton_cpu_shim import shimmed_kernel
from test_flashjolt_kernel_cpu import _call, _run

from flashjolt.kernels.layout import TuckerGroupFactors
from flashjolt.integration.pre_rope_capture import apply_rope_to_k
from flashjolt.residuals._quant import unpack

D, R_V, N_REP = 64, 100, 2
BLOCK_H, BLOCK_E, BLOCK_T, BLOCK_D, BLOCK_RV = 16, 32, 32, 64, 128
BLOCK_RK, BLOCK_DI = 16, 32


@pytest.fixture(scope="module")
def shim():
    with shimmed_kernel() as kernel:
        yield kernel


def _bf16(t):
    return TuckerGroupFactors(
        core=t.core.to(torch.bfloat16), token_factor=t.token_factor.to(torch.bfloat16),
        feature_factor=t.feature_factor.to(torch.bfloat16),
    )


def _record(shim, r_v, bf16_factors=True):
    c = _call(shim, d=D, r_v=r_v, n_rep=N_REP, T=100, bits_k=4, bits_v=8)
    if bf16_factors:
        c.tucker_k, c.tucker_v = _bf16(c.tucker_k), _bf16(c.tucker_v)
    c.query = c.query.to(torch.bfloat16)
    seen = []
    real = shim.tl.dot

    def record(a, b, *args, **kwargs):
        seen.append((tuple(a.shape), tuple(b.shape), a.dtype, b.dtype))
        return real(a, b, *args, **kwargs)

    shim.tl.dot = record
    try:
        _run(shim, c, N_REP, D ** -0.5, precision="ieee")
    finally:
        shim.tl.dot = real
    return seen


@pytest.fixture(scope="module")
def dots(shim):
    return _record(shim, R_V)


@pytest.fixture(scope="module")
def narrow_dots(shim):
    return _record(shim, 10)


@pytest.fixture(scope="module")
def fp32_factor_dots(shim):
    return _record(shim, R_V, bf16_factors=False)


def _stage(dots, a_shape, b_shape):
    hits = [(a, b) for sa, sb, a, b in dots if sa == a_shape and sb == b_shape]
    assert hits
    return hits


def test_k_low_rank_dots_take_bf16_operands(dots):
    assert all(a == b == torch.bfloat16 for a, b in _stage(dots, (BLOCK_T, BLOCK_RK), (BLOCK_RK, BLOCK_E)))


def test_k_residual_dots_take_bf16_operands(dots):
    assert all(a == b == torch.bfloat16 for a, b in _stage(dots, (BLOCK_T, BLOCK_DI), (BLOCK_DI, BLOCK_E)))


def test_scores_dots_take_bf16_operands(dots):
    assert all(a == b == torch.bfloat16 for a, b in _stage(dots, (BLOCK_H, BLOCK_E), (BLOCK_E, BLOCK_T)))


def test_fp32_factors_with_bf16_query_keep_every_dot_fp32(fp32_factor_dots):
    assert fp32_factor_dots
    assert all(a == b == torch.float32 for _, _, a, b in fp32_factor_dots)


def test_v_rank_update_dots_take_bf16_operands(dots):
    assert all(a == b == torch.bfloat16 for a, b in _stage(dots, (BLOCK_H, BLOCK_T), (BLOCK_T, BLOCK_RV)))


def test_v_residual_dots_take_bf16_operands(dots):
    assert all(a == b == torch.bfloat16 for a, b in _stage(dots, (BLOCK_H, BLOCK_T), (BLOCK_T, BLOCK_D)))


def test_narrow_v_rank_keeps_fp32_v_dots(narrow_dots):
    assert all(a == b == torch.float32 for a, b in _stage(narrow_dots, (BLOCK_H, BLOCK_T), (BLOCK_T, 16)))
    assert all(a == b == torch.float32 for a, b in _stage(narrow_dots, (BLOCK_H, BLOCK_T), (BLOCK_T, BLOCK_D)))


def _dense64(t, res, slot):
    x = torch.einsum("tr,hrd->htd", t.token_factor.double(), t.absorbed_core()[slot].double())
    if res is not None:
        n_kv, T, d = res.orig_shape
        codes = unpack(res.packed, res.bits, res.numel).double().reshape(n_kv, T, d)
        x = x + (codes * res.scale.double().unsqueeze(-1)) @ res.rotation.double()
    return x


@pytest.mark.parametrize("T,tail,r_v", [(100, 3, R_V), (130, 0, 10), (64, 5, 70)])
def test_exact_path_matches_fp64_reference(shim, T, tail, r_v):
    c = _call(shim, d=D, r_v=r_v, n_rep=N_REP, T=T, tail=tail, bits_k=4, bits_v=8, dtype=torch.bfloat16)
    c.tucker_k, c.tucker_v = _bf16(c.tucker_k), _bf16(c.tucker_v)
    got = _run(shim, c, N_REP, D ** -0.5, precision="ieee").double()
    k = apply_rope_to_k(_dense64(c.tucker_k, c.residual_k, c.slot)[None], c.cos.double()[None], c.sin.double()[None], unsqueeze_dim=1)[0]
    v = _dense64(c.tucker_v, c.residual_v, c.slot)
    if tail:
        k, v = torch.cat([k, c.tail_k.double()], 1), torch.cat([v, c.tail_v.double()], 1)
    q = c.query.double().view(k.shape[0], N_REP, D)
    ref = torch.einsum("hrt,htd->hrd", torch.softmax(torch.einsum("hrd,htd->hrt", q, k) * D ** -0.5, -1), v).reshape(-1, D)
    assert ((got - ref).norm() / ref.norm()).item() < 1e-5
