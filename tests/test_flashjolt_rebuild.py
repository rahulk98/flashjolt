import pytest
import torch
from helpers import make_residual as _residual, make_rope as _rope, make_tucker as _tucker

from flashjolt.kernels import reference
from flashjolt.kernels.rebuild import rebuild_all, rebuild_k, rebuild_v

RTOL, ATOL = 1e-5, 1e-6


def _case(n_kv=2, T=37, d=16, r=5, f=6, bits=4, slots=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    return _tucker(slots, n_kv, T, d, r, f, g), _residual(bits, n_kv, T, d, g, seed + 1), _rope(T, d)


@pytest.mark.parametrize("bits", [0, 2, 4, 8])
@pytest.mark.parametrize("T", [1, 37, 64, 70])
def test_rebuild_matches_the_reference_for_every_bit_width_and_token_count(bits, T):
    tucker, residual, (cos, sin) = _case(T=T, bits=bits)
    for slot in range(3):
        torch.testing.assert_close(
            rebuild_v(tucker, residual, slot, torch.float32),
            reference.reconstruct_dense(tucker, residual, slot), rtol=RTOL, atol=ATOL,
        )
        torch.testing.assert_close(
            rebuild_k(tucker, residual, slot, cos, sin, torch.float32),
            reference.reconstruct_dense_k_post_rope(tucker, residual, slot, cos, sin), rtol=RTOL, atol=ATOL,
        )


def test_rebuild_matches_when_the_residual_payload_has_zero_bits():
    tucker, _, (cos, sin) = _case(bits=4)
    empty = _residual(0, 2, 37, 16, torch.Generator().manual_seed(0), 0)
    assert empty is None
    torch.testing.assert_close(
        rebuild_v(tucker, None, 0, torch.float32), reference.reconstruct_dense(tucker, None, 0), rtol=RTOL, atol=ATOL
    )


@pytest.mark.parametrize("r,f", [(0, 6), (5, 0), (0, 0), (1, 1)])
def test_rebuild_handles_zero_and_unit_ranks(r, f):
    tucker, residual, (cos, sin) = _case(r=r, f=f, bits=2)
    torch.testing.assert_close(
        rebuild_v(tucker, residual, 1, torch.float32),
        reference.reconstruct_dense(tucker, residual, 1), rtol=RTOL, atol=ATOL,
    )
    torch.testing.assert_close(
        rebuild_k(tucker, residual, 1, cos, sin, torch.float32),
        reference.reconstruct_dense_k_post_rope(tucker, residual, 1, cos, sin), rtol=RTOL, atol=ATOL,
    )


def test_rebuild_ignores_rope_rows_beyond_the_sequence():
    tucker, residual, (cos, sin) = _case(T=37)
    cos_long, sin_long = _rope(100, 16)
    torch.testing.assert_close(
        rebuild_k(tucker, residual, 0, cos_long, sin_long, torch.float32),
        reference.reconstruct_dense_k_post_rope(tucker, residual, 0, cos_long[:37], sin_long[:37]),
        rtol=RTOL, atol=ATOL,
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_low_precision_output_is_the_fp32_rebuild_rounded_once(dtype):
    tucker, residual, (cos, sin) = _case(bits=8)
    got_k = rebuild_k(tucker, residual, 2, cos, sin, dtype)
    got_v = rebuild_v(tucker, residual, 2, dtype)
    assert got_k.dtype == got_v.dtype == dtype
    assert got_k.is_contiguous() and got_v.is_contiguous()
    assert torch.equal(got_k, rebuild_k(tucker, residual, 2, cos, sin, torch.float32).to(dtype))
    assert torch.equal(got_v, rebuild_v(tucker, residual, 2, torch.float32).to(dtype))


def test_rebuild_all_returns_one_k_v_pair_per_handle_in_order():
    from flashjolt.integration.compressed_cache import FlashJoltFactorHandle as Handle

    tk, rk, (cos, sin) = _case(seed=1, bits=4)
    tv, rv, _ = _case(seed=2, bits=2, r=3, f=4)
    handles = [Handle(tk, rk, tv, rv, slot) for slot in (2, 0, 1)]
    out = rebuild_all(handles, cos, sin, torch.float32)
    assert len(out) == 3
    for (k, v), h in zip(out, handles):
        torch.testing.assert_close(
            k, reference.reconstruct_dense_k_post_rope(h.tucker_k, h.residual_k, h.slot, cos, sin), rtol=RTOL, atol=ATOL
        )
        torch.testing.assert_close(v, reference.reconstruct_dense(h.tucker_v, h.residual_v, h.slot), rtol=RTOL, atol=ATOL)


def test_tf32_flag_runs_and_restores_the_global_matmul_setting():
    tucker, residual, (cos, sin) = _case()
    before = torch.backends.cuda.matmul.allow_tf32
    got = rebuild_v(tucker, residual, 0, torch.float32, tf32=True)
    assert torch.backends.cuda.matmul.allow_tf32 == before
    torch.testing.assert_close(got, reference.reconstruct_dense(tucker, residual, 0), rtol=1e-2, atol=1e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("tf32,tol", [(False, 1e-4), (True, 5e-3)])
def test_gpu_rebuild_matches_the_reference_at_production_like_size(tf32, tol):
    g = torch.Generator().manual_seed(0)
    T, d, n_kv = 2048, 128, 8
    tucker = _tucker(2, n_kv, T, d, 128, 32, g)
    residual = _residual(4, n_kv, T, d, g, 1)
    cos, sin = _rope(T, d)
    dev = torch.device("cuda")
    tucker_d = type(tucker)(tucker.core.to(dev), tucker.token_factor.to(dev), tucker.feature_factor.to(dev))
    residual_d = type(residual)(
        residual.packed.to(dev), residual.scale.to(dev), residual.bits, residual.numel,
        residual.rotation.to(dev), residual.orig_shape,
    )
    expected = reference.reconstruct_dense_k_post_rope(tucker, residual, 1, cos, sin)
    got = rebuild_k(tucker_d, residual_d, 1, cos.to(dev), sin.to(dev), torch.float32, tf32=tf32)
    scale = expected.abs().max()
    assert (got.cpu() - expected).abs().max() / scale < tol


def _full_size_copies(fn, shape):
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as prof:
        fn()
    return sum(1 for e in prof.events() if e.name == "aten::copy_" and e.input_shapes and e.input_shapes[0] == list(shape))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_v_output_is_produced_with_at_most_one_full_size_copy(dtype):
    tucker, _, _ = _case(bits=0)
    shape = (2, 37, 16)
    rebuild_v(tucker, None, 0, dtype)
    copies = _full_size_copies(lambda: rebuild_v(tucker, None, 0, dtype), shape)
    assert copies <= 1


def test_k_output_is_produced_with_at_most_one_full_size_copy_after_rope():
    tucker, _, (cos, sin) = _case(bits=0)
    rebuild_k(tucker, None, 0, cos, sin, torch.bfloat16)
    copies = _full_size_copies(lambda: rebuild_k(tucker, None, 0, cos, sin, torch.bfloat16), (2, 37, 16))
    assert copies <= 1


def test_rebuild_upcasts_bf16_factors_and_matches_the_reference_on_the_upcast_values():
    from flashjolt.kernels import store
    from flashjolt.integration.compressed_cache import FlashJoltFactorHandle as Handle

    tk, rk, (cos, sin) = _case(seed=1, bits=4)
    tv, rv, _ = _case(seed=2, bits=2, r=3, f=4)
    handles = [Handle(tk, rk, tv, rv, slot) for slot in (2, 0, 1)]
    quantized = store.bf16_factors(handles)
    assert quantized[0].tucker_k.core.dtype == torch.bfloat16
    exact = [
        Handle(*(type(t)(t.core.float(), t.token_factor.float(), t.feature_factor.float()) for t in (h.tucker_k,)),
               h.residual_k,
               type(h.tucker_v)(h.tucker_v.core.float(), h.tucker_v.token_factor.float(), h.tucker_v.feature_factor.float()),
               h.residual_v, h.slot)
        for h in quantized
    ]
    for (k, v), h in zip(rebuild_all(quantized, cos, sin, torch.float32), exact):
        torch.testing.assert_close(
            k, reference.reconstruct_dense_k_post_rope(h.tucker_k, h.residual_k, h.slot, cos, sin), rtol=RTOL, atol=ATOL
        )
        torch.testing.assert_close(v, reference.reconstruct_dense(h.tucker_v, h.residual_v, h.slot), rtol=RTOL, atol=ATOL)
    out = rebuild_all(quantized, cos, sin, torch.bfloat16)
    assert out[0][0].dtype == out[0][1].dtype == torch.bfloat16


def test_rebuild_all_upcasts_each_shared_group_once_even_with_distinct_group_objects_per_layer():
    from flashjolt.kernels import rebuild as rebuild_module
    from flashjolt.kernels import store
    from flashjolt.kernels.layout import TuckerGroupFactors
    from flashjolt.integration.compressed_cache import FlashJoltFactorHandle as Handle

    tk, rk, (cos, sin) = _case(seed=1, bits=4)
    tv, rv, _ = _case(seed=2, bits=2, r=3, f=4)
    shared = store.bf16_factors([Handle(tk, rk, tv, rv, 0)])[0]

    def own(t):
        return TuckerGroupFactors(t.core, t.token_factor, t.feature_factor)

    handles = [Handle(own(shared.tucker_k), rk, own(shared.tucker_v), rv, slot) for slot in (0, 1, 2)]
    assert len({id(h.tucker_k) for h in handles}) == 3
    upcasts = []
    real = rebuild_module._as_fp32

    def counting(t):
        if t.core.dtype != torch.float32:
            upcasts.append(id(t))
        return real(t)

    rebuild_module._as_fp32 = counting
    try:
        out = rebuild_all(handles, cos, sin, torch.float32)
    finally:
        rebuild_module._as_fp32 = real
    assert len(upcasts) == 2 and len(out) == 3
