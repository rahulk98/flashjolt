import dataclasses
from types import SimpleNamespace

import pytest
import torch
from _triton_cpu_shim import shimmed_kernel

from flashjolt.kernels import kernel as real_kernel
from flashjolt.kernels.layout import TuckerGroupFactors, canonicalize_residual_payload
from flashjolt.residuals.jl_rotated import JLRotatedResidual


@pytest.fixture(scope="module")
def shim():
    with shimmed_kernel() as kernel:
        yield kernel


def _rope(T, d):
    pos = torch.arange(T, dtype=torch.float32)
    inv = 1.0 / (10000 ** (torch.arange(0, d, 2, dtype=torch.float32) / d))
    emb = torch.cat([torch.outer(pos, inv)] * 2, dim=-1)
    return emb.cos(), emb.sin()


def _residual(bits, n_kv, T, d, g, seed):
    if bits == 0:
        return None
    enc = JLRotatedResidual(bits=bits, seed=seed)
    p = enc.encode(torch.randn(n_kv, T, d, generator=g) * 0.3).payload
    return canonicalize_residual_payload(
        packed=p.packed, scale=p.scale, bits=p.bits, numel=p.numel,
        rotation=enc._rotation(d, p.packed.device, torch.float32), orig_shape=(n_kv, T, d),
    )


def _tucker(slots, n_kv, T, d, r, f, g):
    return TuckerGroupFactors(
        core=torch.randn(slots, n_kv, r, f, generator=g) / r ** 0.5,
        token_factor=torch.randn(T, r, generator=g),
        feature_factor=torch.randn(d, f, generator=g) / f ** 0.5,
    )


def _call(kernel, n_kv=2, n_rep=2, T=70, d=32, r_k=5, f_k=9, r_v=3, f_v=7, bits_k=8, bits_v=4,
          tail=0, qpos=None, slots=2, slot=1, seed=0, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    cos, sin = _rope(T, d)
    tail_k = torch.randn(n_kv, tail, d, generator=g).to(dtype) if tail else None
    tail_v = torch.randn(n_kv, tail, d, generator=g).to(dtype) if tail else None
    return kernel.FusedDecodeCall(
        _tucker(slots, n_kv, T, d, r_k, f_k, g), _residual(bits_k, n_kv, T, d, g, seed + 1),
        _tucker(slots, n_kv, T, d, r_v, f_v, g), _residual(bits_v, n_kv, T, d, g, seed + 2),
        slot, cos, sin, torch.randn(n_kv * n_rep, d, generator=g).to(dtype),
        T + tail if qpos is None else qpos, tail_k, tail_v,
    )


def _args(c):
    return (c.tucker_k, c.residual_k, c.tucker_v, c.residual_v, c.slot, c.cos, c.sin, c.query, c.query_position)


def _reference(c, n_rep, sm_scale):
    return real_kernel.fused_decode_attention_cpu(
        *_args(c)[:7], c.query.float(), c.query_position, n_rep,
        tail_k=None if c.tail_k is None else c.tail_k.float(),
        tail_v=None if c.tail_v is None else c.tail_v.float(),
        sm_scale=sm_scale, causal=True,
    )


def _run(kernel, c, n_rep, sm_scale, **kwargs):
    return kernel.fused_decode_attention_triton(
        *_args(c), n_rep, tail_k=c.tail_k, tail_v=c.tail_v, sm_scale=sm_scale, causal=True, **kwargs
    )


PARITY = [
    dict(),
    dict(bits_k=0, bits_v=0),
    dict(bits_k=0, bits_v=8),
    dict(bits_k=8, bits_v=0),
    dict(bits_k=2, bits_v=2),
    dict(bits_k=4, bits_v=8),
    dict(tail=5),
    dict(tail=37, bits_v=0),
    dict(qpos=33),
    dict(qpos=0),
    dict(d=24),
    dict(d=16, T=33),
    dict(n_rep=4),
    dict(n_rep=1),
    dict(n_kv=3, n_rep=3),
    dict(slots=1, slot=0),
    dict(r_k=1, r_v=1, f_k=1, f_v=1),
    dict(r_k=252, r_v=20, T=260),
    dict(r_k=476, r_v=40, T=480, f_k=32),
    dict(r_v=300, T=320),
    dict(d=128, f_k=128, f_v=128, r_k=33, r_v=16, n_kv=2, n_rep=4, T=96, tail=3),
    dict(T=1),
]


@pytest.mark.parametrize("params", PARITY)
def test_fused_kernel_matches_normative_reference(shim, params):
    n_rep = params.get("n_rep", 2)
    sm_scale = params.get("d", 32) ** -0.5
    c = _call(shim, **params)
    torch.testing.assert_close(_run(shim, c, n_rep, sm_scale), _reference(c, n_rep, sm_scale), rtol=2e-4, atol=2e-4)


def test_rope_halves_use_each_half_of_the_tables(shim):
    c = _call(shim, tail=2)
    g = torch.Generator().manual_seed(9)
    c.cos = torch.rand(c.cos.shape, generator=g)
    c.sin = torch.rand(c.sin.shape, generator=g)
    torch.testing.assert_close(_run(shim, c, 2, 0.2), _reference(c, 2, 0.2), rtol=2e-4, atol=2e-4)


def test_bf16_query_and_tail_match_reference(shim):
    c = _call(shim, tail=4, dtype=torch.bfloat16)
    torch.testing.assert_close(_run(shim, c, 2, 0.2), _reference(c, 2, 0.2), rtol=2e-4, atol=2e-4)


def test_fully_masked_rows_return_zeros(shim):
    c = _call(shim, qpos=-1)
    assert torch.equal(_run(shim, c, 2, 0.2), torch.zeros(4, 32))


def test_handle_shares_one_absorbed_core_across_layers_of_a_group():
    from flashjolt.integration import CompressedCacheConfig, CompressedKVCache

    cache = CompressedKVCache(
        CompressedCacheConfig(target_compression_ratio=2.0, grouping="adaptive"), model=None, attach=False
    )
    g = torch.Generator().manual_seed(0)
    for i in range(2):
        cache.inject_prefill_layer(i, torch.randn(1, 2, 48, 16, generator=g), torch.randn(1, 2, 48, 16, generator=g))
    cos, sin = _rope(48, 16)
    cache.inject_prefill_cos_sin(cos[None], sin[None])
    cache.force_compress()
    a, b = cache.flashjolt_factor_handle(0), cache.flashjolt_factor_handle(1)
    assert a.tucker_k.absorbed is b.tucker_k.absorbed
    assert a.tucker_k.absorbed.shape == (2, 2, a.tucker_k.token_rank, 16)
    cache.reset()
    assert not cache._absorbed_k


def test_absorbed_core_equals_core_times_feature_factor():
    g = torch.Generator().manual_seed(0)
    t = _tucker(3, 2, 10, 16, 4, 6, g)
    expected = torch.stack([
        torch.stack([t.core[s, h] @ t.feature_factor.T for h in range(2)]) for s in range(3)
    ])
    torch.testing.assert_close(t.absorbed_core(), expected)
    assert t.absorbed_core() is t.absorbed


def test_batched_launch_matches_single_calls_with_mixed_ranks_bits_and_lengths(shim):
    shapes = [
        dict(seed=1, bits_k=8, bits_v=8, r_k=5, r_v=3, T=70, tail=3, f_k=9, f_v=7),
        dict(seed=2, bits_k=8, bits_v=8, r_k=40, r_v=17, T=64, tail=0, f_k=5, f_v=11),
        dict(seed=3, bits_k=8, bits_v=4, r_k=2, r_v=33, T=90, tail=1, slot=0),
        dict(seed=4, bits_k=0, bits_v=4, r_k=9, r_v=1, T=33, tail=40),
        dict(seed=5, bits_k=8, bits_v=8, r_k=1, r_v=70, T=80, tail=2, qpos=20),
        dict(seed=6, bits_k=0, bits_v=0, r_k=8, r_v=8, T=48, tail=0),
    ]
    calls = [_call(shim, **s) for s in shapes]
    batched = shim.fused_decode_attention_batched(calls, 2, sm_scale=0.2)
    assert batched.shape == (6, 4, 32)
    for out, c in zip(batched, calls):
        torch.testing.assert_close(out, _run(shim, c, 2, 0.2), rtol=2e-4, atol=2e-4)
        torch.testing.assert_close(out, _reference(c, 2, 0.2), rtol=2e-4, atol=2e-4)


def test_batched_launch_groups_by_bit_pair(shim, monkeypatch):
    seen = []
    launch = shim._launch_bucket

    def spy(calls, *args):
        seen.append(len(calls))
        return launch(calls, *args)

    monkeypatch.setattr(shim, "_launch_bucket", spy)
    calls = [_call(shim, seed=i, bits_k=8, bits_v=(8, 4, 8)[i]) for i in range(3)]
    shim.fused_decode_attention_batched(calls, 2)
    assert sorted(seen) == [1, 2]


def test_batched_rejects_a_strided_query(shim):
    c = _call(shim)
    c.query = torch.randn(32, 4).T
    with pytest.raises(ValueError, match="contiguous"):
        shim.fused_decode_attention_batched([c], 2)


def test_batched_cpu_backend_falls_back_to_single_calls():
    c = _call(real_kernel)
    out = real_kernel.fused_decode_attention_batched([c, c], 2, sm_scale=0.2)
    torch.testing.assert_close(out[0], _reference(c, 2, 0.2))
    torch.testing.assert_close(out[1], out[0])


def _overflowing(kernel):
    c = _call(kernel, bits_k=0, bits_v=0)
    c.query = torch.full_like(c.query, 3e38)
    c.tucker_k.absorbed = torch.full_like(c.tucker_k.absorbed_core(), 3e38)
    c.tucker_k.token_factor = torch.full_like(c.tucker_k.token_factor, 3e38)
    return c


def test_nonfinite_scores_raise_by_default(shim):
    with pytest.raises(FloatingPointError, match="denominator"):
        _run(shim, _overflowing(shim), 2, 1.0)
    shim.raise_if_nonfinite(torch.device("cpu"))


def test_deferred_nonfinite_check_raises_once_at_the_flag_read(shim):
    bad, good = _overflowing(shim), _call(shim)
    _run(shim, bad, 2, 1.0, defer_nonfinite_check=True)
    _run(shim, good, 2, 0.2, defer_nonfinite_check=True)
    with pytest.raises(FloatingPointError, match="denominator"):
        shim.raise_if_nonfinite(torch.device("cpu"))
    shim.raise_if_nonfinite(torch.device("cpu"))


def test_clear_drops_a_flag_left_by_an_aborted_step(shim):
    _run(shim, _overflowing(shim), 2, 1.0, defer_nonfinite_check=True)
    shim.clear_nonfinite(torch.device("cpu"))
    shim.raise_if_nonfinite(torch.device("cpu"))


def test_finite_run_leaves_flag_clear(shim):
    _run(shim, _call(shim), 2, 0.2, defer_nonfinite_check=True)
    shim.raise_if_nonfinite(torch.device("cpu"))


def test_batched_defers_nonfinite_check(shim):
    bad = _overflowing(shim)
    shim.fused_decode_attention_batched([bad], 2, sm_scale=1.0, defer_nonfinite_check=True)
    with pytest.raises(FloatingPointError, match="denominator"):
        shim.raise_if_nonfinite(torch.device("cpu"))


def _use_stream(monkeypatch, stream):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda index: SimpleNamespace(cuda_stream=stream))


def test_unindexed_cuda_device_reads_the_current_device_flag(monkeypatch):
    _use_stream(monkeypatch, 7)
    flags = {(torch.device("cuda", 0), 7): torch.ones(1, dtype=torch.int32)}
    monkeypatch.setattr(real_kernel, "_NONFINITE_FLAGS", flags)
    with pytest.raises(FloatingPointError, match="denominator"):
        real_kernel.raise_if_nonfinite(torch.device("cuda"))


def test_a_stream_does_not_consume_another_streams_flag(monkeypatch):
    flag = torch.ones(1, dtype=torch.int32)
    monkeypatch.setattr(real_kernel, "_NONFINITE_FLAGS", {(torch.device("cuda", 0), 7): flag})
    _use_stream(monkeypatch, 8)
    real_kernel.raise_if_nonfinite(torch.device("cuda", 0))
    assert bool(flag)
    _use_stream(monkeypatch, 7)
    with pytest.raises(FloatingPointError, match="denominator"):
        real_kernel.raise_if_nonfinite(torch.device("cuda", 0))
    assert not bool(flag)


@pytest.mark.parametrize("other,field", [
    (dict(dtype=torch.bfloat16), "query"),
    (dict(d=64), "head_dim"),
    (dict(n_kv=4, n_rep=1), "n_kv"),
])
def test_batched_rejects_calls_the_first_call_cannot_describe(shim, other, field):
    with pytest.raises(ValueError, match=f"mixed {field}"):
        shim.fused_decode_attention_batched([_call(shim), _call(shim, **other)], 2, sm_scale=0.2)


def test_batched_rejects_strided_factors(shim):
    c = _call(shim)
    c.tucker_v.token_factor = c.tucker_v.token_factor.T.contiguous().T
    with pytest.raises(ValueError, match="must be contiguous"):
        shim.fused_decode_attention_batched([c], 2, sm_scale=0.2)


def test_batched_rejects_tails_of_different_dtypes(shim):
    a, b = _call(shim, tail=3), _call(shim, tail=3)
    b.tail_v = b.tail_v.to(torch.bfloat16)
    with pytest.raises(ValueError, match="mixed tail"):
        shim.fused_decode_attention_batched([a, b], 2, sm_scale=0.2)


def test_batched_rejects_mixed_residual_dtypes_in_a_bucket(shim):
    a, b = _call(shim), _call(shim)
    b.residual_k = dataclasses.replace(b.residual_k, scale=b.residual_k.scale.to(torch.float16))
    with pytest.raises(ValueError, match="mixed scale_k"):
        shim.fused_decode_attention_batched([a, b], 2, sm_scale=0.2)


@pytest.mark.parametrize("precision,tolerance", [("tf32", 5e-2), ("bf16", 1e-1)])
def test_opt_in_precisions_run_and_change_the_result(shim, precision, tolerance):
    c = _call(shim, d=64, f_k=64, f_v=64, r_k=20, tail=3)
    exact = _run(shim, c, 2, 0.125)
    reduced = _run(shim, c, 2, 0.125, precision=precision)
    assert not torch.equal(reduced, exact)
    torch.testing.assert_close(reduced, exact, rtol=tolerance, atol=tolerance)


def test_default_precision_is_ieee(shim):
    c = _call(shim)
    assert torch.equal(_run(shim, c, 2, 0.2), _run(shim, c, 2, 0.2, precision="ieee"))


def test_precision_validation():
    c = _call(real_kernel)
    with pytest.raises(ValueError, match="must be one of"):
        real_kernel.fused_decode_attention(*_args(c), 2, precision="fp8")
    with pytest.raises(ValueError, match="Triton"):
        real_kernel.fused_decode_attention(*_args(c), 2, precision="bf16")


def test_qrope_arm_still_matches_its_reference_through_the_row_reduce(shim):
    c = _call(shim, tail=3)
    out = shim.fused_decode_attention_qrope_triton(
        *_args(c), 2, tail_k=c.tail_k, tail_v=c.tail_v, sm_scale=0.2, causal=True
    )
    expected = real_kernel.fused_decode_attention_qrope_cpu(
        *_args(c), 2, tail_k=c.tail_k, tail_v=c.tail_v, sm_scale=0.2, causal=True
    )
    torch.testing.assert_close(out, expected, rtol=2e-4, atol=2e-4)


@pytest.mark.parametrize("precision,expected", [("ieee", "ieee"), ("tf32", "ieee"), ("bf16", "bf16")])
def test_k_residual_precision_follows_the_mode_except_tf32(precision, expected):
    assert real_kernel.k_residual_precision(precision) == expected


def test_batched_rejects_a_pointer_that_is_not_16_byte_aligned(shim):
    c = _call(shim, tail=3)
    n_kv, tail, d = c.tail_k.shape
    storage = torch.zeros(n_kv * tail * d + 1)
    storage[1:] = c.tail_k.reshape(-1)
    c.tail_k = storage[1:].view(n_kv, tail, d)
    with pytest.raises(ValueError, match="16-byte aligned"):
        shim.fused_decode_attention_batched([c], 2, sm_scale=0.2)


@pytest.mark.parametrize(
    "n_blocks,programs_per_split,slots,cap,expected",
    [
        (257, 8, 164, 41, 20),
        (257, 8, 164, 5, 5),
        (1025, 8, 164, 41, 41),
        (1, 8, 164, 41, 1),
        (10, 2, 4, 10, 2),
        (4, 1000, 10, 4, 1),
    ],
)
def test_best_split_count_minimises_the_round_cost(n_blocks, programs_per_split, slots, cap, expected):
    assert real_kernel._best_split_count(n_blocks, programs_per_split, slots, cap) == expected


@pytest.mark.parametrize("splits,cost", [(11, 24), (21, 13), (31, 18), (41, 14), (82, 16)])
def test_split_cost_counts_only_the_programs_that_hold_work(splits, cost):
    assert real_kernel._split_cost(257, splits, 8, 164) == cost


def test_best_split_count_never_exceeds_the_cap_or_the_block_count():
    for n_blocks in (1, 2, 7, 50, 300):
        for cap in (1, 3, 40):
            best = real_kernel._best_split_count(n_blocks, 8, 164, cap)
            assert 1 <= best <= min(cap, n_blocks)


def test_single_launch_asks_for_the_split_count_with_two_ctas_per_sm(shim, monkeypatch):
    seen = []
    real = shim._best_split_count
    monkeypatch.setattr(shim, "_best_split_count", lambda *args: (seen.append(args), real(*args))[1])
    c = _call(shim, T=70, tail=3)
    _run(shim, c, 2, 0.2)
    block_t = shim._select_launch_config(
        shim.launch_config.KernelShapeParams(token_rank_k=5, feature_rank_k=9, token_rank_v=3, head_dim=32, n_rep=2),
        shim._shared_mem_limit(c.query.device),
    ).config.block_t
    n_blocks = -(-70 // block_t) + -(-3 // block_t)
    (args,) = seen
    assert args == (n_blocks, 2, 2 * 4, -(-(shim._SPLIT_WAVES * 4) // 2))


def test_batched_launch_picks_one_split_count_from_the_longest_sequence(shim, monkeypatch):
    seen = []
    real = shim._best_split_count
    monkeypatch.setattr(shim, "_best_split_count", lambda *args: (seen.append(args), real(*args))[1])
    short, long = _call(shim, T=40), _call(shim, T=300, seed=1)
    shim.fused_decode_attention_batched([short, long, short], 2, sm_scale=0.2)
    (args,) = seen
    assert args[1] == 2 * 3 and args[2] == 2 * 4
    assert args[0] > 1


def test_split_count_of_an_empty_cache_is_one():
    assert real_kernel._split_cost(0, 1, 8, 164) == 0
    assert real_kernel._best_split_count(0, 8, 164, 41) == 1


def test_single_launch_with_an_empty_cache_returns_zeros(shim):
    c = _call(shim, T=0, tail=0, qpos=0)
    out = _run(shim, c, 2, 0.2)
    assert out.shape == c.query.shape
    assert torch.equal(out, torch.zeros_like(out))


def test_batched_launch_with_one_empty_sequence_keeps_the_others(shim):
    empty, long = _call(shim, T=0, tail=0, qpos=0), _call(shim, T=300, seed=1)
    out_long, out_empty, _ = shim.fused_decode_attention_batched([long, empty, long], 2, sm_scale=0.2)
    assert torch.equal(out_empty, torch.zeros_like(out_empty))
    torch.testing.assert_close(out_long, _run(shim, long, 2, 0.2), rtol=1e-4, atol=1e-4)


def test_best_split_count_never_leaves_an_empty_split():
    for n_blocks in range(1, 120):
        for programs, slots, cap in ((8, 164, 41), (2, 4, 10), (64, 164, 41)):
            best = real_kernel._best_split_count(n_blocks, programs, slots, cap)
            assert -(-n_blocks // (-(-n_blocks // best))) == best


def test_batched_launch_with_every_sequence_empty_returns_zeros(shim):
    calls = [_call(shim, T=0, tail=0, qpos=0, seed=i) for i in range(3)]
    outs = shim.fused_decode_attention_batched(calls, 2, sm_scale=0.2)
    assert len(outs) == 3
    for out, c in zip(outs, calls):
        assert out.shape == c.query.shape
        assert torch.equal(out, torch.zeros_like(out))


def test_qrope_launch_asks_for_the_split_count_with_one_program_per_query_row(shim, monkeypatch):
    seen = []
    real = shim._best_split_count
    monkeypatch.setattr(shim, "_best_split_count", lambda *args: (seen.append(args), real(*args))[1])
    c = _call(shim, T=70, tail=3)
    shim.fused_decode_attention_qrope_triton(
        *_args(c), 2, tail_k=c.tail_k, tail_v=c.tail_v, sm_scale=0.2, causal=True
    )
    (args,) = seen
    assert args[1] == 2 * 2 and args[2] == 2 * 4
    assert args[3] == -(-(shim._SPLIT_WAVES * 4) // 2)


def test_batched_single_bucket_returns_the_bucket_output_without_a_row_scatter(shim, monkeypatch):
    calls = [_call(shim, seed=i) for i in range(3)]
    expected = shim.fused_decode_attention_batched(calls, 2, sm_scale=0.2)

    def forbidden(self, *args, **kwargs):
        raise AssertionError("index_copy_ on a single bucket")

    monkeypatch.setattr(torch.Tensor, "index_copy_", forbidden)
    got = shim.fused_decode_attention_batched(calls, 2, sm_scale=0.2)
    assert torch.equal(got, expected)


def test_batched_single_bucket_rows_follow_call_order_against_the_reference(shim):
    calls = [_call(shim, seed=i) for i in range(3)]
    expected = torch.stack([_reference(c, 2, 0.2) for c in calls])
    assert not torch.allclose(expected[0], expected[1]) and not torch.allclose(expected[1], expected[2])
    got = shim.fused_decode_attention_batched(calls, 2, sm_scale=0.2)
    torch.testing.assert_close(got, expected, rtol=2e-4, atol=2e-4)


def test_batched_multi_bucket_rows_follow_call_order_against_the_reference(shim):
    calls = [_call(shim, seed=i, bits_k=8, bits_v=(8, 4, 8)[i]) for i in range(3)]
    expected = torch.stack([_reference(c, 2, 0.2) for c in calls])
    got = shim.fused_decode_attention_batched(calls, 2, sm_scale=0.2)
    torch.testing.assert_close(got, expected, rtol=2e-4, atol=2e-4)


def _overflowing_with(kernel, bits_k, bits_v):
    c = _overflowing(kernel)
    c.residual_k = _call(kernel, bits_k=bits_k, bits_v=bits_v).residual_k
    c.residual_v = _call(kernel, bits_k=bits_k, bits_v=bits_v).residual_v
    return c


BATCHED_OVERFLOW_BUCKETS = {
    "single_bucket": [(0, 0), (0, 0)],
    "multi_bucket": [(8, 8), (8, 4)],
}


@pytest.mark.parametrize("buckets", BATCHED_OVERFLOW_BUCKETS.values(), ids=BATCHED_OVERFLOW_BUCKETS.keys())
def test_batched_raises_on_nonfinite_scores_by_default(shim, buckets):
    shim.clear_nonfinite(torch.device("cpu"))
    calls = [_overflowing_with(shim, *bits) if i == 0 else _call(shim, bits_k=bits[0], bits_v=bits[1], seed=i)
             for i, bits in enumerate(buckets)]
    with pytest.raises(FloatingPointError, match="denominator"):
        shim.fused_decode_attention_batched(calls, 2, sm_scale=1.0)
    shim.raise_if_nonfinite(torch.device("cpu"))


@pytest.mark.parametrize("buckets", BATCHED_OVERFLOW_BUCKETS.values(), ids=BATCHED_OVERFLOW_BUCKETS.keys())
def test_batched_defers_the_nonfinite_raise_to_the_flag_read(shim, buckets):
    shim.clear_nonfinite(torch.device("cpu"))
    calls = [_overflowing_with(shim, *bits) if i == 0 else _call(shim, bits_k=bits[0], bits_v=bits[1], seed=i)
             for i, bits in enumerate(buckets)]
    shim.fused_decode_attention_batched(calls, 2, sm_scale=1.0, defer_nonfinite_check=True)
    with pytest.raises(FloatingPointError, match="denominator"):
        shim.raise_if_nonfinite(torch.device("cpu"))
    shim.raise_if_nonfinite(torch.device("cpu"))


def test_batched_single_bucket_honours_out_dtype(shim):
    calls = [_call(shim, seed=i, dtype=torch.bfloat16) for i in range(2)]
    out = shim.fused_decode_attention_batched(calls, 2, sm_scale=0.2, out_dtype=torch.bfloat16)
    assert out.dtype == torch.bfloat16 and out.shape == (2, 4, 32)


def test_batched_multi_bucket_still_scatters_in_call_order(shim):
    calls = [_call(shim, seed=i, bits_k=8, bits_v=(8, 4, 8)[i]) for i in range(3)]
    out = shim.fused_decode_attention_batched(calls, 2, sm_scale=0.2)
    for o, c in zip(out, calls):
        torch.testing.assert_close(o, _run(shim, c, 2, 0.2), rtol=2e-4, atol=2e-4)


def test_residual_args_without_a_residual_share_one_dummy_set_per_device(shim):
    device = torch.device("cpu")
    first, second = shim._residual_args(None, device), shim._residual_args(None, device)
    assert all(a is b for a, b in zip(first[:3], second[:3]))
    assert first[3:] == (8, 1, False)
    assert shim._launch_dummy_tail(device) is shim._launch_dummy_tail(device)


def test_residual_args_with_a_residual_track_the_payload_tensors(shim):
    c = _call(shim, bits_k=8)
    packed, scale, rotation, bits, vpb, has = shim._residual_args(c.residual_k, torch.device("cpu"))
    assert packed.data_ptr() == c.residual_k.packed.data_ptr()
    assert scale.data_ptr() == c.residual_k.scale.data_ptr()
    assert rotation.data_ptr() == c.residual_k.rotation.data_ptr()
    assert has and bits == 8 and vpb == 1
    replaced = c.residual_k.packed.clone()
    c.residual_k.packed = replaced
    assert shim._residual_args(c.residual_k, torch.device("cpu"))[0].data_ptr() == replaced.data_ptr()


def test_canonicalized_residual_payload_is_contiguous_even_from_strided_inputs(shim):
    source = _call(shim, bits_k=8).residual_k
    rotation = source.rotation.T.contiguous().T
    scale = source.scale.T.contiguous().T
    assert not rotation.is_contiguous() and not scale.is_contiguous()
    payload = canonicalize_residual_payload(
        packed=source.packed, scale=scale, bits=source.bits, numel=source.numel,
        rotation=rotation, orig_shape=source.orig_shape,
    )
    assert payload.packed.is_contiguous() and payload.scale.is_contiguous() and payload.rotation.is_contiguous()
    assert torch.equal(payload.rotation, source.rotation) and torch.equal(payload.scale, source.scale)


def _force_splits(shim, monkeypatch, n_splits):
    monkeypatch.setattr(shim, "_num_sms", lambda device: 27)
    monkeypatch.setattr(shim, "_best_split_count", lambda *args: n_splits)


@pytest.mark.parametrize("n_splits", [1, 15, 16, 17, 33, 54])
@pytest.mark.parametrize("params", [dict(), dict(bits_v=0, r_v=20), dict(r_v=70, f_v=40, bits_k=0), dict(tail=5)])
def test_reduce_merges_every_split_count_against_the_reference(shim, monkeypatch, n_splits, params):
    _force_splits(shim, monkeypatch, n_splits)
    c = _call(shim, T=32 * 54 + 3, **params)
    torch.testing.assert_close(_run(shim, c, 2, 0.2), _reference(c, 2, 0.2), rtol=2e-4, atol=2e-4)


@pytest.mark.parametrize("n_splits", [1, 17, 54])
def test_reduce_flags_a_nonfinite_split_at_any_position(shim, monkeypatch, n_splits):
    _force_splits(shim, monkeypatch, n_splits)
    c = _overflowing(shim)
    with pytest.raises(FloatingPointError, match="denominator"):
        _run(shim, c, 2, 1.0)
    shim.raise_if_nonfinite(torch.device("cpu"))


@pytest.mark.parametrize("n_splits", [1, 17, 54])
def test_batched_reduce_merges_every_split_count_against_single_launches(shim, monkeypatch, n_splits):
    _force_splits(shim, monkeypatch, n_splits)
    calls = [_call(shim, T=32 * 54 + 3, seed=1), _call(shim, T=40, seed=2, bits_v=0), _call(shim, T=900, seed=3, tail=7)]
    batched = shim.fused_decode_attention_batched(calls, 2, sm_scale=0.2)
    for out, c in zip(batched, calls):
        torch.testing.assert_close(out, _reference(c, 2, 0.2), rtol=2e-4, atol=2e-4)


@pytest.mark.parametrize("n_splits,expected", [(1, 2), (2, 2), (3, 4), (26, 32), (54, 64), (64, 64), (100, 64)])
def test_reduce_block_s_is_the_split_count_rounded_up_and_capped(n_splits, expected):
    assert real_kernel._reduce_block_s(n_splits) == expected


def test_reduce_reads_the_absorbed_value_factor_not_the_core(shim):
    c = _call(shim, r_v=7, f_v=5)
    expected = _reference(c, 2, 0.2)
    c.tucker_v.absorbed_core()
    c.tucker_v.core = torch.full_like(c.tucker_v.core, float("nan"))
    c.tucker_v.feature_factor = torch.full_like(c.tucker_v.feature_factor, float("nan"))
    torch.testing.assert_close(_run(shim, c, 2, 0.2), expected, rtol=2e-4, atol=2e-4)
    torch.testing.assert_close(shim.fused_decode_attention_batched([c], 2, sm_scale=0.2)[0], expected, rtol=2e-4, atol=2e-4)
