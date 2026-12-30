from __future__ import annotations

import pytest

from flashjolt.kernels import launch_config as lc

_R3_CTX32K_SHAPE = lc.KernelShapeParams(
    token_rank_k=256,
    feature_rank_k=128,
    token_rank_v=512,
    head_dim=128,
    n_rep=4,
)

_SMALL_SHAPE = lc.KernelShapeParams(
    token_rank_k=8,
    feature_rank_k=8,
    token_rank_v=8,
    head_dim=128,
    n_rep=4,
)

_CERTIFIED_4K_8K_SHAPE = lc.KernelShapeParams(
    token_rank_k=256,
    feature_rank_k=128,
    token_rank_v=256,
    head_dim=128,
    n_rep=4,
)


def test_next_pow2_matches_expected_values():
    assert lc._next_pow2(0) == 1
    assert lc._next_pow2(1) == 1
    assert lc._next_pow2(2) == 2
    assert lc._next_pow2(3) == 4
    assert lc._next_pow2(4) == 4
    assert lc._next_pow2(5) == 8
    assert lc._next_pow2(128) == 128
    assert lc._next_pow2(129) == 256
    assert lc._next_pow2(512) == 512
    assert lc._next_pow2(513) == 1024


def test_rank_block_floors_at_16_and_caps_at_the_given_cap():
    assert lc._rank_block(1, 32) == 16
    assert lc._rank_block(16, 32) == 16
    assert lc._rank_block(17, 32) == 32
    assert lc._rank_block(256, 32) == 32
    assert lc._rank_block(256, 16) == 16
    assert lc._rank_block(8, 16) == 16


def test_launch_config_derived_properties_for_r3_ctx32k_shape():
    cfg = lc.LaunchConfig(block_t=32, rank_cap=32, block_di=32, num_stages=2, shape=_R3_CTX32K_SHAPE)
    assert cfg.block_rk == 32
    assert cfg.block_fk == 32
    assert cfg.block_d == 128
    assert cfg.block_h == 16
    assert cfg.block_di_eff == 32
    assert cfg.block_rv_full == 512


def test_launch_config_block_di_eff_never_exceeds_block_d():
    tiny_head = lc.KernelShapeParams(
        token_rank_k=8, feature_rank_k=8, token_rank_v=8, head_dim=8, n_rep=2
    )
    cfg = lc.LaunchConfig(block_t=32, rank_cap=32, block_di=32, num_stages=2, shape=tiny_head)
    assert cfg.block_d == 16
    assert cfg.block_di_eff == 16


def test_estimate_is_monotonic_in_num_stages():
    cfg_hi = lc.LaunchConfig(block_t=32, rank_cap=32, block_di=32, num_stages=2, shape=_SMALL_SHAPE)
    cfg_lo = lc.LaunchConfig(block_t=32, rank_cap=32, block_di=32, num_stages=1, shape=_SMALL_SHAPE)
    assert lc.estimate_shared_mem_bytes(cfg_lo) < lc.estimate_shared_mem_bytes(cfg_hi)


def test_estimate_is_monotonic_in_block_t_and_rank_cap_and_block_di():
    base = lc.LaunchConfig(block_t=32, rank_cap=32, block_di=32, num_stages=1, shape=_R3_CTX32K_SHAPE)
    smaller_t = lc.LaunchConfig(block_t=16, rank_cap=32, block_di=32, num_stages=1, shape=_R3_CTX32K_SHAPE)
    smaller_rank = lc.LaunchConfig(block_t=32, rank_cap=16, block_di=32, num_stages=1, shape=_R3_CTX32K_SHAPE)
    smaller_di = lc.LaunchConfig(block_t=32, rank_cap=32, block_di=16, num_stages=1, shape=_R3_CTX32K_SHAPE)

    base_bytes = lc.estimate_shared_mem_bytes(base)
    assert lc.estimate_shared_mem_bytes(smaller_t) < base_bytes
    assert lc.estimate_shared_mem_bytes(smaller_rank) < base_bytes
    assert lc.estimate_shared_mem_bytes(smaller_di) < base_bytes


def test_estimate_is_all_positive_and_deterministic():
    cfg = lc.LaunchConfig(block_t=32, rank_cap=32, block_di=32, num_stages=2, shape=_R3_CTX32K_SHAPE)
    a = lc.estimate_shared_mem_bytes(cfg)
    b = lc.estimate_shared_mem_bytes(cfg)
    assert a == b
    assert a > 0


def test_r3_ctx32k_preferred_rung_exceeds_the_reported_a100_limit():
    rung0 = lc.LaunchConfig(
        block_t=lc._PRODUCTION_BLOCK_T,
        rank_cap=lc._PRODUCTION_RANK_CAP,
        block_di=lc._PRODUCTION_BLOCK_DI,
        num_stages=lc._PRODUCTION_NUM_STAGES,
        shape=_R3_CTX32K_SHAPE,
    )
    assert lc.estimate_shared_mem_bytes(rung0) > lc.A100_SHARED_MEM_LIMIT_BYTES


def test_r3_ctx32k_rung0_estimate_counts_the_current_tiles():
    rung0 = lc.LaunchConfig(
        block_t=lc._PRODUCTION_BLOCK_T,
        rank_cap=lc._PRODUCTION_RANK_CAP,
        block_di=lc._PRODUCTION_BLOCK_DI,
        num_stages=lc._PRODUCTION_NUM_STAGES,
        shape=_R3_CTX32K_SHAPE,
    )
    assert lc.estimate_shared_mem_bytes(rung0) == 174080


def test_certified_4k_8k_shape_rung0_estimate_fits_under_the_a100_limit():
    rung0 = lc.LaunchConfig(
        block_t=lc._PRODUCTION_BLOCK_T,
        rank_cap=lc._PRODUCTION_RANK_CAP,
        block_di=lc._PRODUCTION_BLOCK_DI,
        num_stages=lc._PRODUCTION_NUM_STAGES,
        shape=_CERTIFIED_4K_8K_SHAPE,
    )
    assert lc.estimate_shared_mem_bytes(rung0) == 141312
    assert lc.estimate_shared_mem_bytes(rung0) <= lc.A100_SHARED_MEM_LIMIT_BYTES


def test_select_keeps_certified_4k_8k_shape_on_rung0_at_the_a100_limit():
    result = lc.select_launch_config(_CERTIFIED_4K_8K_SHAPE, limit_bytes=166912)
    assert result.rung_index == 0
    assert result.estimated_bytes == 141312


def test_select_steps_down_to_a_fitting_config_at_the_reported_a100_limit():
    result = lc.select_launch_config(_R3_CTX32K_SHAPE, limit_bytes=166912)

    assert result.rung_index > 0, "expected the selector to step down from rung 0"
    assert result.estimated_bytes <= 166912
    assert result.limit_bytes == 166912
    assert lc.estimate_shared_mem_bytes(result.config) == result.estimated_bytes


def test_select_keeps_the_preferred_config_at_a_huge_limit():
    result = lc.select_launch_config(_R3_CTX32K_SHAPE, limit_bytes=10**9)

    assert result.rung_index == 0
    assert result.config.num_stages == lc._PRODUCTION_NUM_STAGES
    assert result.config.rank_cap == lc._PRODUCTION_RANK_CAP
    assert result.config.block_di == lc._PRODUCTION_BLOCK_DI
    assert result.config.block_t == lc._PRODUCTION_BLOCK_T


def test_select_keeps_the_preferred_config_for_a_small_shape_that_already_fits():
    result = lc.select_launch_config(_SMALL_SHAPE, limit_bytes=lc.A100_SHARED_MEM_LIMIT_BYTES)
    assert result.rung_index == 0


def test_select_raises_when_no_rung_fits():
    with pytest.raises(RuntimeError, match="no launch configuration"):
        lc.select_launch_config(_R3_CTX32K_SHAPE, limit_bytes=1000)


def test_select_raise_message_names_required_and_available_bytes():
    with pytest.raises(RuntimeError) as excinfo:
        lc.select_launch_config(_R3_CTX32K_SHAPE, limit_bytes=1000)
    message = str(excinfo.value)
    assert "1000" in message
    smallest_rung = lc.LaunchConfig(block_t=16, rank_cap=16, block_di=16, num_stages=1, shape=_R3_CTX32K_SHAPE)
    assert str(lc.estimate_shared_mem_bytes(smallest_rung)) in message


def test_select_never_raises_a_non_runtime_error_on_exhaustion():
    with pytest.raises(RuntimeError):
        lc.select_launch_config(_R3_CTX32K_SHAPE, limit_bytes=0)


def test_select_is_deterministic_across_repeated_calls():
    results = [lc.select_launch_config(_R3_CTX32K_SHAPE, limit_bytes=166912) for _ in range(5)]
    rung_indices = {r.rung_index for r in results}
    estimated = {r.estimated_bytes for r in results}
    assert len(rung_indices) == 1
    assert len(estimated) == 1


def test_select_respects_a_custom_ladder():
    custom_ladder = ((1, 16, 16, 16),)
    result = lc.select_launch_config(_R3_CTX32K_SHAPE, limit_bytes=lc.A100_SHARED_MEM_LIMIT_BYTES, ladder=custom_ladder)
    assert result.rung_index == 0
    assert result.config.num_stages == 1
    assert result.config.rank_cap == 16
    assert result.config.block_di == 16
    assert result.config.block_t == 16


def test_select_with_an_empty_ladder_raises_runtime_error_not_attribute_error():
    with pytest.raises(RuntimeError, match="empty ladder"):
        lc.select_launch_config(_SMALL_SHAPE, limit_bytes=10**9, ladder=())


def test_query_device_shared_mem_limit_falls_back_for_a_cpu_device_on_any_host():
    import torch

    limit = lc.query_device_shared_mem_limit(torch.device("cpu"))
    assert limit == lc.A100_SHARED_MEM_LIMIT_BYTES


def _fake_triton_driver(monkeypatch, get_device_properties):
    import sys
    import types

    utils = types.SimpleNamespace(get_device_properties=get_device_properties)
    runtime = types.ModuleType("triton.runtime")
    runtime.driver = types.SimpleNamespace(active=types.SimpleNamespace(utils=utils))
    monkeypatch.setitem(sys.modules, "triton", types.ModuleType("triton"))
    monkeypatch.setitem(sys.modules, "triton.runtime", runtime)


def test_query_device_shared_mem_limit_reads_triton_driver_for_explicit_index(monkeypatch):
    import torch

    seen = []

    def properties(index):
        seen.append(index)
        return {"max_shared_mem": 101376}

    _fake_triton_driver(monkeypatch, properties)
    assert lc.query_device_shared_mem_limit(torch.device("cuda", 1)) == 101376
    assert seen == [1]


def test_query_device_shared_mem_limit_uses_current_device_without_index(monkeypatch):
    import torch

    seen = []

    def properties(index):
        seen.append(index)
        return {"max_shared_mem": 101376}

    _fake_triton_driver(monkeypatch, properties)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    assert lc.query_device_shared_mem_limit(torch.device("cuda")) == 101376
    assert seen == [3]


def test_query_device_shared_mem_limit_falls_back_when_driver_fails(monkeypatch):
    import torch

    def properties(index):
        raise RuntimeError("no driver")

    _fake_triton_driver(monkeypatch, properties)
    assert lc.query_device_shared_mem_limit(torch.device("cuda", 0)) == lc.A100_SHARED_MEM_LIMIT_BYTES


def test_query_device_shared_mem_limit_falls_back_without_triton(monkeypatch):
    import sys

    import torch

    monkeypatch.setitem(sys.modules, "triton", None)
    monkeypatch.setitem(sys.modules, "triton.runtime", None)
    assert lc.query_device_shared_mem_limit(torch.device("cuda", 0)) == lc.A100_SHARED_MEM_LIMIT_BYTES


def test_torch_availability_flag_is_gone():
    assert not hasattr(lc, "TORCH_AVAILABLE")
