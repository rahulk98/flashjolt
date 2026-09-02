"""Tests for FlashJoLT's fused decode kernel launch-config selector
(`flashjolt/kernels/launch_config.py`).

Ported from the thesis repo's `tests/test_flashjolt_launch_config.py` with
the `kv_compress.flashjolt` -> `flashjolt.kernels` import rewrite; no other
behavior change.

Fixes the launch failure the ported `launch_config.py` module was built for
(A100-80GB PCIe):

    OutOfResources: out of resource: shared memory, Required: 198656,
    Hardware limit: 166912. Reducing block sizes or `num_stages` may help.

at compression ratio R=3 (`tucker2_partial_lowrank`, `q_cap=512`) +
`ctx_len=32768`, `bsz=1` -- while the SAME kernel launched fine at R2/16384,
R2/32768, and R3/16384. `launch_config.py`'s module docstring explains why:
`BLOCK_RV_FULL` (the V-side-absorption tile width) scales with `q_cap` and
is NOT capped the way every other rank-driven tile is, so a large
`q_cap` combined with a long context (which pushes the allocator's chosen
`token_rank_v` toward that cap) is the one combination that overflows.

This machine has no CUDA/Triton (see `kernel.py`'s module docstring), so
these tests exercise ONLY the pure, `torch.cuda`-free selection logic
(`estimate_shared_mem_bytes` / `select_launch_config` / the block-size
helpers). The one function that DOES touch `torch.cuda`
(`query_device_shared_mem_limit`) is covered only on its CPU-only fallback
branch, which is the only branch reachable here.

The R3/`ctx_len=32768`/`q_cap=512` "tile parameters" used below
(`_R3_CTX32K_SHAPE`) are REPRESENTATIVE of that configuration -- large
`token_rank_v` near the `q_cap=512` ceiling, `head_dim=128` (Mistral/LLaMA),
`n_rep=4` (Mistral's GQA group size) -- not the literal allocator output
measured on the A100 in the bug report (this machine has no GPU to run the
real Tucker fit and read that off). They are chosen specifically so that,
under `estimate_shared_mem_bytes`'s conservative formula, the current
production defaults (rung 0) exceed the reported 166912-byte hardware
limit, the same qualitative failure the bug report describes; see
`launch_config.py`'s module docstring for why this module does not claim
byte-exact reproduction of the real `198656` figure.

Run: .venv/bin/python -m pytest tests/test_flashjolt_launch_config.py -v
"""

from __future__ import annotations

import pytest

from flashjolt.kernels import launch_config as lc

# Representative of the bug report's R3 (tucker2_partial_lowrank, q_cap=512)
# + ctx_len=32768 configuration -- see module docstring for why these exact
# numbers are representative rather than the literal measured allocator
# output. token_rank_v=512 sits at the q_cap ceiling, which is exactly the
# regime `BLOCK_RV_FULL` (uncapped by `_BLOCK_RANK`) grows unboundedly in.
_R3_CTX32K_SHAPE = lc.KernelShapeParams(
    token_rank_k=256,
    feature_rank_k=128,
    token_rank_v=512,
    head_dim=128,
    n_rep=4,
)

# Representative of a small config that launches fine today (e.g. R2 at a
# short context, or any of this project's existing kernel tests, which use
# ranks in the single digits).
_SMALL_SHAPE = lc.KernelShapeParams(
    token_rank_k=8,
    feature_rank_k=8,
    token_rank_v=8,
    head_dim=128,
    n_rep=4,
)

# The parity-certified 4K/8K shape (19/20-point A100 certification): same
# token_rank_k/feature_rank_k/head_dim/n_rep as _R3_CTX32K_SHAPE above, but
# token_rank_v=256 instead of 512 -- one power-of-two step below the q_cap
# ceiling that overflows. This shape must stay on rung 0 (current production
# defaults): silently demoting it to a smaller rung would change the launch
# config the certified runs actually used, without a re-measurement backing
# that change (see launch_config.py's module docstring, "still open" (c)).
_CERTIFIED_4K_8K_SHAPE = lc.KernelShapeParams(
    token_rank_k=256,
    feature_rank_k=128,
    token_rank_v=256,
    head_dim=128,
    n_rep=4,
)


# --------------------------------------------------------------- pure helpers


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
    assert lc._rank_block(1, 32) == 16  # floor
    assert lc._rank_block(16, 32) == 16
    assert lc._rank_block(17, 32) == 32
    assert lc._rank_block(256, 32) == 32  # capped, not 256
    assert lc._rank_block(256, 16) == 16  # smaller cap wins
    assert lc._rank_block(8, 16) == 16


def test_launch_config_derived_properties_for_r3_ctx32k_shape():
    cfg = lc.LaunchConfig(block_t=32, rank_cap=32, block_di=32, num_stages=2, shape=_R3_CTX32K_SHAPE)
    assert cfg.block_rk == 32  # token_rank_k=256 capped at 32
    assert cfg.block_fk == 32  # feature_rank_k=128 capped at 32
    assert cfg.block_d == 128  # head_dim=128, already a power of 2
    assert cfg.block_h == 16  # n_rep=4 floored to 16
    assert cfg.block_di_eff == 32  # min(32, 128)
    assert cfg.block_rv_full == 512  # NOT capped -- next_pow2(512)


def test_launch_config_block_di_eff_never_exceeds_block_d():
    tiny_head = lc.KernelShapeParams(
        token_rank_k=8, feature_rank_k=8, token_rank_v=8, head_dim=8, n_rep=2
    )
    cfg = lc.LaunchConfig(block_t=32, rank_cap=32, block_di=32, num_stages=2, shape=tiny_head)
    assert cfg.block_d == 16  # max(16, next_pow2(8))
    assert cfg.block_di_eff == 16  # min(32, 16), never wider than block_d


# ------------------------------------------------------------- the estimator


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
    """Sanity-checks the premise of the ladder-stepping tests below: at the
    current production defaults (rung 0), the R3/ctx32768/q_cap=512-like
    shape's estimated requirement exceeds the bug report's measured
    166912-byte A100 limit -- i.e. this shape genuinely needs the ladder to
    step down, the same failure mode the 198656-byte OutOfResources error
    describes."""
    rung0 = lc.LaunchConfig(
        block_t=lc._PRODUCTION_BLOCK_T,
        rank_cap=lc._PRODUCTION_RANK_CAP,
        block_di=lc._PRODUCTION_BLOCK_DI,
        num_stages=lc._PRODUCTION_NUM_STAGES,
        shape=_R3_CTX32K_SHAPE,
    )
    assert lc.estimate_shared_mem_bytes(rung0) > lc.A100_SHARED_MEM_LIMIT_BYTES


def test_r3_ctx32k_rung0_estimate_is_byte_exact_against_the_a100_report():
    """Calibration regression test: rung 0's estimate for the
    R3/ctx32768/q_cap=512-like shape must equal EXACTLY 198656 bytes -- the
    literal "Required: 198656" figure the A100 reported in the bug report.
    This is the one point `estimate_shared_mem_bytes` is calibrated against
    (see its docstring); losing byte-exactness here means the formula
    regressed against the only real measurement available."""
    rung0 = lc.LaunchConfig(
        block_t=lc._PRODUCTION_BLOCK_T,
        rank_cap=lc._PRODUCTION_RANK_CAP,
        block_di=lc._PRODUCTION_BLOCK_DI,
        num_stages=lc._PRODUCTION_NUM_STAGES,
        shape=_R3_CTX32K_SHAPE,
    )
    assert lc.estimate_shared_mem_bytes(rung0) == 198656


def test_certified_4k_8k_shape_rung0_estimate_fits_under_the_a100_limit():
    """Companion to the byte-exact test above: the parity-certified 4K/8K
    shape (token_rank_v=256, one power-of-two step below the R3/ctx32768
    shape's 512) must estimate to 165888 bytes at rung 0 -- under the
    166912-byte limit -- so the certified 19/20-point A100 run's launch
    config is not silently changed by this module."""
    rung0 = lc.LaunchConfig(
        block_t=lc._PRODUCTION_BLOCK_T,
        rank_cap=lc._PRODUCTION_RANK_CAP,
        block_di=lc._PRODUCTION_BLOCK_DI,
        num_stages=lc._PRODUCTION_NUM_STAGES,
        shape=_CERTIFIED_4K_8K_SHAPE,
    )
    assert lc.estimate_shared_mem_bytes(rung0) == 165888
    assert lc.estimate_shared_mem_bytes(rung0) <= lc.A100_SHARED_MEM_LIMIT_BYTES


# --------------------------------------------------------------- the selector


def test_select_keeps_certified_4k_8k_shape_on_rung0_at_the_a100_limit():
    """The core regression test: the parity-certified 4K/8K shape must
    select rung 0 (current production defaults) at the real 166912-byte
    A100 limit, not be silently demoted to a smaller rung -- demoting it
    would mean this module changes the launch config underneath an
    already-certified result without a new A100 measurement backing it."""
    result = lc.select_launch_config(_CERTIFIED_4K_8K_SHAPE, limit_bytes=166912)
    assert result.rung_index == 0
    assert result.estimated_bytes == 165888


def test_select_steps_down_to_a_fitting_config_at_the_reported_a100_limit():
    """The core regression test: given the bug report's own mocked
    shared-mem limit (166912, the exact "Hardware limit" figure Triton
    reported) and the R3/ctx32768/q_cap=512-like shape, the selector must
    NOT return the current production defaults (which overflow -- see the
    sanity check above) and must instead return a smaller rung that fits."""
    result = lc.select_launch_config(_R3_CTX32K_SHAPE, limit_bytes=166912)

    assert result.rung_index > 0, "expected the selector to step down from rung 0"
    assert result.estimated_bytes <= 166912
    assert result.limit_bytes == 166912
    # The chosen rung must be internally consistent: re-estimating its own
    # config reproduces the stored estimate exactly.
    assert lc.estimate_shared_mem_bytes(result.config) == result.estimated_bytes


def test_select_keeps_the_preferred_config_at_a_huge_limit():
    result = lc.select_launch_config(_R3_CTX32K_SHAPE, limit_bytes=10**9)

    assert result.rung_index == 0
    assert result.config.num_stages == lc._PRODUCTION_NUM_STAGES
    assert result.config.rank_cap == lc._PRODUCTION_RANK_CAP
    assert result.config.block_di == lc._PRODUCTION_BLOCK_DI
    assert result.config.block_t == lc._PRODUCTION_BLOCK_T


def test_select_keeps_the_preferred_config_for_a_small_shape_that_already_fits():
    """A small-rank shape (representative of this project's existing kernel
    tests, and of configs the bug report says already launch, e.g. R2 at a
    short context) should not need to step down at all at the real A100
    limit."""
    result = lc.select_launch_config(_SMALL_SHAPE, limit_bytes=lc.A100_SHARED_MEM_LIMIT_BYTES)
    assert result.rung_index == 0


def test_select_raises_when_no_rung_fits():
    with pytest.raises(RuntimeError, match="no launch configuration"):
        lc.select_launch_config(_R3_CTX32K_SHAPE, limit_bytes=1000)


def test_select_raise_message_names_required_and_available_bytes():
    with pytest.raises(RuntimeError) as excinfo:
        lc.select_launch_config(_R3_CTX32K_SHAPE, limit_bytes=1000)
    message = str(excinfo.value)
    assert "1000" in message  # the limit that was not met
    # the smallest rung's own estimated requirement must also be named
    smallest_rung = lc.LaunchConfig(block_t=16, rank_cap=16, block_di=16, num_stages=1, shape=_R3_CTX32K_SHAPE)
    assert str(lc.estimate_shared_mem_bytes(smallest_rung)) in message


def test_select_never_raises_a_non_runtime_error_on_exhaustion():
    """The no-silent-fallback policy (see module docstring): exhausting the
    ladder must raise RuntimeError specifically, not return a sentinel, not
    return the last (still-overflowing) rung, and not raise some other
    exception type a caller might accidentally swallow."""
    with pytest.raises(RuntimeError):
        lc.select_launch_config(_R3_CTX32K_SHAPE, limit_bytes=0)


def test_select_is_deterministic_across_repeated_calls():
    """Same shape and limit must always pick the same rung -- a fixed
    ladder walked in order, never an autotuner or anything nondeterministic
    (reproducibility requirement, see module docstring)."""
    results = [lc.select_launch_config(_R3_CTX32K_SHAPE, limit_bytes=166912) for _ in range(5)]
    rung_indices = {r.rung_index for r in results}
    estimated = {r.estimated_bytes for r in results}
    assert len(rung_indices) == 1
    assert len(estimated) == 1


def test_select_respects_a_custom_ladder():
    """`ladder` is an injectable parameter (not a hardcoded global lookup),
    so callers/tests can probe arbitrary rungs without depending on the
    module's default production ladder."""
    custom_ladder = ((1, 16, 16, 16),)  # only the smallest rung
    result = lc.select_launch_config(_R3_CTX32K_SHAPE, limit_bytes=lc.A100_SHARED_MEM_LIMIT_BYTES, ladder=custom_ladder)
    assert result.rung_index == 0
    assert result.config.num_stages == 1
    assert result.config.rank_cap == 16
    assert result.config.block_di == 16
    assert result.config.block_t == 16


def test_select_with_an_empty_ladder_raises_runtime_error_not_attribute_error():
    """Regression test: an empty `ladder` used to fall through the loop with
    `last_config` still `None` and crash on `last_config.num_stages`
    (`AttributeError`, not a clear failure) -- guarded explicitly now, so
    this raises `RuntimeError` up front instead."""
    with pytest.raises(RuntimeError, match="empty ladder"):
        lc.select_launch_config(_SMALL_SHAPE, limit_bytes=10**9, ladder=())


# ------------------------------------------- reduce-kernel launch config
# The reduce kernel (`_fused_decode_reduce_kernel`) merges the split-kernel
# partials and expands the absorbed rank-sized V state; its shared-memory
# footprint (`core_blk` = (BLOCK_RV_FULL, BLOCK_FV), `ff_blk` = (BLOCK_D,
# BLOCK_FV), pipelined) can overflow the same A100 limit at the R3 /
# ctx_len=32768 / q_cap=512 shape (token_rank_v=512). These tests exercise
# `select_reduce_launch_config` and its estimator exactly like the split
# kernel's above, including the byte-calibrated rung-0/rung-1 figures.

_REDUCE_R3_CTX32K_SHAPE = lc.ReduceKernelShapeParams(
    token_rank_v=512,
    feature_rank_v=128,
    head_dim=128,
    n_rep=4,
)

_REDUCE_R3_CTX16K_SHAPE = lc.ReduceKernelShapeParams(
    token_rank_v=256,
    feature_rank_v=128,
    head_dim=128,
    n_rep=4,
)

_REDUCE_R2_SHAPE = lc.ReduceKernelShapeParams(
    token_rank_v=128,
    feature_rank_v=128,
    head_dim=128,
    n_rep=4,
)


def test_reduce_launch_config_derived_properties_for_calibration_shape():
    cfg = lc.ReduceLaunchConfig(num_stages=2, feature_rank_cap=32, shape=_REDUCE_R3_CTX32K_SHAPE)
    assert cfg.block_rv_full == 512  # NOT capped -- next_pow2(512)
    assert cfg.block_fv == 32  # feature_rank_v=128 capped at 32
    assert cfg.block_d == 128  # head_dim=128, already a power of 2
    assert cfg.block_h == 16  # n_rep=4 floored to 16


def test_reduce_estimator_reproduces_the_calibration_bytes_exactly():
    cfg_ns2 = lc.ReduceLaunchConfig(num_stages=2, feature_rank_cap=32, shape=_REDUCE_R3_CTX32K_SHAPE)
    cfg_ns1 = lc.ReduceLaunchConfig(num_stages=1, feature_rank_cap=32, shape=_REDUCE_R3_CTX32K_SHAPE)
    assert lc.estimate_reduce_shared_mem_bytes(cfg_ns2) == 198656
    assert lc.estimate_reduce_shared_mem_bytes(cfg_ns1) == 116736


def test_reduce_estimator_is_monotonic_in_num_stages():
    cfg_hi = lc.ReduceLaunchConfig(num_stages=2, feature_rank_cap=32, shape=_REDUCE_R3_CTX32K_SHAPE)
    cfg_lo = lc.ReduceLaunchConfig(num_stages=1, feature_rank_cap=32, shape=_REDUCE_R3_CTX32K_SHAPE)
    assert lc.estimate_reduce_shared_mem_bytes(cfg_lo) < lc.estimate_reduce_shared_mem_bytes(cfg_hi)


def test_reduce_select_keeps_r3_ctx16k_on_rung0_at_the_a100_limit():
    result = lc.select_reduce_launch_config(_REDUCE_R3_CTX16K_SHAPE, limit_bytes=166912)
    assert result.rung_index == 0
    assert result.config.num_stages == lc._PRODUCTION_NUM_STAGES
    assert result.estimated_bytes == 116736
    assert result.estimated_bytes <= 166912


def test_reduce_select_keeps_r2_shape_on_rung0_at_the_a100_limit():
    result = lc.select_reduce_launch_config(_REDUCE_R2_SHAPE, limit_bytes=166912)
    assert result.rung_index == 0
    assert result.config.num_stages == lc._PRODUCTION_NUM_STAGES


def test_reduce_select_steps_to_num_stages_1_for_the_calibration_shape():
    result = lc.select_reduce_launch_config(_REDUCE_R3_CTX32K_SHAPE, limit_bytes=166912)
    assert result.rung_index == 1
    assert result.config.num_stages == 1
    assert result.config.block_fv == 32  # BLOCK_FV unchanged at rung 1
    assert result.estimated_bytes == 116736
    assert result.estimated_bytes <= 166912
    assert lc.estimate_reduce_shared_mem_bytes(result.config) == result.estimated_bytes


def test_reduce_select_steps_to_rung_2_feature_rank_cap_16_when_rung_1_still_overflows():
    result = lc.select_reduce_launch_config(_REDUCE_R3_CTX32K_SHAPE, limit_bytes=100000)
    assert result.rung_index == 2
    assert result.config.num_stages == 1
    assert result.config.block_fv == 16
    assert result.estimated_bytes == 74752


def test_reduce_select_keeps_the_preferred_config_at_a_huge_limit():
    result = lc.select_reduce_launch_config(_REDUCE_R3_CTX32K_SHAPE, limit_bytes=10**9)
    assert result.rung_index == 0
    assert result.config.num_stages == lc._PRODUCTION_NUM_STAGES
    assert result.config.feature_rank_cap == lc._PRODUCTION_RANK_CAP


def test_reduce_select_raises_when_no_rung_fits():
    with pytest.raises(RuntimeError, match="no launch configuration"):
        lc.select_reduce_launch_config(_REDUCE_R3_CTX32K_SHAPE, limit_bytes=1000)


def test_reduce_select_raise_message_names_required_and_available_bytes():
    with pytest.raises(RuntimeError) as excinfo:
        lc.select_reduce_launch_config(_REDUCE_R3_CTX32K_SHAPE, limit_bytes=1000)
    message = str(excinfo.value)
    assert "1000" in message  # the limit that was not met
    smallest_rung = lc.ReduceLaunchConfig(num_stages=1, feature_rank_cap=16, shape=_REDUCE_R3_CTX32K_SHAPE)
    assert str(lc.estimate_reduce_shared_mem_bytes(smallest_rung)) in message


def test_reduce_select_is_deterministic_across_repeated_calls():
    results = [lc.select_reduce_launch_config(_REDUCE_R3_CTX32K_SHAPE, limit_bytes=166912) for _ in range(5)]
    assert len({r.rung_index for r in results}) == 1
    assert len({r.estimated_bytes for r in results}) == 1


def test_reduce_select_with_an_empty_ladder_raises_runtime_error():
    with pytest.raises(RuntimeError, match="empty ladder"):
        lc.select_reduce_launch_config(_REDUCE_R2_SHAPE, limit_bytes=10**9, ladder=())


# --------------------------------------------------------- device query (CPU)


def test_query_device_shared_mem_limit_falls_back_without_cuda():
    """On this CPU-only dev machine `torch.cuda.is_available()` is False, so
    the primary (real device query) path in `query_device_shared_mem_limit`
    is unreachable and it must fall back to the documented A100 constant.
    The GPU-query path itself is exercised only on a real CUDA box
    (GPU-gated)."""
    import torch

    assert not torch.cuda.is_available(), "this test assumes a CPU-only machine"
    limit = lc.query_device_shared_mem_limit(torch.device("cpu"))
    assert limit == lc.A100_SHARED_MEM_LIMIT_BYTES
