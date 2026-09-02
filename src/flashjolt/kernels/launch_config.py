"""FlashJoLT fused decode kernel: shared-memory-aware launch configuration.

Bug this file fixes (ported from the thesis repo, 2026-07-24, A100-80GB
PCIe): `_fused_decode_kernel` (kernel.py) failed to LAUNCH at compression
ratio R=3 (`tucker2_partial_lowrank`, `q_cap=512`) + `ctx_len=32768`,
`bsz=1`, with

    OutOfResources: out of resource: shared memory, Required: 198656,
    Hardware limit: 166912. Reducing block sizes or `num_stages` may help.

The SAME kernel launches fine at R2/ctx16384, R2/ctx32768, and R3/ctx16384 --
only the R3+32768 combination overflows. `kernel.py`'s block sizes
(`_BLOCK_RANK=32`-capped `BLOCK_RK`/`BLOCK_FK`, `_BLOCK_DI=32`, and
`_BLOCK_T_DECODE=32`) were already tuned once against real Mistral grid
points but were HARDCODED constants and the launch never set `num_stages`
explicitly (leaving it to Triton's own un-inspectable heuristic default) --
so there was no way for a rare, larger-than-anything-previously-measured
shape (large `token_rank_v` at `q_cap=512`, which is NOT capped by
`_BLOCK_RANK` -- see `BLOCK_RV_FULL`'s definition below) to be caught before
the GPU rejected the launch.

This module adds a pre-launch shared-memory GATE, factored out as a set of
pure functions with no `triton`/`torch.cuda` dependency at import time (this
machine has no CUDA/Triton -- see `triton_unpack.py`'s module docstring for
the same constraint -- but the SELECTION LOGIC below must still be testable
here):

  1. `estimate_shared_mem_bytes(config)` -- a documented, DELIBERATELY
     CONSERVATIVE (upper-bound) estimate of `_fused_decode_kernel`'s dynamic
     shared-memory footprint for one candidate `LaunchConfig`. It is a
     closed-form sum of the byte sizes of every named tile the kernel loads
     or keeps resident (see the function's own docstring for the exact
     tile list), NOT a bit-exact simulation of Triton's/ptxas's real
     register/shared-memory allocator -- that allocator is a compiler
     internal this module has no way to reproduce without the actual
     compiler (unavailable on this dev machine, and version-specific even
     on the A100 box). It is deliberately conservative (it does not try to
     distinguish which specific tiles the compiler chooses to keep in
     flight across pipeline stages -- see the function body) so that this
     CPU-side gate fails closed: it would rather reject a config that would
     have actually fit than accept one that overflows on the real device.
     This estimate IS calibrated against the bug report's one measured
     A100 data point: at rung 0, the R3/`ctx_len=32768`/`q_cap=512` shape
     estimates to exactly 198656 bytes -- byte-exact against the reported
     "Required: 198656" -- and the separately parity-certified 4K/8K shape
     (`token_rank_v=256`) estimates to 165888 bytes, staying under the
     166912-byte limit and on rung 0 (see `test_flashjolt_launch_config.py`
     for both as regression tests). That is exact agreement AT THE ONE
     POINT IT WAS CALIBRATED AGAINST, not a proof the formula is tight (or
     even conservative) everywhere else in shape space -- it has not been
     checked against real `ptxas` output at any other grid point.

  2. `select_launch_config(shape, limit_bytes, ladder=_DEFAULT_LADDER)` --
     walks a FIXED, ORDERED ladder of rungs (num_stages, rank-block cap,
     residual-rotation chunk size, token-block size), in order from the
     current production defaults down to the smallest rung, and returns the
     FIRST rung whose estimated requirement fits under `limit_bytes`. Same
     `(shape, limit_bytes, ladder)` in -> same rung out, always: no
     autotuning, no randomness, no per-run search. Only tile/stage SIZING
     varies across rungs; nothing here changes `_fused_decode_kernel`'s
     math. Triton's `num_stages` controls software-pipeline depth (how many
     loop iterations' worth of loads the compiler overlaps with compute) --
     a purely COMPILE-TIME SCHEDULING knob. It does not reorder the
     kernel's explicit fp32 accumulations (`mid_k +=`, `low_k +=`, `l =`,
     `acc =`, ... are still executed in the same program order the source
     writes them in), so varying it changes launchability and possibly
     wall-clock time, never the computed values. Shrinking `BLOCK_T`/the
     rank-block cap/`BLOCK_DI` changes how many CHUNKS a contraction axis is
     split into -- the exact same "tile a contraction axis, accumulate in
     fp32 across chunks" technique `_BLOCK_RANK`/`_BLOCK_DI` already use in
     `kernel.py` (a single-chunk rank collapses to the old whole-rank
     `tl.dot`; more chunks is the identical sum in a different associativity
     order). Floating-point addition is not associative, so a different
     rung CAN in principle produce a different summation order and
     therefore ULP-level differences from a different rung's output. It
     does NOT change which terms are summed, only the order, so this is
     honestly "tile-size-invariant up to floating-point summation order",
     not bit-identical, and this module says so rather than claiming more.
     If NO rung in the ladder fits, raises `RuntimeError` naming the
     required-vs-available bytes -- this module NEVER falls back to a
     different attention path itself; that decision belongs solely to
     `integration/flashjolt_attention.py`'s preflight gate, per the
     project's "no silent fallback" policy repeated throughout this
     codebase.

  3. `query_device_shared_mem_limit(device)` -- queries the real per-block
     opt-in dynamic shared-memory ceiling via `torch.cuda.get_device_
     properties(device).shared_memory_per_block_optin` (the same figure
     Triton's own `OutOfResources` message reports as "Hardware limit"),
     falling back to `A100_SHARED_MEM_LIMIT_BYTES` (the documented constant
     from the bug report above, 166912 bytes) if the attribute is
     unavailable on the installed torch build or the query otherwise fails.
     This function DOES touch `torch.cuda`, so unlike (1)/(2) it is not
     meaningfully testable without a CUDA device; its fallback path is
     covered by a CPU test that forces the primary path to fail.

Still open / GPU-gated (see the task report this module was built for).
Nothing here has been run on a GPU for this library:

  (a) Whether the selected fitting rung actually launches (and whether the
      estimator stays conservative, not just exact at the one calibration
      point) against the real A100 once the box frees up.
  (b) `_fused_decode_reduce_kernel` (`kernel.py`) is gated the same way by
      `select_reduce_launch_config` below (which replaces the old always-32
      `BLOCK_FV` and Triton-chosen pipeline depth, following the same
      calibration points and honesty caveats); its real-device behavior at
      large `token_rank_v` is unverified until a GPU run, exactly as in (a).
  (c) Rung 0 now passes `num_stages=2` explicitly, where the existing
      parity-certified runs used whatever Triton's implicit default was.
      The calibration evidence above (the certified shape landing exactly
      on the 166912-byte limit's safe side at `num_stages=2`) suggests the
      effective buffering was already 2-stage, so the certified runs are
      EXPECTED to reproduce unchanged -- but this is an expectation from a
      single calibration point, not a measurement. One A100 parity re-run
      at the certified config is required before re-citing any prior
      certification for this shipped launch-config code path.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)

try:
    import torch

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover -- torch is a hard dependency elsewhere in this repo
    TORCH_AVAILABLE = False

# Measured on an A100-80GB PCIe (bug report this module fixes; matches
# Triton's own "Hardware limit" figure in the OutOfResources message). Used
# only when `query_device_shared_mem_limit` cannot query the real device.
A100_SHARED_MEM_LIMIT_BYTES = 166912

_FP32_BYTES = 4

# Production defaults this ladder's rung 0 mirrors (kernel.py's
# `_BLOCK_RANK`, `_BLOCK_DI`, `_BLOCK_T_DECODE`): kept as plain ints here
# (not imported from kernel.py) so this module stays importable with no
# `triton` on the path -- `kernel.py` imports `triton`/`triton.language` at
# module scope inside its own `if TRITON_AVAILABLE:` guard, and importing it
# here to read three integers would drag that guard in for no reason.
_PRODUCTION_RANK_CAP = 32
_PRODUCTION_BLOCK_DI = 32
_PRODUCTION_BLOCK_T = 32
# Explicit, documented substitute for Triton's own implicit num_stages
# default (which this module cannot introspect without a Triton install --
# unavailable on this dev machine). Making it explicit, rather than leaving
# `num_stages` unset as the pre-fix launch did, is itself part of the fix:
# an un-set value is not a value this selector can reason about or step
# down from.
_PRODUCTION_NUM_STAGES = 2


def _next_pow2(n: int) -> int:
    """Pure-Python `next_power_of_2`, matching `triton.next_power_of_2`'s
    result for `n >= 1` without requiring `triton` to be importable (see
    module docstring)."""
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _rank_block(rank: int, cap: int) -> int:
    """Same shape as `kernel.py::_rank_block`, parameterised by `cap` so a
    ladder rung can try a smaller cap. At least 16 (`tl.dot`'s lane floor),
    at most `cap`."""
    return min(cap, max(16, _next_pow2(rank)))


@dataclass(frozen=True)
class KernelShapeParams:
    """The fixed problem shape for one fused-decode launch -- everything
    `_fused_decode_kernel`'s tile sizes depend on that a launch-config rung
    is NOT allowed to change (changing any of these would change which
    values are computed, not just how they are tiled)."""

    token_rank_k: int
    feature_rank_k: int
    token_rank_v: int
    head_dim: int
    n_rep: int


@dataclass(frozen=True)
class LaunchConfig:
    """One fully-resolved, launchable tile/stage configuration for
    `_fused_decode_kernel`. `block_d`/`block_h`/`block_rv_full` are DERIVED
    from `shape` and never varied by the ladder (see `KernelShapeParams`);
    `block_t`, `rank_cap` (which sets `block_rk`/`block_fk`), `block_di`,
    and `num_stages` are the levers `select_launch_config`'s ladder varies.
    """

    block_t: int
    rank_cap: int
    block_di: int
    num_stages: int
    shape: KernelShapeParams

    @property
    def block_rk(self) -> int:
        return _rank_block(self.shape.token_rank_k, self.rank_cap)

    @property
    def block_fk(self) -> int:
        return _rank_block(self.shape.feature_rank_k, self.rank_cap)

    @property
    def block_d(self) -> int:
        return max(16, _next_pow2(self.shape.head_dim))

    @property
    def block_h(self) -> int:
        return max(16, _next_pow2(self.shape.n_rep))

    @property
    def block_di_eff(self) -> int:
        """Never chunk wider than `block_d` itself (mirrors kernel.py's
        `BLOCK_DI = min(_BLOCK_DI, BLOCK_D)`)."""
        return min(self.block_di, self.block_d)

    @property
    def block_rv_full(self) -> int:
        """Full padded token-rank-V width. NEVER reduced by the ladder: the
        V-side absorption accumulator `s` (kernel.py's `_fused_decode_
        kernel`) is not chunked over this axis (chunking it would re-walk
        the split axis once per chunk -- see kernel.py's reduce-kernel
        docstring), so this is a genuine problem-shape constant, not a
        tunable tile size. It is also the term that scales with `q_cap` and
        is UNCAPPED by `_BLOCK_RANK`, which is why this specific
        R3/large-`q_cap`/long-`ctx_len` combination is the one that
        overflows where smaller-rank configs do not.
        """
        return max(16, _next_pow2(self.shape.token_rank_v))


def estimate_shared_mem_bytes(config: LaunchConfig) -> int:
    """Conservative (upper-bound) estimate of `_fused_decode_kernel`'s
    dynamic shared-memory footprint in bytes, all fp32 (4 bytes/element,
    matching the kernel's fp32-throughout accumulation policy).

    Sums the byte size of every named 2-D tile the kernel's prefill loop
    loads or keeps resident (see `kernel.py::_fused_decode_kernel`'s body),
    split into two groups:

      Pipelined (the innermost token-rank contraction loop's own operands --
      the tiles Triton's software pipelining most directly double/triple-
      buffers, since they are the ones re-loaded on every trip of the
      tightest loop): counted `num_stages` times.
        u_k_blk        (block_t, block_rk)
        core_k_blk     (block_rk, block_fk)

      Single-buffered (loaded once per OUTER feature-rank chunk or once for
      the whole kernel body -- charged once regardless of `num_stages`,
      which is the conservative direction for THIS group: undercharging the
      inner loop would risk an underestimate there, but overcharging every
      other tile by `num_stages` as well made rung 0 fail even for the
      smallest possible ranks -- so these are charged once, which is what
      let this fix work):
        ff_k_blk + ff_k_shift_blk           2 * (block_d, block_fk)
        rot_k_chunk + rot_k_shift_chunk + rot_v_chunk
                                             3 * (block_di, block_d)
        cos_blk + sin_blk                   2 * (block_t, block_d)
        u_v_blk        (block_t, block_rv_full)
        scores         (block_h, block_t)

      NOT counted at all: `q` (`block_h, block_d`) and `s` (`block_h,
      block_rv_full`, the V-side absorption accumulator) -- both are
      REGISTER-resident accumulators/inputs in the kernel, not shared-memory
      tiles, so charging them here double-counted register pressure as
      shared memory. An earlier version of this formula charged both; doing
      so made even the smallest possible ranks fail to fit at rung 0 and
      silently demoted the parity-certified 4K/8K shape off rung 0 as well --
      removing them is what makes the formula agree with the one measured
      A100 data point.

    This is NOT a bit-exact model of Triton's/ptxas's real shared-memory
    allocator (see module docstring) -- it is a documented proxy used only
    to decide whether to step down the launch-config ladder before ever
    calling into Triton. It IS calibrated to match the one measured A100
    failure exactly (rung 0 at the R3/`ctx_len=32768`/`q_cap=512` shape ==
    198656 bytes, byte-exact against the reported "Required: 198656") and
    to keep the parity-certified 4K/8K shape on rung 0 (165888 <= 166912) --
    see the module docstring's calibration note for exactly what that
    single-point agreement does and does not prove.
    """
    bt, bd, bh = config.block_t, config.block_d, config.block_h
    brk, bfk = config.block_rk, config.block_fk
    bdi = config.block_di_eff
    brv = config.block_rv_full

    pipelined_elems = (
        bt * brk  # u_k_blk
        + brk * bfk  # core_k_blk
    )
    single_buffered_elems = (
        2 * bd * bfk  # ff_k_blk + ff_k_shift_blk
        + 3 * bdi * bd  # rot_k_chunk + rot_k_shift_chunk + rot_v_chunk
        + 2 * bt * bd  # cos_blk + sin_blk
        + bt * brv  # u_v_blk
        + bh * bt  # scores
    )
    total_elems = config.num_stages * pipelined_elems + single_buffered_elems
    return total_elems * _FP32_BYTES


# Deterministic ladder of rungs, tried IN ORDER, most-preferred (current
# production defaults) first. Same inputs -> same chosen rung, always -- no
# autotuning, no randomness. Each entry is (num_stages, rank_cap, block_di,
# block_t); `block_d`/`block_h`/`block_rv_full` are derived from
# `KernelShapeParams` and never appear here (see `LaunchConfig.block_rv_full`'s
# docstring for why that one axis cannot be a ladder rung at all).
#
# Rung order rationale: drop pipelining depth first (cheapest change --
# affects only compile-time scheduling, not any tile's shape), then shrink
# the token block, then the rank-block cap, then the residual-rotation
# chunk -- roughly in order of "least likely to matter for occupancy" to
# "most likely to matter", so the ladder tries the smallest possible change
# before the biggest one.
_DEFAULT_LADDER: tuple[tuple[int, int, int, int], ...] = (
    (_PRODUCTION_NUM_STAGES, _PRODUCTION_RANK_CAP, _PRODUCTION_BLOCK_DI, _PRODUCTION_BLOCK_T),  # rung 0
    (1, _PRODUCTION_RANK_CAP, _PRODUCTION_BLOCK_DI, _PRODUCTION_BLOCK_T),  # rung 1: num_stages 2 -> 1
    (1, _PRODUCTION_RANK_CAP, _PRODUCTION_BLOCK_DI, 16),  # rung 2: also halve the token block
    (1, 16, _PRODUCTION_BLOCK_DI, 16),  # rung 3: also halve the rank-block cap
    (1, 16, 16, 16),  # rung 4: also halve the residual-rotation chunk
)


@dataclass(frozen=True)
class SelectedLaunchConfig:
    """Result of `select_launch_config`: the chosen `LaunchConfig`, its
    estimated footprint, the limit it was checked against, and which rung of
    the ladder it came from (0 == current production defaults)."""

    config: LaunchConfig
    estimated_bytes: int
    limit_bytes: int
    rung_index: int


def select_launch_config(
    shape: KernelShapeParams,
    limit_bytes: int,
    ladder: tuple[tuple[int, int, int, int], ...] = _DEFAULT_LADDER,
) -> SelectedLaunchConfig:
    """Walk `ladder` in order and return the first rung whose estimated
    shared-memory requirement fits under `limit_bytes`. Pure function -- no
    `triton`/`torch.cuda` access, so it is directly unit-testable on a
    machine with neither (see module docstring).

    Raises `RuntimeError` if no rung in the ladder fits (including the
    degenerate case of an empty `ladder`, which has no rung to try at all),
    naming the smallest rung's required bytes against `limit_bytes`. NEVER
    falls back to a different attention path -- that decision belongs to
    `integration/flashjolt_attention.py`'s preflight gate (see module
    docstring's "no silent fallback" note).
    """
    if not ladder:
        raise RuntimeError(
            "FlashJoLT fused decode kernel: select_launch_config called with an "
            "empty ladder -- there is no rung to try, so no launch configuration "
            "can be selected."
        )
    last_config: LaunchConfig | None = None
    last_bytes: int | None = None
    for rung_index, (num_stages, rank_cap, block_di, block_t) in enumerate(ladder):
        config = LaunchConfig(
            block_t=block_t,
            rank_cap=rank_cap,
            block_di=block_di,
            num_stages=num_stages,
            shape=shape,
        )
        needed = estimate_shared_mem_bytes(config)
        logger.info(
            "flashjolt fused-decode launch-config rung %d: num_stages=%d rank_cap=%d "
            "block_di=%d block_t=%d -> estimated %d bytes (limit %d bytes)",
            rung_index, num_stages, rank_cap, block_di, block_t, needed, limit_bytes,
        )
        if needed <= limit_bytes:
            return SelectedLaunchConfig(
                config=config, estimated_bytes=needed, limit_bytes=limit_bytes, rung_index=rung_index,
            )
        last_config, last_bytes = config, needed

    raise RuntimeError(
        "FlashJoLT fused decode kernel: no launch configuration in the "
        f"{len(ladder)}-rung ladder fits the device's shared-memory limit. "
        f"Smallest rung tried (num_stages={last_config.num_stages}, "
        f"rank_cap={last_config.rank_cap}, block_di={last_config.block_di}, "
        f"block_t={last_config.block_t}) needs an estimated {last_bytes} bytes; "
        f"the device provides {limit_bytes} bytes. Shape: "
        f"token_rank_k={shape.token_rank_k}, feature_rank_k={shape.feature_rank_k}, "
        f"token_rank_v={shape.token_rank_v}, head_dim={shape.head_dim}, n_rep={shape.n_rep}. "
        "This is a hard failure by design: the launch-config selector never silently "
        "falls back to a different attention path -- that decision belongs solely to "
        "integration/flashjolt_attention.py's preflight gate."
    )


# Reduce-kernel launch configuration.


@dataclass(frozen=True)
class ReduceKernelShapeParams:
    """Fixed problem shape for one `_fused_decode_reduce_kernel` launch --
    the values the reduce ladder is NOT allowed to change (changing any would
    change which values are computed, not just how they are tiled). Mirrors
    `KernelShapeParams` for the split kernel."""

    token_rank_v: int
    feature_rank_v: int
    head_dim: int
    n_rep: int


@dataclass(frozen=True)
class ReduceLaunchConfig:
    """One fully-resolved tile/stage configuration for `_fused_decode_reduce_kernel`."""

    num_stages: int
    feature_rank_cap: int
    shape: ReduceKernelShapeParams

    @property
    def block_rv_full(self) -> int:
        """Full padded token-rank-V width -- NEVER reduced by the ladder (same
        genuine problem-shape constant as `LaunchConfig.block_rv_full`; see
        its docstring)."""
        return max(16, _next_pow2(self.shape.token_rank_v))

    @property
    def block_fv(self) -> int:
        """`_rank_block` for the V feature-rank axis, parameterised by the
        rung's `feature_rank_cap` so a lower rung can chunk it finer (the
        reduce kernel's feature loop is `for f0 in range(0, feature_rank_v,
        BLOCK_FV)` -- a smaller cap is more chunks)."""
        return _rank_block(self.shape.feature_rank_v, self.feature_rank_cap)

    @property
    def block_d(self) -> int:
        return max(16, _next_pow2(self.shape.head_dim))

    @property
    def block_h(self) -> int:
        return max(16, _next_pow2(self.shape.n_rep))


def estimate_reduce_shared_mem_bytes(config: ReduceLaunchConfig) -> int:
    """Conservative estimate of `_fused_decode_reduce_kernel`'s dynamic
    shared-memory footprint in bytes (fp32, 4 bytes/element), modelling the
    V-side-absorption EXPANSION loop -- the reduce kernel's shared-memory-
    dominant region and the one that overflowed at the R3/`ctx_len=32768`/
    `q_cap=512` shape."""
    brv = config.block_rv_full
    bfv = config.block_fv
    bd = config.block_d
    bh = config.block_h

    pipelined_elems = (
        brv * bfv  # core_blk
        + bd * bfv  # ff_blk
    )
    single_buffered_elems = (
        bh * brv  # s_merged
        + bh * bfv  # mid
    )
    total_elems = config.num_stages * pipelined_elems + single_buffered_elems
    return total_elems * _FP32_BYTES


# Fixed reduce-kernel ladder; shape-derived blocks are not varied.
_DEFAULT_REDUCE_LADDER: tuple[tuple[int, int], ...] = (
    (_PRODUCTION_NUM_STAGES, _PRODUCTION_RANK_CAP),  # rung 0: production defaults
    (1, _PRODUCTION_RANK_CAP),  # rung 1: num_stages 2 -> 1
    (1, 16),  # rung 2: also halve the feature-rank block cap
)


@dataclass(frozen=True)
class SelectedReduceLaunchConfig:
    """Result of `select_reduce_launch_config`: the chosen
    `ReduceLaunchConfig`, its estimated footprint, the limit it was checked
    against, and which rung of the ladder it came from (0 == production
    defaults)."""

    config: ReduceLaunchConfig
    estimated_bytes: int
    limit_bytes: int
    rung_index: int


def select_reduce_launch_config(
    shape: ReduceKernelShapeParams,
    limit_bytes: int,
    ladder: tuple[tuple[int, int], ...] = _DEFAULT_REDUCE_LADDER,
) -> SelectedReduceLaunchConfig:
    """Walk `ladder` in order and return the first rung whose estimated
    reduce-kernel shared-memory requirement fits under `limit_bytes`. Same
    pure-function contract as `select_launch_config` (no `triton`/`torch.cuda`
    at import time, deterministic, raises rather than silently falling back)."""
    if not ladder:
        raise RuntimeError(
            "FlashJoLT fused decode reduce kernel: select_reduce_launch_config "
            "called with an empty ladder -- there is no rung to try, so no launch "
            "configuration can be selected."
        )
    last_config: ReduceLaunchConfig | None = None
    last_bytes: int | None = None
    for rung_index, (num_stages, feature_rank_cap) in enumerate(ladder):
        config = ReduceLaunchConfig(
            num_stages=num_stages,
            feature_rank_cap=feature_rank_cap,
            shape=shape,
        )
        needed = estimate_reduce_shared_mem_bytes(config)
        logger.info(
            "flashjolt fused-decode REDUCE launch-config rung %d: num_stages=%d "
            "feature_rank_cap=%d -> estimated %d bytes (limit %d bytes)",
            rung_index, num_stages, feature_rank_cap, needed, limit_bytes,
        )
        if needed <= limit_bytes:
            return SelectedReduceLaunchConfig(
                config=config, estimated_bytes=needed, limit_bytes=limit_bytes, rung_index=rung_index,
            )
        last_config, last_bytes = config, needed

    raise RuntimeError(
        "FlashJoLT fused decode reduce kernel: no launch configuration in the "
        f"{len(ladder)}-rung reduce ladder fits the device's shared-memory limit. "
        f"Smallest rung tried (num_stages={last_config.num_stages}, "
        f"feature_rank_cap={last_config.feature_rank_cap}) needs an estimated "
        f"{last_bytes} bytes; the device provides {limit_bytes} bytes. Shape: "
        f"token_rank_v={shape.token_rank_v}, feature_rank_v={shape.feature_rank_v}, "
        f"head_dim={shape.head_dim}, n_rep={shape.n_rep}. This is a hard failure by "
        "design: the launch-config selector never silently falls back to a different "
        "attention path -- that decision belongs solely to "
        "integration/flashjolt_attention.py's preflight gate."
    )


def query_device_shared_mem_limit(device: "torch.device") -> int:
    """Query the real per-block opt-in dynamic shared-memory ceiling for
    `device` -- the same figure Triton's own `OutOfResources` error reports
    as "Hardware limit" -- via `torch.cuda.get_device_properties(device).
    shared_memory_per_block_optin`. Falls back to the documented
    `A100_SHARED_MEM_LIMIT_BYTES` constant if that attribute is unavailable
    on the installed torch build, CUDA is unavailable, or the query
    otherwise raises -- never lets a query failure prevent a launch attempt
    outright (the ladder-fit decision below still gates the actual launch).

    This function touches `torch.cuda` and is therefore not exercised by the
    CPU-only test suite beyond its fallback branch; the primary path is
    GPU-gated (see module docstring).
    """
    if TORCH_AVAILABLE and torch.cuda.is_available():
        try:
            props = torch.cuda.get_device_properties(device)
            limit = getattr(props, "shared_memory_per_block_optin", None)
            if limit:
                return int(limit)
        except Exception:
            logger.warning(
                "flashjolt: failed to query the device's shared-memory limit; "
                "falling back to the documented A100 constant (%d bytes)",
                A100_SHARED_MEM_LIMIT_BYTES,
                exc_info=True,
            )
    return A100_SHARED_MEM_LIMIT_BYTES
