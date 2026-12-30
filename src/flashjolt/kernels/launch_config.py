from __future__ import annotations

import logging
from dataclasses import dataclass

import torch

logger = logging.getLogger(__name__)

A100_SHARED_MEM_LIMIT_BYTES = 166912

_FP32_BYTES = 4

_PRODUCTION_RANK_CAP = 32
_PRODUCTION_BLOCK_DI = 32
_PRODUCTION_BLOCK_T = 32
_PRODUCTION_NUM_STAGES = 2


def _next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _rank_block(rank: int, cap: int) -> int:
    return min(cap, max(16, _next_pow2(rank)))


@dataclass(frozen=True)
class KernelShapeParams:

    token_rank_k: int
    feature_rank_k: int
    token_rank_v: int
    head_dim: int
    n_rep: int


@dataclass(frozen=True)
class LaunchConfig:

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
    def block_e(self) -> int:
        return max(16, _next_pow2(self.shape.head_dim // 2))

    @property
    def block_di_eff(self) -> int:
        return min(self.block_di, self.block_d)

    @property
    def block_rv_full(self) -> int:
        return max(16, _next_pow2(self.shape.token_rank_v))


def estimate_shared_mem_bytes(config: LaunchConfig) -> int:
    bt, bd, be, bh = config.block_t, config.block_d, config.block_e, config.block_h
    brk = config.block_rk
    bdi = config.block_di_eff
    brv = config.block_rv_full

    pipelined_elems = (
        bt * brk
        + 2 * brk * be
    )
    single_buffered_elems = (
        2 * bdi * be
        + 4 * bt * be
        + bt * brv
        + bt * bd
        + bh * bt
    )
    total_elems = config.num_stages * pipelined_elems + single_buffered_elems
    return total_elems * _FP32_BYTES


_DEFAULT_LADDER: tuple[tuple[int, int, int, int], ...] = (
    (_PRODUCTION_NUM_STAGES, _PRODUCTION_RANK_CAP, _PRODUCTION_BLOCK_DI, _PRODUCTION_BLOCK_T),
    (1, _PRODUCTION_RANK_CAP, _PRODUCTION_BLOCK_DI, _PRODUCTION_BLOCK_T),
    (1, _PRODUCTION_RANK_CAP, _PRODUCTION_BLOCK_DI, 16),
    (1, 16, _PRODUCTION_BLOCK_DI, 16),
    (1, 16, 16, 16),
)


@dataclass(frozen=True)
class SelectedLaunchConfig:

    config: LaunchConfig
    estimated_bytes: int
    limit_bytes: int
    rung_index: int


def select_launch_config(
    shape: KernelShapeParams,
    limit_bytes: int,
    ladder: tuple[tuple[int, int, int, int], ...] = _DEFAULT_LADDER,
) -> SelectedLaunchConfig:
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
        "flashjolt/integration/flashjolt_attention.py's preflight gate."
    )


def query_device_shared_mem_limit(device: "torch.device") -> int:
    if device.type == "cuda":
        try:
            from triton.runtime import driver

            index = device.index if device.index is not None else torch.cuda.current_device()
            return int(driver.active.utils.get_device_properties(index)["max_shared_mem"])
        except Exception:
            logger.warning(
                "flashjolt: failed to query the device's shared-memory limit; "
                "falling back to the documented A100 constant (%d bytes)",
                A100_SHARED_MEM_LIMIT_BYTES,
                exc_info=True,
            )
    return A100_SHARED_MEM_LIMIT_BYTES
