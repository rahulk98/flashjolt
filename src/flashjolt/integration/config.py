from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CompressedCacheConfig:
    target_compression_ratio: float | None = 4.0
    memory_budget_bytes: int | None = None
    decomposition: str = "tucker2_partial_lowrank"
    q_cap: int | None = None
    grouping: str = "adaptive"
    alignment_source: str = "k_only"
    dtype_bytes: int = 2
    residual_seed: int = 0
    fused: str = "off"
    fused_decode_precision: str = "ieee"
    factor_storage_dtype: str = "bf16"
    mode3_gram: bool = False

    def __post_init__(self) -> None:
        budgets = [self.target_compression_ratio, self.memory_budget_bytes]
        n_set = sum(b is not None for b in budgets)
        if n_set != 1:
            raise ValueError(
                "CompressedCacheConfig requires exactly one of "
                "(target_compression_ratio, memory_budget_bytes); "
                f"got {n_set} set."
            )
        if self.decomposition not in ("tucker2_partial", "tucker2_partial_lowrank"):
            raise ValueError(
                "decomposition must be one of "
                "('tucker2_partial', 'tucker2_partial_lowrank'); "
                f"got {self.decomposition!r}"
            )
        if self.q_cap is not None and int(self.q_cap) <= 0:
            raise ValueError(
                f"q_cap must be a positive int or None; got {self.q_cap!r}"
            )
        if (
            self.decomposition == "tucker2_partial_lowrank"
            and self.memory_budget_bytes is not None
            and self.q_cap is None
        ):
            raise ValueError(
                "decomposition='tucker2_partial_lowrank' with a "
                "memory_budget_bytes target requires an explicit q_cap; the "
                "R-keyed auto-policy needs a target_compression_ratio. Either "
                "pass q_cap=32|64|... or use decomposition='tucker2_partial'."
            )
        if self.alignment_source not in ("k_only", "v_only", "joint"):
            raise ValueError(
                f"alignment_source must be k_only/v_only/joint; got {self.alignment_source!r}"
            )
        if self.dtype_bytes not in (1, 2, 4):
            raise ValueError(f"dtype_bytes must be 1/2/4; got {self.dtype_bytes}")
        if self.fused not in ("off", "auto", "require"):
            raise ValueError(
                f"fused must be one of ('off', 'auto', 'require'); got {self.fused!r}"
            )
        if self.factor_storage_dtype not in ("bf16", "fp32"):
            raise ValueError(
                "factor_storage_dtype must be one of ('bf16', 'fp32'); "
                f"got {self.factor_storage_dtype!r}"
            )

    @property
    def use_fused_decode(self) -> bool:
        return self.fused != "off"

    def budget_mode(self) -> str:
        return "ratio" if self.target_compression_ratio is not None else "bytes"
