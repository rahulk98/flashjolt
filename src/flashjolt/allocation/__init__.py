from typing import Callable

from .base import BudgetSpec, RankAllocator
from .lagrangian_joint import JointTuckerJLAllocator
from .memory import mem_original, mem_tucker4d_compressed

# Mode indices for the 4D Tucker rank tuple (r_L, r_h, r_T, r_d).
# Variants pin layer (0) and head (1) at max — empirically incompressible —
# and let the allocator vary only T (and optionally d_h).
_TUCKER2_MODES = (2, 3)   # token + head_dim

REGISTRY: dict[str, Callable[[], RankAllocator]] = {
    "tucker+jl_joint": lambda: JointTuckerJLAllocator(active_modes=_TUCKER2_MODES),
}

__all__ = [
    "BudgetSpec",
    "RankAllocator",
    "JointTuckerJLAllocator",
    "mem_original",
    "mem_tucker4d_compressed",
    "REGISTRY",
]
