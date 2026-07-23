from .base import Approximation, Decomposition, Tucker4DApproximation
from .tucker2_partial import Tucker2Partial
from .tucker2_partial_lowrank import Tucker2PartialMode2LowRank, resolve_q_cap

REGISTRY: dict[str, type[Decomposition]] = {
    "tucker2_partial": Tucker2Partial,
    "tucker2_partial_lowrank": Tucker2PartialMode2LowRank,
}

__all__ = [
    "Approximation",
    "Decomposition",
    "Tucker4DApproximation",
    "Tucker2Partial",
    "Tucker2PartialMode2LowRank",
    "resolve_q_cap",
    "REGISTRY",
]
