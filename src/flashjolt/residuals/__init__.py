from .base import EncodedResidual, ResidualEncoder
from .jl_rotated import JLRotatedResidual

REGISTRY: dict[str, type[ResidualEncoder]] = {
    "jl_rotated": JLRotatedResidual,
}

__all__ = [
    "EncodedResidual",
    "ResidualEncoder",
    "JLRotatedResidual",
    "REGISTRY",
]
