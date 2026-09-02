from __future__ import annotations

from dataclasses import dataclass


@dataclass
class EncodedResidual:
    payload: object
    shape: tuple[int, ...]
    nbytes: int
