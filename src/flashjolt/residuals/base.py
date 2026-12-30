from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class EncodedResidual:
    payload: Any
    shape: tuple[int, ...]
    nbytes: int
