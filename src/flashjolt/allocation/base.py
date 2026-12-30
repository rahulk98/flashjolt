from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass
class BudgetSpec:
    mode: Literal["ratio", "bytes", "error"]
    value: float
    dtype_bytes: int = 2
