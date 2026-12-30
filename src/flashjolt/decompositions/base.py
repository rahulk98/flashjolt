from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import tensorly as tl
import torch

tl.set_backend("pytorch")


class Approximation(ABC):
    ranks: tuple[int, ...]
    shape: tuple[int, ...]

    @abstractmethod
    def reconstruct(self) -> torch.Tensor: ...

    @abstractmethod
    def footprint_bytes(self, dtype_bytes: int = 2) -> int: ...


class Decomposition(ABC):
    @abstractmethod
    def fit(
        self,
        X: torch.Tensor,
        ranks: tuple[int, ...],
    ) -> "Approximation": ...

    @abstractmethod
    def hosvd_singular_values(self, X: torch.Tensor) -> list[torch.Tensor]: ...

    @abstractmethod
    def max_ranks(self, shape: tuple[int, ...]) -> tuple[int, ...]: ...


@dataclass
class Tucker4DApproximation(Approximation):
    core: torch.Tensor
    factors: list[torch.Tensor]
    ranks: tuple[int, ...]
    shape: tuple[int, ...]
    orig_dtype: torch.dtype
    _identity_prefix: bool = False

    def cast_storage_bf16_(self) -> None:
        self.core = self.core.to(torch.bfloat16)
        self.factors[2] = self.factors[2].to(torch.bfloat16)
        self.factors[3] = self.factors[3].to(torch.bfloat16)

    def reconstruct(self) -> torch.Tensor:
        if self._identity_prefix and len(self.factors) == 4 and self.core.ndim == 4:
            core32 = self.core.to(torch.float32)
            u2 = self.factors[2].to(torch.float32)
            u3 = self.factors[3].to(torch.float32)
            absorbed = torch.matmul(core32, u3.T)
            return torch.matmul(u2, absorbed).to(self.orig_dtype)
        core32 = self.core.to(torch.float32)
        factors32 = [f.to(torch.float32) for f in self.factors]
        X_hat = tl.tucker_to_tensor((core32, factors32))
        return X_hat.to(self.orig_dtype)

    def reconstruct_slot(self, slot: int) -> torch.Tensor:
        if self._identity_prefix and len(self.factors) == 4 and self.core.ndim == 4:
            core32 = self.core[slot].to(torch.float32)
            u2 = self.factors[2].to(torch.float32)
            u3 = self.factors[3].to(torch.float32)
            absorbed = torch.matmul(core32, u3.T)
            return torch.matmul(u2, absorbed).to(self.orig_dtype)
        return self.reconstruct()[slot]

    def footprint_bytes(self, dtype_bytes: int = 2) -> int:
        from ..allocation.memory import mem_tucker4d_compressed

        return mem_tucker4d_compressed(self.ranks, self.shape, dtype_bytes)
