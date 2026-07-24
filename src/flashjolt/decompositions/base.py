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

    def payload_tensors(self) -> list[torch.Tensor]:
        """Tensors this approximation stores persistently (e.g. a Tucker
        core + factor matrices). Default: none -- a safe fallback for
        subclasses that don't opt into `quantize_payload_`.
        """
        return []

    def quantize_payload_(self, bits: int) -> None:
        """In-place quantize-dequantize (Q-DQ) every tensor returned by
        `payload_tensors()` to `bits` bits/element
        (`flashjolt.residuals._quant.quantize_dequantize_block`), and
        record the achieved bit-width so a subsequent `footprint_bytes()`
        call prices the payload at `bits` (plus per-block fp32 scales)
        instead of the default `dtype_bytes` convention.

        Mutates the payload tensors in place (`Tensor.copy_`), so any other
        object already holding a reference to them (e.g. a cached
        reconstruction) sees the quantized values on its next use -- this
        applies the quantization for real; it is not a hypothetical
        re-pricing.

        Raises NotImplementedError if `payload_tensors()` returns an empty
        list (the subclass has not opted in).
        """
        from ..residuals._quant import quantize_dequantize_block

        tensors = self.payload_tensors()
        if not tensors:
            raise NotImplementedError(
                f"{type(self).__name__} has no payload tensors to quantize "
                "(payload_tensors() returned an empty list); override it to "
                "support quantize_payload_."
            )
        total_bytes = 0
        for t in tensors:
            x_hat, nbytes = quantize_dequantize_block(t, bits)
            t.copy_(x_hat)
            total_bytes += nbytes
        self._quant_bits = int(bits)
        self._quant_bytes = int(total_bytes)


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
    """Fitted 4D Tucker approximation from `Tucker2Partial`/
    `Tucker2PartialMode2LowRank.fit`: modes 0 (layer-group) and 1 (head) are
    always identity (`factors[0]`/`factors[1]`, full-rank `torch.eye`), modes
    2 (token) and 3 (feature/head-dim) are the actually-fitted low-rank
    factors (`factors[2]`/`factors[3]`). This 2-identity/2-fitted split is a
    hardcoded convention of both decompositions (`Tucker2Partial._ACTIVE =
    (2, 3)`), not something this class re-derives.

    Storage dtype (bf16 batch, 2026-07): `core`/`factors[2]`/`factors[3]` are
    stored in bf16 after `cast_storage_bf16_()` runs (the storage choke point
    is `CompressedKVCache._compress_prefill`, immediately after `fit()`
    returns) -- this is what makes `footprint_bytes(dtype_bytes=2)` (the
    default, matching bf16) a PHYSICALLY REAL price instead of a modeling
    fiction; before this change the byte model priced fp32-resident factors
    at the bf16 convention (see `mem_tucker4d_compressed`'s docstring
    history / `notes.md` 2026-07-2x for the ctx8192 ratio-2 17.2 MiB priced
    vs. 22.4 MiB resident gap this closes). `factors[0]`/`factors[1]` (the
    identity factors) are left in fp32 and NOT cast: `mem_tucker4d_compressed`
    already counts them at negligible size (`dims[0]**2 + dims[1]**2`
    elements -- group-size-squared plus head-count-squared, orders of
    magnitude below the token-mode/feature-mode factors and the core), so
    casting them buys no measurable byte savings and would only add a
    special-cased eye-matrix bf16 round-trip for no benefit.

    Priced-vs-physical accounting (exact, not just "negligible"): at
    `dtype_bytes=2`, `footprint_bytes(2)` (core + `factors[2]`/`factors[3]`)
    equals the ACTUAL bytes resident for those three tensors -- both are
    bf16, 2 bytes/element, so pricing and physical storage agree exactly for
    them. `factors[0]`/`factors[1]` are the one place priced and physical
    diverge: `footprint_bytes` prices them at `dtype_bytes` bytes/element
    (2, same as everything else) via the same `dims[m] * ranks[m]` sum, but
    they are physically fp32 (4 bytes/element), never cast. Since modes 0/1
    are identity (`ranks[0] == dims[0] == L_g`, the group size; `ranks[1] ==
    dims[1] == n_kv`, the group's head count), the resulting gap is exactly
    `(L_g**2 + n_kv**2) * (4 - 2) == (L_g**2 + n_kv**2) * 2` bytes per
    `Tucker4DApproximation` (i.e. per group, per K or V side) -- a small,
    closed-form constant, not a fuzzy "negligible" hand-wave. See
    `tests/test_bf16_storage_contract.py` for a real-fixture regression test
    of this exact identity.

    Compute stays fp32 throughout: `reconstruct()` upcasts every stored
    tensor to fp32 before the Tucker multilinear product and returns fp32
    (`.to(orig_dtype)` for the caller-facing cast only), matching the
    frozen fp32-accumulation contract in `kernels/layout.py`.
    """

    core: torch.Tensor
    factors: list[torch.Tensor]
    ranks: tuple[int, ...]
    shape: tuple[int, ...]
    orig_dtype: torch.dtype
    # Set by `quantize_payload_` (base class); None means "not quantized" --
    # footprint_bytes then falls back to the dtype_bytes convention below.
    # This keeps quant_bits=None byte-identical to pre-quantization behavior.
    _quant_bits: int | None = None
    _quant_bytes: int | None = None

    def cast_storage_bf16_(self) -> None:
        """In-place storage-dtype cast: `core` and the fitted (non-identity)
        `factors[2]`/`factors[3]` -> `torch.bfloat16`. `factors[0]`/
        `factors[1]` (modes 0/1, always identity per `Tucker2Partial`/
        `Tucker2PartialMode2LowRank.fit`) are left untouched -- see the class
        docstring for why. Called ONCE, right after `fit()` returns, at the
        one storage choke point (`CompressedKVCache._compress_prefill`)
        before `reconstruct()` is used to form the JL residual, so the
        residual is computed against the ACTUAL bf16-rounded approximation
        that will be resident at decode time, not an illusory fp32 one (a
        residual computed against fp32 factors would leave a systematic bias
        once decode-time reconstruction uses the bf16-rounded factors
        instead). Idempotent: casting an already-bf16 tensor via `.to()` is a
        no-op that returns the same tensor object.
        """
        self.core = self.core.to(torch.bfloat16)
        self.factors[2] = self.factors[2].to(torch.bfloat16)
        self.factors[3] = self.factors[3].to(torch.bfloat16)

    def reconstruct(self) -> torch.Tensor:
        # Upcast every stored tensor to fp32 before the multilinear product:
        # `core`/`factors[2]`/`factors[3]` may be bf16 storage (see
        # `cast_storage_bf16_`), and tensorly/torch do not silently
        # type-promote across float dtypes in tensordot/matmul, so mixing a
        # bf16 core with fp32 identity factors would raise (or, pre-fix,
        # silently compute in bf16) without this. `.to(torch.float32)` is a
        # no-op copy for the already-fp32 identity factors.
        core32 = self.core.to(torch.float32)
        factors32 = [f.to(torch.float32) for f in self.factors]
        X_hat = tl.tucker_to_tensor((core32, factors32))
        return X_hat.to(self.orig_dtype)

    def payload_tensors(self) -> list[torch.Tensor]:
        return [self.core, *self.factors]

    def footprint_bytes(self, dtype_bytes: int = 2) -> int:
        if self._quant_bits is not None:
            return int(self._quant_bytes)
        # Local import: breaks a circular import (allocation.base imports
        # decompositions.base at module scope).
        from ..allocation.memory import mem_tucker4d_compressed

        return mem_tucker4d_compressed(self.ranks, self.shape, dtype_bytes)
