"""FlashJoLT Step 1: the frozen tensor/dtype/rank contract.

This module pins down, with explicit shapes/dtypes/contiguity, every tensor
the eventual fused kernel must consume. It intentionally knows nothing about
fitting: no randomized SVD, no rank allocation, no grouping logic, no JL
projection math. It only describes the ALREADY-FITTED representation shared
by both `experiments/comparison/methods/tucker_joint_fast.py` and
`flashjolt/integration/compressed_cache.py` (two separate reconstruction
paths over the same storage format -- see those modules' docstrings).

Target decode-time math (restated from the Task #44 spec; `reference.py`
implements it):

    K_low[h,t,:] = U_T[t,:] @ G_K[slot,h,:,:] @ U_D_K.T
    K_res[h,t,:] = (unpack(codes_K[h,t,:]) * scale_K[h,t]) @ R_K
    K[h,t,:]     = RoPE(K_low[h,t,:] + K_res[h,t,:])

    V_low[h,t,:] = U_T[t,:] @ G_V[slot,h,:,:] @ U_D_V.T
    V_res[h,t,:] = (unpack(codes_V[h,t,:]) * scale_V[h,t]) @ R_V
    V[h,t,:]     = V_low[h,t,:] + V_res[h,t,:]

Dtype policy: fp32 ACCUMULATION everywhere in this contract and in
`reference.py`/`kernel.py` -- but STORAGE now diverges by tensor group
(bf16 Tucker-factor storage batch, 2026-07; this is a DELIBERATE divergence
from the thesis repo, `master-thesis-private/codebase/kv_compress`, which
still prices and stores Tucker factors at the dtype_bytes convention without
ever materializing bf16 -- see `notes.md`/`tasks/status.md` in this repo's
history for the ctx8192 ratio-2 17.2 MiB priced vs. 22.4 MiB resident gap
that motivated it):

  - `TuckerGroupFactors.core` / `.token_factor` / `.feature_factor`: bf16
    storage (`Tucker4DApproximation.cast_storage_bf16_()` is the storage
    choke point, called once per group right after `fit()` returns in
    `CompressedKVCache._compress_prefill`). This is what makes
    `footprint_bytes(dtype_bytes=2)` -- the production default -- a
    PHYSICALLY REAL price instead of a modeling fiction.
  - `ResidualPayload.scale` / `.rotation` and everything in `AttentionInputs`
    (query, cos/sin, masks, dense decode tail): UNCHANGED, still fp32. Only
    the Tucker factors moved; quantized residuals, per-token scales, and
    cos/sin handling are untouched by this batch.

Every consumer upcasts to fp32 at its own compute entry point before any
arithmetic: `Tucker4DApproximation.reconstruct()` (the dense-path oracle
route), `reference.py`'s `reconstruct_dense`/`_reconstruct_block` (the CPU
oracle), and `kernel.py`'s Triton kernels (every `tl.load` of a Tucker-factor
pointer is immediately followed by `.to(tl.float32)`, so a bf16-dtyped input
tensor is upcast on load with no kernel-body change needed -- Triton infers
the pointer's element type from the tensor object passed at launch).
Accumulation and every `tl.dot` stay fp32 with `input_precision="ieee"`
throughout; only the resting/persisted storage is bf16.

Contiguity / stride decision (read this before writing kernel code against
this contract). The production ``Tucker2Partial(Mode2LowRank).fit`` produces
factor matrices via ``U[:, :rank]`` -- a column-slice of a `torch.linalg.svd`
(or `torch.svd_lowrank`) output. Column-slicing is a non-contiguous VIEW in
PyTorch (row-major storage, so slicing the non-last... actually the *last*
axis here is `rank`, so slicing shrinks the last-axis extent but the STRIDE
between rows still reflects the pre-slice number of columns). Concretely:
``U`` has shape ``(d, d)`` with strides ``(d, 1)``; ``U[:, :r]`` has shape
``(d, r)`` but KEEPS stride ``(d, 1)`` -- not ``(r, 1)`` -- so it is
non-contiguous whenever ``r < d``. This is confirmed empirically for BOTH
factors, not just the token factor the task spec called out: mode 2
(token_factor) AND mode 3 (feature_factor) are produced by the exact same
column-slice pattern in `tucker2_partial.py::Tucker2Partial.fit` and
`tucker2_partial_lowrank.py::Tucker2PartialMode2LowRank.fit`. The Tucker
CORE, by contrast, ends up contiguous in practice: the loop processes modes
in increasing order and the last active mode (3) is also the tensor's last
axis, so its closing `tensordot(...).movedim(-1, 3)` is a no-op permutation
of an already-contiguous `tensordot` output.

Decision: CANONICALIZE, don't propagate arbitrary strides. This contract
requires every `TuckerGroupFactors` instance to hold CONTIGUOUS tensors, and
`canonicalize_tucker_factors()` below is the one entry point that takes
possibly-strided production output and returns a contract-conformant
instance (a plain `.contiguous()` per factor -- values are unchanged, so
this cannot affect numerical parity). Rationale: the eventual Triton kernel
needs known, simple strides to compute block pointers; making every
downstream consumer (this reference, and later the kernel) handle arbitrary
strides multiplies the bug surface for a cost that is one small copy per
group (factors are `rank`-sized, not `T`-sized) done once per prefill, not
per decode step. Supporting arbitrary strides throughout was considered and
rejected as unnecessary generality for a frozen contract whose whole point
is to be simple to validate.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

VALID_BITS = (0, 2, 4, 8)


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _check_fp32(name: str, t: torch.Tensor) -> None:
    _check(
        t.dtype == torch.float32,
        f"{name}: expected dtype=torch.float32, got {t.dtype}",
    )


def _check_bf16(name: str, t: torch.Tensor) -> None:
    _check(
        t.dtype == torch.bfloat16,
        f"{name}: expected dtype=torch.bfloat16, got {t.dtype}",
    )


# --------------------------------------------------------------------- item 1


@dataclass(frozen=True)
class GroupLayout:
    """Maps compressed-KV-cache LAYERS to (group_idx, slot) pairs for the
    joint Tucker fit (the layer-grouping the allocator/decomposition operate
    on -- see `flashjolt/grouping/`). This is NOT the GQA query-head ->
    kv-head mapping; see `HeadMap` below for that.

    `groups[g]` is the list of original layer indices sharing Tucker core
    `g`, in slot order (slot == position within `groups[g]`). Mirrors
    `CompressedKVCache._groups` / `._layer_to_group_slot` exactly.
    """

    groups: list[list[int]]

    def layer_to_slot(self) -> dict[int, tuple[int, int]]:
        out: dict[int, tuple[int, int]] = {}
        for g_idx, group in enumerate(self.groups):
            for slot, layer_idx in enumerate(group):
                out[layer_idx] = (g_idx, slot)
        return out

    def validate(self) -> None:
        _check(len(self.groups) > 0, "GroupLayout: groups must be non-empty")
        seen: set[int] = set()
        for g_idx, group in enumerate(self.groups):
            _check(len(group) > 0, f"GroupLayout: group {g_idx} is empty")
            for layer_idx in group:
                _check(
                    layer_idx not in seen,
                    f"GroupLayout: layer {layer_idx} appears in more than one group",
                )
                seen.add(layer_idx)


# --------------------------------------------------------------- items 2 & 3


@dataclass
class TuckerGroupFactors:
    """One joint Tucker fit shared by every layer in a group, for ONE of K
    or V (K and V each get their own `TuckerGroupFactors` instance -- ranks
    and shapes may differ, see item 5 / `ResidualPayload.bits`).

    Shapes (frozen):
        core:           (group_layers=L_g, kv_heads=n_kv, token_rank, feature_rank)
        token_factor:   (T, token_rank)          -- U_T in the spec
        feature_factor: (head_dim, feature_rank) -- U_D in the spec

    All three tensors are bf16 (STORAGE dtype; see module docstring's Dtype
    policy section -- this is a deliberate divergence from the thesis repo)
    and CONTIGUOUS (see module docstring for why contiguity is required here
    rather than supported generically). Use `canonicalize_tucker_factors()`
    to build an instance from raw `Tucker4DApproximation.core` /
    `.factors[2]` / `.factors[3]` output, which may be non-contiguous.
    Every consumer (`reference.py`, `kernel.py`) upcasts to fp32 at its own
    compute entry point -- this class only carries the bf16 storage.
    """

    core: torch.Tensor
    token_factor: torch.Tensor
    feature_factor: torch.Tensor

    @property
    def num_slots(self) -> int:
        return int(self.core.shape[0])

    @property
    def num_kv_heads(self) -> int:
        return int(self.core.shape[1])

    @property
    def token_rank(self) -> int:
        return int(self.core.shape[2])

    @property
    def feature_rank(self) -> int:
        return int(self.core.shape[3])

    @property
    def seq_len(self) -> int:
        return int(self.token_factor.shape[0])

    @property
    def head_dim(self) -> int:
        return int(self.feature_factor.shape[0])

    def validate(self) -> None:
        _check(self.core.dim() == 4, f"TuckerGroupFactors.core: expected 4D, got {self.core.dim()}D")
        _check(self.token_factor.dim() == 2, "TuckerGroupFactors.token_factor: expected 2D")
        _check(self.feature_factor.dim() == 2, "TuckerGroupFactors.feature_factor: expected 2D")
        _check_bf16("TuckerGroupFactors.core", self.core)
        _check_bf16("TuckerGroupFactors.token_factor", self.token_factor)
        _check_bf16("TuckerGroupFactors.feature_factor", self.feature_factor)
        _check(self.core.is_contiguous(), "TuckerGroupFactors.core must be contiguous")
        _check(self.token_factor.is_contiguous(), "TuckerGroupFactors.token_factor must be contiguous")
        _check(self.feature_factor.is_contiguous(), "TuckerGroupFactors.feature_factor must be contiguous")
        _check(
            self.core.shape[2] == self.token_factor.shape[1],
            f"token_rank mismatch: core={self.core.shape[2]} vs "
            f"token_factor={self.token_factor.shape[1]}",
        )
        _check(
            self.core.shape[3] == self.feature_factor.shape[1],
            f"feature_rank mismatch: core={self.core.shape[3]} vs "
            f"feature_factor={self.feature_factor.shape[1]}",
        )


def canonicalize_tucker_factors(
    core: torch.Tensor,
    token_factor: torch.Tensor,
    feature_factor: torch.Tensor,
) -> TuckerGroupFactors:
    """Build a contract-conformant `TuckerGroupFactors` from raw
    `Tucker4DApproximation` output (`.core`, `.factors[2]`, `.factors[3]`),
    which may be non-contiguous column-slice views (see module docstring).
    `.contiguous()` is a value-preserving copy-if-needed; it never changes
    numerics, only storage layout.

    Casts to bf16 (the contract's storage dtype -- see module docstring's
    Dtype policy section), NOT fp32: production's `Tucker4DApproximation`
    already stores `core`/`factors[2]`/`factors[3]` in bf16
    (`cast_storage_bf16_()`, called once per group in `_compress_prefill`),
    so `.to(torch.bfloat16)` is a no-op for that path; the explicit cast here
    is a defensive normalization for any caller that hands in fp32 (e.g. a
    test building factors directly), so the returned instance always
    satisfies `validate()`'s bf16 check regardless of the caller's input
    dtype.
    """
    out = TuckerGroupFactors(
        core=core.to(torch.bfloat16).contiguous(),
        token_factor=token_factor.to(torch.bfloat16).contiguous(),
        feature_factor=feature_factor.to(torch.bfloat16).contiguous(),
    )
    out.validate()
    return out


def adopt_canonical_tucker_factors(approx) -> TuckerGroupFactors:
    """`canonicalize_tucker_factors`, plus writing the canonical tensors BACK
    into `approx` (`.core`, `.factors[2]`, `.factors[3]`) so exactly ONE copy
    of each factor stays resident.

    Why this exists (resident-memory fix, external review 2026-07-20):
    `Tucker2PartialMode2LowRank.fit` returns `U[:, :rank]` column-slice VIEWS
    whose `untyped_storage()` is the FULL `(T, q_cap)` (resp. `(head_dim,
    head_dim)`) fp32 SVD parent buffer -- rank-independent. Calling
    `canonicalize_tucker_factors` alone copies the view into a fresh
    contiguous tensor but leaves the view alive in the fit state, so BOTH the
    pinned parent AND the contiguous copy stay resident (measured 16.0 MiB of
    parents + 10.7 MiB of copies at ctx8192/target-ratio-2 on Mistral-7B,
    against a 1.6 MiB actual payload -- all fp32-era figures, predating the
    bf16 storage cast below). Writing the canonical tensors back
    releases the parent -- the fit-state view was its only remaining holder
    -- and makes every downstream holder (the fit state itself,
    `experiments/flashjolt/arms.py::ArmSetup.extra`, production's
    `_RuntimeState.factor_cache` in `flashjolt/integration/
    flashjolt_attention.py`) share ONE storage.

    Bf16 storage (2026-07): by the time this runs, `approx.core`/
    `.factors[2]`/`.factors[3]` are already bf16
    (`Tucker4DApproximation.cast_storage_bf16_()` ran earlier in
    `_compress_prefill`, right after `fit()`), so `canonicalize_tucker_factors`'s
    `.to(torch.bfloat16)` below is a no-op dtype-wise -- this function's job
    is unchanged: collapse to one contiguous, exactly-sized copy. The
    fp32->bf16 cast itself already breaks any view into the fp32 SVD parent
    buffer (a dtype conversion cannot alias the original storage), so the
    parent-pinning failure mode above is moot for the bf16 factors; the
    `_exactly_sized` pass below still guards against a merely-strided (not
    necessarily oversized) copy that `.to(bfloat16)` might produce for a
    non-contiguous input, exactly as it did for fp32.

    Numerics: unchanged by construction. `.contiguous()` is a
    value-preserving relayout, and the write-back only swaps which tensor
    OBJECT holds those identical bf16 values; the kernel consumed the
    contiguous copy before this helper existed and consumes the same
    contiguous values after it.

    Idempotent: on a second call the stored factors are already contiguous
    bf16, so `.to()`/`.contiguous()` return `self` and no new storage is
    allocated -- unlike the pre-fix per-call `canonicalize_tucker_factors`,
    which allocated a FRESH copy per call (one per layer of a multi-layer
    group in production's preflight loop).

    `.contiguous()` alone is NOT sufficient to release a parent: PyTorch's
    contiguity check skips size-1 dimensions, so a rank-1 column slice of a
    TRANSPOSED-layout SVD output (LAPACK returns U column-major; torch may
    expose it as a transpose view with strides `(1, d)`) has shape `(d, 1)`,
    stride `(1, d)`, IS `is_contiguous() == True`, and `.contiguous()`
    therefore returns `self` -- still pinning the full parent storage
    (observed with `torch.linalg.svd` mode-3 factors at rank 1). The
    exact-sizing pass below catches every such case by checking the REAL
    allocation (`untyped_storage().nbytes()`) against the logical size and
    cloning -- another value-preserving copy -- when they differ.

    `approx` is duck-typed (needs `.core` and a `.factors` list, i.e.
    `Tucker4DApproximation`-shaped) so this module keeps its "knows nothing
    about fitting" import boundary (see module docstring).
    """
    out = canonicalize_tucker_factors(approx.core, approx.factors[2], approx.factors[3])

    def _exactly_sized(t: torch.Tensor) -> torch.Tensor:
        if t.untyped_storage().nbytes() == t.nelement() * t.element_size():
            return t
        return t.clone()

    out.core = _exactly_sized(out.core)
    out.token_factor = _exactly_sized(out.token_factor)
    out.feature_factor = _exactly_sized(out.feature_factor)
    approx.core = out.core
    approx.factors[2] = out.token_factor
    approx.factors[3] = out.feature_factor
    return out


# ------------------------------------------------------------------- item 4


@dataclass
class ResidualPayload:
    """Per-LAYER residual for one of K/V (residuals are encoded per layer,
    NOT shared across a group, unlike `TuckerGroupFactors`; production
    computes `X_k[slot] - X_k_recon[slot]` and JL-encodes it per layer).

    `bits == 0` is the "no residual term" sentinel (allocator gave this
    layer's K or V zero residual bits): `packed`/`scale` are then empty
    tensors and MUST NOT be read; `reference.py` skips the residual add
    entirely rather than decoding a degenerate payload.

    Shapes (frozen), bits > 0:
        packed:   bit-packed uint8 codes, FLAT (1D), length
                  `ceil(numel * bits / 8)` (matches `_quant.pack`/`payload_quant_bytes`).
                  `_quant.pack` now flattens at EVERY bit width including
                  bits==8 (previously it returned `codes.to(torch.uint8)`
                  unchanged -- the ORIGINAL (kv_heads, T, head_dim) shape --
                  and `_quant.unpack`'s `packed[:numel]` slice only happened
                  to still be correct because `numel` always exceeds
                  `packed.shape[0]` for real KV shapes; fixed for shape
                  consistency, see `_quant.pack`'s docstring). This contract
                  requires a flat `packed` for EVERY bit width so block-range
                  slicing (`reference.unpack_block`) is uniform; use
                  `canonicalize_residual_payload()` to build a conformant
                  instance from raw `JLRotatedResidual`/`_JLPayload` output
                  (a defensive `.reshape(-1)` there, cheap insurance against
                  any future caller that still hands in an ND tensor).
        scale:    (kv_heads, T) fp32, one scale per row (last axis of the
                  original (kv_heads, T, head_dim) residual tensor)
        rotation: (head_dim, head_dim) fp32, the MATERIALIZED orthogonal JL
                  rotation matrix R (production regenerates this from `seed`
                  via `JLRotatedResidual._rotation`; the frozen contract
                  stores the materialized matrix directly -- seed-based
                  regeneration is a Step 2+ packing concern)
        orig_shape: (kv_heads, T, head_dim), the shape `unpack(...).reshape(orig_shape)`
                  must produce before rotation/scale are applied
    """

    packed: torch.Tensor
    scale: torch.Tensor
    bits: int
    numel: int
    rotation: torch.Tensor
    orig_shape: tuple[int, int, int]

    def validate(self) -> None:
        _check(self.bits in VALID_BITS, f"ResidualPayload.bits must be one of {VALID_BITS}, got {self.bits}")
        _check(len(self.orig_shape) == 3, f"ResidualPayload.orig_shape must be 3-tuple, got {self.orig_shape}")
        n_kv, T, head_dim = self.orig_shape
        _check_fp32("ResidualPayload.rotation", self.rotation)
        _check(
            tuple(self.rotation.shape) == (head_dim, head_dim),
            f"ResidualPayload.rotation shape {tuple(self.rotation.shape)} "
            f"!= (head_dim, head_dim)=({head_dim}, {head_dim})",
        )
        if self.bits == 0:
            # bits=0 is the "no residual term" sentinel: packed/scale MUST be
            # empty (and MUST NOT be read -- see class docstring). Enforce
            # this here rather than only documenting it, so a payload that
            # silently carries real data at bits=0 is rejected loudly instead
            # of that data being ignored without complaint.
            _check(
                self.packed.numel() == 0,
                f"ResidualPayload.packed must be empty when bits=0, got numel={self.packed.numel()}",
            )
            _check(
                self.scale.numel() == 0,
                f"ResidualPayload.scale must be empty when bits=0, got numel={self.scale.numel()}",
            )
            return
        _check(self.packed.dtype == torch.uint8, f"ResidualPayload.packed must be uint8, got {self.packed.dtype}")
        _check(self.packed.dim() == 1, f"ResidualPayload.packed must be flat (1D), got {self.packed.dim()}D")
        _check_fp32("ResidualPayload.scale", self.scale)
        _check(
            tuple(self.scale.shape) == (n_kv, T),
            f"ResidualPayload.scale shape {tuple(self.scale.shape)} != (n_kv, T)=({n_kv}, {T})",
        )
        _check(
            self.numel == n_kv * T * head_dim,
            f"ResidualPayload.numel={self.numel} != prod(orig_shape)={n_kv * T * head_dim}",
        )
        expected_packed_len = (self.numel * self.bits + 7) // 8 if self.bits != 8 else self.numel
        _check(
            self.packed.numel() == expected_packed_len,
            f"ResidualPayload.packed length {self.packed.numel()} != expected {expected_packed_len} "
            f"for numel={self.numel} bits={self.bits}",
        )


def canonicalize_residual_payload(
    packed: torch.Tensor,
    scale: torch.Tensor,
    bits: int,
    numel: int,
    rotation: torch.Tensor,
    orig_shape: tuple[int, int, int],
) -> ResidualPayload:
    """Build a contract-conformant `ResidualPayload` from raw
    `JLRotatedResidual`/`_JLPayload` output. Flattens `packed` to 1D (a
    value-preserving reshape/view -- see the `bits == 8` finding in
    `ResidualPayload`'s docstring for why this is necessary) and upcasts
    `scale`/`rotation` to fp32.
    """
    out = ResidualPayload(
        packed=packed.reshape(-1).to(torch.uint8),
        scale=scale.to(torch.float32),
        bits=int(bits),
        numel=int(numel),
        rotation=rotation.to(torch.float32),
        orig_shape=tuple(int(s) for s in orig_shape),
    )
    out.validate()
    return out


# ------------------------------------------------------------------- item 5


@dataclass
class CompressionSpec:
    """Separate K/V ranks and residual bit widths for one group (item 5).
    Purely descriptive/validating -- `TuckerGroupFactors` and
    `ResidualPayload` carry the actual tensors; this cross-checks them.
    """

    token_rank_k: int
    feature_rank_k: int
    token_rank_v: int
    feature_rank_v: int
    bits_k: int
    bits_v: int

    def validate(self) -> None:
        for name, val in (
            ("token_rank_k", self.token_rank_k),
            ("feature_rank_k", self.feature_rank_k),
            ("token_rank_v", self.token_rank_v),
            ("feature_rank_v", self.feature_rank_v),
        ):
            _check(val >= 1, f"CompressionSpec.{name} must be >= 1, got {val}")
        _check(self.bits_k in VALID_BITS, f"CompressionSpec.bits_k must be one of {VALID_BITS}, got {self.bits_k}")
        _check(self.bits_v in VALID_BITS, f"CompressionSpec.bits_v must be one of {VALID_BITS}, got {self.bits_v}")


# ------------------------------------------------------------------- item 7


@dataclass(frozen=True)
class HeadMap:
    """Query-head -> KV-head mapping, covering both GQA (Mistral: 32 query /
    8 kv heads) and MHA (LLaMA-2-13B: 40 query / 40 kv heads).

    Convention matches HuggingFace `repeat_kv`: kv_head 0 serves query heads
    `[0, n_rep)`, kv_head 1 serves `[n_rep, 2*n_rep)`, etc., where
    `n_rep = num_query_heads // num_kv_heads` (consecutive-block grouping,
    not interleaved). MHA is the degenerate case `n_rep == 1`.
    """

    num_query_heads: int
    num_kv_heads: int

    def group_size(self) -> int:
        return self.num_query_heads // self.num_kv_heads

    def kv_head_for_query(self, q_head: int) -> int:
        return q_head // self.group_size()

    def query_heads_for_kv(self, kv_head: int) -> list[int]:
        n_rep = self.group_size()
        start = kv_head * n_rep
        return list(range(start, start + n_rep))

    def validate(self) -> None:
        _check(self.num_query_heads >= 1, "HeadMap.num_query_heads must be >= 1")
        _check(self.num_kv_heads >= 1, "HeadMap.num_kv_heads must be >= 1")
        _check(
            self.num_query_heads % self.num_kv_heads == 0,
            f"HeadMap: num_query_heads={self.num_query_heads} must be a multiple "
            f"of num_kv_heads={self.num_kv_heads}",
        )


# ------------------------------------------------------------------- item 6


@dataclass
class AttentionInputs:
    """Query, RoPE cos/sin, attention scale, masks, and the dense decode
    tail -- everything `reference.py`'s attention-on-factors entry point
    needs beyond the compressed K/V representation itself.

    Shapes:
        query: (num_query_heads, T_q, head_dim) fp32, POST-RoPE (RoPE is
            applied to Q upstream of this contract, same as production)
        query_positions: (T_q,) int64 absolute token positions of each query
            row -- needed for causal masking against both the compressed
            prefill (positions 0..T-1) and the dense tail (positions
            T..T+T_tail-1)
        cos/sin: (T, head_dim) fp32 -- prefill-length RoPE tables, used to
            re-apply RoPE to reconstructed pre-RoPE K (see module docstring
            / `apply_rope_to_k` parity target). Indexed by absolute position
            0..T-1, i.e. only the COMPRESSED prefill's positions; the dense
            tail is already post-RoPE and never re-indexed into these.
        scale: attention softmax scale (1/sqrt(head_dim) conventionally)
        causal: whether to apply a causal (query_pos >= key_pos) mask
        attn_mask: optional additive fp32 mask, EITHER:
            - 2D (T_q, T_total): shared across all query heads, or
            - 3D (num_query_heads, T_q, T_total): one mask per query head.
            `T_total` is `seq_len` (the compressed prefill) plus `T_tail` if
            a dense decode tail is present. None means "no extra mask".
            Both ranks are supported by `reference.py::attention_on_factors`
            (the 3D case is sliced to the current kv head's query-head group
            via `HeadMap.query_heads_for_kv` before use); `validate()` below
            rejects any other rank.
        tail_k/tail_v: optional (num_kv_heads, T_tail, head_dim) fp32 dense
            decode-tail K/V. tail_k is ALREADY POST-RoPE and must NOT be
            RoPE'd again. None/absent means an empty tail (pure prefill
            attention). A tail with T_tail == 0 is ALSO syntactically valid
            here -- `validate()` below applies the same dim/dtype/shape
            checks regardless of length and does not reject it -- but
            `reference.py::attention_on_factors` treats it as EXACTLY
            equivalent to tail_k=None (see that function's tail-handling
            guard): a zero-length tail carries no keys to attend over, and
            an incrementally-built decode tail naturally starts at
            T_tail == 0 before the first generated token, so rejecting it
            here would just push a None-vs-empty special case onto callers.
    """

    query: torch.Tensor
    query_positions: torch.Tensor
    cos: torch.Tensor
    sin: torch.Tensor
    scale: float
    causal: bool
    attn_mask: torch.Tensor | None = None
    tail_k: torch.Tensor | None = None
    tail_v: torch.Tensor | None = None

    def validate(self, num_query_heads: int, num_kv_heads: int, head_dim: int, seq_len: int) -> None:
        _check(self.query.dim() == 3, f"AttentionInputs.query: expected 3D, got {self.query.dim()}D")
        _check_fp32("AttentionInputs.query", self.query)
        _check(
            self.query.shape[0] == num_query_heads,
            f"AttentionInputs.query num_query_heads={self.query.shape[0]} != "
            f"head_map.num_query_heads={num_query_heads}",
        )
        _check(
            self.query.shape[-1] == head_dim,
            f"AttentionInputs.query head_dim={self.query.shape[-1]} != {head_dim}",
        )
        _check(
            self.query_positions.dim() == 1,
            f"AttentionInputs.query_positions: expected 1D, got {self.query_positions.dim()}D",
        )
        _check(
            self.query_positions.dtype == torch.int64,
            f"AttentionInputs.query_positions: expected dtype=torch.int64, got {self.query_positions.dtype}",
        )
        _check(
            self.query_positions.shape[0] == self.query.shape[1],
            "AttentionInputs.query_positions length must match query's T_q",
        )
        _check_fp32("AttentionInputs.cos", self.cos)
        _check_fp32("AttentionInputs.sin", self.sin)
        _check(
            tuple(self.cos.shape) == (seq_len, head_dim),
            f"AttentionInputs.cos shape {tuple(self.cos.shape)} != (T, head_dim)=({seq_len}, {head_dim})",
        )
        _check(
            tuple(self.sin.shape) == (seq_len, head_dim),
            f"AttentionInputs.sin shape {tuple(self.sin.shape)} != (T, head_dim)=({seq_len}, {head_dim})",
        )

        devices = {
            "query": self.query.device,
            "query_positions": self.query_positions.device,
            "cos": self.cos.device,
            "sin": self.sin.device,
        }

        has_tail_k = self.tail_k is not None
        has_tail_v = self.tail_v is not None
        _check(has_tail_k == has_tail_v, "AttentionInputs: tail_k and tail_v must both be set or both be None")
        T_tail = 0
        if has_tail_k:
            _check(self.tail_k.dim() == 3, f"AttentionInputs.tail_k: expected 3D, got {self.tail_k.dim()}D")
            _check(self.tail_v.dim() == 3, f"AttentionInputs.tail_v: expected 3D, got {self.tail_v.dim()}D")
            _check_fp32("AttentionInputs.tail_k", self.tail_k)
            _check_fp32("AttentionInputs.tail_v", self.tail_v)
            _check(
                self.tail_k.shape == self.tail_v.shape,
                f"AttentionInputs: tail_k shape {tuple(self.tail_k.shape)} != tail_v shape {tuple(self.tail_v.shape)}",
            )
            _check(
                self.tail_k.shape[0] == num_kv_heads and self.tail_k.shape[-1] == head_dim,
                f"AttentionInputs.tail_k shape {tuple(self.tail_k.shape)} inconsistent with "
                f"(num_kv_heads, T_tail, head_dim)=({num_kv_heads}, ?, {head_dim})",
            )
            T_tail = int(self.tail_k.shape[1])
            devices["tail_k"] = self.tail_k.device
            devices["tail_v"] = self.tail_v.device

        if self.attn_mask is not None:
            _check(
                self.attn_mask.dim() in (2, 3),
                f"AttentionInputs.attn_mask: expected 2D (T_q, T_total) or 3D "
                f"(num_query_heads, T_q, T_total), got {self.attn_mask.dim()}D",
            )
            _check_fp32("AttentionInputs.attn_mask", self.attn_mask)
            T_total = seq_len + T_tail
            _check(
                self.attn_mask.shape[-2] == self.query.shape[1],
                f"AttentionInputs.attn_mask T_q={self.attn_mask.shape[-2]} != query's T_q={self.query.shape[1]}",
            )
            _check(
                self.attn_mask.shape[-1] == T_total,
                f"AttentionInputs.attn_mask T_total={self.attn_mask.shape[-1]} != "
                f"seq_len+T_tail={T_total}",
            )
            if self.attn_mask.dim() == 3:
                _check(
                    self.attn_mask.shape[0] == num_query_heads,
                    f"AttentionInputs.attn_mask per-head axis={self.attn_mask.shape[0]} != "
                    f"num_query_heads={num_query_heads}",
                )
            devices["attn_mask"] = self.attn_mask.device

        unique_devices = {str(d) for d in devices.values()}
        _check(
            len(unique_devices) == 1,
            f"AttentionInputs: all tensors must share one device, got {devices}",
        )


# --------------------------------------------------------------- top-level


@dataclass
class FactorizedKVGroup:
    """Everything needed to reconstruct/attend for ONE Tucker group (K and V
    together): the two Tucker fits, the per-layer residuals, and the group
    layout. One instance per group produced by `_compress_prefill` /
    `TuckerJointFastCompressor.fit`.
    """

    layout: GroupLayout
    tucker_k: TuckerGroupFactors
    tucker_v: TuckerGroupFactors
    residual_k: dict[int, ResidualPayload | None]  # layer_idx -> payload or None (bits=0)
    residual_v: dict[int, ResidualPayload | None]
    head_map: HeadMap

    def validate(self) -> None:
        self.layout.validate()
        self.tucker_k.validate()
        self.tucker_v.validate()
        self.head_map.validate()
        _check(
            self.tucker_k.num_kv_heads == self.head_map.num_kv_heads,
            f"FactorizedKVGroup: tucker_k.num_kv_heads={self.tucker_k.num_kv_heads} != "
            f"head_map.num_kv_heads={self.head_map.num_kv_heads}",
        )
        _check(
            self.tucker_v.num_kv_heads == self.head_map.num_kv_heads,
            f"FactorizedKVGroup: tucker_v.num_kv_heads={self.tucker_v.num_kv_heads} != "
            f"head_map.num_kv_heads={self.head_map.num_kv_heads}",
        )
        _check(
            self.tucker_k.seq_len == self.tucker_v.seq_len,
            f"FactorizedKVGroup: K seq_len={self.tucker_k.seq_len} != V seq_len={self.tucker_v.seq_len}",
        )
        _check(
            self.tucker_k.head_dim == self.tucker_v.head_dim,
            f"FactorizedKVGroup: K head_dim={self.tucker_k.head_dim} != V head_dim={self.tucker_v.head_dim}",
        )
        _check(
            self.tucker_k.num_slots == self.tucker_v.num_slots,
            f"FactorizedKVGroup: K num_slots={self.tucker_k.num_slots} != "
            f"V num_slots={self.tucker_v.num_slots}",
        )
        # This class holds exactly ONE Tucker fit per side (tucker_k/tucker_v),
        # i.e. exactly one group's worth of factors -- `layout` therefore must
        # describe exactly that one group. Multiple groups were previously
        # silently ACCEPTED here even though `reference.py::attention_on_factors`
        # discards the group index returned by `layer_to_slot()` and only ever
        # consults `tucker_k`/`tucker_v` (the single fit carried on this
        # instance): a second group would have no matching Tucker factors and
        # would silently reconstruct against the wrong (only) fit. Enforced
        # here (uniqueness) rather than by threading the group index through
        # reference.py, since a `FactorizedKVGroup` structurally cannot
        # represent more than one group's factors anyway.
        _check(
            len(self.layout.groups) == 1,
            f"FactorizedKVGroup: layout must describe exactly one group (got "
            f"{len(self.layout.groups)}) -- this instance holds a single Tucker "
            f"fit per side, so extra groups would have no matching factors",
        )
        n_slots = self.tucker_k.num_slots
        for layers in self.layout.groups:
            _check(
                len(layers) == n_slots,
                f"FactorizedKVGroup: layout has {len(layers)} layers but tucker core has "
                f"{n_slots} slots",
            )
        group_layers = self.layout.groups[0]
        for layer_idx in group_layers:
            _check(
                layer_idx in self.residual_k,
                f"FactorizedKVGroup: residual_k is missing an entry for layer {layer_idx} "
                "-- a missing key silently becomes None via dict.get() at decode time, "
                "dropping an intended residual rather than raising",
            )
            _check(
                layer_idx in self.residual_v,
                f"FactorizedKVGroup: residual_v is missing an entry for layer {layer_idx} "
                "-- a missing key silently becomes None via dict.get() at decode time, "
                "dropping an intended residual rather than raising",
            )
        for layer_idx, payload in self.residual_k.items():
            if payload is not None:
                payload.validate()
                _check(
                    payload.orig_shape == (self.tucker_k.num_kv_heads, self.tucker_k.seq_len, self.tucker_k.head_dim),
                    f"FactorizedKVGroup: residual_k[{layer_idx}].orig_shape "
                    f"{payload.orig_shape} inconsistent with tucker_k",
                )
        for layer_idx, payload in self.residual_v.items():
            if payload is not None:
                payload.validate()
                _check(
                    payload.orig_shape == (self.tucker_v.num_kv_heads, self.tucker_v.seq_len, self.tucker_v.head_dim),
                    f"FactorizedKVGroup: residual_v[{layer_idx}].orig_shape "
                    f"{payload.orig_shape} inconsistent with tucker_v",
                )
