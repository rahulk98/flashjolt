from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CompressedCacheConfig:
    """Configuration for `CompressedKVCache`.

    Mirrors the relevant subset of `CompressionConfig` from the offline
    pipeline. The cache always uses pre-RoPE K capture and per-prompt
    allocation at first-decode (xKV-style runtime adaptation), so options
    that don't apply at runtime are not exposed.
    """

    # Compression target. Exactly one knob; ratio is the typical choice.
    target_compression_ratio: float | None = 4.0
    memory_budget_bytes: int | None = None

    # Method.
    decomposition: str = "tucker2_partial_lowrank"
    allocation: str = "tucker+jl_joint"
    residual: str = "jl_rotated"

    # Mode-2 randomized-SVD cap for ``decomposition="tucker2_partial_lowrank"``.
    # ``None`` -> auto-select via the T-aware ``resolve_q_cap`` policy: a
    # ``q_min(R)`` floor (32 for ``target_ratio <= 4``, 64 for ``>= 5``) that
    # grows as ``ceil(T/32)`` to track the token-mode effective rank at long
    # context, clipped to ``QCAP_HARD_MAX`` (see ``decompositions.
    # tucker2_partial_lowrank.resolve_q_cap``, the 2026-05-21 lesson in
    # ``tasks/lessons.md``, and the 2026-06-08 T-aware design doc). Equals the
    # old constant policy for ``T <= 1024``. Ignored when
    # ``decomposition == "tucker2_partial"``.
    q_cap: int | None = None

    # Grouping across layers.
    grouping: str = "adaptive"
    alignment_source: str = "k_only"

    # Numeric.
    #
    # `dtype_bytes` is the byte-per-element convention `Approximation.
    # footprint_bytes(dtype_bytes)` prices EVERY Tucker mode at, core
    # included. The actual bf16 storage cast (`Tucker4DApproximation.
    # cast_storage_bf16_`, applied unconditionally in `_compress_prefill`
    # right after `fit()` returns) casts core/factors[2]/factors[3] to
    # bfloat16 regardless of what `dtype_bytes` is set to here -- the two
    # are independent knobs. At the default `dtype_bytes=2` they agree (bf16
    # is 2 bytes/element) for those three tensors, so the priced ratio
    # matches physical storage there; at any other `dtype_bytes` value (1 or
    # 4; see the validator below), `footprint_bytes()` prices those tensors
    # at a byte width they are NOT physically stored at, and priced bytes
    # diverge from actual resident bytes for the whole approximation, not
    # just the identity-factor gap `decompositions.base.Tucker4DApproximation`
    # documents (which is specific to dtype_bytes=2). Passing dtype_bytes !=
    # 2 with the current unconditional-bf16-cast code path is therefore a
    # deliberately unfaithful byte accounting, not a supported alternate
    # storage format.
    dtype_bytes: int = 2
    residual_seed: int = 0

    # Runtime decode path knob. One of "off" / "auto" / "require".
    #
    #   "off"     Default. Every existing consumer keeps the dense Tucker+JL
    #             reconstruction decode path byte-for-byte; the fused adapter
    #             is never installed.
    #   "auto"    (and the cache is built with a model + attach=True):
    #             `CompressedKVCache.__init__` auto-installs the
    #             instance-scoped FlashJoLT fused-decode-attention adapter
    #             (`integration/flashjolt_attention.py`), which bypasses dense
    #             reconstruction so `_recon_cache_{k,v,layer}` stay empty (the
    #             live-memory footprint fix). The adapter latches
    #             fused-vs-dense once per prompt at preflight and falls back
    #             to the unchanged dense path when its preflight
    #             preconditions (CUDA + Triton, output_attentions=False,
    #             trivial-causal mask, even head_dim, factors resident on
    #             CUDA) are not met. A batch>1 or query-length>1 step on an
    #             already-latched fused prompt raises rather than falling
    #             back (the reference decode path is strictly bsz=1, q_len=1).
    #   "require" Same adapter install as "auto", but the adapter is told to
    #             raise `flashjolt.errors.FusedFallbackError` the moment a
    #             prompt's preflight decision is anything other than latched
    #             (`integration/flashjolt_attention.py`'s `strict` install
    #             flag) -- a silent fallback to dense is a hard failure
    #             instead of a quiet, unenforced behavior change.
    #
    # `use_fused_decode` (bool) is a derived, read-only property below for
    # existing call sites that only need "is the adapter installed at all".
    fused: str = "off"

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
        # The R-keyed q_cap auto-policy needs a target ratio. Reject the
        # lowrank + bytes-budget + auto-cap combination at config time so the
        # failure surfaces before prefill runs (codex review 2026-05-21
        # 'med' finding). Explicit q_cap override is still allowed.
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
        if self.allocation != "tucker+jl_joint":
            raise ValueError(
                "v1 only supports allocation='tucker+jl_joint'; "
                f"got {self.allocation!r}"
            )
        if self.residual != "jl_rotated":
            raise ValueError(
                "v1 only supports residual='jl_rotated'; "
                f"got {self.residual!r}"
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

    @property
    def use_fused_decode(self) -> bool:
        """Derived read-only convenience for existing call sites that only
        need "is the fused adapter installed at all" (True for both "auto"
        and "require"). The `fused` field is the source of truth."""
        return self.fused != "off"

    def budget_mode(self) -> str:
        return "ratio" if self.target_compression_ratio is not None else "bytes"
