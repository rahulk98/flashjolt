"""CompressedKVCache: HuggingFace `Cache` that stores K/V via Tucker + JL residual.

See `__init__.py` for the user-facing example and `pre_rope_capture.py` for the
hook mechanism that intercepts pre-RoPE K.

State machine
-------------
Three phases, transitioned inside `update()`:

  "fresh"            no update() yet
  "prefill_stashed"  one full forward done; raw pre-RoPE K and raw V are
                     stashed per layer; nothing compressed yet
  "compressed"       joint allocator + Tucker fit + JL encode have run;
                     raw stash discarded; decode-step tail buffer accumulates

Transition signal: when layer 0's `update()` is called a second time, the
previous forward completed. If the previous forward was prefill, this is the
first decode call -> trigger `_compress_prefill()` and switch to "compressed".

Batched generation (B > 1) is not supported in v1.

Memory semantics (v1, persistent-only): see module-level docstring in
`__init__.py` and the thesis plan file. Reconstruction materialises full
shape tensors transiently inside each forward; persistent storage between
forwards is the Tucker core + factors + JL packed residual + tail.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from ..allocation.base import BudgetSpec
from ..allocation.lagrangian_joint import JointTuckerJLAllocator
from ..decompositions.tucker2_partial import Tucker2Partial
from ..decompositions.tucker2_partial_lowrank import (
    Tucker2PartialMode2LowRank,
    resolve_q_cap,
)
from ..kernels.layout import (
    ResidualPayload,
    TuckerGroupFactors,
    adopt_canonical_tucker_factors,
    canonicalize_residual_payload,
)
from ..errors import FusedFallbackError
from ..grouping import parse_grouping_id
from ..residuals.jl_rotated import JLRotatedResidual
from .config import CompressedCacheConfig
from .pre_rope_capture import PreRoPECapture, apply_rope_to_k


class FlashJoltFactorHandle(NamedTuple):
    """FlashJoLT fused-decode-attention factor handle for one layer: the
    already-fitted Tucker K/V factors and JL residual payloads, canonicalized
    to the frozen `flashjolt/kernels/layout.py` contract, plus the group
    slot -- exactly what `flashjolt.kernels.kernel.fused_decode_attention`
    needs. Handed out by `CompressedKVCache.flashjolt_factor_handle`; the
    only consumer is the fused-decode-attention adapter in
    `flashjolt/integration/flashjolt_attention.py` (Step 6).
    """

    tucker_k: TuckerGroupFactors
    residual_k: ResidualPayload | None
    tucker_v: TuckerGroupFactors
    residual_v: ResidualPayload | None
    slot: int


try:
    from transformers.cache_utils import Cache as _HFCache
except Exception:  # pragma: no cover - transformers missing in dev shells
    _HFCache = object  # type: ignore[misc,assignment]


# Stopgap bound for the layer-level recon cache (codex review #8, 2026-05-20).
# When prefill T > LAYER_RECON_CACHE_MAX_T, _decode_ready_layer() skips
# populating _recon_cache_layer and falls through to the group cache + JL
# decode + RoPE re-apply on every forward. Removes the dense (n_kv, T, d_h)
# decode-ready copy of every layer at long context. Proper fix is the custom
# attention kernel from tensor decomposition (Task #44, MLSys 2027).
LAYER_RECON_CACHE_MAX_T = 8192


class CompressedKVCache(_HFCache):
    """Cache that compresses the prefill K/V at first decode and keeps an
    uncompressed tail buffer of decoded tokens.

    Args:
        config: knobs for compression (ratio, method, etc.).
        model: the model the cache is attached to. Required so we can install
            pre-RoPE K and (cos, sin) capture hooks before `model.generate()`
            runs. Pass `attach=False` to defer the hook install (useful for
            unit tests that feed K/V manually without a model).
        attach: install capture hooks on construction (default True).
    """

    def __init__(
        self,
        config: CompressedCacheConfig,
        model=None,
        attach: bool = True,
    ):
        # transformers v5's Cache.__init__ requires either `layers=` or
        # `layer_class_to_replicate=`. We override the entire layer-delegated
        # surface (update, get_seq_length, get_mask_sizes, ...), so an empty
        # list satisfies the parent without affecting our state. On older
        # transformers (v4) Cache.__init__ takes no args; fall back.
        try:
            super().__init__(layers=[])
        except TypeError:
            super().__init__()
        self.config = config
        self.model = model

        # `fused="require"` asserts every decode step MUST run through the
        # fused kernel (see `errors.FusedFallbackError`'s module docstring).
        # The fused adapter is only ever installed a few lines below when
        # `model is not None and attach and config.use_fused_decode` -- since
        # `fused="require"` implies `use_fused_decode` (CompressedCacheConfig.
        # use_fused_decode is False only for `fused="off"`), the adapter WILL
        # NOT be installed here whenever `model is None` or `attach` is
        # False. Left unchecked, that combination would silently degrade to
        # the dense reconstruction decode path for the entire cache lifetime
        # -- the exact "require means require" violation this class's other
        # `strict=True` install path guards against, just triggered before
        # that code ever runs instead of during a per-prompt preflight. Fail
        # loudly here, at construction time, instead.
        if config.fused == "require" and not (model is not None and attach):
            raise FusedFallbackError(
                "fused='require' needs a model with attach=True so the fused "
                "adapter can be installed; got "
                f"model={'None' if model is None else 'given'}/attach={attach}"
            )

        # Hooks. Tests feed (k, v) manually with a pre-built capture stand-in,
        # so `attach=False` lets the cache run without a model.
        self._capture: PreRoPECapture | None = None
        if model is not None and attach:
            self._capture = PreRoPECapture(model)
            self._capture.attach()

        # Opt-in fused decode adapter (default OFF). When enabled, install the
        # instance-scoped FlashJoLT fused-decode-attention adapter over the
        # model's attention modules, bound to this cache. Lazy import: the
        # flashjolt_attention module imports CompressedKVCache at its top, so a
        # top-level import here would cycle. Teardown happens in detach().
        self._flashjolt_installation = None
        if model is not None and attach and config.use_fused_decode:
            from .flashjolt_attention import install as _fj_install
            try:
                self._flashjolt_installation = _fj_install(
                    model, self, strict=(config.fused == "require")
                )
            except Exception:
                # The capture hooks + module-level RoPE patch are already
                # attached; if the fused install fails, __init__ propagates and
                # the caller never gets the object, so detach here to avoid
                # leaking the capture with no owning handle.
                if self._capture is not None:
                    self._capture.detach()
                    self._capture = None
                raise

        # Phase state.
        self._phase: str = "fresh"
        self._num_layers: int | None = None
        self._prefill_seen: set[int] = set()

        # Prefill stash (cleared after compression).
        self._prefill_k_pre: dict[int, torch.Tensor] = {}  # (B, n_kv, T, d_h)
        self._prefill_v: dict[int, torch.Tensor] = {}      # (B, n_kv, T, d_h)
        self._prefill_seq_len: int = 0
        self._prefill_cos: torch.Tensor | None = None
        self._prefill_sin: torch.Tensor | None = None

        # Compressed state (populated by _compress_prefill).
        self._approx_k: list = []  # list[Tucker4DApproximation], per group
        self._approx_v: list = []
        self._residual_k: dict[int, object] = {}  # layer_idx -> EncodedResidual | None
        self._residual_v: dict[int, object] = {}
        self._bits_k: list[int] = []
        self._bits_v: list[int] = []
        self._groups: list[list[int]] = []
        self._layer_to_group_slot: dict[int, tuple[int, int]] = {}
        self._enc_cache: dict[int, JLRotatedResidual] = {}

        # Group-level recon cache: Tucker reconstruction for each layer group,
        # before JL residual decode. Populated lazily; invalidated when the
        # compressed prefill state changes (transition in update()) or on
        # reset(); RELEASED early once every layer of the group has a
        # decode-ready entry in _recon_cache_layer (it is only an intermediate
        # for building those entries). Static during decode.
        self._recon_cache_k: dict[int, torch.Tensor] = {}
        self._recon_cache_v: dict[int, torch.Tensor] = {}
        # Layer-level decode-ready cache: FINAL (k_post_rope, v) per layer,
        # AFTER Tucker recon + JL residual decode + RoPE re-application +
        # cast to the attention dtype. Everything in it is static during
        # decode, so each decode step's per-layer work reduces to two concats
        # with the tail. Storing post-RoPE in the attention dtype (vs the
        # earlier pre-RoPE float32 entries) removes a full-T RoPE re-apply
        # plus two dtype casts per layer per step and halves the cache's
        # footprint (2026-06-09). Invalidated with the group caches.
        self._recon_cache_layer: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        # g_idx -> layer indices whose decode-ready entry is still pending.
        # When a group's set empties, its group-level recon caches are freed.
        self._group_layers_pending: dict[int, set[int]] = {}
        # (dtype, device)-cast copy of prefill cos/sin used at decode.
        self._cos_sin_cast: (
            tuple[torch.dtype, torch.device, torch.Tensor, torch.Tensor] | None
        ) = None

        # Decode tail: post-RoPE k and v for tokens generated after prefill.
        self._tail_k: dict[int, torch.Tensor] = {}
        self._tail_v: dict[int, torch.Tensor] = {}

        # Compression stats (set by _compress_prefill, exposed for tests).
        self.last_compression_ratio: float | None = None
        self.last_compressed_bytes: int | None = None
        self.last_original_bytes: int | None = None

    # ---------------------------------------------------------------- Cache API

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if key_states.shape[0] != 1:
            raise NotImplementedError(
                "CompressedKVCache v1 supports batch size 1 only; "
                f"got batch={key_states.shape[0]}"
            )

        # Layer 0's update marks the start of a new forward. Use it to detect
        # the prefill->decode transition. The reconstruction cache is intentionally
        # NOT cleared per-forward: the compressed prefill state is static during
        # decode, so per-step re-reconstruction is wasted work (especially with
        # CPU-bridged compressors like turboquant). The cache is invalidated
        # only when _compress_prefill() actually changes the compressed state,
        # and in reset(). One materialisation per group per prompt, reused across
        # all decode steps.
        if layer_idx == 0:
            self.prepare_decode_transition()

        if self._phase in ("fresh", "prefill_stashed"):
            return self._handle_prefill_layer(key_states, value_states, layer_idx)

        return self._handle_decode_layer(key_states, value_states, layer_idx)

    def prepare_decode_transition(self) -> bool:
        """Explicit prefill->decode compression trigger. Extracted, unchanged,
        from `update()`'s old inline layer-0-second-call check so a caller
        that bypasses `update()` for compressed decode (the FlashJoLT
        fused-decode-attention adapter, `flashjolt/integration/
        flashjolt_attention.py`, Step 6 -- it intercepts the attention entry
        point BEFORE `update()` would normally run) can still trigger the
        SAME transition, with the SAME cache invalidation, instead of the
        transition silently never happening. `update()` above now just calls
        this. Returns True iff a transition (compression) actually happened
        this call.
        """
        if self._phase == "prefill_stashed" and 0 in self._prefill_seen:
            self._compress_prefill()
            self._recon_cache_k.clear()
            self._recon_cache_v.clear()
            self._recon_cache_layer.clear()
            self._cos_sin_cast = None
            return True
        return False

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if self._phase == "fresh":
            return 0
        tail_len = self._tail_k[layer_idx].shape[-2] if layer_idx in self._tail_k else 0
        return self._prefill_seq_len + tail_len

    def get_max_length(self) -> int | None:
        return None  # dynamic, no preallocation

    def get_max_cache_shape(self, layer_idx: int = 0) -> int:
        # transformers v5 method. Dynamic cache -> -1 (no fixed max).
        return -1

    def get_mask_sizes(self, query_length: int, layer_idx: int) -> tuple[int, int]:
        # transformers v5 method. Returns (kv_length, kv_offset). kv_length is
        # the full cached length + the new query; kv_offset is 0 (no rolling
        # window). Until we have anything cached, return query-only.
        kv_length = self.get_seq_length(layer_idx) + query_length
        return kv_length, 0

    def early_initialization(self, *args, **kwargs) -> None:
        # transformers v5 hook for ahead-of-time layer setup (used by export
        # recipes). Our state is fully lazy; nothing to pre-allocate.
        return

    def reset(self) -> None:
        # Drop all cached state. Hooks remain attached (use detach() to remove).
        # Also reset the pre-RoPE capture wrapper's own cos/sin latch
        # (PreRoPECapture.begin_forward()): the wrapper only records a fresh
        # (cos, sin) table while its own field is empty (see
        # pre_rope_capture.py's `wrapped()`), so without this call the NEXT
        # prompt's prefill silently reuses the PREVIOUS prompt's stale RoPE
        # table instead of capturing its own (H1 fix).
        if self._capture is not None:
            self._capture.begin_forward()
        # Drop the fused adapter's PER-PROMPT latch + factor cache (NOT the
        # installation itself -- that must survive reset()). Leaving them alive
        # would pin the finished prompt's Tucker factor handles until the next
        # transition. The next prompt's transition rebuilds both anyway.
        if getattr(self, "_flashjolt_installation", None) is not None:
            self._flashjolt_installation.clear_prompt_state()
        self._phase = "fresh"
        self._num_layers = None
        self._prefill_seen.clear()
        self._prefill_k_pre.clear()
        self._prefill_v.clear()
        self._prefill_seq_len = 0
        self._prefill_cos = None
        self._prefill_sin = None
        self._approx_k.clear()
        self._approx_v.clear()
        self._residual_k.clear()
        self._residual_v.clear()
        self._bits_k.clear()
        self._bits_v.clear()
        self._groups.clear()
        self._layer_to_group_slot.clear()
        self._recon_cache_k.clear()
        self._recon_cache_v.clear()
        self._recon_cache_layer.clear()
        self._group_layers_pending.clear()
        self._cos_sin_cast = None
        self._tail_k.clear()
        self._tail_v.clear()
        self.last_compression_ratio = None
        self.last_compressed_bytes = None
        self.last_original_bytes = None

    def __len__(self) -> int:
        return self._num_layers or 0

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        raise NotImplementedError(
            "CompressedKVCache does not support beam search reordering in v1"
        )

    # ----------------------------------------------------------- Public helpers

    def detach(self) -> None:
        """Remove pre-RoPE capture hooks and any fused-decode adapter from the model."""
        if self._capture is not None:
            self._capture.detach()
            self._capture = None
        if self._flashjolt_installation is not None:
            self._flashjolt_installation.uninstall()
            self._flashjolt_installation = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.detach()

    @property
    def fused_latched(self) -> bool | None:
        """The FlashJoLT fused-decode-attention adapter's per-prompt latch
        decision (`_RuntimeState.latched_fused`), or `None` if no fused
        adapter is installed on this cache (`config.fused == "off"`, or the
        cache was built without a model/attach). `True`/`False` once a
        prompt has run its preflight; `None` before any prompt has (the
        installation exists but nothing has latched yet)."""
        if self._flashjolt_installation is None:
            return None
        return self._flashjolt_installation.state.latched_fused

    @property
    def fused_latch_reason(self) -> str:
        """The FlashJoLT fused-decode-attention adapter's latch reason
        (`_RuntimeState.latch_reason`) -- empty string when latched fused,
        the preflight refusal reason when latched dense, or when no fused
        adapter is installed on this cache."""
        if self._flashjolt_installation is None:
            return ""
        return self._flashjolt_installation.state.latch_reason

    def has_persistent_dense_recon(self) -> bool:
        """True iff any persistent dense K/V reconstruction cache is
        currently populated (`_recon_cache_k` / `_recon_cache_v` /
        `_recon_cache_layer`). These are exactly the caches the
        FlashJoLT fused-decode-attention adapter's fused branch
        (`flashjolt/integration/flashjolt_attention.py::_fused_forward`)
        documents itself as never touching -- see that module's docstring,
        state 4. Exposed here so a caller driving `--attention-path fused`
        (e.g. `experiments/downstream/ruler_hard.py`) can assert the "never
        materializes a persistent dense reconstruction" guarantee at its own
        call site, not just inside this module's own test suite.
        """
        return bool(self._recon_cache_k or self._recon_cache_v or self._recon_cache_layer)

    def compression_stats(self) -> dict:
        if self._phase != "compressed":
            return {"phase": self._phase}
        return {
            "phase": self._phase,
            "compression_ratio": self.last_compression_ratio,
            "compressed_bytes": self.last_compressed_bytes,
            "original_bytes": self.last_original_bytes,
            "groups": list(self._groups),
            "bits_k": list(self._bits_k),
            "bits_v": list(self._bits_v),
            "prefill_seq_len": self._prefill_seq_len,
        }

    # ----------------------------------------------------------- Prefill path

    def _handle_prefill_layer(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Capture pre-RoPE K from the proj hook for this layer, fall back to
        # post-RoPE k from the update arg if capture is not installed (unit
        # test path).
        if self._capture is not None:
            try:
                k_pre = self._capture.pop_pre_rope_k(layer_idx)
            except KeyError as exc:
                raise RuntimeError(
                    f"pre-RoPE K not captured for layer {layer_idx}; "
                    "make sure CompressedKVCache.attach() ran before model.generate()"
                ) from exc
        else:
            # Test path: caller supplies pre-RoPE K via cache_kwargs or sets
            # it via inject_prefill_layer().
            k_pre = key_states  # assumed pre-RoPE in this fallback

        self._prefill_k_pre[layer_idx] = k_pre.detach()
        self._prefill_v[layer_idx] = value_states.detach()
        self._prefill_seen.add(layer_idx)
        self._prefill_seq_len = key_states.shape[-2]
        self._phase = "prefill_stashed"

        if self._num_layers is None or layer_idx + 1 > self._num_layers:
            self._num_layers = layer_idx + 1

        # Capture cos/sin once during prefill (only after capture has them).
        if (
            self._capture is not None
            and self._prefill_cos is None
            and layer_idx == 0
        ):
            try:
                cos, sin = self._capture.get_cos_sin()
                self._prefill_cos = cos.detach()
                self._prefill_sin = sin.detach()
            except RuntimeError:
                # Patch failed (e.g. modeling module doesn't expose it).
                # The cache will fail at reconstruction time with a clearer
                # message; do nothing here.
                pass

        # Prefill attention reads the full post-RoPE K and V, unchanged.
        return key_states, value_states

    # ---------------------------------------------------- Compression trigger

    def _compress_prefill(self) -> None:
        if self._phase != "prefill_stashed":
            return
        if self._prefill_cos is None or self._prefill_sin is None:
            raise RuntimeError(
                "prefill cos/sin not captured; cannot reconstruct pre-RoPE K. "
                "Check the apply_rotary_pos_emb monkey-patch installed for this model."
            )

        # Build layers dict in the format the grouping / allocator expect.
        layers_for_alloc: dict[int, dict[str, torch.Tensor]] = {}
        for layer_idx in sorted(self._prefill_k_pre):
            k = self._prefill_k_pre[layer_idx]
            v = self._prefill_v[layer_idx]
            # Drop batch dim 1 -> (n_kv, T, d_h), float32 for HOSVD.
            layers_for_alloc[layer_idx] = {
                "k": k.squeeze(0).to(torch.float32),
                "v": v.squeeze(0).to(torch.float32),
            }

        # The bf16 prefill stash is fully copied into float32 above; free it
        # now instead of at the end so compression does not hold both copies.
        self._prefill_k_pre.clear()
        self._prefill_v.clear()

        cfg = self.config
        grouper = parse_grouping_id(cfg.grouping, alignment_source=cfg.alignment_source)
        groups = grouper.assign(layers_for_alloc)

        # Stack per group.
        k_stacks = [
            torch.stack([layers_for_alloc[i]["k"] for i in g], dim=0) for g in groups
        ]
        v_stacks = [
            torch.stack([layers_for_alloc[i]["v"] for i in g], dim=0) for g in groups
        ]

        # Bytes accounting needs only the shapes; free the per-layer float32
        # dict now that the group stacks own copies of the data.
        from ..allocation.memory import mem_original

        original_bytes = sum(
            mem_original(tuple(layers_for_alloc[i]["k"].shape), cfg.dtype_bytes)
            + mem_original(tuple(layers_for_alloc[i]["v"].shape), cfg.dtype_bytes)
            for i in layers_for_alloc
        )
        layers_for_alloc.clear()

        mode = cfg.budget_mode()
        if mode == "ratio":
            bvalue = float(cfg.target_compression_ratio)
        else:
            bvalue = float(cfg.memory_budget_bytes)

        if cfg.decomposition == "tucker2_partial_lowrank":
            # The bytes-budget + auto-q_cap combination is rejected upstream
            # in ``CompressedCacheConfig.__post_init__``; here we only need
            # to pick a ratio for ``resolve_q_cap`` when an explicit override
            # is not supplied. ``seq_len`` (token dim of the stacked group)
            # drives the T-aware cap schedule.
            ratio_for_qcap = bvalue if mode == "ratio" else 4.0
            seq_len = int(k_stacks[0].shape[-2]) if k_stacks else None
            decomp = Tucker2PartialMode2LowRank(
                q_cap=resolve_q_cap(ratio_for_qcap, override=cfg.q_cap, seq_len=seq_len)
            )
        else:
            decomp = Tucker2Partial()
        allocator = JointTuckerJLAllocator(active_modes=(2, 3), residual_seed=cfg.residual_seed)
        budget = BudgetSpec(mode=mode, value=bvalue, dtype_bytes=cfg.dtype_bytes)

        ranks_k, ranks_v, bits_k, bits_v = allocator.allocate_joint_with_bits(
            k_stacks, v_stacks, budget, decomp
        )

        self._groups = groups
        self._bits_k = list(bits_k)
        self._bits_v = list(bits_v)
        self._approx_k = []
        self._approx_v = []
        self._layer_to_group_slot = {}
        self._group_layers_pending = {
            g_idx: set(group) for g_idx, group in enumerate(groups)
        }

        compressed_bytes = 0

        for g_idx, group in enumerate(groups):
            X_k = k_stacks[g_idx]
            X_v = v_stacks[g_idx]
            r_k = ranks_k[g_idx]
            r_v = ranks_v[g_idx]
            b_k = int(bits_k[g_idx])
            b_v = int(bits_v[g_idx])

            approx_k = decomp.fit(X_k, r_k)
            approx_v = decomp.fit(X_v, r_v)
            # Storage choke point (bf16 Tucker-factor storage, 2026-07):
            # cast core + the fitted mode-2/3 factors to bf16 right after fit
            # returns, BEFORE footprint_bytes()/reconstruct() run below, so
            # (a) the priced compression ratio matches what is actually
            # resident and (b) the residual computed a few lines down is
            # against the REAL bf16-rounded approximation, not an illusory
            # fp32 one. See Tucker4DApproximation.cast_storage_bf16_'s
            # docstring for the full rationale.
            approx_k.cast_storage_bf16_()
            approx_v.cast_storage_bf16_()
            self._approx_k.append(approx_k)
            self._approx_v.append(approx_v)
            compressed_bytes += approx_k.footprint_bytes(cfg.dtype_bytes)
            compressed_bytes += approx_v.footprint_bytes(cfg.dtype_bytes)

            # Reconstructions are only needed to form residuals; skip them
            # for tensors whose allocated residual bits are zero.
            X_k_recon = approx_k.reconstruct() if b_k > 0 else None  # (L_g, n_kv, T, d_h)
            X_v_recon = approx_v.reconstruct() if b_v > 0 else None

            for slot, layer_idx in enumerate(group):
                self._layer_to_group_slot[layer_idx] = (g_idx, slot)

                if b_k > 0:
                    enc = self._get_encoder(b_k)
                    E_k = X_k[slot] - X_k_recon[slot]
                    encoded = enc.encode(E_k)
                    self._residual_k[layer_idx] = encoded
                    compressed_bytes += encoded.nbytes
                else:
                    self._residual_k[layer_idx] = None

                if b_v > 0:
                    enc = self._get_encoder(b_v)
                    E_v = X_v[slot] - X_v_recon[slot]
                    encoded = enc.encode(E_v)
                    self._residual_v[layer_idx] = encoded
                    compressed_bytes += encoded.nbytes
                else:
                    self._residual_v[layer_idx] = None

            # Group g_idx is fully fitted + residual-encoded; release its
            # float32 stacks so peak transient memory stays at ~one group.
            k_stacks[g_idx] = None
            v_stacks[g_idx] = None

        self.last_original_bytes = int(original_bytes)
        self.last_compressed_bytes = int(compressed_bytes)
        self.last_compression_ratio = (
            float(original_bytes) / float(compressed_bytes) if compressed_bytes > 0 else float("inf")
        )

        # Raw stash was already freed right after the float32 copy was built.
        self._phase = "compressed"

    def _get_encoder(self, bits: int) -> JLRotatedResidual:
        enc = self._enc_cache.get(bits)
        if enc is None:
            enc = JLRotatedResidual(bits=bits, seed=self.config.residual_seed)
            self._enc_cache[bits] = enc
        return enc

    # ----------------------------------------------------------- Decode path

    def _handle_decode_layer(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Append new tokens (1 per step in practice) to the tail.
        self.append_decode_tail(layer_idx, key_states, value_states)

        k_ready, v_ready = self._decode_ready_layer(
            layer_idx, key_states.dtype, key_states.device
        )
        # Decode-ready shapes: (B, n_kv, T_prefill, d_h), post-RoPE K, both in
        # the attention dtype. Per-step work is just the two tail concats.
        k_full = torch.cat([k_ready, self._tail_k[layer_idx]], dim=-2)
        v_full = torch.cat([v_ready, self._tail_v[layer_idx]], dim=-2)
        return k_full, v_full

    def append_decode_tail(
        self, layer_idx: int, key_states: torch.Tensor, value_states: torch.Tensor
    ) -> None:
        """Append one decode step's already-post-RoPE `key_states` and raw
        `value_states` to layer `layer_idx`'s decode tail. Extracted,
        unchanged, from `_handle_decode_layer`'s old inline append so the
        FlashJoLT fused-decode-attention adapter (`flashjolt/integration/
        flashjolt_attention.py`, Step 6), which bypasses `update()` for
        compressed decode, appends through the SAME code path instead of a
        second copy that could drift.
        """
        # M4: build BOTH new tails before assigning EITHER (adversarial
        # pre-launch review 2026-07-20). Assigning _tail_k before the V-side
        # torch.cat meant an exception between the two (e.g. CUDA OOM on the
        # V concat) left K one token longer than V -- a silent length skew
        # that every later step would faithfully attend over. Computing both
        # concats first makes the update atomic with respect to exceptions:
        # either both tails advance or neither does.
        if layer_idx not in self._tail_k:
            new_k = key_states.detach()
            new_v = value_states.detach()
        else:
            new_k = torch.cat([self._tail_k[layer_idx], key_states.detach()], dim=-2)
            new_v = torch.cat([self._tail_v[layer_idx], value_states.detach()], dim=-2)
        self._tail_k[layer_idx] = new_k
        self._tail_v[layer_idx] = new_v

    def decode_tail(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Current (post-append) decode tail K/V for `layer_idx`, shape
        `(1, n_kv, T_tail, head_dim)`. For callers (the FlashJoLT adapter)
        that need the tail AFTER `append_decode_tail` has folded in this
        step's new token, so self-attention over it is included.
        """
        return self._tail_k[layer_idx], self._tail_v[layer_idx]

    def flashjolt_factor_handle(self, layer_idx: int) -> FlashJoltFactorHandle:
        """Build a `FlashJoltFactorHandle` for `layer_idx`: the already-fitted
        Tucker K/V factors and JL residual payloads, canonicalized to the
        frozen `flashjolt/kernels/layout.py` contract. Only touches
        rank/head_dim-sized factor tensors -- never calls `.reconstruct()` or
        anything else that would materialize a dense `(kv_heads, T,
        head_dim)` tensor (that is exactly what the fused kernel is for).
        Requires `_phase == "compressed"` (call after
        `prepare_decode_transition()` has run).
        """
        if self._phase != "compressed":
            raise RuntimeError(
                f"flashjolt_factor_handle: cache phase is {self._phase!r}, expected "
                "'compressed' -- call after prepare_decode_transition() has triggered "
                "compression"
            )
        g_idx, slot = self._layer_to_group_slot[layer_idx]
        approx_k = self._approx_k[g_idx]
        approx_v = self._approx_v[g_idx]
        # adopt_* (not plain canonicalize_*): writes the canonical contiguous
        # factors back into the stored fit state, releasing the full-size
        # `(T, q_cap)` fp32 SVD parent buffers the column-slice factor VIEWS
        # were pinning, and making the handle share ONE storage with the fit
        # state instead of allocating a fresh per-layer copy on every call
        # (resident-memory fix, external review 2026-07-20; values are
        # unchanged -- see the helper's docstring in flashjolt/layout.py).
        tucker_k = adopt_canonical_tucker_factors(approx_k)
        tucker_v = adopt_canonical_tucker_factors(approx_v)
        orig_shape = (tucker_k.num_kv_heads, tucker_k.seq_len, tucker_k.head_dim)
        residual_k = self._flashjolt_residual_payload(
            self._residual_k.get(layer_idx), self._bits_k[g_idx], orig_shape
        )
        residual_v = self._flashjolt_residual_payload(
            self._residual_v.get(layer_idx), self._bits_v[g_idx], orig_shape
        )
        return FlashJoltFactorHandle(
            tucker_k=tucker_k, residual_k=residual_k, tucker_v=tucker_v, residual_v=residual_v, slot=slot
        )

    def _flashjolt_residual_payload(
        self, encoded, bits: int, orig_shape: tuple[int, int, int]
    ) -> ResidualPayload | None:
        """Mirrors `experiments/flashjolt/validate_model.py::
        _residual_payload_from_state`'s reuse pattern: build a
        contract-conformant `ResidualPayload` from a raw `EncodedResidual`,
        regenerating the materialized JL rotation matrix from the SAME
        deterministic-seed encoder (`_rotation` is reused, not
        reimplemented) rather than storing a redundant copy.
        """
        if encoded is None:
            return None
        enc = self._get_encoder(bits)
        p = encoded.payload
        rotation = enc._rotation(orig_shape[-1], p.packed.device, torch.float32)
        return canonicalize_residual_payload(
            packed=p.packed, scale=p.scale, bits=p.bits, numel=p.numel,
            rotation=rotation, orig_shape=orig_shape,
        )

    def _cos_sin_for(
        self, dtype: torch.dtype, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cached = self._cos_sin_cast
        if cached is not None and cached[0] == dtype and cached[1] == device:
            return cached[2], cached[3]
        cos = self._prefill_cos.to(dtype=dtype, device=device)
        sin = self._prefill_sin.to(dtype=dtype, device=device)
        self._cos_sin_cast = (dtype, device, cos, sin)
        return cos, sin

    def _decode_ready_layer(
        self, layer_idx: int, dtype: torch.dtype, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the decode-ready (post-RoPE K, V) prefill reconstruction for
        a layer, cached in the attention dtype across decode steps."""
        cached = self._recon_cache_layer.get(layer_idx)
        if (
            cached is not None
            and cached[0].dtype == dtype
            and cached[0].device == device
        ):
            k_ready, v_ready = cached
            return k_ready.unsqueeze(0), v_ready.unsqueeze(0)

        k_pre_recon, v_recon = self._reconstruct_layer(layer_idx)
        # Re-apply RoPE to pre-RoPE K using captured prefill cos/sin, then
        # cast both tensors to the attention dtype once.
        cos, sin = self._cos_sin_for(dtype, device)
        k_ready_b = apply_rope_to_k(
            k_pre_recon.to(dtype=dtype, device=device), cos, sin
        )
        v_ready_b = v_recon.to(dtype=dtype, device=device)

        # Skip layer-cache population at long context (stopgap option (c),
        # codex review #8): the dense decode-ready copy per layer is the
        # dominant transient cost there. Above the threshold every forward
        # re-runs JL decode + RoPE (cheap on GPU) but avoids holding a dense
        # (n_kv, T, d_h) copy per layer; the group caches stay resident.
        if k_ready_b.shape[-2] <= LAYER_RECON_CACHE_MAX_T:
            v_store = v_ready_b.squeeze(0)
            if v_ready_b is v_recon:
                # `.to()` was a no-op (dtype/device already matched), so with
                # zero V residual bits this is a VIEW into the fp32 group
                # cache; clone so the layer entry owns its storage and the
                # group-cache release below actually frees memory (codex
                # review 2026-06-09 round 2 P2). K never aliases: RoPE
                # re-application always allocates a fresh tensor.
                v_store = v_store.clone()
                v_ready_b = v_store.unsqueeze(0)
            self._recon_cache_layer[layer_idx] = (
                k_ready_b.squeeze(0),
                v_store,
            )
            self._release_group_cache_if_done(layer_idx)
        return k_ready_b, v_ready_b

    def _release_group_cache_if_done(self, layer_idx: int) -> None:
        """Free a group's float32 recon cache once every one of its layers has
        a decode-ready entry; the group cache is only an intermediate.

        When the pending set is already gone (the group completed earlier and
        a decode-ready entry is being REBUILT, e.g. after an attention
        dtype/device change repopulated the group cache via
        `_reconstruct_layer`), fall through and release again so the rebuild
        path cannot leave the float32 group reconstruction resident (codex
        review 2026-06-09 P3).
        """
        g_idx, _slot = self._layer_to_group_slot[layer_idx]
        pending = self._group_layers_pending.get(g_idx)
        if pending is not None:
            pending.discard(layer_idx)
            if pending:
                return
            self._group_layers_pending.pop(g_idx, None)
        self._recon_cache_k.pop(g_idx, None)
        self._recon_cache_v.pop(g_idx, None)

    def _reconstruct_layer(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Pre-RoPE float32 reconstruction (Tucker + JL residual) for a layer.

        Used as the builder for `_decode_ready_layer` and directly by
        analysis/tests that want the pre-RoPE reconstruction. Not cached at
        layer level itself; the decode path caches the post-RoPE result.
        """
        g_idx, slot = self._layer_to_group_slot[layer_idx]

        # Reconstruct group once and cache (released again once every layer
        # of the group has its decode-ready entry).
        if g_idx not in self._recon_cache_k:
            self._recon_cache_k[g_idx] = self._approx_k[g_idx].reconstruct()
        if g_idx not in self._recon_cache_v:
            self._recon_cache_v[g_idx] = self._approx_v[g_idx].reconstruct()

        k_layer = self._recon_cache_k[g_idx][slot]  # (n_kv, T, d_h)
        v_layer = self._recon_cache_v[g_idx][slot]

        # Add JL residual if present.
        encoded_k = self._residual_k.get(layer_idx)
        if encoded_k is not None:
            enc = self._get_encoder(self._bits_k[g_idx])
            k_layer = k_layer + enc.decode(encoded_k)
        encoded_v = self._residual_v.get(layer_idx)
        if encoded_v is not None:
            enc = self._get_encoder(self._bits_v[g_idx])
            v_layer = v_layer + enc.decode(encoded_v)

        # Add batch dim back.
        return k_layer.unsqueeze(0), v_layer.unsqueeze(0)

    # --------------------------------------------- Test-only injection points

    def inject_prefill_layer(
        self,
        layer_idx: int,
        k_pre_rope: torch.Tensor,
        v: torch.Tensor,
    ) -> None:
        """Stash pre-RoPE K and V for a layer without going through forward
        hooks. For unit tests that drive the cache manually."""
        if k_pre_rope.dim() != 4 or v.dim() != 4:
            raise ValueError("expected 4D tensors (B, n_kv, T, d_h)")
        self._prefill_k_pre[layer_idx] = k_pre_rope.detach()
        self._prefill_v[layer_idx] = v.detach()
        self._prefill_seen.add(layer_idx)
        self._prefill_seq_len = k_pre_rope.shape[-2]
        self._phase = "prefill_stashed"
        if self._num_layers is None or layer_idx + 1 > self._num_layers:
            self._num_layers = layer_idx + 1

    def inject_prefill_cos_sin(self, cos: torch.Tensor, sin: torch.Tensor) -> None:
        """Set the prefill cos/sin used to re-RoPE reconstructed K."""
        self._prefill_cos = cos.detach()
        self._prefill_sin = sin.detach()
        self._cos_sin_cast = None

    def force_compress(self) -> None:
        """Trigger compression of currently stashed prefill (test helper)."""
        self._compress_prefill()
