"""FlashJoLT Step 6: instance-scoped forward adapter wiring the fused decode
kernel (`flashjolt/kernels/kernel.py`, Steps 3-5, A100-validated on
orion, 316 passed / 2 skipped / 0 failed before this step) into a real
HuggingFace attention module, so it OWNS the attention entry point for
compressed decode instead of the kernel sitting unused next to the dense
path.

Architecture (decided by an external xhigh review; this module implements
it, it does not re-litigate it)
-------------------------------------------------------------------------
The `transformers` `ALL_ATTENTION_FUNCTIONS` registry is structurally too
late. In the pinned `transformers==5.5.4`, `LlamaAttention.forward` does:

    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
    if past_key_values is not None:
        key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)
    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(...)
    attn_output, attn_weights = attention_interface(self, query_states, key_states, value_states, attention_mask, ...)

`past_key_values.update()` already ran (and, for `CompressedKVCache`, already
did the dense Tucker+JL reconstruction + tail concat) by the time
`attention_interface` is even chosen, and `attention_interface` never
receives `past_key_values` at all. Registering a custom name in
`ALL_ATTENTION_FUNCTIONS` also suppresses `transformers`' own mask
construction unless a matching `AttentionMaskInterface` is registered too.
So the registry hook cannot intercept before `update()` runs. Confirmed
against the actual 5.5.4 source on orion, 2026-07-20 (see notes.md).

Instead: wrap each `LlamaAttention` (or compatible) module INSTANCE's bound
`forward` with a plain-function adapter (`install()` below), saving the
original bound forward for both prefill and dense-decode fallback. This
never touches the class -- `uninstall()` restores each module's pre-install
state exactly: it puts back a pre-existing instance-level `forward`
(accelerate/PEFT/nested install) when one was recorded at install time, and
otherwise deletes the instance-level override so ordinary class-method
lookup resumes -- byte-for-byte pre-install behavior either way (M7 fix;
see `FlashJoltInstallation`).

State machine per wrapped forward call
---------------------------------------
  1. `layer_idx == 0`: call `cache.prepare_decode_transition()` (this is the
     ONLY place the prefill->compressed transition can happen now that the
     adapter bypasses `update()`'s own layer-0-second-call detection for
     compressed decode -- see that method's docstring). If it just
     transitioned, run `_run_preflight()` ONCE and latch the fused-vs-dense
     decision for the WHOLE prompt (`state.latched_fused`), never
     per-layer, never per-step: a later dense fallback call would
     repopulate `cache`'s persistent dense recon caches and silently
     invalidate the "never materializes dense prefill K/V" guarantee for
     every other layer already committed to fused, so the decision must be
     made before ANY tail token is appended and then held fixed.
  2. `cache._phase != "compressed"`: still prefill (or the very first,
     "fresh" call) -- delegate to the saved original bound forward
     unconditionally. Compressed decode is the ONLY thing this adapter ever
     intercepts.
  3. `cache._phase == "compressed"` and NOT `state.latched_fused`: dense
     decode fallback -- delegate to the saved original bound forward, which
     drives `CompressedKVCache`'s existing dense reconstruction path
     unchanged (`update()` -> `_handle_decode_layer` ->
     `_decode_ready_layer`). Nothing in this module modifies that path.
  4. `cache._phase == "compressed"` and `state.latched_fused`: `_fused_forward`
     below -- projects Q/K/V, applies the MODEL-SUPPLIED RoPE
     (`state.apply_rotary_pos_emb`, resolved once at install time from the
     attention module's own modeling module -- reused, never regenerated
     from theta, so scaled/dynamic RoPE variants are reproduced exactly),
     appends the new post-RoPE K / raw V to the decode tail EXACTLY ONCE
     (`cache.append_decode_tail`, before attention, after the
     query-position check below so a rejected step never mutates the
     tail), then calls `kernel.fused_decode_attention` directly against the
     compressed-prefill factor handle (`cache.flashjolt_factor_handle`,
     cached per layer per prompt in `state.factor_cache`) plus the current
     tail. `cache._recon_cache_k` / `_recon_cache_v` / `_recon_cache_layer`
     are never touched anywhere in this branch -- see
     `tests/test_flashjolt_attention.py`'s empty-recon-cache test, which
     asserts exactly this after a full decode run.

Position / mask handling
-------------------------
`query_position` is read from the model-supplied `position_ids` kwarg (the
same kwarg `LlamaDecoderLayer.forward` already threads through to
`self_attn`, confirmed present on orion, 2026-07-20) and cross-checked
against `cache.get_seq_length(layer_idx)` (computed BEFORE the tail append)
on EVERY fused step, not just at preflight: a mismatch means cache cropping,
reordering, or a left-padded layout -- all explicitly unsupported (the
reference assumes compressed positions `0..T-1` with the tail immediately
after) -- and raises rather than silently computing a wrong result, per the
architecture review's requirement. The 4D `attention_mask` HuggingFace
builds for eager attention uses `torch.finfo(dtype).min` (never literal
`-inf`) for masked positions and exactly `0.0` for allowed ones (confirmed
empirically on orion); `_mask_is_trivial_causal` checks against half that
per-dtype minimum, so `None`, an all-zero (padding-free, pure-causal) mask
both pass, and any real padding/custom mask correctly fails preflight and
falls back to dense for the whole prompt.
"""

from __future__ import annotations

import importlib
import inspect
import logging
from dataclasses import dataclass, field
from typing import Callable

import torch

from ..errors import FusedFallbackError
from ..kernels import kernel as _kernel
from ..kernels.triton_unpack import TRITON_AVAILABLE
from .compressed_cache import CompressedKVCache

logger = logging.getLogger(__name__)

# The validated transformers==5.5.4 LlamaAttention.forward parameter order
# (see module docstring). Checked once at install time; a mismatch disables
# fused decode for the WHOLE installation (never a per-layer decision -- see
# `install()`) with the exact reason logged, rather than running against an
# unvalidated signature.
_VALIDATED_PARAM_NAMES = ("hidden_states", "position_embeddings", "attention_mask", "past_key_values")


_VALIDATED_TRANSFORMERS_VERSION = "5.5.4"


def _installed_transformers_version() -> str:
    try:
        import transformers
        return transformers.__version__
    except Exception:  # pragma: no cover - transformers missing entirely
        return "<not importable>"


def _signature_check(forward: Callable) -> tuple[bool, str]:
    try:
        sig = inspect.signature(forward)
    except (TypeError, ValueError) as exc:
        return False, f"could not inspect attention forward signature: {exc}"
    params = list(sig.parameters.values())
    names = tuple(p.name for p in params[: len(_VALIDATED_PARAM_NAMES)])
    version_note = (
        f"this adapter is validated against transformers=={_VALIDATED_TRANSFORMERS_VERSION} "
        f"(installed: {_installed_transformers_version()}). Install 'flashjolt[hf]' for a "
        "compatible version, or use fused='off' for the dense reconstruction path."
    )
    if names != _VALIDATED_PARAM_NAMES:
        return False, (
            f"attention forward signature starts with {names!r}, expected the "
            f"validated transformers {_VALIDATED_TRANSFORMERS_VERSION} order "
            f"{_VALIDATED_PARAM_NAMES!r}; {version_note}"
        )
    if not params or params[-1].kind != inspect.Parameter.VAR_KEYWORD:
        return False, (
            "attention forward signature has no trailing **kwargs parameter; "
            f"{version_note}"
        )
    return True, ""


def _mask_is_trivial_causal(mask: torch.Tensor | None) -> bool:
    """True iff `mask` imposes no restriction beyond the pure causal mask the
    fused kernel's own `CAUSAL=True` + `query_position` already implements
    (see kernel.py's `_fused_decode_kernel`). See module docstring for the
    `finfo(dtype).min`-vs-`0.0` convention this checks against: HF's eager
    mask uses exactly `0.0` for "no restriction" and `finfo(dtype).min` for
    "fully disallowed" (e.g. padding) -- for a single decode query row,
    pure causal masking with no padding is ALWAYS all-zero (the query
    always sees every previously cached position, nothing to disallow), so
    ANY non-zero entry -- the disallowed sentinel, or any other finite value
    such as a real additive bias -- signals real masking the fused kernel
    does not implement and must be refused.

    The old check only asked whether every value exceeded half the dtype
    minimum, which correctly caught the disallowed sentinel but ALSO let any
    other finite value through unnoticed (e.g. a finite additive bias like
    -100.0 is comfortably above that threshold despite genuinely changing
    attention) -- exactly the H2 bug. Requiring exact equality to 0.0 catches
    both cases with one check.
    """
    if mask is None:
        return True
    return bool((mask == 0).all())


@dataclass
class _RuntimeState:
    """Shared, per-installation state referenced by every wrapped layer's
    closure. `latched_fused` is the ONE fused-vs-dense decision for the
    current prompt (None = not yet decided this prompt); `factor_cache` is
    populated once per prompt (during preflight) and cleared at the next
    transition, so a fused decode step never rebuilds a layer's Tucker
    factor handle from scratch.
    """

    cache: CompressedKVCache
    apply_rotary_pos_emb: Callable
    signature_ok: bool
    signature_reason: str
    num_layers: int
    original_forwards: dict = field(default_factory=dict)
    latched_fused: bool | None = None
    latch_reason: str = ""
    factor_cache: dict = field(default_factory=dict)
    # When True, the wrapped forward raises `FusedFallbackError` the instant
    # the per-prompt preflight latch decision comes back False, instead of
    # silently falling back to dense reconstruction for that prompt (set from
    # `CompressedCacheConfig.fused == "require"` -- see `install()`).
    strict: bool = False


class FlashJoltInstallation:
    """Handle returned by `install()`. `.uninstall()` restores every wrapped
    attention module's `forward` to its pre-install state (M7 fix): a module
    that already carried an INSTANCE-level `forward` at install time (an
    accelerate device_map hook, a PEFT wrapper, or a previous install of
    this adapter) gets that exact object put back from
    `state.original_forwards`; a module that had none (plain class-method
    lookup) gets its instance override deleted so normal bound lookup
    resumes. The old code always deleted, which silently destroyed any
    pre-existing instance-level forward and stripped BOTH wrappers on a
    double-install/single-uninstall; never leaves a residual wrapper
    behind, even a pass-through one.
    """

    def __init__(self, attn_modules: list, state: _RuntimeState, model=None):
        self._attn_modules = list(attn_modules)
        self.state = state
        # Back-reference to the model this handle is installed on, so
        # `install()`'s idempotency guard can find and uninstall a prior
        # installation and `uninstall()` can clear the model's pointer.
        self._model = model

    def uninstall(self) -> None:
        for i, attn in enumerate(self._attn_modules):
            saved = self.state.original_forwards.get(i)
            if saved is not None:
                # A pre-install INSTANCE-level forward existed: put back the
                # exact saved object.
                attn.forward = saved
            elif "forward" in vars(attn):
                # No pre-install instance forward: delete the wrapper so
                # ordinary class-method (bound) lookup resumes byte-for-byte.
                del attn.forward
        self._attn_modules = []
        # Clear the model's back-reference, but ONLY if it still points at this
        # handle: a later install on the same model may already have replaced
        # it, and we must not delete a newer installation's pointer.
        if self._model is not None and getattr(self._model, "_flashjolt_installation", None) is self:
            del self._model._flashjolt_installation
        self._model = None

    def clear_prompt_state(self) -> None:
        """Drop the PER-PROMPT latch decision and factor cache, WITHOUT
        uninstalling. Called from `CompressedKVCache.reset()`: the installation
        itself must survive `reset()`, but `latched_fused` / `factor_cache`
        describe the prompt just finished -- leaving them alive pins the
        previous prompt's Tucker factor handles (real VRAM) until the next
        transition and could hand a stale latch to any path that reaches the
        compressed phase without going through `prepare_decode_transition()`.
        The next prompt's transition rebuilds both from scratch regardless.
        """
        self.state.latched_fused = None
        self.state.latch_reason = ""
        self.state.factor_cache.clear()


def _run_preflight(
    state: _RuntimeState, hidden_states: torch.Tensor, attention_mask, kwargs: dict
) -> tuple[bool, str]:
    """ONE latch decision for the whole prompt, checked BEFORE the first
    decode token is appended anywhere (see module docstring). Every layer's
    factor handle is built and cached here (not lazily per-step) so a
    fused-latched prompt never has to touch `flashjolt_factor_handle` again.
    """
    if not state.signature_ok:
        return False, state.signature_reason
    if kwargs.get("output_attentions"):
        return False, "output_attentions=True requested; the fused kernel never materializes attention weights"
    if not TRITON_AVAILABLE:
        return False, "triton is not importable in this environment"
    if not torch.cuda.is_available() or not hidden_states.is_cuda:
        return False, "CUDA is not available (or hidden_states is not on a CUDA device)"
    major, minor = torch.cuda.get_device_capability(hidden_states.device)
    if (major, minor) < (8, 0):
        return False, (
            f"fused decode requires compute capability >= 8.0 (Ampere); device is "
            f"sm_{major}{minor}; falling back to dense"
        )
    if not _mask_is_trivial_causal(attention_mask):
        return False, "attention_mask carries non-trivial masking (padding or a custom mask) the fused kernel does not support"

    cache = state.cache
    for layer_idx in range(state.num_layers):
        handle = cache.flashjolt_factor_handle(layer_idx)
        if handle.tucker_k.head_dim % 2 != 0:
            return False, f"layer {layer_idx}: head_dim={handle.tucker_k.head_dim} is odd; RoPE kernel requires even head_dim"
        if not handle.tucker_k.core.is_cuda or not handle.tucker_v.core.is_cuda:
            return False, f"layer {layer_idx}: Tucker factors are not on a CUDA device"
        state.factor_cache[layer_idx] = handle
    return True, ""


def _fused_forward(
    attn_module,
    layer_idx: int,
    state: _RuntimeState,
    hidden_states: torch.Tensor,
    position_embeddings,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    cache = state.cache
    bsz, q_len, _hidden = hidden_states.shape
    if bsz != 1 or q_len != 1:
        raise RuntimeError(
            f"FlashJoLT fused decode requires batch=1, query_len=1 (got bsz={bsz}, "
            f"q_len={q_len}); the latch already committed this prompt to the fused "
            "path, so this is a hard error, not a fallback -- see module docstring."
        )

    position_ids = kwargs.get("position_ids")
    if position_ids is None:
        raise RuntimeError("FlashJoLT fused decode requires a position_ids kwarg; none was supplied")
    query_position = int(position_ids[0, 0])
    expected_position = cache.get_seq_length(layer_idx)
    if query_position != expected_position:
        raise RuntimeError(
            f"FlashJoLT fused decode: layer {layer_idx} query_position={query_position} "
            f"!= cache.get_seq_length()={expected_position}. Cache cropping, reordering, "
            "or a left-padded layout is not supported (the reference assumes compressed "
            "positions 0..T-1 with the tail immediately after) -- refusing to silently "
            "compute a wrong result."
        )

    head_dim = attn_module.head_dim
    hidden_shape = (bsz, q_len, -1, head_dim)
    q = attn_module.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    k = attn_module.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    v = attn_module.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    cos, sin = position_embeddings
    q, k = state.apply_rotary_pos_emb(q, k, cos, sin)

    # Exactly-once tail append: AFTER the position check above (a rejected
    # step must never mutate the tail) and BEFORE attention (so self
    # attention over the just-generated token is included -- appending
    # after would lose it).
    cache.append_decode_tail(layer_idx, k, v)
    tail_k, tail_v = cache.decode_tail(layer_idx)

    handle = state.factor_cache[layer_idx]
    prefill_cos, prefill_sin = cache._cos_sin_for(hidden_states.dtype, hidden_states.device)

    query_kernel = q[0, :, 0, :].contiguous()  # (n_q, head_dim), consecutive-per-kv_head (HF repeat_kv convention)
    tail_k_kernel = tail_k[0]  # (n_kv, T_tail, head_dim)
    tail_v_kernel = tail_v[0]

    out = _kernel.fused_decode_attention(
        handle.tucker_k, handle.residual_k, handle.tucker_v, handle.residual_v, handle.slot,
        prefill_cos[0], prefill_sin[0], query_kernel, query_position, attn_module.num_key_value_groups,
        tail_k=tail_k_kernel, tail_v=tail_v_kernel,
        sm_scale=attn_module.scaling, causal=True, out_dtype=hidden_states.dtype,
    )
    attn_output = out.reshape(bsz, q_len, -1, head_dim).reshape(bsz, q_len, -1).contiguous()
    attn_output = attn_module.o_proj(attn_output)
    return attn_output, None


def _make_wrapped_forward(attn_module, layer_idx: int, state: _RuntimeState, original_forward: Callable) -> Callable:
    def wrapped_forward(hidden_states, position_embeddings=None, attention_mask=None, past_key_values=None, **kwargs):
        cache = state.cache
        if layer_idx == 0:
            transitioned = cache.prepare_decode_transition()
            if transitioned:
                # M5: drop the PREVIOUS prompt's latch BEFORE clearing the
                # factor cache or running preflight -- if _run_preflight
                # raises partway through, a stale latched_fused=True next to
                # a cleared/partially-rebuilt factor_cache would send the
                # next step down the fused path into a KeyError AFTER
                # earlier layers' tails were already mutated. With the latch
                # reset first, an aborted preflight leaves the installation
                # in the safe "not latched" state (dense fallback) instead.
                state.latched_fused = None
                state.latch_reason = "preflight did not complete"
                state.factor_cache.clear()
                ok, reason = _run_preflight(state, hidden_states, attention_mask, kwargs)
                state.latched_fused = ok
                state.latch_reason = reason
                if ok:
                    logger.info("FlashJoLT fused decode ENABLED for this prompt (%d layers)", state.num_layers)
                else:
                    logger.info("FlashJoLT fused decode DISABLED for this prompt (dense fallback): %s", reason)
                # strict=True (fused="require"): a silent fallback to dense
                # is exactly the failure mode `fused="require"` exists to
                # rule out. Raise on the FIRST latch decision for this
                # prompt -- never per-layer, never per-step (see the class
                # docstring on `latched_fused`) -- so the caller gets a hard
                # failure instead of an unenforced, silently-degraded run.
                # Nothing above or below this point catches
                # `FusedFallbackError`, so it propagates uncaught out of this
                # wrapped forward call.
                if state.strict and not ok:
                    raise FusedFallbackError(reason)

        if cache._phase != "compressed" or not state.latched_fused:
            return original_forward(
                hidden_states, position_embeddings=position_embeddings,
                attention_mask=attention_mask, past_key_values=past_key_values, **kwargs,
            )

        # H3: the fused branch below reads/mutates `state.cache` (the cache
        # this installation was bound to at install()), never the
        # `past_key_values` argument actually supplied to this call. If a
        # caller leaves the adapter installed but calls with a different (or
        # no) cache while `state.cache` is still latched-fused, silently
        # using `state.cache` would attend over and mutate a DIFFERENT
        # prompt's tail. Refuse rather than silently compute a wrong result.
        if past_key_values is not cache:
            raise RuntimeError(
                "FlashJoLT fused decode: past_key_values supplied to this call "
                f"({past_key_values!r}) is not the cache this installation is bound "
                "to; refusing to attend over or mutate a different cache while "
                "latched to the fused path for another prompt. This usually means a "
                "previous CompressedKVCache built with fused='auto' or fused='require' "
                "was not detach()ed, so its adapter still owns this module's forward -- call "
                "detach() on that cache (or build the next fused cache, which "
                "uninstalls the stale one via the install() idempotency guard)."
            )

        # H2 (second form): the mask/output_attentions gate was only ever
        # checked once, at preflight. Recheck on EVERY fused step: a later
        # decode call in the SAME latched prompt could introduce a
        # nontrivial mask or output_attentions=True, which the fused kernel
        # cannot honor. Never silently ignore it -- refuse the fused path.
        if kwargs.get("output_attentions") or not _mask_is_trivial_causal(attention_mask):
            raise RuntimeError(
                "FlashJoLT fused decode: this step introduced output_attentions=True "
                "or a non-trivial attention_mask after the prompt already latched to "
                "the fused path; the fused kernel cannot honor it. Refusing rather "
                "than silently ignoring it."
            )

        return _fused_forward(attn_module, layer_idx, state, hidden_states, position_embeddings, **kwargs)

    return wrapped_forward


def install(model, cache: CompressedKVCache, strict: bool = False) -> FlashJoltInstallation:
    """Wrap every attention module instance in `model.model.layers` with the
    FlashJoLT fused-decode-attention adapter, bound to `cache`. Call BEFORE
    `model.generate(..., past_key_values=cache)`. See module docstring for
    the full state machine; `.uninstall()` on the returned handle restores
    every module's `forward` to its pre-install state.

    `strict`: when True, the wrapped forward raises `FusedFallbackError`
    (from `flashjolt.errors`) the instant a prompt's preflight latch
    decision is False instead of silently falling back to dense
    reconstruction for that prompt (`CompressedCacheConfig.fused ==
    "require"` wires this through).
    """
    # Idempotency guard: if this model already carries a FlashJoLT
    # installation (e.g. a per-`__init__` auto-install by a previous
    # `CompressedKVCache` over the same reused model -- the GSM8K harness
    # builds one cache per example against one model), uninstall it FIRST.
    # Otherwise the per-module `original_forward = attn.forward` capture below
    # would record the previous installation's wrapper (bound to the previous,
    # now-detached cache) and nest, silently corrupting cross-prompt state.
    prior = getattr(model, "_flashjolt_installation", None)
    if prior is not None:
        prior.uninstall()

    layers = model.model.layers
    attn_modules = [layer.self_attn for layer in layers]
    if not attn_modules:
        raise ValueError("install: model.model.layers is empty")

    signature_ok, signature_reason = True, ""
    for i, attn in enumerate(attn_modules):
        ok, reason = _signature_check(attn.forward)
        if not ok:
            signature_ok, signature_reason = False, f"layer {i}: {reason}"
            break

    apply_rotary_pos_emb = None
    if signature_ok:
        module_name = type(attn_modules[0]).__module__
        try:
            modeling_module = importlib.import_module(module_name)
            apply_rotary_pos_emb = getattr(modeling_module, "apply_rotary_pos_emb")
        except (ImportError, AttributeError) as exc:
            signature_ok = False
            signature_reason = f"could not resolve apply_rotary_pos_emb from {module_name!r}: {exc}"

    if not signature_ok:
        logger.warning("FlashJoLT fused decode permanently disabled for this installation: %s", signature_reason)

    state = _RuntimeState(
        cache=cache,
        apply_rotary_pos_emb=apply_rotary_pos_emb,
        signature_ok=signature_ok,
        signature_reason=signature_reason,
        num_layers=len(attn_modules),
        strict=strict,
    )

    for i, attn in enumerate(attn_modules):
        # `attn.forward` here is whatever the module resolved BEFORE this
        # install: usually the class-lookup bound method, but possibly a
        # pre-existing INSTANCE-level override (accelerate device_map, PEFT,
        # or a previous install of this adapter). The wrapper always
        # delegates to it; `original_forwards[i]` records the instance-level
        # override itself when one existed (else None) so `uninstall()` can
        # restore the exact pre-install state instead of blindly deleting
        # (M7 fix -- see FlashJoltInstallation's docstring).
        original_forward = attn.forward
        state.original_forwards[i] = vars(attn).get("forward")
        attn.forward = _make_wrapped_forward(attn, i, state, original_forward)

    handle = FlashJoltInstallation(attn_modules, state, model=model)
    # Record the back-reference so a subsequent install on the same model can
    # find and uninstall this one first (idempotency guard above), and so
    # `uninstall()` can clear it. Instance-scoped, never a class attribute.
    model._flashjolt_installation = handle
    # Keep the cache's own handle in sync too, so `cache.detach()` tears down
    # THIS installation whether it was created by the `__init__` auto-install
    # or a manual `install()` call. `CompressedKVCache.__init__` always
    # initialises `_flashjolt_installation`; the getattr guard keeps `install()`
    # usable with a non-CompressedKVCache stand-in in isolated unit tests.
    if hasattr(cache, "_flashjolt_installation"):
        cache._flashjolt_installation = handle
    return handle
