"""Generation helpers: build a compressed KV cache and drive `model.generate()`
through it, with an honest accounting of which attention path (dense
Tucker+JL reconstruction, or the FlashJoLT fused-decode kernel) actually ran.

Ported from `experiments/downstream/ruler_hard.py` (`_model_kv_shape`,
`_check_fused_latch`, `_check_fused_invariant`, and the "compressed" branch
of its `make_cache`), pruned of every experiment-only knob (baseline/
method-registry routing, quantization, byte-accounting/scoring/resume rows).
See that module's docstring for the fused-decode-attention state machine
this mirrors; see `integration/flashjolt_attention.py` for the adapter
itself.

Neither this module nor `integration/` imports `transformers` at module
scope -- both operate on an already-constructed `model`/`tokenizer` object
handed in by the caller, so `flashjolt` itself has no hard dependency on
`transformers` being installed (only `flashjolt.cli`, which constructs the
model, needs it -- see that module's try/except ImportError guard).

Example:
    >>> from transformers import AutoModelForCausalLM, AutoTokenizer
    >>> import flashjolt
    >>> model = AutoModelForCausalLM.from_pretrained("mistralai/Mistral-7B-v0.3")
    >>> tok = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-v0.3")
    >>> result = flashjolt.generate(model, tok, "Hello world", ratio=4.0)
    >>> result.text, result.attention_path, result.compression_ratio
"""

from __future__ import annotations

from dataclasses import dataclass

from .errors import FusedFallbackError, FusedInvariantError
from .integration import CompressedCacheConfig, CompressedKVCache


def model_kv_shape(model) -> tuple[int, int, int]:
    """(n_layers, n_kv_heads, head_dim) read off `model.config`.

    `n_kv` falls back to `num_attention_heads` for MHA models (e.g.
    LLaMA-2-13B) that have no `num_key_value_heads` config field. `head_dim`
    falls back to `hidden_size // num_attention_heads`. Ported verbatim from
    `ruler_hard._model_kv_shape`.
    """
    cfg = model.config
    n_layers = int(cfg.num_hidden_layers)
    n_kv = int(getattr(cfg, "num_key_value_heads", None) or cfg.num_attention_heads)
    head_dim = int(
        getattr(cfg, "head_dim", None) or (cfg.hidden_size // cfg.num_attention_heads)
    )
    return n_layers, n_kv, head_dim


def check_fused_latch(
    requested_fused: bool, latched_fused: bool | None, latch_reason: str
) -> tuple[str, bool, str | None]:
    """Decide (attention_path, fused_enabled, fallback_reason) from whether
    fused was requested and the FlashJoLT adapter's actual per-prompt latch
    decision (`cache.fused_latched` / `cache.fused_latch_reason`).

    Pure (no torch/model dependency), ported verbatim from
    `ruler_hard._check_fused_latch`. Raises `FusedFallbackError` (never
    returns) when fused was requested but not achieved -- callers must let
    this propagate rather than catch and continue.
    """
    if not requested_fused:
        return "reconstruction", False, None
    if bool(latched_fused):
        return "fused", True, None
    raise FusedFallbackError(
        latch_reason or "fused path requested but the adapter did not latch to it"
    )


def check_fused_invariant(fused_enabled: bool, has_persistent_dense_recon: bool) -> None:
    """Raise `FusedInvariantError` iff the fused path latched for this
    prompt (`fused_enabled`) but the cache nonetheless retained a
    persistent dense K/V reconstruction (`cache.has_persistent_dense_recon()`,
    read by the caller). No-op (returns None) whenever `fused_enabled` is
    False. Ported verbatim from `ruler_hard._check_fused_invariant`.
    """
    if fused_enabled and has_persistent_dense_recon:
        raise FusedInvariantError(
            "FlashJoLT fused decode latched for this prompt but a persistent "
            "dense K/V reconstruction cache is populated -- this violates the "
            "'never materializes dense prefill K/V' guarantee (see "
            "integration/flashjolt_attention.py's module docstring)"
        )


def make_cache(
    model,
    *,
    ratio: float = 4.0,
    fused: str = "off",
    decomposition: str = "tucker2_partial_lowrank",
    q_cap: int | None = None,
    config: CompressedCacheConfig | None = None,
) -> CompressedKVCache:
    """Build a `CompressedKVCache` attached to `model`.

    If `config` is given it wins verbatim (the `ratio`/`fused`/
    `decomposition`/`q_cap` keywords are ignored); otherwise a
    `CompressedCacheConfig` is built from those keywords. Always constructed
    with `model=model` (`attach=True` default) so the pre-RoPE capture hooks
    (and the fused adapter, when `fused != "off"`) are installed. Mirrors
    the "compressed" branch of `ruler_hard.make_cache`, minus the
    experiment-only method-registry/quant-bits knobs.
    """
    if config is not None:
        return CompressedKVCache(config, model=model)
    cfg = CompressedCacheConfig(
        target_compression_ratio=ratio,
        decomposition=decomposition,
        q_cap=q_cap,
        fused=fused,
    )
    return CompressedKVCache(cfg, model=model)


@dataclass
class JoltGeneration:
    """Result of `generate()`.

    Attributes:
        output_ids: the full `model.generate()` output (prompt + continuation).
        text: the decoded continuation only (prompt tokens excluded).
        attention_path: "reconstruction" or "fused" -- what actually ran.
        fused_latched: the cache's raw per-prompt latch decision (`None` if
            no fused adapter was installed at all, i.e. `fused == "off"`).
        fallback_reason: the adapter's preflight refusal reason when it did
            not latch fused, else `None`.
        compression_ratio: achieved compression ratio, or `None`.
        compressed_bytes: persistent compressed byte count, or `None`.
        original_bytes: uncompressed byte count, or `None`.
        bytes_per_token: `compressed_bytes / prompt_tokens`, or `None` when
            either operand is unavailable.
        stats: the raw `cache.compression_stats()` dict.
    """

    output_ids: object
    text: str
    attention_path: str
    fused_latched: bool | None
    fallback_reason: str | None
    compression_ratio: float | None
    compressed_bytes: int | None
    original_bytes: int | None
    bytes_per_token: float | None
    stats: dict


def generate(
    model,
    tokenizer,
    prompt: str,
    *,
    ratio: float = 4.0,
    fused: str = "off",
    max_new_tokens: int = 128,
    config: CompressedCacheConfig | None = None,
    **generate_kwargs,
) -> JoltGeneration:
    """Tokenize `prompt`, generate through a fresh `CompressedKVCache`, and
    report which attention path actually ran.

    If `config` is provided it wins entirely (see `make_cache`): the
    `ratio`/`fused`/`decomposition`/`q_cap` keyword arguments are ignored,
    including for the require-check below -- the EFFECTIVE fused mode is
    read back off `config.fused`, not the `fused` keyword, so the hard-fail
    gate always matches what actually built the cache.

    `effective_fused == "require"` hard-fails (`FusedFallbackError` /
    `FusedInvariantError`, both propagate uncaught) if the fused kernel did
    not actually latch for this prompt, or latched but left a persistent
    dense K/V reconstruction populated -- mirroring `ruler_hard.py`'s
    hard-fail gate (see that module's docstring). For `effective_fused` in
    `("off", "auto")`, no error is raised either way: `attention_path`
    simply reports what happened.

    `effective_fused == "require"` needs at least one DECODE step to latch:
    the fused-vs-dense decision is made by the adapter's per-prompt
    preflight, which only runs on the first decode step after prefill (see
    `integration/flashjolt_attention.py`'s module docstring, state machine
    step 1). A call with `max_new_tokens=0` (prefill only, no decode step)
    never reaches that preflight, so `cache.fused_latched` stays `None` and
    `check_fused_latch` raises `FusedFallbackError` just as it would for any
    other never-latched prompt -- this is the existing "not achieved"
    behavior applied to the zero-decode-step case, not special-cased logic.
    """
    import torch

    device = model.device
    encoded = tokenizer(prompt, return_tensors="pt")
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)

    # The config, when given, wins entirely for cache construction (see
    # make_cache) -- so the EFFECTIVE fused mode for everything downstream
    # (the require-check below) must be read off config.fused too, not the
    # `fused` keyword alone. Otherwise generate(fused="off", config=cfg)
    # with cfg.fused == "require" would build a require cache (the in-
    # adapter strict gate already fires from config.fused) but skip this
    # function's own post-hoc invariant check -- a gap, not a real
    # protection, since the adapter's own strict install already raises.
    effective_fused = config.fused if config is not None else fused

    cache = make_cache(model, ratio=ratio, fused=fused, config=config)

    generate_kwargs.setdefault("do_sample", False)
    generate_kwargs.setdefault("pad_token_id", tokenizer.eos_token_id)

    latched: bool | None = None
    reason = ""
    has_dense_recon = False
    stats: dict = {}
    try:
        with torch.no_grad():
            out = model.generate(
                input_ids,
                attention_mask=attention_mask,
                past_key_values=cache,
                use_cache=True,
                max_new_tokens=max_new_tokens,
                **generate_kwargs,
            )
    finally:
        # Read the cache's per-prompt state BEFORE detach() tears down the
        # fused installation (and with it, the latch/reason it exposes).
        latched = cache.fused_latched
        reason = cache.fused_latch_reason
        has_dense_recon = cache.has_persistent_dense_recon()
        stats = cache.compression_stats()
        cache.detach()

    if effective_fused == "require":
        attention_path, fused_enabled, fallback_reason = check_fused_latch(True, latched, reason)
        check_fused_invariant(fused_enabled, has_dense_recon)
    else:
        fused_enabled = bool(latched)
        attention_path = "fused" if fused_enabled else "reconstruction"
        fallback_reason = reason or None

    text = tokenizer.decode(out[0, input_ids.shape[1]:], skip_special_tokens=True)

    prompt_tokens = int(input_ids.shape[1])
    compressed_bytes = stats.get("compressed_bytes")
    original_bytes = stats.get("original_bytes")
    compression_ratio = stats.get("compression_ratio")
    bytes_per_token = (
        compressed_bytes / prompt_tokens
        if compressed_bytes is not None and prompt_tokens
        else None
    )

    return JoltGeneration(
        output_ids=out,
        text=text,
        attention_path=attention_path,
        fused_latched=latched,
        fallback_reason=fallback_reason,
        compression_ratio=compression_ratio,
        compressed_bytes=compressed_bytes,
        original_bytes=original_bytes,
        bytes_per_token=bytes_per_token,
        stats=stats,
    )
