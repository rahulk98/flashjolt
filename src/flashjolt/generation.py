from __future__ import annotations

from dataclasses import dataclass

from .errors import FusedFallbackError, FusedInvariantError
from .integration import CompressedCacheConfig, CompressedKVCache


def model_kv_shape(model) -> tuple[int, int, int]:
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
    if not requested_fused:
        return "reconstruction", False, None
    if bool(latched_fused):
        return "fused", True, None
    raise FusedFallbackError(
        latch_reason or "fused path requested but the adapter did not latch to it"
    )


def check_fused_invariant(fused_enabled: bool, has_persistent_dense_recon: bool) -> None:
    if fused_enabled and has_persistent_dense_recon:
        raise FusedInvariantError(
            "FlashJoLT fused decode latched for this prompt but a persistent "
            "dense K/V reconstruction cache is populated."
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
    engine: str | None = None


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
    import torch

    device = model.device
    encoded = tokenizer(prompt, return_tensors="pt")
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)

    effective_fused = config.fused if config is not None else fused

    cache = make_cache(model, ratio=ratio, fused=fused, config=config)

    generate_kwargs.setdefault("do_sample", False)
    generate_kwargs.setdefault("pad_token_id", tokenizer.eos_token_id)

    latched: bool | None = None
    reason = ""
    engine: str | None = None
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
        latched = cache.fused_latched
        reason = cache.fused_latch_reason
        engine = cache.fused_engine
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
        engine=engine,
    )
