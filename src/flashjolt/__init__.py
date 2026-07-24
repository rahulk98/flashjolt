"""FlashJoLT: KV-cache compression (Tucker2 + JL residual) with fused decode attention for HF LLMs.

Two ways in:

    # 1. Drop-in HF Cache -- full control over model.generate() yourself.
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import flashjolt

    model = AutoModelForCausalLM.from_pretrained("mistralai/Mistral-7B-v0.3")
    tok = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-v0.3")
    cache = flashjolt.make_cache(model, ratio=4.0)
    out = model.generate(ids, past_key_values=cache, use_cache=True, max_new_tokens=64)
    cache.detach()

    # 2. One-liner -- tokenize, generate, decode, and report which attention
    #    path (dense reconstruction vs the fused kernel) actually ran.
    result = flashjolt.generate(model, tok, "Hello world", ratio=4.0)
    print(result.text, result.attention_path, result.compression_ratio)
"""

from .errors import FusedFallbackError, FusedInvariantError

__version__ = "0.1.0"

__all__ = [
    "JoltCache",
    "JoltConfig",
    "JoltGeneration",
    "generate",
    "make_cache",
    "model_kv_shape",
    "check_fused_latch",
    "check_fused_invariant",
    "FusedFallbackError",
    "FusedInvariantError",
    "__version__",
]


def __getattr__(name):
    if name in ("JoltCache", "JoltConfig"):
        from .integration import CompressedKVCache, CompressedCacheConfig
        return {"JoltCache": CompressedKVCache, "JoltConfig": CompressedCacheConfig}[name]
    if name in (
        "JoltGeneration", "generate", "make_cache", "model_kv_shape",
        "check_fused_latch", "check_fused_invariant",
    ):
        from . import generation
        return getattr(generation, name)
    raise AttributeError(f"module 'flashjolt' has no attribute {name!r}")
