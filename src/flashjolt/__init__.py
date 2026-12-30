from .errors import FusedFallbackError, FusedInvariantError

__version__ = "0.2.0"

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
        from .integration import CompressedCacheConfig, CompressedKVCache
        return {"JoltCache": CompressedKVCache, "JoltConfig": CompressedCacheConfig}[name]
    if name in (
        "JoltGeneration", "generate", "make_cache", "model_kv_shape",
        "check_fused_latch", "check_fused_invariant",
    ):
        from . import generation
        return getattr(generation, name)
    raise AttributeError(f"module 'flashjolt' has no attribute {name!r}")
