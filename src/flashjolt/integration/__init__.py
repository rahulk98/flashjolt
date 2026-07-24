"""HuggingFace Transformers integration for flashjolt.

Plug the Tucker + JL residual compression library into `model.generate()` by
passing a `CompressedKVCache` as `past_key_values=`. The cache subclasses
`transformers.cache_utils.Cache` and compresses K/V between forward calls.

Memory semantics (v1):
  - Persistent KV cache between forwards drops at the configured ratio.
  - Peak transient memory during a forward matches baseline when the dense
    reconstruction decode path runs (`fused="off"`, the default), because
    reconstruction materialises the full K/V tensor.
  - Peak savings at decode come from the fused dequant-and-attend kernel
    (`fused="auto"`/`"require"`, `flashjolt/integration/flashjolt_attention.py`
    + `flashjolt/kernels/kernel.py`): it reads attention directly off the
    compressed Tucker+JL factors without ever materialising a dense K/V
    reconstruction. That is this library's point, not out of scope.

Example:
    >>> from transformers import AutoModelForCausalLM, AutoTokenizer
    >>> from flashjolt.integration import CompressedKVCache, CompressedCacheConfig
    >>> model = AutoModelForCausalLM.from_pretrained("mistralai/Mistral-7B-v0.3")
    >>> tok = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-v0.3")
    >>> cache = CompressedKVCache(CompressedCacheConfig(target_compression_ratio=4.0), model=model)
    >>> ids = tok("Hello world", return_tensors="pt").input_ids.to(model.device)
    >>> out = model.generate(ids, past_key_values=cache, max_new_tokens=64)
    >>> cache.detach()
"""

from .config import CompressedCacheConfig
from .compressed_cache import CompressedKVCache

__all__ = ["CompressedKVCache", "CompressedCacheConfig"]
