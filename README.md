# FlashJoLT

[![Open In Colab](https://colab.research.google.com/github/rahulk98/flashjolt/blob/main/examples/quickstart.ipynb)](https://colab.research.google.com/github/rahulk98/flashjolt/blob/main/examples/quickstart.ipynb)

FlashJoLT is a training-free KV-cache compression library and fused decode attention engine for HuggingFace transformer models. JoLT compresses the prefill KV cache using a partial Tucker decomposition on the token and feature modes plus a rotated low-bit residual over a `(2, 4, 8)` bit-width menu, with per-group ranks and bit-widths set jointly by a Lagrangian dual under a global memory budget.

FlashJoLT executes decode-time attention directly on the compressed factors without ever materializing a dense KV cache. On Ampere and newer GPUs (`sm_80+`), the default two-pass engine dispatches to five custom NVRTC CUDA kernels (native 2-, 4-, and 8-bit residuals across GQA and MHA heads, zero-sync decode guards, preallocated decode tails, and CUDA Graph support) with automatic Triton fallback.

## Highlights

- **Near-lossless 2x-3x, near-dense at 4x:** Validated training-free across LLaMA, Mistral, Qwen2.5, and OLMoE families without retraining.
- **Custom `sm_80` CUDA fused decode engine:** Up to 1.59x faster than FlashAttention-2 dense peak decode throughput on MHA models and 4x concurrent serving capacity across MHA and GQA on a single 40 GB A100.
- **Multi-turn & prompt-cache ready:** Supports batched fused decode, CUDA Graph replay, zero-copy shared prefixes, and flat binary factor storage (`flashjolt.kernels.store` / `rebuild`).

## Install

| Command | What you get |
|---|---|
| `pip install flashjolt` | Core library (decompositions, residual coding, cache logic, flat store/rebuild). No HF integration. |
| `pip install "flashjolt[hf]"` | Adds `transformers` and `accelerate` for running against HuggingFace models. |
| `pip install "flashjolt[hf,fused]"` | Adds the fused CUDA/Triton decode-attention path. Linux with a CUDA GPU (`sm_80+`) only. |

## Quickstart A: drop-in cache

```python
import flashjolt

cache = flashjolt.JoltCache(
    flashjolt.JoltConfig(target_compression_ratio=4.0, fused="auto"),
    model=model,
)
out = model.generate(ids, past_key_values=cache, max_new_tokens=64)
cache.detach()
```

`cache.detach()` releases the compressed factors and any fused-path state once generation is done. `JoltCache` also works as a context manager (`with flashjolt.make_cache(...) as cache:`).

## Quickstart B: one-call helper

```python
result = flashjolt.generate(
    model, tokenizer, "prompt", ratio=4.0, fused="auto",
)
```

`result` is a `JoltGeneration` with these fields:

- `text`: the decoded generation
- `attention_path`: which attention path actually ran (`"fused"` or `"reconstruction"`)
- `engine`: active fused decode engine when latched (`"twopass_sm80"`, `"twopass_triton"`, `"twopass_mixed"`, `"legacy_triton"`), or `None`
- `fused_latched`: the cache's raw per-prompt latch decision (`None` when `fused == "off"`)
- `fallback_reason`: the adapter's preflight refusal reason when it did not latch fused, else `None`
- `compression_ratio`: the realized KV-cache compression ratio
- `compressed_bytes`: persistent compressed KV-cache size in bytes, or `None`
- `original_bytes`: uncompressed KV-cache size in bytes, or `None`
- `bytes_per_token`: `compressed_bytes / prompt_tokens`, or `None`
- `stats`: the raw `cache.compression_stats()` dict

## CLI

```bash
flashjolt --model mistralai/Mistral-7B-v0.3 --prompt "..." --ratio 4 --fused auto
```

Passing `--fused require` instead of `auto` makes the run hard-fail with the specific reason if the fused path cannot latch, rather than silently falling back to dense reconstruction.

## Runtime engine controls

By default on CUDA `sm_80+`, FlashJoLT uses the two-pass engine with automatic `sm_80` CUDA dispatch and strict IEEE-accurate `int8x3` rotation. Optional environment variables let you select alternatives:

- `FLASHJOLT_ENGINE`: `twopass` (default) or `legacy`
- `FLASHJOLT_BACKEND`: `auto` (default, prefers custom `sm_80` CUDA kernels with Triton fallback), `sm80`, or `triton`
- `FLASHJOLT_ROT_MODE`: `int8x3` (default strict IEEE), `int8x2`, `int8x1` (fast single-pass), `fp16x2`, `fp16x1`, `bf16x1`, or `ieee`
- `FLASHJOLT_SM80_CACHE`: directory for cached compiled CUBIN/PTX binaries (defaults to `~/.cache/flashjolt_sm80`)

## Fused path requirements

The fused decode-attention path needs all of the following:

- CUDA GPU, compute capability `sm_80` or higher (Ampere+)
- Triton installed (the `fused` extra)
- `transformers` 5.5.x (validated against 5.5.4)
- Attention implementation set to `eager`
- A trivial causal mask (no custom or padded attention mask)
- Batch size 1 for the drop-in HuggingFace `JoltCache` adapter (batched fused decode is available directly via `flashjolt.kernels.kernel.fused_decode_attention_batched` and `prepare_layer_plan` / `fused_decode_attention_planned`)

Under `fused="auto"`, if any requirement is not met, generation falls back to dense reconstruction automatically. Under `fused="require"`, an unmet requirement raises `FusedFallbackError` with the specific reason. `fused="require"` requires at least one decode step (`max_new_tokens >= 1`) so preflight can latch on the first generated token.

## Validated environment

| Package | Version |
|---|---|
| torch | 2.5.1+cu121 |
| transformers | 5.5.4 |
| tensorly | 0.9.0 |
| python | 3.12 |

Other versions within the ranges in `pyproject.toml` may work but have not been explicitly validated.

## License

Apache-2.0. See `LICENSE`.
