# FlashJoLT

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rahulk98/flashjolt/blob/main/examples/quickstart.ipynb)

FlashJoLT is a KV-cache compression library for HuggingFace transformer models. JoLT compresses the KV cache during prefill using a joint Tucker2 low-rank decomposition plus a JL-rotated, quantized residual. FlashJoLT is a Triton kernel that computes decode-time attention directly on the compressed factors, without ever reconstructing a dense KV cache. The library targets batch size 1 generation on LLaMA-family models (LLaMA, Mistral, Qwen2).

## Install

| Command | What you get |
|---|---|
| `pip install flashjolt` | Core library only (decompositions, residual coding, cache logic). No HF integration. |
| `pip install "flashjolt[hf]"` | Adds `transformers` and `accelerate` so you can run the cache against real HF models. |
| `pip install "flashjolt[hf,fused]"` | Adds the Triton fused decode-attention path. Linux with a CUDA GPU only. |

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

`cache.detach()` releases the compressed factors and any fused-path state once generation is done.

## Quickstart B: one-call helper

```python
result = flashjolt.generate(
    model, tokenizer, "prompt", ratio=4.0, fused="auto",
)
```

`result` is a `JoltGeneration` with these fields:

- `text`: the decoded generation
- `attention_path`: which attention path actually ran (`"fused"` or `"reconstruction"`)
- `fused_latched`: the cache's raw per-prompt latch decision (`None` if no fused adapter was installed at all, i.e. `fused == "off"`)
- `fallback_reason`: the adapter's preflight refusal reason when it did not latch fused, else `None`
- `compression_ratio`: the realized KV-cache compression ratio
- `compressed_bytes`: persistent compressed KV-cache size in bytes, or `None`
- `original_bytes`: uncompressed KV-cache size in bytes, or `None`
- `bytes_per_token`: `compressed_bytes / prompt_tokens`, or `None`
- `stats`: the raw `cache.compression_stats()` dict

## CLI

```
flashjolt --model mistralai/Mistral-7B-v0.3 --prompt "..." --ratio 4 --fused auto
```

Passing `--fused require` instead of `auto` makes the run hard-fail with the specific reason if the fused path cannot latch, rather than silently falling back to the dense path. This is the honesty gate: `auto` is for convenience, `require` is for when you need to know the fused kernel actually ran.

## Fused path requirements

The fused decode-attention kernel needs all of the following:

- CUDA GPU, compute capability sm80 or higher
- Triton installed (the `fused` extra)
- transformers 5.5.x (validated against 5.5.4)
- Attention implementation set to `eager`
- A trivial causal mask (no custom or padded attention mask)
- Batch size 1

Under `fused="auto"`, if any requirement is not met, generation falls back to the dense reconstruction path automatically. Under `fused="require"`, an unmet requirement raises `FusedFallbackError` with the specific reason instead of silently falling back.

`fused="require"` needs at least one decode step to latch: the fused-vs-dense decision is made on the first token generated after prefill, so a call with `max_new_tokens=0` never reaches that decision and raises `FusedFallbackError` (nothing to latch to).

## Limitations

- Batch size 1 only.
- One generation per `JoltCache` instance: build a fresh cache for each new prompt.
- Compression happens at the prefill phase; newly generated decode tokens are kept in an uncompressed dense tail until the cache is rebuilt.
- Compressed factors are stored in bf16; internal compute (decomposition fitting, residual quantization) happens in fp32.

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
