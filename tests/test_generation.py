"""CPU tests for `flashjolt.generate()` (`flashjolt/generation.py`) against a
real (tiny) HuggingFace causal LM.

Uses `hf-internal-testing/tiny-random-LlamaForCausalLM` with
`local_files_only=True` -- never downloads the model; skips cleanly if it is
not already present in the local HF hub cache. This machine has no CUDA/
Triton (see `flashjolt/kernels/kernel.py`'s module docstring), so every
`generate()` call here runs the dense reconstruction decode path; what is
under test is `generate()`'s own wiring (attention-path reporting, the
config-wins `effective_fused` require-check, byte accounting, cache
teardown), not the fused kernel itself.

Run: .venv/bin/python -m pytest tests/test_generation.py -v
"""

from __future__ import annotations

import pytest
import torch

import flashjolt
from flashjolt.errors import FusedFallbackError
from flashjolt.generation import JoltGeneration
from flashjolt.integration import CompressedCacheConfig

_TINY_MODEL_ID = "hf-internal-testing/tiny-random-LlamaForCausalLM"


@pytest.fixture(scope="module")
def tiny_model_and_tokenizer():
    """A real, tiny (2-layer, hidden_size=16) LlamaForCausalLM loaded strictly
    from the local HF hub cache (`local_files_only=True`) -- never triggers a
    download. Skips the whole module if the model is not already cached
    locally (this test suite never falls back to synthetic data or fetches
    weights over the network)."""
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        pytest.skip("transformers not installed")
    try:
        tokenizer = AutoTokenizer.from_pretrained(_TINY_MODEL_ID, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            _TINY_MODEL_ID, local_files_only=True, attn_implementation="eager"
        )
    except OSError:
        pytest.skip(
            f"{_TINY_MODEL_ID} not found in the local HF hub cache "
            "(local_files_only=True); skipping rather than downloading it."
        )
    model.eval()
    return model, tokenizer


def _k_proj_hook_counts(model) -> list[int]:
    """Number of forward hooks currently registered on each layer's
    `self_attn.k_proj` -- the exact hook `PreRoPECapture.attach()` installs
    (see `pre_rope_capture.py`) and `detach()` removes via `handle.remove()`.
    Reading transformers' own `nn.Module._forward_hooks` dict directly (not
    a flashjolt-internal attribute) is a black-box check that nothing was
    left registered on the real model after `generate()` returns.
    """
    return [len(layer.self_attn.k_proj._forward_hooks) for layer in model.model.layers]


# ------------------------------------------------------------------ (a)/(c)


def test_generate_reconstruction_path_reports_expected_fields(tiny_model_and_tokenizer):
    """(a) On this CPU-only machine, an unrequested-fused `generate()` call
    returns a `JoltGeneration` whose `attention_path` is "reconstruction",
    with a positive `compression_ratio` and a string `text`.
    (c) `bytes_per_token` equals `compressed_bytes / prefill_token_count`
    exactly, recomputed independently from the tokenizer's own prompt
    encoding (not just re-reading the field back off the result).
    """
    model, tokenizer = tiny_model_and_tokenizer
    prompt = "Hello world, this is a test prompt for flashjolt."

    result = flashjolt.generate(model, tokenizer, prompt, ratio=4.0, fused="off", max_new_tokens=8)

    assert isinstance(result, JoltGeneration)
    assert result.attention_path == "reconstruction"
    assert isinstance(result.text, str)
    assert result.compression_ratio is not None and result.compression_ratio > 0

    prompt_tokens = int(tokenizer(prompt, return_tensors="pt")["input_ids"].shape[1])
    assert result.compressed_bytes is not None
    expected_bytes_per_token = result.compressed_bytes / prompt_tokens
    assert result.bytes_per_token == pytest.approx(expected_bytes_per_token)


# ---------------------------------------------------------------------- (b)


def test_generate_effective_fused_reads_config_not_keyword(tiny_model_and_tokenizer):
    """(b) When both `config=` and the `fused=` keyword are given, the
    EFFECTIVE fused mode for the require hard-fail gate is read off
    `config.fused`, not the keyword (see `generate()`'s docstring) -- a
    `config` with `fused="require"` must still hard-fail even though the
    keyword here says `fused="off"`. On this CPU-only machine (no CUDA/
    Triton) the fused adapter's preflight cannot latch, so this must raise
    `FusedFallbackError`.
    """
    model, tokenizer = tiny_model_and_tokenizer
    cfg = CompressedCacheConfig(target_compression_ratio=4.0, fused="require")

    with pytest.raises(FusedFallbackError):
        flashjolt.generate(
            model, tokenizer, "Hello world test.", fused="off", config=cfg, max_new_tokens=4,
        )


# ---------------------------------------------------------------------- (d)


def test_generate_detaches_cache_and_removes_hooks_on_success(tiny_model_and_tokenizer):
    """(d) After a successful `generate()` call, the model must have no
    leftover FlashJoLT hooks: `PreRoPECapture.detach()` (invoked from
    `CompressedKVCache.detach()`, which `generate()` calls in its `finally`
    block) removes every `k_proj` forward hook it installed."""
    model, tokenizer = tiny_model_and_tokenizer

    before = _k_proj_hook_counts(model)
    assert all(n == 0 for n in before), "test setup: model must start with no leftover hooks"

    flashjolt.generate(model, tokenizer, "Hello world.", ratio=4.0, fused="off", max_new_tokens=4)

    after = _k_proj_hook_counts(model)
    assert all(n == 0 for n in after), f"leftover k_proj forward hooks after generate(): {after}"


def test_generate_detaches_cache_and_removes_hooks_on_fused_fallback_error(tiny_model_and_tokenizer):
    """(d), failure path: even when `generate()` raises `FusedFallbackError`
    (the require-without-latch hard-fail), the cache must still have been
    detached first -- `generate()`'s `finally` block runs `cache.detach()`
    before the require-check that raises (see `generation.py`'s `generate`
    body) -- so hooks must not leak on this path either."""
    model, tokenizer = tiny_model_and_tokenizer
    cfg = CompressedCacheConfig(target_compression_ratio=4.0, fused="require")

    with pytest.raises(FusedFallbackError):
        flashjolt.generate(
            model, tokenizer, "Hello world test.", fused="off", config=cfg, max_new_tokens=4,
        )

    after = _k_proj_hook_counts(model)
    assert all(n == 0 for n in after), f"leftover k_proj forward hooks after a raised generate(): {after}"
