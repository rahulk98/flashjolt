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
    return [len(layer.self_attn.k_proj._forward_hooks) for layer in model.model.layers]


def test_generate_reconstruction_path_reports_expected_fields(tiny_model_and_tokenizer):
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


def test_generate_effective_fused_reads_config_not_keyword(tiny_model_and_tokenizer):
    model, tokenizer = tiny_model_and_tokenizer
    cfg = CompressedCacheConfig(target_compression_ratio=4.0, fused="require")

    with pytest.raises(FusedFallbackError):
        flashjolt.generate(
            model, tokenizer, "Hello world test.", fused="off", config=cfg, max_new_tokens=4,
        )


def test_generate_detaches_cache_and_removes_hooks_on_success(tiny_model_and_tokenizer):
    model, tokenizer = tiny_model_and_tokenizer

    before = _k_proj_hook_counts(model)
    assert all(n == 0 for n in before), "test setup: model must start with no leftover hooks"

    flashjolt.generate(model, tokenizer, "Hello world.", ratio=4.0, fused="off", max_new_tokens=4)

    after = _k_proj_hook_counts(model)
    assert all(n == 0 for n in after), f"leftover k_proj forward hooks after generate(): {after}"


def test_generate_detaches_cache_and_removes_hooks_on_fused_fallback_error(tiny_model_and_tokenizer):
    model, tokenizer = tiny_model_and_tokenizer
    cfg = CompressedCacheConfig(target_compression_ratio=4.0, fused="require")

    with pytest.raises(FusedFallbackError):
        flashjolt.generate(
            model, tokenizer, "Hello world test.", fused="off", config=cfg, max_new_tokens=4,
        )

    after = _k_proj_hook_counts(model)
    assert all(n == 0 for n in after), f"leftover k_proj forward hooks after a raised generate(): {after}"
