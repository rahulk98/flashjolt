"""End-to-end generation parity tests for `CompressedKVCache`.

These tests run a real model (Mistral-7B-v0.3 or LLaMA-2-13B) and compare
greedy generation with the default `DynamicCache` against `CompressedKVCache`
at various compression ratios. They require a GPU, the real model weights,
and the venv at codebase/.venv. Designed to run on the thesis A100 server.

Env vars:
  MODEL_PATH   path or HF repo id (default: local codebase/models/mistral-7b-v0.3
               checkout if present, else the mistralai/Mistral-7B-v0.3 hub ID)
  PROMPT       text prompt (default: short fixed string)
  DEVICE       cuda / cpu (default: cuda if available)
  MAX_NEW      number of decoded tokens (default: 16)
  RATIO        compression ratio for the parity check (default: 2.0)

Run:
    python codebase/tests/integration/test_compressed_cache.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import torch

# jolt_library port: local checkout convention is FLASHJOLT_TEST_MODEL_DIR
# (this library's env var, replacing the thesis repo's hardcoded
# codebase/models/mistral-7b-v0.3 path -- see tests/conftest.py).
_LOCAL_MISTRAL_DIR = (
    Path(os.environ["FLASHJOLT_TEST_MODEL_DIR"]) / "mistral-7b-v0.3"
    if os.environ.get("FLASHJOLT_TEST_MODEL_DIR")
    else None
)

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
    _HAS_TRANSFORMERS = True
except Exception as exc:  # pragma: no cover
    _HAS_TRANSFORMERS = False
    _IMPORT_ERR = exc

from flashjolt.integration import CompressedCacheConfig, CompressedKVCache

# jolt_library port: the source file has no pytest skip guard at all -- it
# was only ever invoked as a manual script (`main()`) on the thesis A100
# server (see module docstring: "Designed to run on the thesis A100
# server"). Under plain pytest collection this would try to load a full
# Mistral-7B/LLaMA-2-13B checkpoint and run real generation on whatever
# device is available, including CPU -- out of scope for a routine test-
# suite pass. Gate on CUDA (the tests' own stated requirement) so the suite
# skips cleanly here and lights up on the A100.
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="designed to run on the thesis A100 server (real Mistral-7B/LLaMA-2-13B "
    "generation); no GPU on this machine",
)


def _device() -> torch.device:
    name = os.environ.get("DEVICE")
    if name:
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _local_mistral_present() -> bool:
    return (
        _LOCAL_MISTRAL_DIR is not None
        and _LOCAL_MISTRAL_DIR.exists()
        and any(_LOCAL_MISTRAL_DIR.glob("*.safetensors"))
    )


def _model_path() -> str:
    """MODEL_PATH env var wins if set (e.g. to point at a LLaMA-2-13B
    checkout). Otherwise prefer the local Mistral checkout over the hub ID --
    see module docstring."""
    override = os.environ.get("MODEL_PATH")
    if override:
        return override
    if _local_mistral_present():
        return str(_LOCAL_MISTRAL_DIR)
    return "mistralai/Mistral-7B-v0.3"


def _prompt() -> str:
    return os.environ.get(
        "PROMPT",
        "The mathematical study of low-rank tensor decompositions has",
    )


def _max_new() -> int:
    return int(os.environ.get("MAX_NEW", "16"))


def _ratio() -> float:
    return float(os.environ.get("RATIO", "2.0"))


def _load() -> tuple[object, object, torch.Tensor, torch.device]:
    if not _HAS_TRANSFORMERS:
        raise RuntimeError(f"transformers not importable: {_IMPORT_ERR}")
    dev = _device()
    tok = AutoTokenizer.from_pretrained(_model_path())
    model = AutoModelForCausalLM.from_pretrained(_model_path(), torch_dtype=torch.bfloat16)
    model = model.to(dev)
    model.eval()
    ids = tok(_prompt(), return_tensors="pt").input_ids.to(dev)
    return model, tok, ids, dev


@torch.no_grad()
def test_generation_parity_at_high_quality() -> None:
    """At ratio 2x (high quality), greedy decoding should match the first
    few tokens of the uncompressed baseline."""
    model, tok, ids, dev = _load()
    max_new = _max_new()
    ratio = _ratio()

    base_out = model.generate(
        ids,
        max_new_tokens=max_new,
        do_sample=False,
        past_key_values=DynamicCache(),
        use_cache=True,
    )

    cache = CompressedKVCache(
        CompressedCacheConfig(target_compression_ratio=ratio),
        model=model,
    )
    try:
        comp_out = model.generate(
            ids,
            max_new_tokens=max_new,
            do_sample=False,
            past_key_values=cache,
            use_cache=True,
        )
    finally:
        cache.detach()

    base_tokens = base_out[0, ids.shape[-1] :].tolist()
    comp_tokens = comp_out[0, ids.shape[-1] :].tolist()
    print(f"  base : {tok.decode(base_tokens)!r}")
    print(f"  comp : {tok.decode(comp_tokens)!r}")
    print(f"  achieved_ratio={cache.last_compression_ratio:.3f}x")

    # First 4 tokens should match at ratio 2x for short generations.
    match_n = min(4, max_new)
    assert base_tokens[:match_n] == comp_tokens[:match_n], (
        f"first {match_n} tokens differ:\n  base={base_tokens[:match_n]}\n  comp={comp_tokens[:match_n]}"
    )


@torch.no_grad()
def test_generation_no_nan_runs_to_completion() -> None:
    """Compressed generation should not produce NaN logits or crash."""
    model, _tok, ids, _dev = _load()
    cache = CompressedKVCache(
        CompressedCacheConfig(target_compression_ratio=4.0),
        model=model,
    )
    try:
        out = model.generate(
            ids,
            max_new_tokens=_max_new(),
            do_sample=False,
            past_key_values=cache,
            use_cache=True,
        )
    finally:
        cache.detach()

    assert out.shape[-1] == ids.shape[-1] + _max_new(), (
        f"generation truncated: out.shape={out.shape}, expected new={_max_new()}"
    )
    assert torch.isfinite(out.float()).all(), "non-finite token ids returned"
    print(f"  out.shape={tuple(out.shape)}  ratio={cache.last_compression_ratio:.3f}x")


@torch.no_grad()
def test_persistent_memory_drops() -> None:
    """The compressed cache should report compressed_bytes < original_bytes
    after prefill compression. Persistent-only memory metric (see plan)."""
    model, _tok, ids, _dev = _load()
    cache = CompressedKVCache(
        CompressedCacheConfig(target_compression_ratio=_ratio()),
        model=model,
    )
    try:
        # Need >= 2 new tokens so generation runs at least one decode forward
        # (which is when CompressedKVCache triggers compression of the stashed
        # prefill). max_new_tokens=1 produces its single token from prefill
        # logits and exits without a decode step.
        _ = model.generate(
            ids,
            max_new_tokens=2,
            do_sample=False,
            past_key_values=cache,
            use_cache=True,
        )
        stats = cache.compression_stats()
    finally:
        cache.detach()

    print(f"  phase={stats['phase']}  ratio={stats.get('compression_ratio'):.3f}x  "
          f"bytes={stats.get('compressed_bytes')}/{stats.get('original_bytes')}")
    assert stats["phase"] == "compressed", f"expected compressed phase, got {stats['phase']}"
    assert stats["compressed_bytes"] < stats["original_bytes"], (
        f"compressed cache not smaller: {stats['compressed_bytes']} vs {stats['original_bytes']}"
    )
    target = _ratio()
    achieved = stats["compression_ratio"]
    # Within 25% of target ratio (tol_frac defaults to 0.005 but we relax for
    # the bit-switch plateau effect on small prompts).
    assert 0.75 * target <= achieved <= 1.5 * target, (
        f"achieved ratio {achieved:.3f} far from target {target:.3f}"
    )


def main() -> int:
    if not _HAS_TRANSFORMERS:
        print(f"  SKIP all: transformers not importable ({_IMPORT_ERR})")
        return 0
    tests = [
        test_generation_parity_at_high_quality,
        test_generation_no_nan_runs_to_completion,
        test_persistent_memory_drops,
    ]
    failed = 0
    for t in tests:
        print(f"\n[{t.__name__}]")
        try:
            t()
        except AssertionError as e:
            failed += 1
            print(f"  FAIL: {e}")
        except Exception as e:
            failed += 1
            print(f"  ERROR: {type(e).__name__}: {e}")
    print(f"\n{'=' * 60}\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
