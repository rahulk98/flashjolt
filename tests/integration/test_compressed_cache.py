from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from conftest import local_model_dir

try:
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, DynamicCache
    _HAS_TRANSFORMERS = True
except Exception as exc:
    _HAS_TRANSFORMERS = False
    _IMPORT_ERR = exc

from flashjolt.integration import CompressedCacheConfig, CompressedKVCache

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


def _model_path() -> str:
    override = os.environ.get("MODEL_PATH")
    if override:
        return override
    model_dir = local_model_dir()
    if model_dir is not None:
        return str(model_dir)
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


def _kv_width() -> int:
    cfg = AutoConfig.from_pretrained(_model_path())
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    return cfg.num_key_value_heads * head_dim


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
    kv_width = _kv_width()
    if kv_width < 512:
        pytest.skip(
            f"model KV width {kv_width} < 512; 4-token greedy parity at ratio "
            "2x only holds on 7B-class models (see test docstring)"
        )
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

    match_n = min(4, max_new)
    assert base_tokens[:match_n] == comp_tokens[:match_n], (
        f"first {match_n} tokens differ:\n  base={base_tokens[:match_n]}\n  comp={comp_tokens[:match_n]}"
    )


@torch.no_grad()
def test_generation_no_nan_runs_to_completion() -> None:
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
    model, _tok, ids, _dev = _load()
    cache = CompressedKVCache(
        CompressedCacheConfig(target_compression_ratio=_ratio()),
        model=model,
    )
    try:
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
    assert 0.75 * target <= achieved <= 1.5 * target, (
        f"achieved ratio {achieved:.3f} far from target {target:.3f}"
    )
