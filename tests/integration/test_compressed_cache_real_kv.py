"""Drive `CompressedKVCache` with saved real KV tensors, no model.

These tests load KV tensors extracted by `kv_extraction.KVExtractor` from
Mistral-7B-v0.3 or LLaMA-2-13B and feed them to the cache via the manual
injection API. No synthetic data — see CLAUDE.md (real-caches-only rule).

Set the env var to point at a sample directory layout produced by
`kv_extraction.storage.save_sample`:

    export KV_SAMPLE_DIR=/path/to/wikitext2/seq1024/sample_0

Each directory holds layer_XX_k_pre_rope.pt, layer_XX_k_post_rope.pt,
layer_XX_v.pt and a metadata.json.

Run:
    python codebase/tests/integration/test_compressed_cache_real_kv.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
import torch

from flashjolt.integration import CompressedCacheConfig, CompressedKVCache


def _sample_dir() -> Path | None:
    p = os.environ.get("KV_SAMPLE_DIR")
    if not p:
        return None
    path = Path(p)
    return path if path.exists() and (path / "metadata.json").exists() else None


def _load_sample(sample_dir: Path) -> tuple[dict[int, dict[str, torch.Tensor]], dict]:
    with (sample_dir / "metadata.json").open() as f:
        meta = json.load(f)
    num_layers = int(meta["num_layers"])
    layers: dict[int, dict[str, torch.Tensor]] = {}
    for i in range(num_layers):
        layers[i] = {
            "k_pre_rope": torch.load(
                sample_dir / f"layer_{i:02d}_k_pre_rope.pt", map_location="cpu", weights_only=True
            ),
            "k_post_rope": torch.load(
                sample_dir / f"layer_{i:02d}_k_post_rope.pt", map_location="cpu", weights_only=True
            ),
            "v": torch.load(
                sample_dir / f"layer_{i:02d}_v.pt", map_location="cpu", weights_only=True
            ),
        }
    return layers, meta


def _synthesise_cos_sin(seq_len: int, head_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """For tests-without-model, fabricate cos/sin matching the standard RoPE
    parameterisation. Used only to round-trip the apply_rope_to_k path; the
    reconstruction error metric is independent of these values.
    """
    inv_freq = 1.0 / (10000 ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(seq_len).float()
    freqs = torch.einsum("i,j->ij", t, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().unsqueeze(0), emb.sin().unsqueeze(0)


def _rel_frob(a: torch.Tensor, b: torch.Tensor) -> float:
    a32 = a.to(torch.float32)
    b32 = b.to(torch.float32)
    num = float(torch.linalg.vector_norm(a32 - b32))
    den = float(torch.linalg.vector_norm(a32))
    return num / max(den, 1e-12)


def _make_cache_and_inject(
    layers: dict[int, dict[str, torch.Tensor]],
    ratio: float,
) -> CompressedKVCache:
    cfg = CompressedCacheConfig(target_compression_ratio=ratio)
    cache = CompressedKVCache(cfg, model=None, attach=False)

    # Inject prefill via the test API. KV tensors arrive as (n_kv, T, d_h);
    # the cache expects (B, n_kv, T, d_h), so add batch dim.
    for i in sorted(layers.keys()):
        k_pre = layers[i]["k_pre_rope"].unsqueeze(0).float()
        v = layers[i]["v"].unsqueeze(0).float()
        cache.inject_prefill_layer(i, k_pre, v)

    # Fabricated cos/sin for the apply-RoPE-to-K step in decode reconstruction.
    seq_len = next(iter(layers.values()))["k_pre_rope"].shape[-2]
    head_dim = next(iter(layers.values()))["k_pre_rope"].shape[-1]
    cos, sin = _synthesise_cos_sin(seq_len, head_dim)
    cache.inject_prefill_cos_sin(cos, sin)

    cache.force_compress()
    return cache


def test_round_trip_at_ratio_2() -> None:
    sample_dir = _sample_dir()
    if sample_dir is None:
        pytest.skip("set KV_SAMPLE_DIR to a real wikitext2 sample directory")
    layers, meta = _load_sample(sample_dir)
    print(f"  sample={sample_dir.name}  num_layers={meta['num_layers']}  "
          f"k_shape={meta['shapes']['k_pre_rope']}")

    cache = _make_cache_and_inject(layers, ratio=2.0)
    stats = cache.compression_stats()
    print(f"  ratio={stats['compression_ratio']:.3f}x  "
          f"bytes={stats['compressed_bytes']}/{stats['original_bytes']}  "
          f"groups={len(stats['groups'])}")

    # Reconstruct each layer's pre-RoPE K and V via the same internal path
    # the decode loop uses, then measure relative Frobenius error against
    # the original pre-RoPE K and original V.
    rel_errors_k = []
    rel_errors_v = []
    for i in sorted(layers.keys()):
        k_pre_recon, v_recon = cache._reconstruct_layer(i)  # (1, n_kv, T, d_h)
        k_pre_orig = layers[i]["k_pre_rope"].unsqueeze(0).float()
        v_orig = layers[i]["v"].unsqueeze(0).float()
        rel_errors_k.append(_rel_frob(k_pre_orig, k_pre_recon.float()))
        rel_errors_v.append(_rel_frob(v_orig, v_recon.float()))

    mean_k = sum(rel_errors_k) / len(rel_errors_k)
    mean_v = sum(rel_errors_v) / len(rel_errors_v)
    max_k = max(rel_errors_k)
    max_v = max(rel_errors_v)
    print(f"  rel_err_K: mean={mean_k:.4f}  max={max_k:.4f}")
    print(f"  rel_err_V: mean={mean_v:.4f}  max={max_v:.4f}")

    # At ratio 2.0, mean per-layer relative Frobenius should be small for both K and V.
    assert mean_k < 0.15, f"K mean rel err too high at 2x: {mean_k:.4f}"
    assert mean_v < 0.15, f"V mean rel err too high at 2x: {mean_v:.4f}"
    assert 1.5 <= stats["compression_ratio"] <= 2.5, (
        f"compression_ratio off-target: {stats['compression_ratio']:.3f}"
    )


def test_ratio_monotone_error() -> None:
    sample_dir = _sample_dir()
    if sample_dir is None:
        pytest.skip("set KV_SAMPLE_DIR to a real wikitext2 sample directory")
    layers, _ = _load_sample(sample_dir)

    errors_by_ratio: dict[float, float] = {}
    for ratio in (2.0, 4.0, 8.0):
        cache = _make_cache_and_inject(layers, ratio=ratio)
        errs_k = []
        errs_v = []
        for i in sorted(layers.keys()):
            k_pre_recon, v_recon = cache._reconstruct_layer(i)
            k_pre_orig = layers[i]["k_pre_rope"].unsqueeze(0).float()
            v_orig = layers[i]["v"].unsqueeze(0).float()
            errs_k.append(_rel_frob(k_pre_orig, k_pre_recon.float()))
            errs_v.append(_rel_frob(v_orig, v_recon.float()))
        mean_combined = (sum(errs_k) + sum(errs_v)) / (2 * len(errs_k))
        errors_by_ratio[ratio] = mean_combined
        print(f"  ratio={ratio:.1f}x  achieved={cache.last_compression_ratio:.3f}x  "
              f"mean_err={mean_combined:.4f}")

    # Soft monotonicity: tighter budget -> not-lower error.
    assert errors_by_ratio[2.0] <= errors_by_ratio[4.0] + 1e-3, (
        f"error not monotone 2x->4x: {errors_by_ratio}"
    )
    assert errors_by_ratio[4.0] <= errors_by_ratio[8.0] + 1e-3, (
        f"error not monotone 4x->8x: {errors_by_ratio}"
    )


def test_seq_length_accounting() -> None:
    sample_dir = _sample_dir()
    if sample_dir is None:
        pytest.skip("set KV_SAMPLE_DIR to a real wikitext2 sample directory")
    layers, _ = _load_sample(sample_dir)
    cache = _make_cache_and_inject(layers, ratio=4.0)

    T_prefill = next(iter(layers.values()))["k_pre_rope"].shape[-2]
    assert cache.get_seq_length(0) == T_prefill, (
        f"get_seq_length mismatch: got {cache.get_seq_length(0)}, expected {T_prefill}"
    )

    # Simulate one decode step on layer 0 only.
    n_kv = next(iter(layers.values()))["k_pre_rope"].shape[0]
    head_dim = next(iter(layers.values()))["k_pre_rope"].shape[-1]
    new_k = torch.zeros(1, n_kv, 1, head_dim)
    new_v = torch.zeros(1, n_kv, 1, head_dim)
    k_full, v_full = cache.update(new_k, new_v, layer_idx=0)
    assert k_full.shape[-2] == T_prefill + 1, f"k_full T mismatch: {k_full.shape}"
    assert v_full.shape[-2] == T_prefill + 1, f"v_full T mismatch: {v_full.shape}"
    assert cache.get_seq_length(0) == T_prefill + 1
    print(f"  prefill={T_prefill}  after-decode={cache.get_seq_length(0)}  "
          f"k_full.shape={tuple(k_full.shape)}")


def main() -> int:
    tests = [
        test_round_trip_at_ratio_2,
        test_ratio_monotone_error,
        test_seq_length_accounting,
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
