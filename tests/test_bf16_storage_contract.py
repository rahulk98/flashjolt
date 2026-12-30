from __future__ import annotations

import torch

from flashjolt.integration import CompressedCacheConfig, CompressedKVCache


def _synthesise_cos_sin(seq_len: int, head_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (10000 ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(seq_len).float()
    freqs = torch.einsum("i,j->ij", t, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().unsqueeze(0), emb.sin().unsqueeze(0)


def _build_compressed_cache(real_local_kv) -> CompressedKVCache:
    cfg = CompressedCacheConfig(target_compression_ratio=4.0)
    cache = CompressedKVCache(cfg, model=None, attach=False)

    layer_indices = sorted(real_local_kv)
    for layer_idx in layer_indices:
        k = real_local_kv[layer_idx]["k"].unsqueeze(0).float()
        v = real_local_kv[layer_idx]["v"].unsqueeze(0).float()
        cache.inject_prefill_layer(layer_idx, k, v)

    seq_len = real_local_kv[layer_indices[0]]["k"].shape[-2]
    head_dim = real_local_kv[layer_indices[0]]["k"].shape[-1]
    cos, sin = _synthesise_cos_sin(seq_len, head_dim)
    cache.inject_prefill_cos_sin(cos, sin)

    cache.force_compress()
    return cache


def _physical_bytes(approx) -> int:
    tensors = [approx.core, approx.factors[0], approx.factors[1], approx.factors[2], approx.factors[3]]
    return sum(t.element_size() * t.numel() for t in tensors)


def test_bf16_storage_contract_on_real_local_kv(real_local_kv):
    cache = _build_compressed_cache(real_local_kv)
    try:
        assert cache._phase == "compressed"
        assert cache._approx_k and cache._approx_v, "force_compress() must have populated approximations"

        total_gap = 0
        total_expected_gap = 0

        for approx in [*cache._approx_k, *cache._approx_v]:
            assert approx.core.dtype == torch.bfloat16, "core must be bf16 after cast_storage_bf16_"
            assert approx.factors[2].dtype == torch.bfloat16, "factors[2] (token mode) must be bf16"
            assert approx.factors[3].dtype == torch.bfloat16, "factors[3] (feature mode) must be bf16"
            assert approx.factors[0].dtype == torch.float32, "factors[0] (identity, layer-group mode) must stay fp32"
            assert approx.factors[1].dtype == torch.float32, "factors[1] (identity, head mode) must stay fp32"

            recon = approx.reconstruct()
            assert recon.dtype == torch.float32, "reconstruct() must return fp32"

            physical = _physical_bytes(approx)
            priced = approx.footprint_bytes(dtype_bytes=2)
            gap = physical - priced
            assert gap >= 0, "physical storage must never be cheaper than the bf16 price"

            L_g, n_kv = approx.shape[0], approx.shape[1]
            assert approx.ranks[0] == L_g, "mode-0 (layer-group) rank must equal the group size (identity)"
            assert approx.ranks[1] == n_kv, "mode-1 (head) rank must equal n_kv (identity)"
            expected_gap = (L_g ** 2 + n_kv ** 2) * 2

            assert gap == expected_gap, (
                f"priced-vs-physical gap mismatch: got {gap}, expected the documented "
                f"(L_g**2 + n_kv**2)*2 == {expected_gap} (L_g={L_g}, n_kv={n_kv})"
            )
            total_gap += gap
            total_expected_gap += expected_gap

        assert total_gap == total_expected_gap
        assert total_gap > 0, "test setup sanity: identity factors must be nonempty (L_g, n_kv > 0)"
    finally:
        cache.detach()
