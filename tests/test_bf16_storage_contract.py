"""Regression test for the bf16 storage-dtype contract documented in
`flashjolt/decompositions/base.py` (`Tucker4DApproximation.cast_storage_bf16_`
/ `footprint_bytes`) and `flashjolt/integration/config.py`'s `dtype_bytes`
docstring.

Uses the real-fixture machinery from `tests/conftest.py` (`real_mistral_kv`,
the same fixture `test_quant_payload.py` uses) and drives `CompressedKVCache`
via the manual injection API (`attach=False`, `inject_prefill_layer` +
`inject_prefill_cos_sin`, `force_compress()`), mirroring
`tests/integration/test_compressed_cache_real_kv.py`'s `_make_cache_and_inject`
helper -- no synthetic K/V (see the "real caches only" project rule),
skipping cleanly (never falling back to synthetic data) if the Mistral-7B-v0.3
fixture is unavailable.

What is checked, per fitted `Tucker4DApproximation` (one per group per K/V
side, after `force_compress()`):

  (a) storage dtypes: `core`/`factors[2]`/`factors[3]` are `torch.bfloat16`
      (the post-`cast_storage_bf16_()` contract); `factors[0]`/`factors[1]`
      (the identity modes) stay `torch.float32`.
  (b) `reconstruct()` returns fp32 (it upcasts every stored tensor before the
      Tucker product and casts to `orig_dtype`, which is fp32 here since the
      cache stacks prefill K/V to float32 before fitting).
  (c) the EXACT byte gap between real resident storage and
      `footprint_bytes(dtype_bytes=2)`'s pricing equals the documented
      `(L_g**2 + n_kv**2) * 2` identity-factor delta per approximation, no
      more and no less -- both sides computed independently from the live
      objects, not asserted as pre-known constants.

Run: .venv/bin/python -m pytest tests/test_bf16_storage_contract.py -v
"""

from __future__ import annotations

import torch

from flashjolt.integration import CompressedCacheConfig, CompressedKVCache


def _synthesise_cos_sin(seq_len: int, head_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Standard RoPE cos/sin table for the manual-injection cache API (no
    model to capture real cos/sin from here) -- same construction as
    `tests/integration/test_compressed_cache_real_kv.py::_synthesise_cos_sin`.
    The reconstruction error metric this test cares about (byte accounting,
    not numerical fidelity) is independent of these exact values.
    """
    inv_freq = 1.0 / (10000 ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(seq_len).float()
    freqs = torch.einsum("i,j->ij", t, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().unsqueeze(0), emb.sin().unsqueeze(0)


def _build_compressed_cache(real_mistral_kv) -> CompressedKVCache:
    cfg = CompressedCacheConfig(target_compression_ratio=4.0)
    cache = CompressedKVCache(cfg, model=None, attach=False)

    layer_indices = sorted(real_mistral_kv)
    for layer_idx in layer_indices:
        k = real_mistral_kv[layer_idx]["k"].unsqueeze(0).float()  # (1, n_kv, T, d_h)
        v = real_mistral_kv[layer_idx]["v"].unsqueeze(0).float()
        cache.inject_prefill_layer(layer_idx, k, v)

    seq_len = real_mistral_kv[layer_indices[0]]["k"].shape[-2]
    head_dim = real_mistral_kv[layer_indices[0]]["k"].shape[-1]
    cos, sin = _synthesise_cos_sin(seq_len, head_dim)
    cache.inject_prefill_cos_sin(cos, sin)

    cache.force_compress()
    return cache


def _physical_bytes(approx) -> int:
    """Actual resident storage bytes for one `Tucker4DApproximation`: core +
    factors[2]/factors[3] at their real (bf16) element size, factors[0]/
    factors[1] at their real (fp32) element size -- the ground truth this
    test checks `footprint_bytes(dtype_bytes=2)` against.
    """
    tensors = [approx.core, approx.factors[0], approx.factors[1], approx.factors[2], approx.factors[3]]
    return sum(t.element_size() * t.numel() for t in tensors)


def test_bf16_storage_contract_on_real_mistral_kv(real_mistral_kv):
    cache = _build_compressed_cache(real_mistral_kv)
    try:
        assert cache._phase == "compressed"
        assert cache._approx_k and cache._approx_v, "force_compress() must have populated approximations"

        total_gap = 0
        total_expected_gap = 0

        for approx in [*cache._approx_k, *cache._approx_v]:
            # (a) storage dtypes.
            assert approx.core.dtype == torch.bfloat16, "core must be bf16 after cast_storage_bf16_"
            assert approx.factors[2].dtype == torch.bfloat16, "factors[2] (token mode) must be bf16"
            assert approx.factors[3].dtype == torch.bfloat16, "factors[3] (feature mode) must be bf16"
            assert approx.factors[0].dtype == torch.float32, "factors[0] (identity, layer-group mode) must stay fp32"
            assert approx.factors[1].dtype == torch.float32, "factors[1] (identity, head mode) must stay fp32"

            # (b) reconstruct() returns fp32.
            recon = approx.reconstruct()
            assert recon.dtype == torch.float32, "reconstruct() must return fp32"

            # (c) exact priced-vs-physical byte gap.
            physical = _physical_bytes(approx)
            priced = approx.footprint_bytes(dtype_bytes=2)
            gap = physical - priced
            assert gap >= 0, "physical storage must never be cheaper than the bf16 price"

            L_g, n_kv = approx.shape[0], approx.shape[1]
            # ranks[0]/ranks[1] are full-rank (identity) by construction of
            # Tucker2Partial/Tucker2PartialMode2LowRank's pinned modes -- the
            # allocator's max_ranks() sets non-active-mode ranks to the full
            # dimension (see allocation/lagrangian_joint.py's
            # "pinned modes start at max rank" comment) -- confirmed directly
            # rather than assumed:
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
