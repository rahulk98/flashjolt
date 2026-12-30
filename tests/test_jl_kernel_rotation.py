from __future__ import annotations

import pytest
import torch

from flashjolt.integration import CompressedCacheConfig, CompressedKVCache
from flashjolt.residuals.jl_rotated import JLRotatedResidual
from flashjolt.residuals._quant import pack, quant_range

CPU = torch.device("cpu")
N_KV, T, D = 2, 16, 32


def fresh_rotation(d, seed):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(d, d, generator=gen))
    return q


def reference_codes(x, seed, bits):
    rotated = x.float() @ fresh_rotation(x.shape[-1], seed).T
    _, qmax = quant_range(bits)
    amax = rotated.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 0, amax / max(qmax, 1), torch.ones_like(amax))
    lo, hi = quant_range(bits)
    return pack(torch.round(rotated / scale).clamp(lo, hi).to(torch.int8), bits)


def test_kernel_rotation_is_contiguous_where_the_encode_rotation_is_not():
    enc = JLRotatedResidual(bits=8, seed=3)
    assert not enc._rotation(D, CPU, torch.float32).is_contiguous()
    assert enc._kernel_rotation(D, CPU, torch.float32).is_contiguous()


def test_kernel_rotation_has_the_values_of_the_encode_rotation():
    enc = JLRotatedResidual(bits=8, seed=3)
    assert torch.equal(enc._kernel_rotation(D, CPU, torch.float32), enc._rotation(D, CPU, torch.float32))


def test_kernel_rotation_is_cached_per_key():
    enc = JLRotatedResidual(bits=8, seed=3)
    first = enc._kernel_rotation(D, CPU, torch.float32)
    assert enc._kernel_rotation(D, CPU, torch.float32) is first
    assert enc._kernel_rotation(D // 2, CPU, torch.float32) is not first


def test_encode_codes_equal_those_of_an_independent_rotation_before_and_after_the_kernel_copy_exists():
    x = torch.randn(N_KV, T, D, generator=torch.Generator().manual_seed(5)) * 0.3
    enc = JLRotatedResidual(bits=8, seed=3)
    before = enc.encode(x).payload.packed
    enc._kernel_rotation(D, CPU, torch.float32)
    after = enc.encode(x).payload.packed
    expected = reference_codes(x, 3, 8)
    assert torch.equal(before, expected)
    assert torch.equal(after, expected)


@pytest.fixture
def cache():
    return CompressedKVCache(CompressedCacheConfig(target_compression_ratio=2.0), model=None, attach=False)


def payloads(cache, count, bits=8):
    gen = torch.Generator().manual_seed(11)
    enc = cache._get_encoder(bits)
    return [
        cache._flashjolt_residual_payload(enc.encode(torch.randn(N_KV, T, D, generator=gen) * 0.3), bits, (N_KV, T, D))
        for _ in range(count)
    ]


def test_payloads_from_many_layers_alias_one_rotation_buffer(cache):
    built = payloads(cache, 56)
    assert len({p.rotation.data_ptr() for p in built}) == 1


def test_payload_rotation_is_contiguous_float32_with_the_encode_values(cache):
    (payload,) = payloads(cache, 1)
    assert payload.rotation.is_contiguous() and payload.rotation.dtype == torch.float32
    assert torch.equal(payload.rotation, cache._get_encoder(8)._rotation(D, CPU, torch.float32))


def test_payload_codes_equal_those_of_an_independent_rotation(cache):
    x = torch.randn(N_KV, T, D, generator=torch.Generator().manual_seed(7)) * 0.3
    enc = cache._get_encoder(8)
    payload = cache._flashjolt_residual_payload(enc.encode(x), 8, (N_KV, T, D))
    assert torch.equal(payload.packed, reference_codes(x, cache.config.residual_seed, 8))
