from __future__ import annotations

import pytest
import torch

from flashjolt.residuals._quant import (
    pack,
    quant_range,
    quantize_dequantize_block,
    unpack,
)


@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize("shape", [(4, 5), (2, 3, 4), (7,)])
def test_pack_always_returns_flat_tensor(bits, shape):
    qmin, qmax = quant_range(bits)
    g = torch.Generator().manual_seed(0)
    codes = torch.randint(qmin, qmax + 1, shape, generator=g).to(torch.int8)
    packed = pack(codes, bits)
    assert packed.dim() == 1, f"bits={bits} shape={shape}: pack() returned {packed.dim()}D, expected flat (1D)"
    expected_len = (codes.numel() * bits + 7) // 8 if bits != 8 else codes.numel()
    assert packed.numel() == expected_len


def test_pack_flat_tensor_assertion_catches_wrong_sized_8bit_payload():
    bits = 8
    qmin, qmax = quant_range(bits)
    g = torch.Generator().manual_seed(0)
    codes = torch.randint(qmin, qmax + 1, (4, 5), generator=g).to(torch.int8)
    packed = pack(codes, bits)
    corrupted = packed[:-1]
    expected_len = (codes.numel() * bits + 7) // 8 if bits != 8 else codes.numel()

    with pytest.raises(AssertionError):
        assert corrupted.numel() == expected_len

    old_buggy_result = corrupted.numel() == expected_len if bits != 8 else codes.numel()
    assert old_buggy_result, "documents the bug: the old form is truthy regardless of corruption"


@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize("shape", [(4, 5), (2, 3, 4), (7,)])
def test_pack_output_independent_of_input_shape(bits, shape):
    qmin, qmax = quant_range(bits)
    g = torch.Generator().manual_seed(1)
    codes_nd = torch.randint(qmin, qmax + 1, shape, generator=g).to(torch.int8)
    codes_flat = codes_nd.reshape(-1)

    packed_nd = pack(codes_nd, bits)
    packed_flat = pack(codes_flat, bits)
    assert torch.equal(packed_nd, packed_flat)
    assert packed_nd.numel() == packed_flat.numel(), "byte count must not depend on input shape"

    numel = codes_nd.numel()
    assert torch.equal(unpack(packed_nd, bits, numel), codes_flat)


@pytest.mark.parametrize("shape", [
    (128, 4), (4, 128), (128, 1), (1, 128), (2, 2), (64, 64),
    (8, 8, 64, 32), (2, 2, 1, 1), (5,),
])
def test_quantize_dequantize_block_preserves_shape_and_dtype(shape):
    g = torch.Generator(device="cpu").manual_seed(1)
    x = torch.randn(*shape, generator=g, dtype=torch.float32)
    x_hat, _nbytes = quantize_dequantize_block(x, 8)
    assert x_hat.shape == x.shape
    assert x_hat.dtype == x.dtype


@pytest.mark.parametrize("bits", [-1, 0, 1, 3, 5, 6, 7, 9, 16])
def test_quantize_dequantize_block_rejects_unsupported_bits(real_local_kv, bits):
    layer_idx = sorted(real_local_kv)[0]
    K = real_local_kv[layer_idx]["k"]
    with pytest.raises(ValueError):
        quantize_dequantize_block(K, bits)


@pytest.mark.parametrize("bits", [2, 4, 8])
def test_quantize_dequantize_block_accepts_supported_bits(real_local_kv, bits):
    layer_idx = sorted(real_local_kv)[0]
    K = real_local_kv[layer_idx]["k"]
    x_hat, nbytes = quantize_dequantize_block(K, bits)
    assert x_hat.shape == K.shape
    assert nbytes > 0
