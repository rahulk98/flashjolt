"""Tests for the applied Q-DQ payload quantization: `quantize_dequantize_block`
and `pack`/`unpack` (`flashjolt/residuals/_quant.py`).

PARTIAL port from the thesis repo's `tests/test_quant_payload.py`: that file
also covered `Approximation.quantize_payload_` byte-parity against
`experiments.downstream.byte_accounting`, and the opt-in `quant_bits` on the
four experiment/baseline method Compressors (tucker_jl_joint,
tucker_joint_fast, xkv, per_head_svd) -- all of that imports
`experiments.*`/`baselines.*`, which do not exist in this library (flashjolt
ships only the runtime `CompressedKVCache` path, no offline experiment
harness). Kept here: only the tests that exercise `flashjolt.residuals._quant`
directly, with no experiments/baselines dependency.

Run: .venv/bin/python -m pytest tests/test_quant_payload.py -v
"""

from __future__ import annotations

import pytest
import torch

from flashjolt.residuals._quant import (
    pack,
    quant_range,
    quantize_dequantize_block,
    unpack,
)


# -------------------------------------------------- pack/unpack shape contract
# `pack`/`unpack` must return a FLAT (1D) tensor at every supported bit width,
# including bits==8. Previously bits==8 returned `codes` in its ORIGINAL ND
# shape while 2/4-bit packing always flattened first -- an inconsistent
# shape contract across bit widths (Codex xhigh review, 2026-07-19; flagged
# by `flashjolt/kernels/layout.py`'s frozen contract, which requires a
# flat `packed` uniformly). This did not affect any byte count: every pricer
# in this codebase keys off `numel()` or pure integer math, never
# `packed.shape`, and `numel()` is identical regardless of shape.


@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize("shape", [(4, 5), (2, 3, 4), (7,)])
def test_pack_always_returns_flat_tensor(bits, shape):
    qmin, qmax = quant_range(bits)
    g = torch.Generator().manual_seed(0)
    codes = torch.randint(qmin, qmax + 1, shape, generator=g).to(torch.int8)
    packed = pack(codes, bits)
    assert packed.dim() == 1, f"bits={bits} shape={shape}: pack() returned {packed.dim()}D, expected flat (1D)"
    # NOTE: parenthesize the ternary explicitly. `assert packed.numel() ==
    # EXPR if bits != 8 else OTHER` parses (per Python's operator precedence,
    # `==` binds tighter than the conditional expression) as
    # `assert (packed.numel() == EXPR) if bits != 8 else OTHER` -- at bits==8
    # this asserted only `codes.numel()` (a truthy check), never actually
    # comparing packed.numel() to anything (Codex xhigh review, 2026-07-19;
    # see test_pack_flat_tensor_assertion_catches_wrong_sized_8bit_payload
    # below for proof the fixed form actually fires).
    expected_len = (codes.numel() * bits + 7) // 8 if bits != 8 else codes.numel()
    assert packed.numel() == expected_len


def test_pack_flat_tensor_assertion_catches_wrong_sized_8bit_payload():
    """Prove the FIXED byte-count assertion in `test_pack_always_returns_flat_tensor`
    actually fires at bits==8 (the width the precedence bug silently
    disabled) by replaying its exact (now-parenthesized) comparison against a
    deliberately corrupted (wrong-length) 8-bit packed tensor, and confirm
    the ORIGINAL buggy expression form would NOT have caught it.
    """
    bits = 8
    qmin, qmax = quant_range(bits)
    g = torch.Generator().manual_seed(0)
    codes = torch.randint(qmin, qmax + 1, (4, 5), generator=g).to(torch.int8)
    packed = pack(codes, bits)
    corrupted = packed[:-1]  # deliberately wrong-sized 8-bit payload
    expected_len = (codes.numel() * bits + 7) // 8 if bits != 8 else codes.numel()

    # The fixed assertion (parenthesized comparison) DOES fail on this.
    with pytest.raises(AssertionError):
        assert corrupted.numel() == expected_len

    # The ORIGINAL buggy precedence would NOT have caught it: at bits==8 it
    # reduces to a truthy check on `codes.numel()`, independent of `corrupted`.
    old_buggy_result = corrupted.numel() == expected_len if bits != 8 else codes.numel()
    assert old_buggy_result, "documents the bug: the old form is truthy regardless of corruption"


@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize("shape", [(4, 5), (2, 3, 4), (7,)])
def test_pack_output_independent_of_input_shape(bits, shape):
    """Packing an ND tensor and packing the same values pre-flattened must
    produce byte-identical `packed` tensors, and unpacking must reproduce the
    original flat values exactly -- pins that `pack`'s output (and therefore
    every byte count derived from it) no longer depends on the input tensor's
    shape at any bit width.
    """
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


# ------------------------------------------------------ UNSUPPORTED BIT WIDTHS
# `pack`/`unpack` in the same module only support bits in {2, 4, 8} (they
# assume `8 // bits` values per byte), and codes are always cast to
# torch.int8. bits=1 gives qmax=(1<<0)-1=0 -- every value quantizes to zero,
# silent total data destruction. bits>=9 gives qmax outside int8's range --
# the cast wraps, silent corruption. Both must be rejected loudly instead
# (Codex xhigh review, 2026-07-14). Real K, not synthetic, per the "real
# caches only" rule -- this exercises the library's own validation path,
# not a byte-count formula, but there is no reason to reach for torch.randn
# when a real tensor is one fixture away.


@pytest.mark.parametrize("bits", [-1, 0, 1, 3, 5, 6, 7, 9, 16])
def test_quantize_dequantize_block_rejects_unsupported_bits(real_mistral_kv, bits):
    layer_idx = sorted(real_mistral_kv)[0]
    K = real_mistral_kv[layer_idx]["k"]
    with pytest.raises(ValueError):
        quantize_dequantize_block(K, bits)


@pytest.mark.parametrize("bits", [2, 4, 8])
def test_quantize_dequantize_block_accepts_supported_bits(real_mistral_kv, bits):
    layer_idx = sorted(real_mistral_kv)[0]
    K = real_mistral_kv[layer_idx]["k"]
    x_hat, nbytes = quantize_dequantize_block(K, bits)
    assert x_hat.shape == K.shape
    assert nbytes > 0
