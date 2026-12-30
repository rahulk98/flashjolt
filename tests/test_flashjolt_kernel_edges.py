import pytest
import torch
from test_flashjolt_kernel_cpu import _call, _overflowing, _reference, shim


def _good(kernel, seed=1, **params):
    return _call(kernel, seed=seed, **params)


@pytest.mark.parametrize(
    "shapes",
    [
        [dict(bits_k=2, bits_v=8), dict(bits_k=2, bits_v=2, seed=2), dict(bits_k=4, bits_v=0, seed=3)],
        [dict(T=1), dict(T=33, seed=2), dict(T=1, bits_k=0, bits_v=0, seed=3)],
    ],
    ids=["two_bit_pairs", "single_token_sequences"],
)
@pytest.mark.parametrize("n_rep", [1, 4])
def test_mixed_batches_match_the_reference(shim, shapes, n_rep):
    calls = [_call(shim, n_rep=n_rep, **shape) for shape in shapes]
    batched = shim.fused_decode_attention_batched(calls, n_rep, sm_scale=0.2)
    for out, call in zip(batched, calls):
        torch.testing.assert_close(out, _reference(call, n_rep, 0.2), rtol=2e-4, atol=2e-4)


@pytest.mark.parametrize("position", [0, 1, 2])
def test_one_nonfinite_sequence_fails_the_whole_batch(shim, position):
    calls = [_good(shim, seed=1), _good(shim, seed=2)]
    calls.insert(position, _overflowing(shim))
    with pytest.raises(FloatingPointError, match="denominator"):
        shim.fused_decode_attention_batched(calls, 2, sm_scale=1.0)
    shim.raise_if_nonfinite(torch.device("cpu"))


def test_a_later_finite_batch_cannot_clear_a_deferred_nonfinite_flag(shim):
    device = torch.device("cpu")
    shim.fused_decode_attention_batched(
        [_good(shim), _overflowing(shim)], 2, sm_scale=1.0, defer_nonfinite_check=True
    )
    shim.fused_decode_attention_batched([_good(shim, seed=2)], 2, sm_scale=0.2, defer_nonfinite_check=True)
    with pytest.raises(FloatingPointError, match="denominator"):
        shim.raise_if_nonfinite(device)
    shim.raise_if_nonfinite(device)
