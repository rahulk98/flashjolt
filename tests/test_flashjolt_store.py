import json

import pytest
import torch
from helpers import make_residual as _residual, make_tucker as _tucker

from flashjolt.kernels import store
from flashjolt.integration.compressed_cache import FlashJoltFactorHandle as Handle


def _handles(bits_k=4, bits_v=0):
    g = torch.Generator().manual_seed(0)
    tk, tv = _tucker(3, 2, 37, 16, 5, 6, g), _tucker(3, 2, 37, 16, 4, 3, g)
    rk = [_residual(bits_k, 2, 37, 16, g, 10 + i) for i in range(3)]
    rv = [_residual(bits_v, 2, 37, 16, g, 20 + i) for i in range(3)]
    return [Handle(tk, rk[i], tv, rv[i], i) for i in range(3)]


def _assert_same(a, b):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert x.slot == y.slot
        for name in store.handle_tensors(x):
            tx, ty = store.handle_tensors(x)[name], store.handle_tensors(y)[name]
            assert tx.dtype == ty.dtype and tx.shape == ty.shape and torch.equal(tx.cpu(), ty.cpu()), name
        for rx, ry in ((x.residual_k, y.residual_k), (x.residual_v, y.residual_v)):
            assert (rx is None) == (ry is None)
            if rx is not None:
                assert (rx.bits, rx.numel, rx.orig_shape) == (ry.bits, ry.numel, ry.orig_shape)


@pytest.mark.parametrize("bits_k,bits_v", [(4, 0), (2, 8), (0, 0), (8, 4)])
def test_handles_round_trip_bit_exactly_with_bf16_tucker_factors(tmp_path, bits_k, bits_v):
    handles = _handles(bits_k, bits_v)
    store.save_handles(tmp_path / "h.bin", handles)
    loaded = store.load_handles(tmp_path / "h.bin", torch.device("cpu"))
    _assert_same(store.bf16_factors(handles), loaded)
    for h, o in zip(loaded, handles):
        for side in ("k", "v"):
            tucker = getattr(h, f"tucker_{side}")
            assert tucker.core.dtype == tucker.token_factor.dtype == tucker.feature_factor.dtype == torch.bfloat16
            assert torch.equal(tucker.core, getattr(o, f"tucker_{side}").core.to(torch.bfloat16))
            residual = getattr(h, f"residual_{side}")
            if residual is not None:
                assert residual.scale.dtype == residual.rotation.dtype == torch.float32
                assert residual.packed.dtype == torch.uint8


def test_bf16_factors_leave_the_input_untouched_and_keep_group_sharing():
    handles = _handles()
    quantized = store.bf16_factors(handles)
    assert handles[0].tucker_k.core.dtype == torch.float32
    assert quantized[0].tucker_k.core is quantized[2].tucker_k.core
    assert quantized[0].residual_k is handles[0].residual_k


def test_flat_file_bytes_predicts_the_written_size_for_dense_and_handles(tmp_path):
    ks = [torch.ones(1, 2, 37, 16).bfloat16() for _ in range(3)]
    store.save_dense(tmp_path / "d.bin", ks, ks)
    assert store.dense_file_bytes(3, 2, 37, 16, torch.bfloat16) == (tmp_path / "d.bin").stat().st_size


def test_loaded_handles_share_group_tensors_and_the_file_stores_them_once(tmp_path):
    handles = _handles(0, 0)
    store.save_handles(tmp_path / "all.bin", handles)
    store.save_handles(tmp_path / "one.bin", handles[:1])
    loaded = store.load_handles(tmp_path / "all.bin", torch.device("cpu"))
    assert loaded[0].tucker_k.core.data_ptr() == loaded[2].tucker_k.core.data_ptr()
    assert (tmp_path / "all.bin").stat().st_size - (tmp_path / "one.bin").stat().st_size < 3 * store.ALIGNMENT


def test_absorbed_factors_are_not_stored(tmp_path):
    handles = _handles()
    handles[0].tucker_k.absorbed_core()
    store.save_handles(tmp_path / "h.bin", handles)
    assert store.load_handles(tmp_path / "h.bin", torch.device("cpu"))[0].tucker_k.absorbed is None


def test_dense_cache_round_trips_bit_exactly_in_bf16(tmp_path):
    g = torch.Generator().manual_seed(1)
    ks = [torch.randn(1, 2, 37, 16, generator=g).bfloat16() for _ in range(3)]
    vs = [torch.randn(1, 2, 37, 16, generator=g).bfloat16() for _ in range(3)]
    store.save_dense(tmp_path / "d.bin", ks, vs)
    got_k, got_v = store.load_dense(tmp_path / "d.bin", torch.device("cpu"))
    assert all(torch.equal(a, b) and a.dtype == b.dtype for a, b in zip(ks + vs, got_k + got_v))


def test_file_is_one_flat_binary_with_a_json_header_and_no_pickle(tmp_path):
    store.save_dense(tmp_path / "d.bin", [torch.ones(2, 3)], [torch.zeros(2, 3)])
    raw = (tmp_path / "d.bin").read_bytes()
    assert raw[: len(store.MAGIC)] == store.MAGIC
    header_len = int.from_bytes(raw[len(store.MAGIC): len(store.MAGIC) + 8], "little")
    header = json.loads(raw[len(store.MAGIC) + 8: len(store.MAGIC) + 8 + header_len])
    assert all(t["offset"] % store.ALIGNMENT == 0 for t in header["tensors"])
    assert b"pickle" not in raw and not raw.startswith(b"PK")


def test_loading_reuses_a_caller_staging_buffer_and_copies_out_of_it(tmp_path):
    handles = _handles()
    store.save_handles(tmp_path / "h.bin", handles)
    staging = store.staging_buffer((tmp_path / "h.bin").stat().st_size, torch.device("cpu"))
    first = store.load_handles(tmp_path / "h.bin", torch.device("cpu"), staging)
    staging.zero_()
    _assert_same(store.bf16_factors(handles), first)


def test_a_staging_buffer_that_is_too_small_is_refused(tmp_path):
    store.save_handles(tmp_path / "h.bin", _handles())
    with pytest.raises(ValueError, match="staging"):
        store.load_handles(tmp_path / "h.bin", torch.device("cpu"), store.staging_buffer(64, torch.device("cpu")))


def test_a_truncated_file_is_refused(tmp_path):
    store.save_dense(tmp_path / "d.bin", [torch.ones(64)], [torch.ones(64)])
    raw = (tmp_path / "d.bin").read_bytes()
    (tmp_path / "t.bin").write_bytes(raw[:-8])
    with pytest.raises(ValueError, match="truncated"):
        store.load_dense(tmp_path / "t.bin", torch.device("cpu"))


def test_a_file_without_the_magic_is_refused(tmp_path):
    (tmp_path / "x.bin").write_bytes(b"PK\x03\x04" + bytes(64))
    with pytest.raises(ValueError, match="magic"):
        store.load_dense(tmp_path / "x.bin", torch.device("cpu"))


def test_empty_tensors_round_trip(tmp_path):
    store.save_dense(tmp_path / "d.bin", [torch.empty(0, 4)], [torch.empty(1, 0, dtype=torch.uint8)])
    k, v = store.load_dense(tmp_path / "d.bin", torch.device("cpu"))
    assert k[0].shape == (0, 4) and v[0].dtype == torch.uint8 and v[0].shape == (1, 0)
