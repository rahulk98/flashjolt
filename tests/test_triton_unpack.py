from __future__ import annotations

import sys
from pathlib import Path

import torch

from flashjolt.kernels import reference
from flashjolt.kernels.unpack_conformance import run_conformance
from flashjolt.residuals._quant import pack

from conftest import requires_cuda


def test_module_imports_cleanly_without_triton():
    import flashjolt.kernels.triton_unpack as triton_unpack

    try:
        import triton
        expected = True
    except ImportError:
        expected = False
    assert triton_unpack.TRITON_AVAILABLE is expected


def test_select_backend_reports_cpu_on_this_machine():
    from flashjolt.kernels.triton_unpack import TRITON_AVAILABLE, select_backend

    assert select_backend("cpu") == "cpu"
    assert select_backend(torch.device("cpu")) == "cpu"

    if TRITON_AVAILABLE and torch.cuda.is_available():
        assert select_backend("cuda") == "triton"
    else:
        assert select_backend("cuda") == "cpu"


def test_unpack_block_dispatch_logs_backend(caplog):
    import logging

    from flashjolt.kernels.triton_unpack import unpack_block

    packed = torch.tensor([0x1B], dtype=torch.uint8)
    with caplog.at_level(logging.INFO, logger="flashjolt.kernels.triton_unpack"):
        out = unpack_block(packed, bits=4, total_numel=2, start=0, end=2)
    assert out.tolist() == [3, -7]
    assert any("backend=cpu" in rec.message for rec in caplog.records)


def test_cpu_fallback_conforms_to_every_vector_via_dispatch():
    from flashjolt.kernels.triton_unpack import unpack_block

    report = run_conformance(unpack_block)
    assert report.all_passed, (
        f"dispatch (cpu fallback) failed conformance: {report.summary()}\n"
        f"first failures: {report.failed[:10]}"
    )


def test_unpack_block_cpu_is_reference_unpack_block():
    from flashjolt.kernels.triton_unpack import unpack_block_cpu

    assert unpack_block_cpu is reference.unpack_block


@requires_cuda
def test_triton_unpack_block_conforms_to_every_vector():
    from flashjolt.kernels.triton_unpack import unpack_block_triton

    report = run_conformance(unpack_block_triton, device="cuda")
    assert report.all_passed, (
        f"unpack_block_triton failed conformance: {report.summary()}\n"
        f"first failures: {report.failed[:10]}"
    )


@requires_cuda
def test_select_backend_reports_triton_on_cuda():
    from flashjolt.kernels.triton_unpack import select_backend

    assert select_backend("cuda") == "triton"
    assert select_backend(torch.device("cuda")) == "triton"


@requires_cuda
def test_triton_and_cpu_agree_on_real_payload_shapes():
    from flashjolt.kernels.triton_unpack import unpack_block_triton

    n_kv, T, head_dim = 3, 37, 16
    numel = n_kv * T * head_dim
    gen = torch.Generator().manual_seed(0)

    for bits in (2, 4, 8):
        qmax = (1 << (bits - 1)) - 1
        codes = torch.randint(-qmax, qmax + 1, (numel,), generator=gen, dtype=torch.int32).to(torch.int8)
        packed_cpu = pack(codes, bits)
        packed_cuda = packed_cpu.to("cuda")

        ranges = [
            (0, numel),
            (0, 1),
            (numel - 1, numel),
            (1, numel - 1),
            (numel // 3, 2 * numel // 3),
            (numel // 2 + 1, numel // 2 + 5),
        ]
        for start, end in ranges:
            expected = reference.unpack_block(packed_cpu, bits, numel, start, end)
            got = unpack_block_triton(packed_cuda, bits, numel, start, end).cpu()
            assert torch.equal(got, expected), (
                f"bits={bits} start={start} end={end}: triton={got.tolist()} "
                f"!= cpu={expected.tolist()}"
            )
