"""Tests for `flashjolt/kernels/triton_unpack.py`: the Triton
bit-unpacking kernel, its CPU fallback, and the dispatch between them.

This machine has no CUDA and no Triton (`torch.cuda.is_available()` is
False, `import triton` raises `ModuleNotFoundError`), so the Triton kernel
itself CANNOT be run here -- see the module's docstring STATUS banner. What
runs and passes HERE:

  1. The module imports cleanly with no Triton installed (proves the
     `try/except ImportError` guard actually works, not just that it looks
     right).
  2. The dispatch function (`select_backend`) correctly reports "cpu" on
     this machine.
  3. The full exhaustive conformance suite (`unpack_conformance.py`)
     against the CPU fallback path, exercised through the SAME dispatch
     function (`unpack_block`) production code will call -- this is a real
     end-to-end conformance run, not a stub.

CUDA-gated tests below (`skipif(not torch.cuda.is_available())`) exercise
the Triton kernel itself and its parity with the CPU path; they SKIP here
by construction and light up automatically the moment this suite runs on a
CUDA host with Triton installed (see `triton_unpack.py`'s A100 runbook).

Run: .venv/bin/python -m pytest tests/test_triton_unpack.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

from flashjolt.kernels import reference
from flashjolt.kernels.unpack_conformance import run_conformance
from flashjolt.residuals._quant import pack


# --------------------------------------------------------- import / dispatch


def test_module_imports_cleanly_without_triton():
    """Import must not raise regardless of whether `triton` is installed --
    proves the module-scope `try/except ImportError` guard actually works
    (not just that the code looks right), and that `TRITON_AVAILABLE`
    reports the honest state of THIS environment. On this Mac dev machine
    (no CUDA, no Triton) that means False; on a host with Triton installed
    (e.g. orion, triton 3.1.0 ships with the CUDA torch wheel) it means
    True -- both are correct, so the assertion is gated on the real import
    outcome instead of hard-coding "this machine lacks Triton".
    """
    import flashjolt.kernels.triton_unpack as triton_unpack

    try:
        import triton  # noqa: F401
        expected = True
    except ImportError:
        expected = False
    assert triton_unpack.TRITON_AVAILABLE is expected


def test_select_backend_reports_cpu_on_this_machine():
    """The dispatcher must report "cpu" for a CPU tensor's device always
    (Triton cannot launch against CPU memory regardless of availability).
    For a "cuda" device string, the reported backend depends on whether
    THIS environment actually has both Triton and CUDA: this machine (no
    CUDA, no Triton) must report "cpu" even for a "cuda" device string,
    while a host with both (e.g. orion, triton 3.1.0) must report "triton" --
    gated on `TRITON_AVAILABLE` and `torch.cuda.is_available()` so the test
    is meaningful on both machines instead of asserting one machine's
    absence of Triton as if it were universal.
    """
    from flashjolt.kernels.triton_unpack import TRITON_AVAILABLE, select_backend

    assert select_backend("cpu") == "cpu"
    assert select_backend(torch.device("cpu")) == "cpu"

    if TRITON_AVAILABLE and torch.cuda.is_available():
        assert select_backend("cuda") == "triton"
    else:
        assert select_backend("cuda") == "cpu"


def test_unpack_block_dispatch_logs_backend(caplog):
    """The dispatch function must expose (via logging, per the task spec)
    which backend it used, not just silently pick one.
    """
    import logging

    from flashjolt.kernels.triton_unpack import unpack_block

    packed = torch.tensor([0x1B], dtype=torch.uint8)
    with caplog.at_level(logging.INFO, logger="flashjolt.kernels.triton_unpack"):
        out = unpack_block(packed, bits=4, total_numel=2, start=0, end=2)
    assert out.tolist() == [3, -7]
    assert any("backend=cpu" in rec.message for rec in caplog.records)


# --------------------------------------------------- CPU fallback conformance


def test_cpu_fallback_conforms_to_every_vector_via_dispatch():
    """The full exhaustive conformance oracle, run through the SAME
    dispatch function (`unpack_block`) production code calls -- proves the
    dispatcher's CPU fallback path (not just `reference.unpack_block` in
    isolation, already covered by `test_unpack_conformance.py`) is bit-exact.
    """
    from flashjolt.kernels.triton_unpack import unpack_block

    report = run_conformance(unpack_block)
    assert report.all_passed, (
        f"dispatch (cpu fallback) failed conformance: {report.summary()}\n"
        f"first failures: {report.failed[:10]}"
    )


def test_unpack_block_cpu_is_reference_unpack_block():
    """`unpack_block_cpu` must be the actual production `reference.unpack_block`
    function (re-exported, not reimplemented) -- if this ever drifted to a
    separate copy, the two could silently diverge.
    """
    from flashjolt.kernels.triton_unpack import unpack_block_cpu

    assert unpack_block_cpu is reference.unpack_block


# --------------------------------------------------------------- CUDA-gated
# These exercise the Triton kernel itself. They skip on this machine (no
# CUDA/Triton) and light up automatically on a host that has both -- see
# triton_unpack.py's A100 runbook for the exact command sequence.


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/Triton; no GPU on this machine")
def test_triton_unpack_block_conforms_to_every_vector():
    from flashjolt.kernels.triton_unpack import unpack_block_triton

    report = run_conformance(unpack_block_triton, device="cuda")
    assert report.all_passed, (
        f"unpack_block_triton failed conformance: {report.summary()}\n"
        f"first failures: {report.failed[:10]}"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/Triton; no GPU on this machine")
def test_select_backend_reports_triton_on_cuda():
    from flashjolt.kernels.triton_unpack import select_backend

    assert select_backend("cuda") == "triton"
    assert select_backend(torch.device("cuda")) == "triton"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/Triton; no GPU on this machine")
def test_triton_and_cpu_agree_on_real_payload_shapes():
    """Bit-exact parity between the Triton kernel and the CPU reference on
    realistic `ResidualPayload`-shaped data (not just the small synthetic
    conformance vectors): pack a random (n_kv, T, head_dim) residual tensor
    at each supported bit width, then compare `unpack_block_triton` (on
    CUDA) against `reference.unpack_block` (on CPU, same packed bytes) over
    several block ranges, including mid-byte start/end.
    """
    from flashjolt.kernels.triton_unpack import unpack_block_triton

    n_kv, T, head_dim = 3, 37, 16  # deliberately not a multiple of any vpb
    numel = n_kv * T * head_dim
    gen = torch.Generator().manual_seed(0)

    for bits in (2, 4, 8):
        qmax = (1 << (bits - 1)) - 1
        codes = torch.randint(-qmax, qmax + 1, (numel,), generator=gen, dtype=torch.int32).to(torch.int8)
        packed_cpu = pack(codes, bits)
        packed_cuda = packed_cpu.to("cuda")

        # A spread of ranges, deliberately including mid-byte start/end.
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
