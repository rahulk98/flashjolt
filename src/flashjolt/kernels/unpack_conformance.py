"""FlashJoLT Step 2 prep: a conformance oracle for `unpack` semantics,
written test-first against a hardware constraint.

Scope: this suite is exhaustive within each category's stated scope (e.g.
`byte_enum` truly covers all 256 byte values, `block_slice` truly covers all
`(start, end)` pairs over its fixed small `numel`), not exhaustive over
every possible `total_numel`/`start`/`end` combination (that space is
unbounded). The `multi_block`, `large_offset`, and `full_range_offset`
categories below are representative samples, at multiple bit widths, for
the block-boundary and large-index cases a real kernel must get right (see
their per-category descriptions below for the specific failure mechanisms
each one targets -- a kernel ignoring `program_id`, a kernel truncating
index arithmetic like `idx & 15`, and the asymmetric negative extremum -2
at bits=2 / -8 at bits=4 only ever being hit at `start == 0`).

Why this file exists now, before any Triton code: the eventual fused kernel
must unpack bit-packed residual codes bit-for-bit identically to
`flashjolt/residuals/_quant.py::unpack` (whole-array) and
`flashjolt/kernels/reference.py::unpack_block` (range-restricted, the
kernel's actual access pattern -- it will only ever decode the block of
tokens it is currently processing, never the full `(kv_heads, T, head_dim)`
payload). Pin the exact input/output truth table the kernel must reproduce,
as DATA (not just assertions), so that the moment a GPU is available,
validating the kernel is one function call (`run_conformance(triton_impl)`)
with zero new test authoring.

Ground truth is an INDEPENDENT reimplementation of the documented bit layout
(`_decode_byte` / `_encode_group` below), not a call into `_quant.pack`/
`unpack` -- a conformance oracle that only checks a function against itself
would be a tautology. The layout being pinned (see `_quant.py`'s `pack`/
`unpack` docstrings):

    pack:   vpb = 8 // bits values per byte, shifted to unsigned via
            `offset = 1 << (bits - 1)`, value `i` of a group occupies bits
            `[bits*i, bits*i+bits)` of the byte (value 0 = least significant).
    unpack: the exact inverse -- extract each `bits`-wide field, subtract
            `offset` to recover the signed code, truncate to `numel` (the
            mechanism that discards trailing pad elements).
    bits=8: no packing -- the byte IS the signed int8 code directly
            (two's-complement reinterpretation, no offset/mask).

Unified calling convention for the runner: every conformance vector is
expressed as a BLOCK request `(packed, bits, total_numel, start, end) ->
expected_codes[start:end]`. A whole-array `unpack(packed, bits, numel)` call
is just the special case `start=0, end=numel`, so `unpack_adapter()` below
lets the SAME vectors validate both `_quant.unpack` and
`reference.unpack_block` without duplicating a single vector.

Seven vector categories (`generate_conformance_vectors()`):
  - byte_enum:    ALL 256 byte values, for bits in {2, 4, 8} -- the literal
                  truth table a Triton kernel's per-lane decode must match.
  - padding:      every possible remainder of numel mod vpb, per bit width --
                  pins that trailing pad elements are discarded, not leaked.
  - block_slice:  every (start, end) pair over a fixed small numel, including
                  every intra-byte offset and the empty range start==end --
                  the case most likely to be wrong in a kernel doing
                  sub-byte-aligned block reads. Run once on a byte-aligned
                  numel and once on a numel with a nonzero remainder (the
                  realistic case: `reference.py`'s residual `numel` is
                  `n_kv * T * head_dim`, essentially never a multiple of vpb).
  - empty:        total_numel=0 (empty payload) at every valid bit width.
  - multi_block:  whole-array requests at lengths that straddle and exceed
                  the Triton kernel's BLOCK_SIZE=1024 program grid (1023,
                  1024, 1025, 2048, 2049, 5000 -- the last one spanning 5
                  program instances), per bit width. Every earlier category
                  tops out at numel=13, so a kernel whose per-lane output
                  position ignores `program_id` (writing every program's
                  lane 0 to output position 0, lane 1 to position 1, ...)
                  passed all of them; these vectors have a wrong element as
                  soon as a second program instance exists.
  - large_offset: block requests with an absolute start index far beyond the
                  <=13 ceiling every other category ever reaches (thousands),
                  including the literal repro `bits=8, packed=arange(17),
                  start=16, end=17 -> [16]`. Catches index-truncation bugs
                  (e.g. `idx = (start + out_pos) & 15`) that happen to agree
                  with the correct answer for every small absolute index.
  - full_range_offset: multibyte payload content cycled through the FULL
                  bit-field-representable signed range (e.g. -2..1 at
                  bits=2, -8..7 at bits=4 -- see `_decode_byte`'s docstring),
                  which is one wider on the negative side than
                  `_quant_range`'s symmetric clamp range that `padding`/
                  `block_slice` cycle through, crossed with every nonzero
                  slice start in the first two cycles. `byte_enum` covers the
                  negative extremum too, but only ever at start==0 (a single
                  packed byte); this category is what catches a decoder that
                  only corrupts that one code when `start != 0`. bits=8 has
                  no sub-byte alignment (every element is a standalone byte
                  regardless of `start`), so it is skipped here.

bits=0 (the "no residual term" sentinel in `ResidualPayload`/
`CompressionSpec`) is DELIBERATELY excluded from these vectors: `unpack`
itself has no bits=0 branch (division by `8 // bits` would raise
ZeroDivisionError), and production code never calls `unpack`/`unpack_block`
at bits=0 in the first place -- `reconstruct_dense`/`_reconstruct_block`
both gate on `residual.bits > 0` and skip decoding entirely (see
`reference.py`). `ResidualPayload.validate()` separately enforces that
`packed`/`scale` are empty whenever `bits == 0` (already covered by
`tests/test_flashjolt_reference.py::test_residual_payload_rejects_
nonempty_packed_at_bits_zero` and its sibling). This file's empty-payload
category instead covers `total_numel=0` at the three bit widths `unpack`
DOES support (2, 4, 8) -- the "nothing to decode" case that a real
(bits>0, but zero-length) block request would hit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

VALID_UNPACK_BITS = (2, 4, 8)


# --------------------------------------------------------- independent oracle
# Pure-Python reimplementation of the documented bit layout. Deliberately NOT
# calling `_quant.pack`/`unpack` -- see module docstring.


def _quant_range(bits: int) -> tuple[int, int]:
    qmax = (1 << (bits - 1)) - 1
    return -qmax, qmax


def _decode_byte(byte_val: int, bits: int) -> list[int]:
    """One packed byte -> its `8 // bits` signed codes, index 0 = least
    significant `bits` bits (matches `pack`'s `shifts = bits * i` layout).
    bits=8 is the direct two's-complement reinterpretation, one value.
    """
    if bits == 8:
        return [byte_val if byte_val < 128 else byte_val - 256]
    vpb = 8 // bits
    offset = 1 << (bits - 1)
    mask = (1 << bits) - 1
    return [((byte_val >> (bits * i)) & mask) - offset for i in range(vpb)]


def _encode_group(values: list[int], bits: int) -> int:
    """Inverse of `_decode_byte`: pack up to `vpb` signed codes into one byte.
    Fewer than `vpb` values (a partial trailing group) are padded with plain
    integer 0 in the shifted (post-offset) space -- matching `pack`'s
    `flat.new_zeros(pad)`, which pads BEFORE the offset has any further
    effect, i.e. the pad slot decodes back to `-offset`, not to 0.
    """
    if bits == 8:
        assert len(values) == 1
        v = values[0]
        return v if v >= 0 else v + 256
    vpb = 8 // bits
    offset = 1 << (bits - 1)
    mask = (1 << bits) - 1
    byte_val = 0
    for i in range(vpb):
        shifted = (values[i] + offset) if i < len(values) else 0
        byte_val |= (shifted & mask) << (bits * i)
    return byte_val


def _encode_codes(codes: list[int], bits: int) -> list[int]:
    """Encode a full flat `codes` sequence (any length, including one not a
    multiple of `vpb`) into packed bytes, matching `pack`'s zero-padding of
    the final partial group.
    """
    vpb = 8 // bits
    n_bytes = -(-len(codes) // vpb) if vpb > 1 else len(codes)  # ceil div
    out = []
    for g in range(n_bytes):
        group = codes[g * vpb : g * vpb + vpb]
        out.append(_encode_group(group, bits))
    return out


# --------------------------------------------------------------- vector types


@dataclass(frozen=True)
class ConformanceVector:
    """One pinned (input, expected-output) case. `packed`/`expected` are
    plain Python int lists (not tensors) so this module stays import-light
    and the vectors are trivially serializable/replayable against a future
    Triton implementation without any torch/device dependency at generation
    time.
    """

    id: str
    category: str
    bits: int
    packed: list[int]
    total_numel: int
    start: int
    end: int
    expected: list[int]

    def packed_tensor(self, device: torch.device | str = "cpu") -> torch.Tensor:
        return torch.tensor(self.packed, dtype=torch.uint8, device=device)


# -------------------------------------------------------- category: byte_enum


def _byte_enum_vectors() -> list[ConformanceVector]:
    """Every one of the 256 possible byte values, for every bits in
    VALID_UNPACK_BITS -- the exact per-byte truth table a Triton kernel's
    per-lane decode must reproduce bit-for-bit. Not sampled: all 256 cases,
    per bit width.
    """
    vectors = []
    for bits in VALID_UNPACK_BITS:
        vpb = 8 // bits
        for byte_val in range(256):
            expected = _decode_byte(byte_val, bits)
            vectors.append(
                ConformanceVector(
                    id=f"byte_enum/bits={bits}/byte={byte_val}",
                    category="byte_enum",
                    bits=bits,
                    packed=[byte_val],
                    total_numel=vpb,
                    start=0,
                    end=vpb,
                    expected=expected,
                )
            )
    return vectors


# --------------------------------------------------------- category: padding


def _padding_vectors() -> list[ConformanceVector]:
    """Every possible remainder of numel mod vpb, per bit width (bits=2 ->
    vpb=4 -> remainders 0,1,2,3; bits=4 -> vpb=2 -> remainders 0,1; bits=8 ->
    vpb=1 -> remainder 0 only, included for symmetry even though it is
    degenerate). Two full byte-groups plus the remainder, so the packed
    tensor spans more than one byte and the pad (if any) lands in a REAL
    trailing partial byte, not a single-byte edge case (that is covered by
    byte_enum instead).
    """
    vectors = []
    for bits in VALID_UNPACK_BITS:
        vpb = 8 // bits
        qmin, qmax = _quant_range(bits)
        span = qmax - qmin + 1
        for r in range(vpb):
            numel = 2 * vpb + r
            codes = [qmin + (i % span) for i in range(numel)]
            packed = _encode_codes(codes, bits)
            vectors.append(
                ConformanceVector(
                    id=f"padding/bits={bits}/numel={numel}/rem={r}",
                    category="padding",
                    bits=bits,
                    packed=packed,
                    total_numel=numel,
                    start=0,
                    end=numel,
                    expected=codes,
                )
            )
    return vectors


# ------------------------------------------------------ category: block_slice


def _block_slice_vectors_for(bits: int, numel: int, label: str) -> list[ConformanceVector]:
    """Exhaustively enumerate EVERY (start, end) pair with
    0 <= start <= end <= numel over a fixed packed payload -- covers every
    intra-byte start offset, every intra-byte end offset, byte-aligned
    boundaries, and the empty range (start == end) at every position, all in
    one sweep. Not sampled: O(numel^2) pairs, all of them.
    """
    qmin, qmax = _quant_range(bits)
    span = qmax - qmin + 1
    codes = [qmin + (i % span) for i in range(numel)]
    packed = _encode_codes(codes, bits)
    vectors = []
    for start in range(numel + 1):
        for end in range(start, numel + 1):
            vectors.append(
                ConformanceVector(
                    id=f"block_slice/{label}/bits={bits}/numel={numel}/[{start}:{end}]",
                    category="block_slice",
                    bits=bits,
                    packed=packed,
                    total_numel=numel,
                    start=start,
                    end=end,
                    expected=codes[start:end],
                )
            )
    return vectors


def _block_slice_vectors() -> list[ConformanceVector]:
    vectors = []
    # Byte-aligned total_numel (a clean multiple of vpb): isolates the
    # block-slicing concern from padding.
    for bits, numel in ((2, 12), (4, 10), (8, 8)):
        vectors += _block_slice_vectors_for(bits, numel, "aligned")
    # total_numel with a nonzero remainder mod vpb: the realistic case in
    # production, where `residual.numel = n_kv * T * head_dim` is essentially
    # never a multiple of vpb -- combines block-slicing with padding.
    # bits=8 has vpb=1, so no remainder is possible; skipped.
    for bits, numel in ((2, 13), (4, 11)):
        vectors += _block_slice_vectors_for(bits, numel, "padded")
    return vectors


# ----------------------------------------------------------- category: empty


def _empty_payload_vectors() -> list[ConformanceVector]:
    """total_numel=0 at every valid bit width -- nothing to decode, empty
    result. (bits=0 itself, the "no residual term" sentinel, is out of scope
    for `unpack`/`unpack_block` entirely -- see module docstring.)
    """
    return [
        ConformanceVector(
            id=f"empty/bits={bits}",
            category="empty",
            bits=bits,
            packed=[],
            total_numel=0,
            start=0,
            end=0,
            expected=[],
        )
        for bits in VALID_UNPACK_BITS
    ]


def _multi_block_vectors() -> list[ConformanceVector]:
    """Whole-array requests at lengths that straddle and exceed the Triton
    kernel's BLOCK_SIZE=1024 program grid: 1023 (just under one program),
    1024 (exactly one program), 1025 (one element into a second program),
    2048/2049 (two vs. two-plus-one programs), and 5000 (five program
    instances) -- per bit width. Every other category tops out at numel=13,
    so a kernel that computes its output position as the within-block
    `local_offset` and ignores `program_id` (every program writing to output
    positions `0..BLOCK_SIZE-1` instead of `pid*BLOCK_SIZE..`) passed all of
    them; these vectors have at least one element genuinely produced by a
    second (or later) program instance, so that bug shows up as a wrong
    value (or, worst case, an unwritten output slot at the tail) as soon as
    `numel > 1024`.
    """
    lengths = (1023, 1024, 1025, 2048, 2049, 5000)
    vectors = []
    for bits in VALID_UNPACK_BITS:
        qmin, qmax = _quant_range(bits)
        span = qmax - qmin + 1
        for numel in lengths:
            codes = [qmin + (i % span) for i in range(numel)]
            packed = _encode_codes(codes, bits)
            vectors.append(
                ConformanceVector(
                    id=f"multi_block/bits={bits}/numel={numel}",
                    category="multi_block",
                    bits=bits,
                    packed=packed,
                    total_numel=numel,
                    start=0,
                    end=numel,
                    expected=codes,
                )
            )
    return vectors


# ------------------------------------------------------- category: large_offset


def _large_offset_vectors() -> list[ConformanceVector]:
    """Block requests whose absolute `start` index is far beyond the <=13
    ceiling every other category ever reaches (thousands), per bit width,
    plus the literal repro from the external review: `bits=8,
    packed=arange(17), start=16, end=17 -> [16]`. A kernel that truncates its
    index arithmetic (e.g. `idx = (start + out_pos) & 15`) agrees with the
    correct answer for every absolute index <= 15 -- exactly the range every
    other category stays within -- and only diverges once `start` genuinely
    exceeds the truncation mask.
    """
    vectors = [
        ConformanceVector(
            id="large_offset/bits=8/literal_repro_start16",
            category="large_offset",
            bits=8,
            packed=list(range(17)),
            total_numel=17,
            start=16,
            end=17,
            expected=[16],
        )
    ]
    starts = (17, 1024, 4096)
    block_len = 5
    for bits in VALID_UNPACK_BITS:
        qmin, qmax = _quant_range(bits)
        span = qmax - qmin + 1
        for s in starts:
            total_numel = s + block_len + 3  # a little slack past `end`
            codes = [qmin + (i % span) for i in range(total_numel)]
            packed = _encode_codes(codes, bits)
            start, end = s, s + block_len
            vectors.append(
                ConformanceVector(
                    id=f"large_offset/bits={bits}/start={s}",
                    category="large_offset",
                    bits=bits,
                    packed=packed,
                    total_numel=total_numel,
                    start=start,
                    end=end,
                    expected=codes[start:end],
                )
            )
    return vectors


# --------------------------------------------------- category: full_range_offset


def _full_range_offset_vectors() -> list[ConformanceVector]:
    """Multibyte payload content cycled through the FULL bit-field-
    representable signed range -- e.g. -2..1 at bits=2, -8..7 at bits=4 (see
    `_decode_byte`'s docstring) -- which is one wider on the negative side
    than `_quant_range`'s symmetric clamp range (-1..1 at bits=2, -7..7 at
    bits=4) that `padding`/`block_slice` cycle through instead. Crossed with
    every nonzero slice start across the first two cycles, so the negative
    extremum (which `byte_enum` only ever exercises at `start == 0`, a
    single standalone packed byte) is decoded from every intra-byte
    position at least once. Catches a decoder that only corrupts that one
    code when `start != 0` (e.g. a hand-rolled special case for `start ==
    0` that the generic `idx = start + out_pos` derivation would not need).

    bits=8 is skipped: with vpb=1 there is no sub-byte alignment, so every
    element is a standalone byte regardless of `start` -- this category's
    concern does not apply.
    """
    vectors = []
    for bits in (2, 4):
        offset = 1 << (bits - 1)
        full_qmin = -offset
        full_span = 1 << bits  # full bit-field range, e.g. 4 at bits=2
        vpb = 8 // bits
        numel = full_span * 2 * vpb + 1  # >= two full cycles, byte-crossing
        codes = [full_qmin + (i % full_span) for i in range(numel)]
        packed = _encode_codes(codes, bits)
        for start in range(numel - 1):
            end = start + 1
            vectors.append(
                ConformanceVector(
                    id=f"full_range_offset/bits={bits}/numel={numel}/[{start}:{end}]",
                    category="full_range_offset",
                    bits=bits,
                    packed=packed,
                    total_numel=numel,
                    start=start,
                    end=end,
                    expected=codes[start:end],
                )
            )
    return vectors


def generate_conformance_vectors() -> list[ConformanceVector]:
    """All conformance vectors, across all categories. Returned as DATA (a
    list of `ConformanceVector`), not just wrapped in assertions, so the same
    set replays against any future implementation (e.g. a Triton kernel)
    without duplicating vector authoring.
    """
    return (
        _byte_enum_vectors()
        + _padding_vectors()
        + _block_slice_vectors()
        + _empty_payload_vectors()
        + _multi_block_vectors()
        + _large_offset_vectors()
        + _full_range_offset_vectors()
    )


# --------------------------------------------------------------------- runner


@dataclass(frozen=True)
class ConformanceFailure:
    vector_id: str
    category: str
    bits: int
    start: int
    end: int
    expected: list[int]
    got: list[int] | str  # str only when the impl raised


@dataclass(frozen=True)
class ConformanceReport:
    total: int
    failed: list[ConformanceFailure] = field(default_factory=list)

    @property
    def passed(self) -> int:
        return self.total - len(self.failed)

    @property
    def all_passed(self) -> bool:
        return not self.failed

    def summary(self) -> str:
        by_cat: dict[str, int] = {}
        for f in self.failed:
            by_cat[f.category] = by_cat.get(f.category, 0) + 1
        cat_str = ", ".join(f"{k}={v}" for k, v in sorted(by_cat.items())) or "none"
        return f"{self.passed}/{self.total} passed, failures by category: {cat_str}"


def _check_result_contract(
    got_t, v: ConformanceVector, want_device: torch.device
) -> str | None:
    """Validate `got_t`'s dtype/shape/device against what `impl` is
    contractually required to return for vector `v` -- `reference.
    unpack_block`'s exact contract: a 1-D `torch.int8` tensor of length
    `v.end - v.start`, on `want_device`. Returns a human-readable reason
    string on the first violation found, or `None` if the contract holds.

    This exists because the runner used to flatten+tolist() the result and
    compare Python ints only, which cannot distinguish a correct-VALUED
    tensor from one with the wrong dtype/shape/device -- e.g. a CPU int32
    tensor of shape `(n, 1)` reshapes and int()-casts to the same Python
    list a correct 1-D int8 CUDA tensor would, silently passing every
    vector despite violating the contract three different ways.
    """
    if not isinstance(got_t, torch.Tensor):
        return f"return type: expected torch.Tensor, got {type(got_t).__name__}"
    if got_t.dtype != torch.int8:
        return f"dtype: expected torch.int8, got {got_t.dtype}"
    if got_t.dim() != 1:
        return f"shape: expected a 1-D tensor, got shape {tuple(got_t.shape)}"
    expected_len = v.end - v.start
    if got_t.shape[0] != expected_len:
        return f"length: expected {expected_len} (end-start), got {got_t.shape[0]}"
    if got_t.device.type != want_device.type or (
        want_device.index is not None and got_t.device.index != want_device.index
    ):
        return f"device: expected {want_device}, got {got_t.device}"
    return None


def run_conformance(
    impl,
    vectors: list[ConformanceVector] | None = None,
    device: torch.device | str = "cpu",
) -> ConformanceReport:
    """Run every conformance vector against `impl` and return structured
    pass/fail detail.

    `impl` must accept `(packed: Tensor[uint8], bits: int, total_numel: int,
    start: int, end: int)` and return a Tensor of `end - start` signed int8
    codes -- exactly `reference.unpack_block`'s signature. Use
    `unpack_adapter()` to wrap a whole-array `unpack(packed, bits, numel)`
    callable (e.g. `_quant.unpack`) into this signature.

    Every returned tensor is checked against that contract (dtype ==
    torch.int8, 1-D, length == end-start, device == the requested `device`)
    before its values are compared; a violation is reported as an ordinary
    `ConformanceFailure` with a descriptive reason string, exactly like a
    value mismatch -- not raised as an exception. See
    `_check_result_contract`.

    This is the ONE function a future Triton kernel's conformance check
    calls: `run_conformance(triton_unpack_block)`.
    """
    if vectors is None:
        vectors = generate_conformance_vectors()
    want_device = torch.device(device)
    failed: list[ConformanceFailure] = []
    for v in vectors:
        packed_t = v.packed_tensor(device)
        try:
            got_t = impl(packed_t, v.bits, v.total_numel, v.start, v.end)
            reason = _check_result_contract(got_t, v, want_device)
            if reason is not None:
                failed.append(
                    ConformanceFailure(
                        v.id, v.category, v.bits, v.start, v.end, v.expected, reason
                    )
                )
                continue
            got = [int(x) for x in got_t.reshape(-1).tolist()]
        except Exception as e:  # noqa: BLE001 -- a raising impl is a reportable failure, not a crash
            failed.append(
                ConformanceFailure(
                    v.id, v.category, v.bits, v.start, v.end, v.expected,
                    f"raised {type(e).__name__}: {e}",
                )
            )
            continue
        if got != v.expected:
            failed.append(
                ConformanceFailure(v.id, v.category, v.bits, v.start, v.end, v.expected, got)
            )
    return ConformanceReport(total=len(vectors), failed=failed)


def unpack_adapter(unpack_fn):
    """Wrap a whole-array `unpack(packed, bits, numel) -> codes` callable
    (e.g. `_quant.unpack`) into the unified `(packed, bits, total_numel,
    start, end) -> codes[start:end]` signature `run_conformance` uses, so the
    SAME vectors validate both the whole-array unpacker and a range-
    restricted one (`reference.unpack_block`) without duplicating any vector.
    """

    def _call(packed: torch.Tensor, bits: int, total_numel: int, start: int, end: int) -> torch.Tensor:
        return unpack_fn(packed, bits, total_numel)[start:end]

    return _call
