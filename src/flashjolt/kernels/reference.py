"""FlashJoLT Step 1: pure-PyTorch reference implementations.

Two entry points, per the frozen contract in `layout.py`:

1. `reconstruct_dense()` -- a dense-tensor reconstruction reference (Tucker
   low-rank + JL residual). TEST ORACLE ONLY. Never call this from an
   attention path; it exists so tests have a ground truth to compare the
   memory-bounded path against.

2. `attention_on_factors()` -- computes attention output WITHOUT ever
   materializing a dense (kv_heads, T, head_dim) K or V tensor. Uses an
   online/streaming softmax over token blocks of the compressed prefill,
   followed by the dense decode tail, in the SAME softmax normalization
   (no post-hoc blending of two separately-computed attentions). Pre-RoPE
   compressed K gets RoPE applied per block via the reused production
   `apply_rope_to_k`; the dense tail is already post-RoPE and is never
   RoPE'd again.

`reconstruct_dense()` and the block primitive `_reconstruct_block()` used by
`attention_on_factors()` are DELIBERATELY structurally independent code
paths (full single-shot einsum + whole-array `unpack()` vs. per-kv-head
per-block slicing + `unpack_block()`), so that comparing them is a real
cross-check and not a self-consistency tautology.

Dtype policy: fp32 COMPUTE throughout (see `layout.py` module docstring).
`TuckerGroupFactors.core`/`.token_factor`/`.feature_factor` are bf16 STORAGE
(2026-07 bf16 batch); both reconstruction entry points below upcast them to
fp32 at the top of the function, before any matmul/einsum, so this module's
own arithmetic and its tight-tolerance-oracle status are unaffected --
everything downstream of the upcast is byte-for-byte the same fp32
computation as before the storage change. `ResidualPayload`/`AttentionInputs`
are untouched fp32 (only the Tucker factors moved to bf16 storage).
"""

from __future__ import annotations

import torch

from ..integration.pre_rope_capture import apply_rope_to_k
from ..residuals._quant import unpack
from .layout import (
    AttentionInputs,
    FactorizedKVGroup,
    HeadMap,
    ResidualPayload,
    TuckerGroupFactors,
)

# --------------------------------------------------------- unpack_block


def unpack_block(
    packed: torch.Tensor, bits: int, total_numel: int, start: int, end: int
) -> torch.Tensor:
    """Unpack only elements `[start, end)` of a bit-packed uint8 tensor,
    touching only the bytes that contain them, instead of the full
    `total_numel`-length codes tensor `unpack()` returns.

    Bit-exact identical to `unpack(packed, bits, total_numel)[start:end]`
    (see `tests/test_flashjolt_reference.py`'s dedicated parity test,
    including the case where `total_numel` is not a multiple of
    `8 // bits`). The only "extra" work versus the exact requested range is
    the sub-byte alignment slack -- at most `(8 // bits) - 1` elements at
    each end, O(1), not O(T) -- so a caller that only ever asks for
    block-sized ranges never touches T-sized memory.
    """
    if bits == 8:
        return packed[start:end].to(torch.int8)
    vpb = 8 // bits
    byte_start = start // vpb
    byte_end = -(-end // vpb)  # ceil div
    sub_packed = packed[byte_start:byte_end]
    sub_numel = min(total_numel, byte_end * vpb) - byte_start * vpb
    codes = unpack(sub_packed, bits, sub_numel)
    local_start = start - byte_start * vpb
    local_end = end - byte_start * vpb
    return codes[local_start:local_end]


# ----------------------------------------------------- dense reconstruction
# (entry point 1 -- TEST ORACLE ONLY)


def reconstruct_dense(
    tucker: TuckerGroupFactors,
    residual: ResidualPayload | None,
    slot: int,
) -> torch.Tensor:
    """Dense (kv_heads, T, head_dim) reconstruction: Tucker low-rank plus JL
    residual (if present), fp32. TEST ORACLE ONLY -- never call this from
    `attention_on_factors` or any future kernel; use `_reconstruct_block`.

    For K this returns the PRE-RoPE tensor (matching the storage
    convention); apply `apply_rope_to_k` (or `reconstruct_dense_k_post_rope`
    below) to get the post-RoPE K actually used in attention. V needs no
    RoPE.
    """
    # Compute-entry upcast: `tucker.core`/`.token_factor`/`.feature_factor`
    # are bf16 storage (see module docstring); einsum requires matching
    # dtypes across operands, so upcast to fp32 here before any arithmetic.
    core_slot = tucker.core[slot].to(torch.float32)  # (kv_heads, token_rank, feature_rank)
    token_factor32 = tucker.token_factor.to(torch.float32)
    feature_factor32 = tucker.feature_factor.to(torch.float32)
    low = torch.einsum(
        "tr,hrf,df->htd", token_factor32, core_slot, feature_factor32
    )
    if residual is not None and residual.bits > 0:
        n_kv, T, head_dim = residual.orig_shape
        codes = (
            unpack(residual.packed, residual.bits, residual.numel)
            .to(torch.float32)
            .reshape(n_kv, T, head_dim)
        )
        scale = residual.scale.unsqueeze(-1)  # (n_kv, T, 1)
        rotated = codes * scale
        res = rotated @ residual.rotation  # (n_kv, T, head_dim) -- matches JLRotatedResidual.decode
        low = low + res
    return low


def reconstruct_dense_k_post_rope(
    tucker_k: TuckerGroupFactors,
    residual_k: ResidualPayload | None,
    slot: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """`reconstruct_dense` for K, with RoPE re-applied via the SAME
    production `apply_rope_to_k` used everywhere else in this module --
    reused, not reimplemented, so RoPE parity holds by construction.
    """
    k_pre = reconstruct_dense(tucker_k, residual_k, slot)  # (n_kv, T, head_dim)
    k_post = apply_rope_to_k(
        k_pre.unsqueeze(0), cos.unsqueeze(0), sin.unsqueeze(0), unsqueeze_dim=1
    )
    return k_post.squeeze(0)


# ------------------------------------------------- memory-bounded primitive
# (the ONLY reconstruction call `attention_on_factors` makes)


def _reconstruct_block(
    tucker: TuckerGroupFactors,
    residual: ResidualPayload | None,
    slot: int,
    kv_head: int,
    t_start: int,
    t_end: int,
) -> torch.Tensor:
    """Reconstruct Tucker low-rank + residual for ONE kv head, tokens
    `[t_start, t_end)`. Returns `(t_end - t_start, head_dim)` fp32.

    This is the sole reconstruction choke point `attention_on_factors` uses;
    nothing here scales with `T` -- the largest tensor produced is bounded
    by `(t_end - t_start, head_dim)` (see the instrumentation test in
    `tests/test_flashjolt_reference.py` that monkeypatches this function).
    """
    # Compute-entry upcast (see module docstring): tucker.core/.token_factor/
    # .feature_factor are bf16 storage; matmul requires matching dtypes.
    core_slot_head = tucker.core[slot, kv_head].to(torch.float32)  # (token_rank, feature_rank)
    U_T_blk = tucker.token_factor[t_start:t_end].to(torch.float32)  # (blk, token_rank)
    feature_factor32 = tucker.feature_factor.to(torch.float32)
    low = U_T_blk @ core_slot_head @ feature_factor32.T  # (blk, head_dim)
    if residual is not None and residual.bits > 0:
        n_kv, T, head_dim = residual.orig_shape
        block_len = t_end - t_start
        elem_start = kv_head * T * head_dim + t_start * head_dim
        elem_end = kv_head * T * head_dim + t_end * head_dim
        codes = unpack_block(
            residual.packed, residual.bits, residual.numel, elem_start, elem_end
        )
        codes = codes.to(torch.float32).reshape(block_len, head_dim)
        scale = residual.scale[kv_head, t_start:t_end].unsqueeze(-1)  # (blk, 1)
        rotated = codes * scale
        res = rotated @ residual.rotation  # (blk, head_dim)
        low = low + res
    return low


def _assert_softmax_denominator_invariants(l: torch.Tensor, acc: torch.Tensor) -> None:
    """Invariant check for the online-softmax running denominator `l` and
    accumulator `acc`, run immediately before the final `acc / l` division in
    `attention_on_factors`. For valid finite inputs there is no legitimate
    state where `l == 0` (no softmax mass accumulated) and `acc != 0` for the
    same row -- both accumulate the identical non-negative exponential
    weights (see the online-softmax update in `attention_on_factors._step`),
    so this is a correctness ORACLE, not just documentation: tripping it
    means `l`/`acc` disagree in a way that should be structurally
    unreachable through the real recurrence, which is worth failing loudly on
    rather than silently sanitizing away (Codex xhigh review, 2026-07-19; see
    `tests/test_flashjolt_reference.py`'s dedicated invariant test, which
    trips this directly since the real recurrence can never reach it).
    """
    assert torch.all(torch.isfinite(l)), (
        "online-softmax denominator l contains NaN/inf -- this should be "
        "structurally unreachable (l is a sum of exp(...) terms, which are "
        "always finite for finite scores)"
    )
    assert torch.all(l >= 0), (
        "online-softmax denominator l is negative -- l is a running sum of "
        "exp(...) terms and must be non-negative"
    )
    assert not torch.any((l == 0) & torch.any(acc != 0, dim=-1)), (
        "online-softmax invariant violated: l == 0 (no mass accumulated) but "
        "acc != 0 for the same row -- l and acc share the same non-negative "
        "exponential weights, so this state should be unreachable"
    )


def _rope_block(
    k_blk: torch.Tensor, cos_blk: torch.Tensor, sin_blk: torch.Tensor
) -> torch.Tensor:
    """Apply RoPE to a `(block_len, head_dim)` pre-RoPE K slice via the
    production `apply_rope_to_k`, reshaping to/from its `(B, n_kv, T,
    head_dim)` contract. Reused rather than reimplemented (see module
    docstring) so the RoPE parity requirement holds by construction.
    """
    k_b = k_blk.unsqueeze(0).unsqueeze(0)  # (1, 1, blk, head_dim)
    cos_b = cos_blk.unsqueeze(0)
    sin_b = sin_blk.unsqueeze(0)
    return apply_rope_to_k(k_b, cos_b, sin_b, unsqueeze_dim=1).squeeze(0).squeeze(0)


# ------------------------------------------------------- attention on factors
# (entry point 2)


def attention_on_factors(
    group: FactorizedKVGroup,
    layer_idx: int,
    attn: AttentionInputs,
    *,
    block_size: int = 128,
) -> torch.Tensor:
    """Attention output `(num_query_heads, T_q, head_dim)` computed without
    ever materializing dense K or V. Compressed prefill tokens are streamed
    block-by-block (Tucker reconstruct + RoPE re-apply happen per block);
    the dense decode tail (already post-RoPE) is folded into the SAME
    online-softmax running statistics -- not computed separately and
    blended afterward.

    `group.residual_k[layer_idx]` / `residual_v[layer_idx]` being `None`
    (bits=0, no residual term allocated) is handled by skipping the residual
    add entirely inside `_reconstruct_block`.
    """
    group.validate()
    g_idx, slot = group.layout.layer_to_slot()[layer_idx]
    assert g_idx == 0, (
        "unreachable: FactorizedKVGroup.validate() enforces exactly one layout group, "
        "so layer_to_slot() can never return a non-zero group index here"
    )
    residual_k = group.residual_k.get(layer_idx)
    residual_v = group.residual_v.get(layer_idx)
    head_map: HeadMap = group.head_map
    attn.validate(head_map.num_query_heads, head_map.num_kv_heads, group.tucker_k.head_dim, group.tucker_k.seq_len)

    T = group.tucker_k.seq_len
    head_dim = group.tucker_k.head_dim
    T_q = attn.query.shape[1]
    device = attn.query.device
    n_q = head_map.num_query_heads

    out = torch.empty(n_q, T_q, head_dim, dtype=torch.float32, device=device)

    for kv_head in range(head_map.num_kv_heads):
        q_heads = head_map.query_heads_for_kv(kv_head)
        Q = attn.query[q_heads]  # (n_rep, T_q, head_dim)
        n_rep = Q.shape[0]

        m = torch.full((n_rep, T_q), float("-inf"), dtype=torch.float32, device=device)
        l = torch.zeros((n_rep, T_q), dtype=torch.float32, device=device)
        acc = torch.zeros((n_rep, T_q, head_dim), dtype=torch.float32, device=device)

        def _step(K_blk: torch.Tensor, V_blk: torch.Tensor, key_positions: torch.Tensor) -> None:
            nonlocal m, l, acc
            scores = torch.einsum("rtd,sd->rts", Q, K_blk) * attn.scale  # (n_rep, T_q, blk)
            if attn.causal:
                allowed = attn.query_positions.unsqueeze(-1) >= key_positions.unsqueeze(0)  # (T_q, blk)
                scores = scores.masked_fill(~allowed.unsqueeze(0), float("-inf"))
            if attn.attn_mask is not None:
                # Two documented shapes (see AttentionInputs.attn_mask): 2D
                # (T_q, T_total) shared across all query heads, or 3D
                # (num_query_heads, T_q, T_total) per query head. The 3D case
                # must be sliced down to THIS kv head's query-head group
                # (`q_heads`) before adding -- adding the full per-head mask
                # would broadcast every other kv head's query rows into this
                # kv head's scores (or, for a mismatched head count, fail the
                # later einsum outright).
                if attn.attn_mask.dim() == 2:
                    mask_slice = attn.attn_mask[:, key_positions].unsqueeze(0)  # (1, T_q, blk)
                else:
                    mask_slice = attn.attn_mask[q_heads][..., key_positions]  # (n_rep, T_q, blk)
                scores = scores + mask_slice
            block_max = scores.amax(dim=-1)  # (n_rep, T_q), may be -inf if fully masked
            new_max = torch.maximum(m, block_max)
            # Guard the -inf - (-inf) = NaN case for the LOCAL exponent
            # computation only: substitute 0 wherever nothing valid has been
            # seen yet (both m and block_max are -inf there). This substitute
            # must NEVER be written back into `m` (see below) -- when both
            # are -inf, `correction` and `p` come out as exactly 0 with this
            # substitution (exp(-inf - 0) == 0), which is already the correct
            # "no mass yet" contribution, so the substitution is needed only
            # to dodge the NaN, not to change any real running state.
            new_max_safe = torch.where(torch.isinf(new_max), torch.zeros_like(new_max), new_max)
            correction = torch.exp(m - new_max_safe)
            p = torch.exp(scores - new_max_safe.unsqueeze(-1))
            l = l * correction + p.sum(dim=-1)
            acc = acc * correction.unsqueeze(-1) + torch.einsum("rts,sd->rtd", p, V_blk)
            # Store the TRUE running max (possibly -inf), not the 0-substituted
            # safe value. Storing the substitute here was the bug: it made a
            # fully-masked block permanently overwrite "nothing seen yet"
            # (-inf) with 0, so a LATER valid block with very negative logits
            # would then be normalized against 0 instead of its own true max
            # and underflow its whole contribution to exactly zero (see
            # tests/test_flashjolt_reference.py's masked-first-block repro).
            m = new_max

        for t0 in range(0, T, block_size):
            t1 = min(t0 + block_size, T)
            k_blk_pre = _reconstruct_block(group.tucker_k, residual_k, slot, kv_head, t0, t1)
            k_blk = _rope_block(k_blk_pre, attn.cos[t0:t1], attn.sin[t0:t1])
            v_blk = _reconstruct_block(group.tucker_v, residual_v, slot, kv_head, t0, t1)
            key_positions = torch.arange(t0, t1, device=device)
            _step(k_blk, v_blk, key_positions)

        # A tail with T_tail == 0 (shape (n_kv, 0, head_dim)) is syntactically
        # permitted by AttentionInputs.validate() -- it is not None, so the
        # dim/dtype/shape checks there apply regardless of length -- but it
        # carries no keys to attend over, so it is treated as EXACTLY
        # equivalent to tail_k=None here: skip the tail step entirely.
        # Without this guard, `_step` ran `scores.amax(dim=-1)` (above) over
        # an empty last dimension and crashed (`IndexError: amax(): Expected
        # reduction dim -1 to have non-zero size` -- Codex xhigh review,
        # 2026-07-19). Rejecting zero-length tails in validate() instead was
        # considered, but a caller building a decode-step tail incrementally
        # (T_tail starts at 0 before the first generated token) would then
        # need a special case to substitute None for a natural zero-length
        # slice; treating the two as equivalent here removes that footgun.
        if attn.tail_k is not None and attn.tail_k.shape[1] > 0:
            T_tail = attn.tail_k.shape[1]
            tail_k_h = attn.tail_k[kv_head]  # (T_tail, head_dim), already post-RoPE
            tail_v_h = attn.tail_v[kv_head]
            key_positions = torch.arange(T, T + T_tail, device=device)
            _step(tail_k_h, tail_v_h, key_positions)

        # A row masked for its ENTIRE length (every compressed block AND the
        # dense tail, if any) never accumulates any mass: `l` and `acc` stay
        # exactly 0. Convention (documented here since nothing upstream
        # specifies it): such a row returns all-zeros, not NaN. Substituting
        # 1 for l only where l == 0 is enough to realize that convention --
        # acc is already exactly 0 there, so acc / 1 == 0, with no separate
        # masking of the output needed.
        #
        # The invariant check below must run BEFORE the substitution: an
        # earlier version substituted with `torch.where(l > 0, l, ones)`,
        # which covers l == 0 exactly as documented but ALSO silently
        # substitutes for any NEGATIVE or NaN `l` -- both should be
        # structurally unreachable (see
        # `_assert_softmax_denominator_invariants`'s docstring), but silently
        # sanitizing them would hide a real recurrence bug instead of raising
        # (Codex xhigh review, 2026-07-19).
        _assert_softmax_denominator_invariants(l, acc)
        l_safe = torch.where(l == 0, torch.ones_like(l), l)
        out[q_heads] = acc / l_safe.unsqueeze(-1)

    return out
