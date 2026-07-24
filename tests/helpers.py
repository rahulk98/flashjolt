"""Small pure-function test helpers shared across the flashjolt test suite.

Ported from the thesis repo's `experiments/comparison/metrics.py`
(`capture_prefill_kv`) and `experiments/flashjolt/validate_model.py`
(tolerance-derivation helpers), trimmed to exactly what the ported tests use
-- no experiment-only knobs (baseline registries, quantization, byte
accounting/scoring), since `flashjolt` itself has no dependency on
`experiments`/`baselines`.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch

from flashjolt.integration.pre_rope_capture import PreRoPECapture

# ------------------------------------------------------- real-KV capture


def capture_prefill_kv(
    model,
    input_ids: torch.LongTensor,
    capture_q: bool = False,
) -> tuple[
    dict[int, torch.Tensor],
    dict[int, torch.Tensor],
    torch.Tensor,
    torch.Tensor,
    dict[int, torch.Tensor] | None,
]:
    """Run one prefill forward with `PreRoPECapture` and return per-layer
    pre-RoPE K, V (squeezed to (n_kv, T, d_h), float32) plus prefill cos/sin.

    If `capture_q` is True, also returns per-layer pre-RoPE Q
    (n_q, T, d_h); otherwise the last tuple element is None.

    The hooks are attached and detached within this call; the model is
    left in its original state. Ported verbatim (module path only) from
    `experiments/comparison/metrics.py::capture_prefill_kv`.
    """
    device = next(model.parameters()).device
    input_ids = input_ids.to(device)

    capture = PreRoPECapture(model)
    capture.attach()

    k_per_layer: dict[int, torch.Tensor] = {}
    v_per_layer: dict[int, torch.Tensor] = {}
    q_per_layer: dict[int, torch.Tensor] = {}

    n_kv = capture.num_kv_heads
    d_h = capture.head_dim
    n_q = model.config.num_attention_heads
    v_hooks: list = []
    q_hooks: list = []

    def make_v_hook(layer_idx: int):
        def hook_fn(_module, _inputs, output: torch.Tensor):
            bsz, seq_len, _ = output.shape
            t = output.view(bsz, seq_len, n_kv, d_h).transpose(1, 2).detach()
            v_per_layer[layer_idx] = t

        return hook_fn

    def make_q_hook(layer_idx: int):
        def hook_fn(_module, _inputs, output: torch.Tensor):
            bsz, seq_len, _ = output.shape
            t = output.view(bsz, seq_len, n_q, d_h).transpose(1, 2).detach()
            q_per_layer[layer_idx] = t

        return hook_fn

    for i, attn in enumerate(capture.attn_layers):
        v_hooks.append(attn.v_proj.register_forward_hook(make_v_hook(i)))
        if capture_q:
            q_hooks.append(attn.q_proj.register_forward_hook(make_q_hook(i)))

    try:
        with torch.no_grad():
            model(input_ids=input_ids, use_cache=False)
        cos, sin = capture.get_cos_sin()
        for i in range(len(capture.attn_layers)):
            k_per_layer[i] = capture.pop_pre_rope_k(i)
    finally:
        for h in v_hooks + q_hooks:
            h.remove()
        capture.detach()

    k32 = {i: k.squeeze(0).to(torch.float32) for i, k in k_per_layer.items()}
    v32 = {i: v.squeeze(0).to(torch.float32) for i, v in v_per_layer.items()}
    q32 = (
        {i: q.squeeze(0).to(torch.float32) for i, q in q_per_layer.items()}
        if capture_q
        else None
    )
    return k32, v32, cos.detach(), sin.detach(), q32


# ------------------------------------------------------- tolerance helpers
# Ported from `experiments/flashjolt/validate_model.py`, trimmed to the
# pure functions (+ their constants) that `tests/test_flashjolt_attention.py`'s
# real-model test needs. No CLI/report/model-loading code copied.

ATTN_SAFETY_FACTOR = 5.0
ATTN_MIN_TOL = 1e-6
LOGIT_SAFETY_FACTOR = 5.0
LOGIT_MIN_TOL = 1e-3

# Harness self-consistency check, not a compression-quality assertion: the
# FIRST generated token comes entirely from the prefill forward, before
# `CompressedKVCache` has compressed anything -- so step 0 should match the
# dense baseline almost exactly regardless of ratio. A large step-0 diff
# means the comparison harness itself is wired wrong, not that compression
# is bad.
STEP0_SANITY_TOL = 1e-2


def max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    """Elementwise max abs diff, robust to matching +-inf sentinels.

    Positions where `a` and `b` are EXACTLY equal (this covers matching-sign
    infinities, not just finite ties) contribute zero diff; every other
    position -- including a real finite-vs-infinite mismatch, which is a
    genuine divergence -- is compared normally.
    """
    a = a.to(torch.float32)
    b = b.to(torch.float32)
    diff = (a - b).abs()
    diff = torch.where(a == b, torch.zeros_like(diff), diff)
    return float(diff.max())


def derive_tolerance(floor: float, safety_factor: float, min_tol: float) -> float:
    if not math.isfinite(floor) or floor < 0:
        raise ValueError(f"derive_tolerance: floor must be finite and >= 0, got {floor}")
    if safety_factor <= 0:
        raise ValueError(f"derive_tolerance: safety_factor must be > 0, got {safety_factor}")
    return max(floor * safety_factor, min_tol)


def exact_sequence_match(seq_a: Sequence[int], seq_b: Sequence[int]) -> dict:
    """Pass/fail exact-token-match for greedy generation -- NEVER a
    similarity score."""
    match = list(seq_a) == list(seq_b)
    first_divergence_idx = None
    if not match:
        for i, (x, y) in enumerate(zip(seq_a, seq_b)):
            if x != y:
                first_divergence_idx = i
                break
        else:
            first_divergence_idx = min(len(seq_a), len(seq_b))
    return {
        "match": match,
        "len_a": len(seq_a),
        "len_b": len(seq_b),
        "first_divergence_idx": first_divergence_idx,
    }


def _measure_bf16_fp32_floor(
    model_bf16, model_fp32, tokenizer, prompt: str, probe_layer_idx: int
) -> tuple[float, float]:
    """Compare fp32 vs bf16 dense: an auxiliary fp32 forward of the SAME
    weights, on the SAME prompt, diffed against the REAL bf16 forward -- no
    compression anywhere. Returns (floor_attn, floor_logits). `floor_attn` is
    measured on the probe layer's `self_attn` module OUTPUT (post `o_proj`).
    """
    device_fp32 = next(model_fp32.parameters()).device
    device_bf16 = next(model_bf16.parameters()).device
    ids_fp32 = tokenizer(prompt, return_tensors="pt").input_ids.to(device_fp32)
    ids_bf16 = ids_fp32.to(device_bf16)

    captured: dict[str, torch.Tensor] = {}

    def _make_hook(key: str):
        def hook(_module, _inputs, output):
            out = output[0] if isinstance(output, tuple) else output
            captured[key] = out.detach()

        return hook

    h1 = model_fp32.model.layers[probe_layer_idx].self_attn.register_forward_hook(
        _make_hook("fp32")
    )
    h2 = model_bf16.model.layers[probe_layer_idx].self_attn.register_forward_hook(
        _make_hook("bf16")
    )
    try:
        with torch.no_grad():
            out_fp32 = model_fp32(ids_fp32, use_cache=False)
            out_bf16 = model_bf16(ids_bf16, use_cache=False)
    finally:
        h1.remove()
        h2.remove()

    floor_attn = max_abs_diff(captured["fp32"], captured["bf16"].to(captured["fp32"].device))
    floor_logits = max_abs_diff(
        out_fp32.logits[0, -1], out_bf16.logits[0, -1].to(out_fp32.logits.device)
    )
    return floor_attn, floor_logits
