from __future__ import annotations

from typing import Sequence

import torch

from flashjolt.integration.pre_rope_capture import PreRoPECapture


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


LOGIT_TOL = 1.0

STEP0_SANITY_TOL = 1e-2


def max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.to(torch.float32)
    b = b.to(torch.float32)
    diff = (a - b).abs()
    diff = torch.where(a == b, torch.zeros_like(diff), diff)
    return float(diff.max())


def exact_sequence_match(seq_a: Sequence[int], seq_b: Sequence[int]) -> dict:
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


def make_rope(T: int, d: int) -> tuple[torch.Tensor, torch.Tensor]:
    pos = torch.arange(T, dtype=torch.float32)
    inv = 1.0 / (10000 ** (torch.arange(0, d, 2, dtype=torch.float32) / d))
    emb = torch.cat([torch.outer(pos, inv)] * 2, dim=-1)
    return emb.cos(), emb.sin()


def make_residual(bits: int, n_kv: int, T: int, d: int, g: torch.Generator, seed: int):
    from flashjolt.kernels.layout import canonicalize_residual_payload
    from flashjolt.residuals.jl_rotated import JLRotatedResidual

    if bits == 0:
        return None
    enc = JLRotatedResidual(bits=bits, seed=seed)
    p = enc.encode(torch.randn(n_kv, T, d, generator=g) * 0.3).payload
    return canonicalize_residual_payload(
        packed=p.packed, scale=p.scale, bits=p.bits, numel=p.numel,
        rotation=enc._rotation(d, p.packed.device, torch.float32), orig_shape=(n_kv, T, d),
    )


def make_tucker(slots: int, n_kv: int, T: int, d: int, r: int, f: int, g: torch.Generator):
    from flashjolt.kernels.layout import TuckerGroupFactors

    return TuckerGroupFactors(
        core=torch.randn(slots, n_kv, r, f, generator=g) / r ** 0.5,
        token_factor=torch.randn(T, r, generator=g),
        feature_factor=torch.randn(d, f, generator=g) / f ** 0.5,
    )
