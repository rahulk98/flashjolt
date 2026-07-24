"""Pre-RoPE K and (cos, sin) capture for live model generation.

Reuses the patterns from `kv_extraction/hooks.py:KVExtractor` but scoped to
the lifetime of a `CompressedKVCache`. Two pieces:

  1. forward_hook on each `self_attn.k_proj` to capture pre-RoPE K
     (shape: (B, n_kv, T, d_h) after reshape) per layer per forward.
  2. monkey-patch on `apply_rotary_pos_emb` in the model's modeling module
     to capture (cos, sin) per forward — needed to re-apply RoPE to
     reconstructed pre-RoPE K at decode time.

Both are installed at `attach()` and removed at `detach()`. Safe to call
detach() multiple times. The patch tracks the original function so the
module is restored on detach.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from transformers import PreTrainedModel


def _get_attention_layers(model) -> list:
    return [layer.self_attn for layer in model.model.layers]


class PreRoPECapture:
    """Captures per-forward pre-RoPE K and cos/sin tensors.

    The buffers are overwritten on every forward (including 1-token decode
    steps) — consumers must `pop_*` what they need before the next forward.
    """

    def __init__(self, model: "PreTrainedModel"):
        self.model = model
        self.attn_layers = _get_attention_layers(model)
        # MHA models (e.g. LLaMA-2) may not define num_key_value_heads at all;
        # fall back to num_attention_heads (every KV head is its own group).
        self.num_kv_heads = int(getattr(model.config, "num_key_value_heads", None)
                                or model.config.num_attention_heads)
        head_dim = getattr(model.config, "head_dim", None)
        if head_dim is None:
            head_dim = model.config.hidden_size // model.config.num_attention_heads
        self.head_dim = head_dim

        self._k_pre_rope: dict[int, torch.Tensor] = {}
        self._cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None
        self._hooks: list = []
        self._rope_patch: tuple | None = None

    def _make_proj_hook(self, layer_idx: int):
        def hook_fn(_module, _inputs, output: torch.Tensor):
            bsz, seq_len, _ = output.shape
            t = output.view(bsz, seq_len, self.num_kv_heads, self.head_dim)
            self._k_pre_rope[layer_idx] = t.transpose(1, 2).detach()
        return hook_fn

    def _install_rope_patch(self) -> None:
        module_name = type(self.model).__module__
        try:
            mod = importlib.import_module(module_name)
            original = getattr(mod, "apply_rotary_pos_emb")
        except (ImportError, AttributeError):
            self._rope_patch = None
            return

        def wrapped(q, k, cos, sin, *args, **kwargs):
            # cos/sin are identical across layers in a forward; capture once.
            if self._cos_sin is None:
                self._cos_sin = (cos.detach(), sin.detach())
            return original(q, k, cos, sin, *args, **kwargs)

        mod.apply_rotary_pos_emb = wrapped
        self._rope_patch = (mod, original)

    def attach(self) -> None:
        if self._hooks or self._rope_patch is not None:
            return  # idempotent
        for i, attn in enumerate(self.attn_layers):
            self._hooks.append(
                attn.k_proj.register_forward_hook(self._make_proj_hook(i))
            )
        self._install_rope_patch()

    def detach(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        if self._rope_patch is not None:
            mod, original = self._rope_patch
            mod.apply_rotary_pos_emb = original
            self._rope_patch = None
        self._k_pre_rope.clear()
        self._cos_sin = None

    def begin_forward(self) -> None:
        """Reset cos/sin so the next forward captures fresh values."""
        self._cos_sin = None

    def pop_pre_rope_k(self, layer_idx: int) -> torch.Tensor:
        return self._k_pre_rope[layer_idx]

    def get_cos_sin(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self._cos_sin is None:
            raise RuntimeError(
                "cos/sin not captured. apply_rotary_pos_emb patch may have failed; "
                "check that the model's modeling module exposes apply_rotary_pos_emb."
            )
        return self._cos_sin


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope_to_k(
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> torch.Tensor:
    """K-only RoPE that matches HuggingFace LLaMA/Mistral's apply_rotary_pos_emb.

    Shapes:
        k: (B, n_kv, T, d_h)
        cos/sin: (B, T, d_h)  -> unsqueezed to (B, 1, T, d_h)
    """
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    return (k * cos) + (rotate_half(k) * sin)
