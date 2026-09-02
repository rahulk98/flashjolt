"""Shared pytest fixtures for jolt_library/tests.

Real-activation fixtures only -- this project's standing rule (inherited
from the thesis repo) is that KV-compression code is NEVER tested on
synthetic/random data. `real_mistral_kv` below extracts a FEW layers of REAL
Mistral-7B-v0.3 pre-RoPE K / V from one real short-prompt forward pass,
caches the (tiny) result to a local .pt file so later runs are instant, and
`pytest.skip`s -- never fabricates data -- if the model weights are not
present in the local HF cache.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Shared CUDA/Triton gate: every test that exercises the real Triton kernel
# skips on a machine with no GPU (e.g. this Mac dev box) and runs on orion.
# One shared marker so every such test file gates on exactly the same
# condition, imported rather than each file redefining its own copy.
requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA/Triton; no GPU on this machine"
)

MISTRAL_MODEL_ID = "mistralai/Mistral-7B-v0.3"  # hub ID: fallback only, see _resolve_mistral_source
# `FLASHJOLT_TEST_MODEL_DIR` is this repo's convention for "a local model
# checkout lives here" (see also test_flashjolt_attention.py / test_mha_
# fallback.py); falls back to the HF hub cache when unset.
_LOCAL_MISTRAL_DIR = (
    Path(os.environ["FLASHJOLT_TEST_MODEL_DIR"]) / "mistral-7b-v0.3"
    if os.environ.get("FLASHJOLT_TEST_MODEL_DIR")
    else Path(__file__).resolve().parent.parent / "models" / "mistral-7b-v0.3"
)
_MISTRAL_WEIGHTS_DIR = (
    Path.home() / ".cache" / "huggingface" / "hub" / "models--mistralai--Mistral-7B-v0.3"
)
_FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "mistral_kv_small.pt"
# Consecutive layers (not scattered indices): flashjolt's adaptive grouping
# groups CONSECUTIVE layers, so a real (if tiny) multi-layer group is only
# meaningful if the fixture layers are themselves consecutive.
_FIXTURE_LAYERS = (0, 1, 2)

# Real public-domain English prose (opening of Pride and Prejudice), not
# fabricated/random text -- only the MODEL is what turns this into "real KV
# activations"; the point of the "real caches only" rule is that the K/V
# tensors come from an actual forward pass, not torch.randn.
_FIXTURE_TEXT = (
    "It is a truth universally acknowledged, that a single man in possession "
    "of a good fortune, must be in want of a wife. However little known the "
    "feelings or views of such a man may be on his first entering a "
    "neighbourhood, this truth is so well fixed in the minds of the "
    "surrounding families, that he is considered as the rightful property of "
    "some one or other of their daughters. My dear Mr. Bennet, said his lady "
    "to him one day, have you heard that Netherfield Park is let at last? "
    "Mr. Bennet replied that he had not. But it is, returned she; for Mrs. "
    "Long has just been here, and she told me all about it."
)


def _local_mistral_present() -> bool:
    return _LOCAL_MISTRAL_DIR.exists() and any(_LOCAL_MISTRAL_DIR.glob("*.safetensors"))


def _hub_cache_mistral_present() -> bool:
    return _MISTRAL_WEIGHTS_DIR.exists() and any(
        _MISTRAL_WEIGHTS_DIR.rglob("*.safetensors")
    )


def _mistral_weights_present() -> bool:
    """True iff Mistral-7B-v0.3 weights are already present SOMEWHERE local
    (the FLASHJOLT_TEST_MODEL_DIR / codebase/models checkout, or an
    already-populated HF hub cache). Never triggers a download itself --
    only checks what is already on disk."""
    return _local_mistral_present() or _hub_cache_mistral_present()


def _resolve_mistral_source() -> str:
    """Local checkout takes priority over the hub ID: using the hub ID when
    a local checkout exists re-downloads the full ~14 GB checkpoint into
    ~/.cache/huggingface. Falls back to the hub ID only when no local
    checkout is present -- callers must gate on `_mistral_weights_present()`
    first (see `real_mistral_kv`'s skip) so this never triggers a fresh
    download when NEITHER is present."""
    if _local_mistral_present():
        return str(_LOCAL_MISTRAL_DIR)
    return MISTRAL_MODEL_ID


def _build_mistral_kv_fixture() -> dict[int, dict[str, torch.Tensor]]:
    """One real forward pass through the full model (T~128), keeping only
    `_FIXTURE_LAYERS`' pre-RoPE K / V (float32, on CPU). Cached to
    `_FIXTURE_PATH` so this only runs once across all test sessions."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from helpers import capture_prefill_kv

    source = _resolve_mistral_source()
    tokenizer = AutoTokenizer.from_pretrained(source)
    model = AutoModelForCausalLM.from_pretrained(
        source, torch_dtype=torch.bfloat16
    )
    model.eval()

    ids = tokenizer(_FIXTURE_TEXT, return_tensors="pt").input_ids
    k_per_layer, v_per_layer, _cos, _sin, _q = capture_prefill_kv(
        model, ids, capture_q=False
    )

    small = {
        layer_idx: {
            "k": k_per_layer[layer_idx].to(torch.float32).contiguous(),
            "v": v_per_layer[layer_idx].to(torch.float32).contiguous(),
        }
        for layer_idx in _FIXTURE_LAYERS
        if layer_idx in k_per_layer
    }

    _FIXTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"layers": small, "seq_len": int(ids.shape[-1])}, _FIXTURE_PATH)

    del model
    return small


@pytest.fixture(scope="session")
def real_mistral_kv() -> dict[int, dict[str, torch.Tensor]]:
    """A few layers of REAL Mistral-7B-v0.3 pre-RoPE K / V, shape
    (n_kv=8, T~128, d_h=128) each, float32, on CPU.

    Skips the test (does not fall back to synthetic data, and never
    downloads the model) if no weights are present locally, either as the
    `FLASHJOLT_TEST_MODEL_DIR` checkout or in the HF hub cache.
    """
    if _FIXTURE_PATH.exists():
        data = torch.load(_FIXTURE_PATH, weights_only=False)
        return data["layers"]
    if not _mistral_weights_present():
        pytest.skip(
            f"{MISTRAL_MODEL_ID} weights not found under {_LOCAL_MISTRAL_DIR} or "
            f"{_MISTRAL_WEIGHTS_DIR}; skipping real-KV test (this suite never "
            "falls back to synthetic data, and never downloads the model -- see "
            "the 'real caches only' rule)."
        )
    return _build_mistral_kv_fixture()
