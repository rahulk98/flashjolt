from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA/Triton; no GPU on this machine"
)

def local_model_dir() -> Path | None:
    env = os.environ.get("FLASHJOLT_TEST_MODEL_DIR")
    if not env:
        return None
    path = Path(env)
    return path if path.exists() and any(path.glob("*.safetensors")) else None


_FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "real_kv_small.pt"
_FIXTURE_LAYERS = (0, 1, 2)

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


def _build_real_kv_fixture(model_dir: Path) -> dict[int, dict[str, torch.Tensor]]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from helpers import capture_prefill_kv

    source = str(model_dir)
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
def real_local_kv() -> dict[int, dict[str, torch.Tensor]]:
    if _FIXTURE_PATH.exists():
        data = torch.load(_FIXTURE_PATH, weights_only=False)
        return data["layers"]
    model_dir = local_model_dir()
    if model_dir is None:
        pytest.skip(
            "FLASHJOLT_TEST_MODEL_DIR is unset or has no local weights; skipping "
            "real-KV test (this suite never falls back to synthetic data, and "
            "never downloads a model -- see the 'real caches only' rule)."
        )
    return _build_real_kv_fixture(model_dir)
