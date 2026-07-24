"""Command-line entry point for flashjolt: load a HF causal LM, compress its
KV cache, and generate one completion.

    flashjolt --model <hf-id-or-path> --prompt "..." [--ratio 4.0]
              [--fused off|auto|require] [--max-new-tokens 64]
              [--dtype auto|float32|bfloat16|float16] [--device auto|cpu|cuda]

`transformers` is an optional dependency of the core `flashjolt` package
(only this CLI and any user script that constructs a model needs it) -- see
`generation.py`'s module docstring. Missing it here prints an actionable
install hint and exits 2 rather than raising a raw ImportError traceback.
"""

from __future__ import annotations

import argparse
import sys

from .errors import FusedFallbackError, FusedInvariantError


def _resolve_device(requested: str):
    import torch

    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def _resolve_dtype(requested: str, device):
    import torch

    if requested == "auto":
        return torch.bfloat16 if device.type == "cuda" else torch.float32
    return {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[requested]


def _parse_args(argv) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="flashjolt", description=__doc__)
    parser.add_argument("--model", required=True, help="HF model id or local path")
    parser.add_argument("--prompt", required=True, help="Prompt text to generate a continuation for")
    parser.add_argument("--ratio", type=float, default=4.0, help="Target KV compression ratio")
    parser.add_argument(
        "--fused",
        choices=("off", "auto", "require"),
        default="off",
        help="off: dense reconstruction decode (default). auto: use the "
             "fused kernel when the runtime supports it, fall back silently "
             "otherwise. require: hard-fail (nonzero exit) if the fused "
             "kernel does not latch.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=64, dest="max_new_tokens")
    parser.add_argument(
        "--dtype", choices=("auto", "float32", "bfloat16", "float16"), default="auto"
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        print(
            "flashjolt CLI requires transformers; install it with:\n"
            "    pip install 'flashjolt[hf]'",
            file=sys.stderr,
        )
        return 2

    from . import generate as flashjolt_generate

    device = _resolve_device(args.device)
    dtype = _resolve_dtype(args.dtype, device)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype, attn_implementation="eager"
    )
    model = model.to(device)
    model.eval()

    try:
        result = flashjolt_generate(
            model,
            tokenizer,
            args.prompt,
            ratio=args.ratio,
            fused=args.fused,
            max_new_tokens=args.max_new_tokens,
        )
    except (FusedFallbackError, FusedInvariantError) as exc:
        print(f"flashjolt: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    print(result.text)
    print("---")
    print(f"attention_path: {result.attention_path}")
    if result.fallback_reason:
        print(f"fallback_reason: {result.fallback_reason}")
    print(f"compression_ratio: {result.compression_ratio}")
    print(f"compressed_bytes: {result.compressed_bytes}")
    print(f"original_bytes: {result.original_bytes}")
    print(f"bytes_per_token: {result.bytes_per_token}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
