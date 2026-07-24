"""FlashJoLT: attention that reads Tucker+JL-compressed KV directly, without
ever materializing dense K/V.

Package contents:
  - `layout.py`: the frozen tensor/dtype/rank contract every other module in
    this package is built against.
  - `reference.py`: a pure-PyTorch "attention on factors" reference
    (`attention_on_factors`) that separates mathematical mistakes from
    packing/attention/Triton mistakes -- the numerics every backend below is
    validated against.
  - `kernel.py`: the actual Triton fused decode-attention kernels
    (`_fused_decode_kernel` / `_fused_decode_reduce_kernel`) plus a
    pure-PyTorch CPU fallback (`fused_decode_attention_cpu`) that runs the
    same reference math when Triton/CUDA are unavailable, so the glue code
    around the kernel launch is testable on any machine.
  - `launch_config.py`: the shared-memory-aware launch-configuration
    selector (`select_launch_config`) that picks the fused kernel's tile
    sizes and `num_stages` per launch shape, stepping down a fixed ladder
    before the launch would otherwise overflow the device's shared-memory
    limit.
  - `unpack_conformance.py` / `triton_unpack.py`: the quantized-residual
    unpack path (Triton kernel + CPU fallback) and its conformance checks
    against the reference unpack.
"""

from __future__ import annotations
