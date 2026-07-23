"""FlashJoLT (Task #44): attention that reads Tucker+JL-compressed KV
directly, without ever materializing dense K/V.

Step 1 (this package's current content) freezes the tensor/dtype/rank
contract (`layout.py`) and provides a pure-PyTorch "attention on factors"
reference (`reference.py`) that separates mathematical mistakes from
packing/attention/Triton mistakes later. No Triton code lives here yet.
"""

from __future__ import annotations
