"""Exceptions for the FlashJoLT fused-decode-attention adapter's honesty gate.

Both errors below are deliberately loud: a caller that opts into
`fused="require"` (see `integration.config.CompressedCacheConfig`) is
asserting that every decode step of the current process MUST run through the
fused kernel, not silently fall back to (or drift into) the dense
Tucker+JL-residual reconstruction path. Callers that care about this
invariant should let both propagate uncaught rather than catching them in a
generic `except Exception` handler -- swallowing either one turns a hard
correctness/performance guarantee into an unenforced hint.
"""

from __future__ import annotations


class FusedFallbackError(RuntimeError):
    """Raised when `fused="require"` was configured but the FlashJoLT adapter
    did NOT actually latch to the fused kernel for a prompt (a silent
    fallback to dense reconstruction would otherwise result). See
    `integration.flashjolt_attention`'s module docstring for the per-prompt
    latch decision (`_run_preflight` / `state.latched_fused`) this checks.
    Callers should NOT catch this in a broad exception handler that would
    let execution continue as if the fused path had been used -- it must
    propagate so the caller can fail loudly instead of silently measuring
    (or serving) the dense path under a caller-visible contract that promised
    fused.
    """


class FusedInvariantError(RuntimeError):
    """Raised when the fused path DID latch for a prompt (`latched_fused` is
    True) but the "never materializes a persistent dense K/V reconstruction"
    invariant was violated anyway -- i.e.
    `CompressedKVCache.has_persistent_dense_recon()` returned True after a
    fused-latched decode (see that method's docstring for exactly what it
    checks). This combination means the fused kernel path is not delivering
    the memory-savings guarantee it claims to provide for this run; it is
    invalid evidence for anything measured downstream (memory, latency, or
    otherwise), not a one-off, recoverable condition. Like
    `FusedFallbackError`, callers should let this propagate rather than catch
    and continue.
    """
