from __future__ import annotations

from math import ceil

import tensorly as tl
import torch

from .tucker2_partial import Tucker2Partial
from .base import Tucker4DApproximation

tl.set_backend("pytorch")


class Tucker2PartialMode2LowRank(Tucker2Partial):
    """Tucker2Partial with randomized low-rank SVD on the token mode.

    Drop-in replacement for ``Tucker2Partial`` that swaps the exact mode-2
    (token-mode) SVD inside ``hosvd_singular_values`` and ``fit`` for
    ``torch.svd_lowrank(q=q_cap)``. Mode 3 (head-dim) keeps the exact SVD;
    mode-3 low-rank was tested and rejected because K-error movement above
    R=4 was too large (see ``codebase/experiments/tucker_joint_fast`` ratio
    sweeps for the empirical justification).

    Correctness note (tail-mass accounting). The truncated low-rank SVD
    discards everything past ``q_cap``. The joint rank-and-bits allocator
    would otherwise read the truncated spectrum as if the tensor's energy
    ends at ``q_cap`` and assign zero residual error past that rank, causing
    it to overshoot compression. To keep the allocator honest, the omitted
    Frobenius mass is appended to the returned singular-value vector as one
    synthetic residual singular value, so the per-mode error-vs-rank curve
    seen by the allocator is unchanged from the exact case in expectation.

    The mode-2 left singular vectors are cached during
    ``hosvd_singular_values`` (allocation phase) and reused in ``fit`` to
    avoid a second randomized SVD per group. The cache is keyed by tensor
    ``id`` and the entry is popped on first ``fit`` consumption so it does
    not retain references to large tensors across phases.

    Mode-3 Gram path (``mode3_gram=True``, OPT-IN; default False). The mode-3
    unfolding is short and wide, ``(d_h, |L_g| * n_kv * T)`` with
    ``d_h <= 128``, so its left singular vectors and singular values can be
    recovered from the ``d_h x d_h`` Gram matrix ``G = unf @ unf.T`` via a
    symmetric eigendecomposition instead of a LAPACK/cuSOLVER SVD of the wide
    unfolding: ``G = U diag(sigma^2) U.T``. Same subspace and same spectrum in
    exact arithmetic, at BLAS-3 matmul cost plus an O(d_h^3) eigensolve:
    measured 38x-87x faster for the spectrum and 68x-164x for the factor on
    CPU at production shapes (``experiments/tucker_joint_fast/
    bench_decode_mode3_local.py``, 2026-06-09), worth ~1.8x on the end-to-end
    alloc+fit call. Numerics: the Gram product squares the condition number,
    so singular values below ~sqrt(eps_fp32) * sigma_1 lose accuracy;
    benign for KV caches because (a) mode-3 spectra are well-conditioned
    (sigma_1/sigma_min <= ~30, results.md section 1.1) and (b) the allocator
    consumes tail *energies* (sums of sigma^2 = Gram eigenvalues), preserved
    by the trace identity. The eigensolve runs in float64 on the tiny Gram
    matrix for solver robustness at negligible cost.

    Why opt-in: the ~1e-6 relative spectrum perturbation can flip *degenerate
    ties* in the joint Lagrangian (observed on a near-exactly-low-rank
    synthetic: one group flipped rank/bits at 1 of 4 RNG seeds; both
    solutions hit the byte target). Cell-level reproducibility against the
    published exact-mode-3 sweeps is therefore not bitwise. Flip the default
    only after the orion real-KV validation gate (decision-stability +
    ΔK <= 0.005 at matched achieved ratio across the §7h grid).
    """

    def __init__(
        self, q_cap: int = 32, niter: int = 1, mode3_gram: bool = False
    ) -> None:
        self.q_cap = int(q_cap)
        self.niter = int(niter)
        self.mode3_gram = bool(mode3_gram)
        self._mode2_cache: dict[int, torch.Tensor] = {}

    def _lowrank_mode2(
        self, X32: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        unf = tl.unfold(X32, 2)
        q = min(self.q_cap, X32.shape[2], unf.shape[1])
        U, S, _ = torch.svd_lowrank(unf, q=q, niter=self.niter)
        return U, S

    @staticmethod
    def _mode3_gram(X32: torch.Tensor) -> tuple[torch.Tensor, int]:
        unf = tl.unfold(X32, 3)
        gram = unf @ unf.transpose(0, 1)
        return gram, min(unf.shape)

    def _mode3_singvals(self, X32: torch.Tensor) -> torch.Tensor:
        gram, k = self._mode3_gram(X32)
        evals = torch.linalg.eigvalsh(gram.to(torch.float64))
        # Ascending eigenvalues -> descending singular values; trim to the
        # exact-SVD length min(unf.shape) so toy shapes with d_h > L*n_kv*T
        # match the svdvals contract.
        return evals.clamp(min=0.0).sqrt().flip(0)[:k].to(X32.dtype)

    def _mode3_factor(self, Z: torch.Tensor) -> torch.Tensor:
        gram, _ = self._mode3_gram(Z)
        evals, evecs = torch.linalg.eigh(gram.to(torch.float64))
        return evecs.flip(1).to(Z.dtype)

    def fit(
        self,
        X: torch.Tensor,
        ranks: tuple[int, ...],
    ) -> Tucker4DApproximation:
        orig_dtype = X.dtype
        X32 = X.to(torch.float32)

        factors: list[torch.Tensor] = [
            torch.eye(X32.shape[0], dtype=X32.dtype, device=X32.device),
            torch.eye(X32.shape[1], dtype=X32.dtype, device=X32.device),
        ]

        U2 = self._mode2_cache.pop(id(X), None)
        if U2 is None or U2.device != X32.device:
            U2, _ = self._lowrank_mode2(X32)
        U2_r = U2[:, : ranks[2]].to(device=X32.device, dtype=X32.dtype)
        factors.append(U2_r)
        Z = torch.tensordot(X32, U2_r, dims=([2], [0])).movedim(-1, 2)

        if self.mode3_gram:
            U3 = self._mode3_factor(Z)
        else:
            U3, _, _ = torch.linalg.svd(tl.unfold(Z, 3), full_matrices=False)
        U3_r = U3[:, : ranks[3]]
        factors.append(U3_r)
        core = torch.tensordot(Z, U3_r, dims=([3], [0])).movedim(-1, 3)

        return Tucker4DApproximation(
            core=core,
            factors=factors,
            ranks=tuple(int(r) for r in ranks),
            shape=tuple(X.shape),
            orig_dtype=orig_dtype,
        )

    def hosvd_singular_values(self, X: torch.Tensor) -> list[torch.Tensor]:
        X32 = X.to(torch.float32)
        norm = float(torch.linalg.vector_norm(X32))
        placeholder = torch.tensor([norm], dtype=X32.dtype, device=X32.device)

        U2, S2 = self._lowrank_mode2(X32)
        # Tail-mass accounting: see class docstring. ``norm`` is reused from
        # the placeholder computation above (same ||X||_F).
        residual2 = torch.clamp(
            norm ** 2 - (S2.to(torch.float32) ** 2).sum(),
            min=0.0,
        ).sqrt().reshape(1)
        S2_for_alloc = torch.cat(
            [S2, residual2.to(device=S2.device, dtype=S2.dtype)]
        )
        self._mode2_cache[id(X)] = U2

        if self.mode3_gram:
            S3 = self._mode3_singvals(X32)
        else:
            S3 = torch.linalg.svdvals(tl.unfold(X32, 3))
        return [placeholder, placeholder, S2_for_alloc, S3]

    def max_ranks(self, shape: tuple[int, ...]) -> tuple[int, ...]:
        ranks = list(super().max_ranks(shape))
        ranks[2] = min(ranks[2], self.q_cap)
        return tuple(ranks)


# T-aware q_cap schedule constants. See
# ``docs/superpowers/specs/2026-06-08-t-aware-qcap-policy-design.md``.
QCAP_ALPHA_DENOM = 32  # q_alpha = ceil(T / 32); pins q_cap=32 at the validated T=1024 point
QCAP_HARD_MAX = 512    # speedup guard; no binding through T=16384


def _q_min(target_ratio: float) -> int:
    """Validated small-T floor: 32 through R=4, 64 from R=5 (the LLaMA cliff)."""
    return 32 if float(target_ratio) <= 4.0 else 64


def resolve_q_cap(
    target_ratio: float,
    override: int | None = None,
    *,
    seq_len: int | None = None,
) -> int:
    """Resolve the mode-2 randomized-SVD cap from the target ratio and context
    length.

    The mode-2 (token-mode) effective rank of a KV cache scales with ``T``
    (``results.md`` §1.1: K needs 228/1024, V 563/1024 components at T=1024),
    so a constant cap captures a shrinking fraction of token-mode energy as
    ``T`` grows and the K-error delta widens at long context. The cap therefore
    grows linearly in ``T`` to hold the captured fraction constant:

        q_min(R)    = 32 if R <= 4 else 64          # validated floor (unchanged)
        q_alpha(T)  = ceil(T / QCAP_ALPHA_DENOM)    # linear schedule, alpha = 1/32
        q_cap(T, R) = min(max(q_min(R), q_alpha(T)), QCAP_HARD_MAX)

    ``alpha = 1/32`` is pinned so ``ceil(1024/32) = 32`` reproduces the one
    operating point with quality data (T=1024, q_cap=32). For ``T <= 1024``,
    ``q_alpha <= 32`` so the policy is exactly the old constant policy and every
    validated result stands. Linear is the unique schedule that keeps the
    cap-induced error floor flat under a scale-invariant spectrum; over-
    provisioning (if real growth is sublinear) is safe for quality. The orion
    sweep (``benchmark_real_kv.py``) finalizes ``alpha`` / ``QCAP_HARD_MAX``
    against the ΔK <= +0.025 criterion.

    ``seq_len`` is keyword-only and falls back to the constant ``q_min(R)``
    policy when ``None`` (callers that cannot supply ``T``). ``override`` stays
    the 2nd positional argument (the original signature) and short-circuits the
    auto-select; keeping it positional preserves the legacy
    ``resolve_q_cap(ratio, cap)`` form, so an explicit cap is never silently
    reinterpreted as ``seq_len`` (codex P2, 2026-06-10).
    """
    if override is not None:
        return int(override)
    q_min = _q_min(target_ratio)
    if seq_len is None:
        return q_min
    q_alpha = ceil(int(seq_len) / QCAP_ALPHA_DENOM)
    return min(max(q_min, q_alpha), QCAP_HARD_MAX)
