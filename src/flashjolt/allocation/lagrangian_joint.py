from __future__ import annotations

from math import inf, prod

import torch

from ..decompositions.base import Decomposition
from ..residuals.jl_rotated import JLRotatedResidual
from .base import BudgetSpec
from .memory import mem_original, mem_tucker4d_compressed

_BIT_CHOICES: tuple[int, ...] = (0, 2, 4, 8)
DEFAULT_BIT_MENU: tuple[int, ...] = (2, 4, 8)
_ROUNDING_MARGIN = 1e-12
_EPS2_CACHE: dict[tuple, dict[int, float]] = {}


def _greedy_ranks_on_floats(
    lam: float,
    sigma_sq: list[list[float]],
    dims: tuple[int, ...],
    max_ranks: tuple[int, ...],
    active_modes: tuple[int, ...],
    dtype_bytes: int,
) -> tuple[list[int], float, float]:
    ranks = [
        int(max_ranks[m]) if m not in active_modes else 1
        for m in range(len(sigma_sq))
    ]
    lam_lo, lam_hi = 0.0, inf
    improved = True
    while improved:
        improved = False
        for m in active_modes:
            idx = ranks[m]
            if idx >= max_ranks[m] or idx >= len(sigma_sq[m]):
                continue
            delta_err = sigma_sq[m][idx]
            delta_bytes = (prod(ranks) // idx + dims[m]) * dtype_bytes
            if delta_err > lam * delta_bytes:
                ranks[m] += 1
                improved = True
                lam_hi = min(lam_hi, delta_err / delta_bytes)
            else:
                lam_lo = max(lam_lo, delta_err / delta_bytes)
    return ranks, lam_lo * (1 + _ROUNDING_MARGIN), lam_hi * (1 - _ROUNDING_MARGIN)


class JointTuckerJLAllocator:
    def __init__(
        self,
        max_outer: int = 50,
        tol_frac: float = 0.005,
        active_modes: tuple[int, ...] = (2, 3),
        residual_seed: int = 0,
        calibration_n: int = 64,
        *,
        force_bits: int | None = None,
        uniform_rank: bool = False,
        couple_kv: bool = True,
        max_token_rank: int | None = None,
        force_bits_kv: tuple[int, int] | None = None,
        bit_menu: tuple[int, ...] = DEFAULT_BIT_MENU,
    ):
        if force_bits is not None and force_bits not in _BIT_CHOICES:
            raise ValueError(
                f"force_bits must be one of {_BIT_CHOICES}, got {force_bits}"
            )
        if force_bits_kv is not None and (
            force_bits is not None
            or uniform_rank
            or not couple_kv
            or not set(force_bits_kv) <= set(_BIT_CHOICES)
        ):
            raise ValueError(
                f"force_bits_kv needs bits in {_BIT_CHOICES} and the coupled "
                f"per-group solve, got {force_bits_kv}"
            )
        if not bit_menu or not set(bit_menu) <= set(_BIT_CHOICES):
            raise ValueError(f"bit_menu must be non-empty and within {_BIT_CHOICES}, got {bit_menu}")
        self.max_outer = max_outer
        self.tol_frac = tol_frac
        self.active_modes = active_modes
        self.residual_seed = residual_seed
        self.calibration_n = calibration_n
        self.force_bits = force_bits
        self.uniform_rank = uniform_rank
        self.couple_kv = couple_kv
        self.max_token_rank = max_token_rank
        self.force_bits_kv = force_bits_kv
        self.bit_menu = bit_menu
        self._n_k: int | None = None
        self._eps2_cache: dict[int, dict[int, float]] = {}
        self._enc_cache: dict[int, JLRotatedResidual] = {}
        self._sigma_sq: list[list[list[float]]] = []
        self._greedy_memo: dict[tuple[int, int], list[tuple]] = {}

    def _encoder(self, bits: int) -> JLRotatedResidual:
        enc = self._enc_cache.get(bits)
        if enc is None:
            enc = JLRotatedResidual(bits=bits, seed=self.residual_seed)
            self._enc_cache[bits] = enc
        return enc

    def _calibrate_eps2(self, last_dim: int) -> dict[int, float]:
        cached = self._eps2_cache.get(last_dim)
        if cached is not None:
            return cached
        codecs = tuple(
            (b, None if self._encoder(b).levels is None else tuple(self._encoder(b).levels)) for b in (2, 4, 8)
        )
        key = (type(self).__qualname__, int(last_dim), int(self.residual_seed), int(self.calibration_n), codecs)
        shared = _EPS2_CACHE.get(key)
        if shared is not None:
            self._eps2_cache[last_dim] = shared
            return shared
        gen = torch.Generator(device="cpu").manual_seed(self.residual_seed + 1)
        n = self.calibration_n
        E = torch.randn(n, n, last_dim, generator=gen, dtype=torch.float32)
        denom = float((E ** 2).sum())
        eps2 = {0: 1.0}
        for b in (2, 4, 8):
            enc = self._encoder(b)
            E_hat = enc.decode(enc.encode(E))
            num = float(((E - E_hat) ** 2).sum())
            eps2[b] = num / max(denom, 1e-12)
        _EPS2_CACHE[key] = eps2
        self._eps2_cache[last_dim] = eps2
        return eps2

    def _residual_bytes(self, bits: int, dims: tuple[int, ...]) -> int:
        if bits == 0:
            return 0
        return int(self._encoder(bits).expected_footprint_bytes(dims))

    @staticmethod
    def _tail_energy(
        sigmas: list[torch.Tensor],
        ranks: list[int],
        active_modes: tuple[int, ...],
    ) -> float:
        tot = 0.0
        for m in active_modes:
            s = sigmas[m]
            r = ranks[m]
            if r < s.numel():
                tot += float((s[r:] ** 2).sum())
        return tot

    def _bit_choices(self, g: int) -> tuple[int, ...]:
        if self.force_bits_kv is not None:
            return (self.force_bits_kv[int(g >= self._n_k)],)
        return self.bit_menu if self.force_bits is None else (self.force_bits,)

    def _solve_inner_joint(
        self,
        lam: float,
        per_group_sigmas: list[list[torch.Tensor]],
        per_group_dims: list[tuple[int, ...]],
        per_group_max: list[tuple[int, ...]],
        per_group_eps2: list[dict[int, float]],
        dtype_bytes: int,
    ) -> tuple[list[list[int]], list[int]]:
        all_ranks: list[list[int]] = []
        all_bits: list[int] = []
        for g in range(len(per_group_sigmas)):
            sigmas = per_group_sigmas[g]
            dims = per_group_dims[g]
            max_r = per_group_max[g]
            eps2 = per_group_eps2[g]
            best: tuple[float, list[int], int] | None = None
            for b in self._bit_choices(g):
                eps = eps2[b]
                lam_eff = lam / max(eps, 1e-12)
                memo = self._greedy_memo.setdefault((g, b), [])
                hit = next((e for e in memo if e[0] <= lam_eff <= e[1]), None)
                if hit is None:
                    ranks_b, lam_lo, lam_hi = _greedy_ranks_on_floats(
                        lam_eff, self._sigma_sq[g], dims, max_r, self.active_modes, dtype_bytes
                    )
                    hit = (
                        lam_lo,
                        lam_hi,
                        ranks_b,
                        self._tail_energy(sigmas, ranks_b, self.active_modes),
                        mem_tucker4d_compressed(tuple(ranks_b), dims, dtype_bytes)
                        + self._residual_bytes(b, dims),
                    )
                    memo.append(hit)
                _, _, ranks_b, tail, total_b = hit
                L = eps * tail + lam * total_b
                if best is None or L < best[0]:
                    best = (L, ranks_b, b)
            assert best is not None
            all_ranks.append(best[1])
            all_bits.append(best[2])
        return all_ranks, all_bits

    def _group_ranks_from_shared(
        self, shared: dict[int, int], max_ranks: tuple[int, ...]
    ) -> list[int]:
        return [
            int(max_ranks[m])
            if m not in self.active_modes
            else min(int(shared[m]), int(max_ranks[m]))
            for m in range(len(max_ranks))
        ]

    def _solve_inner_uniform(
        self,
        lam: float,
        per_group_sigmas: list[list[torch.Tensor]],
        per_group_dims: list[tuple[int, ...]],
        per_group_max: list[tuple[int, ...]],
        per_group_eps2: list[dict[int, float]],
        dtype_bytes: int,
    ) -> tuple[list[list[int]], list[int]]:
        n_groups = len(per_group_sigmas)
        active = self.active_modes
        min_max = {
            m: min(int(per_group_max[g][m]) for g in range(n_groups))
            for m in active
        }
        shared = {m: 1 for m in active}
        improved = True
        while improved:
            improved = False
            for m in active:
                if shared[m] >= min_max[m]:
                    continue
                sum_err = 0.0
                sum_db = 0
                idx = shared[m]
                for g in range(n_groups):
                    sigma = per_group_sigmas[g][m]
                    if idx < sigma.numel():
                        sum_err += float(sigma[idx] ** 2)
                    ranks_g = self._group_ranks_from_shared(
                        shared, per_group_max[g]
                    )
                    cur_b = mem_tucker4d_compressed(
                        tuple(ranks_g), per_group_dims[g], dtype_bytes
                    )
                    trial = list(ranks_g)
                    trial[m] = shared[m] + 1
                    new_b = mem_tucker4d_compressed(
                        tuple(trial), per_group_dims[g], dtype_bytes
                    )
                    sum_db += new_b - cur_b
                if sum_db > 0 and sum_err > lam * sum_db:
                    shared[m] += 1
                    improved = True

        bit_choices = self._bit_choices(0)
        all_ranks: list[list[int]] = []
        all_bits: list[int] = []
        for g in range(n_groups):
            ranks_g = self._group_ranks_from_shared(shared, per_group_max[g])
            sigmas = per_group_sigmas[g]
            dims = per_group_dims[g]
            eps2 = per_group_eps2[g]
            tail = self._tail_energy(sigmas, ranks_g, active)
            tucker_b = mem_tucker4d_compressed(tuple(ranks_g), dims, dtype_bytes)
            best: tuple[float, int] | None = None
            for b in bit_choices:
                jl_b = self._residual_bytes(b, dims)
                L = eps2[b] * tail + lam * (tucker_b + jl_b)
                if best is None or L < best[0]:
                    best = (L, b)
            assert best is not None
            all_ranks.append(ranks_g)
            all_bits.append(best[1])
        return all_ranks, all_bits

    def _run_joint(
        self,
        groups: list[torch.Tensor],
        budget: BudgetSpec,
        decomposition: Decomposition,
    ) -> tuple[list[tuple[int, ...]], list[int]]:
        dtype_bytes = budget.dtype_bytes

        per_group_dims = [tuple(int(s) for s in g.shape) for g in groups]
        per_group_max = [decomposition.max_ranks(d) for d in per_group_dims]
        if self.max_token_rank is not None:
            per_group_max = [
                tuple(
                    m[i] if i != 2 else min(m[2], self.max_token_rank)
                    for i in range(len(m))
                )
                for m in per_group_max
            ]
        per_group_sigmas_raw = [
            [s.detach().cpu() for s in decomposition.hosvd_singular_values(g)]
            for g in groups
        ]
        per_group_norms = [float((sigs[0] ** 2).sum()) ** 0.5 for sigs in per_group_sigmas_raw]
        per_group_sigmas = [
            [s / max(norm, 1e-12) for s in sigs]
            for sigs, norm in zip(per_group_sigmas_raw, per_group_norms)
        ]
        self._sigma_sq = [[(s ** 2).tolist() for s in sigs] for sigs in per_group_sigmas]
        self._greedy_memo = {}
        per_group_eps2 = [self._calibrate_eps2(d[-1]) for d in per_group_dims]

        total_original_bytes = sum(mem_original(d, dtype_bytes) for d in per_group_dims)
        if budget.mode == "ratio":
            target_bytes = int(total_original_bytes / budget.value)
        elif budget.mode == "bytes":
            target_bytes = int(budget.value)
        else:
            target_bytes = None
            full_energy = sum(
                sum(float((s ** 2).sum()) for s in sigs) / max(1, len(sigs))
                for sigs in per_group_sigmas
            )
            target_resid = (float(budget.value) ** 2) * full_energy

        def total_bytes_for(ranks_list: list[list[int]], bits_list: list[int]) -> int:
            tot = 0
            for g in range(len(groups)):
                tot += mem_tucker4d_compressed(tuple(ranks_list[g]), per_group_dims[g], dtype_bytes)
                tot += self._residual_bytes(bits_list[g], per_group_dims[g])
            return tot

        def residual_energy_for(ranks_list: list[list[int]], bits_list: list[int]) -> float:
            tot = 0.0
            for g in range(len(groups)):
                tail = self._tail_energy(per_group_sigmas[g], ranks_list[g], self.active_modes)
                tot += per_group_eps2[g][bits_list[g]] * tail
            return tot

        all_sigmas = torch.cat([s.flatten() for sigs in per_group_sigmas for s in sigs])
        max_sigma2 = float((all_sigmas ** 2).max()) if all_sigmas.numel() else 1.0
        lo, hi = 1e-12, max(max_sigma2, 1e-6) * 1e6

        inner = (
            self._solve_inner_uniform
            if self.uniform_rank
            else self._solve_inner_joint
        )

        def solve(lam: float) -> tuple[list[list[int]], list[int]]:
            return inner(
                lam,
                per_group_sigmas,
                per_group_dims,
                per_group_max,
                per_group_eps2,
                dtype_bytes,
            )

        best: tuple[list[list[int]], list[int]] | None = None
        best_key = None
        for _ in range(self.max_outer):
            mid = (lo * hi) ** 0.5
            ranks_list, bits_list = solve(mid)
            cur = total_bytes_for(ranks_list, bits_list)
            if target_bytes is not None:
                feasible = cur <= target_bytes
                key = -cur
                in_tol = target_bytes * (1 - self.tol_frac) <= cur
                if not feasible:
                    lo = mid
                else:
                    hi = mid
            else:
                resid = residual_energy_for(ranks_list, bits_list)
                feasible = resid <= target_resid
                key = cur
                in_tol = target_resid * (1 - self.tol_frac) <= resid
                if not feasible:
                    hi = mid
                else:
                    lo = mid
            if feasible:
                if best_key is None or key < best_key:
                    best, best_key = (ranks_list, bits_list), key
                if in_tol:
                    break

        if best is None:
            ranks_list, bits_list = solve(1e30 if target_bytes is not None else 1e-30)
            if target_bytes is not None:
                ok = total_bytes_for(ranks_list, bits_list) <= target_bytes
            else:
                ok = residual_energy_for(ranks_list, bits_list) <= target_resid
            if not ok:
                raise ValueError(
                    "Budget infeasible: even the "
                    + ("minimum-rank" if target_bytes is not None else "maximum-rank")
                    + " allocation violates the target"
                )
            best = (ranks_list, bits_list)
        ranks_out = [tuple(int(r) for r in best[0][g]) for g in range(len(groups))]
        bits_out = [int(b) for b in best[1]]
        return ranks_out, bits_out

    def allocate(
        self,
        groups: list[torch.Tensor],
        budget: BudgetSpec,
        decomposition: Decomposition,
    ) -> list[tuple[int, ...]]:
        ranks, _ = self._run_joint(groups, budget, decomposition)
        return ranks

    def allocate_joint(
        self,
        k_groups: list[torch.Tensor],
        v_groups: list[torch.Tensor],
        budget: BudgetSpec,
        decomposition: Decomposition,
    ) -> tuple[list[tuple[int, ...]], list[tuple[int, ...]]]:
        rk, rv, _, _ = self.allocate_joint_with_bits(k_groups, v_groups, budget, decomposition)
        return rk, rv

    def allocate_joint_with_bits(
        self,
        k_groups: list[torch.Tensor],
        v_groups: list[torch.Tensor],
        budget: BudgetSpec,
        decomposition: Decomposition,
    ) -> tuple[list[tuple[int, ...]], list[tuple[int, ...]], list[int], list[int]]:
        if not self.couple_kv:
            if budget.mode == "bytes":
                side_budget = BudgetSpec(
                    mode="bytes",
                    value=float(budget.value) / 2.0,
                    dtype_bytes=budget.dtype_bytes,
                )
            else:
                side_budget = budget
            ranks_k, bits_k = self._run_joint(k_groups, side_budget, decomposition)
            ranks_v, bits_v = self._run_joint(v_groups, side_budget, decomposition)
            return ranks_k, ranks_v, bits_k, bits_v
        n_k = self._n_k = len(k_groups)
        ranks, bits = self._run_joint(k_groups + v_groups, budget, decomposition)
        return ranks[:n_k], ranks[n_k:], bits[:n_k], bits[n_k:]
