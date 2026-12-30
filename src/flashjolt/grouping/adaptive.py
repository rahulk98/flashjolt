from __future__ import annotations

from typing import Literal

import torch

AlignmentSource = Literal["k_only", "v_only", "joint"]

_KRYLOV_STEPS = 5
_KRYLOV_TOL = 1e-4
_EXACT_M_THRESHOLD = 64
_MAX_BATCH_CHUNK_BYTES = 256 * 1024 * 1024


def _det_orth_init(m: int, b: int, device: torch.device) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(0)
    q0 = torch.randn(m, b, generator=g, dtype=torch.float32)
    q0, _ = torch.linalg.qr(q0, mode="reduced")
    return q0.to(device=device, dtype=torch.float32)


def _exact_gram_basis(unf: torch.Tensor, k: int) -> torch.Tensor:
    T, D = unf.shape
    if T > D:
        gram = (unf.T @ unf).to(torch.float64)
        _, evecs = torch.linalg.eigh(gram)
        v_top = evecs[:, -k:].flip(1).to(unf.dtype)
        u, _ = torch.linalg.qr(unf @ v_top, mode="reduced")
        return u[:, :k]
    gram = (unf @ unf.T).to(torch.float64)
    _, evecs = torch.linalg.eigh(gram)
    return evecs[:, -k:].flip(1).to(torch.float32)


def _batched_token_mode_bases_same_shape(
    tensors: list[torch.Tensor],
    k_top: int,
) -> list[torch.Tensor]:
    if not tensors:
        return []
    n_h, T, d_h = tensors[0].shape
    D = n_h * d_h
    k = min(k_top, T, D)
    if k == 0:
        return [t.new_empty((T, 0), dtype=torch.float32) for t in tensors]

    m = min(T, D)
    b = max(16, k + 8)
    r_k = _KRYLOV_STEPS * b
    use_krylov = m > max(_EXACT_M_THRESHOLD, r_k)
    q0 = _det_orth_init(m, b, tensors[0].device) if use_krylov else None

    row_bytes = max(1, T * D * 4)
    chunk_size = max(1, min(len(tensors), _MAX_BATCH_CHUNK_BYTES // row_bytes))
    out: list[torch.Tensor] = []

    for start in range(0, len(tensors), chunk_size):
        chunk = tensors[start : start + chunk_size]
        unfs = torch.stack(
            [x.permute(1, 0, 2).reshape(T, D).to(torch.float32) for x in chunk],
            dim=0,
        )
        L = unfs.shape[0]
        if not use_krylov:
            if T > D:
                gram = torch.bmm(unfs.transpose(1, 2), unfs).to(torch.float64)
                _, evecs = torch.linalg.eigh(gram)
                v_top = evecs[:, :, -k:].flip(2).to(torch.float32)
                u, _ = torch.linalg.qr(torch.bmm(unfs, v_top), mode="reduced")
                out.extend(u[:, :, :k].unbind(0))
            else:
                gram = torch.bmm(unfs, unfs.transpose(1, 2)).to(torch.float64)
                _, evecs = torch.linalg.eigh(gram)
                out.extend(evecs[:, :, -k:].flip(2).to(torch.float32).unbind(0))
            continue

        unfs_t = unfs.transpose(1, 2)
        Q = q0.unsqueeze(0).expand(L, m, b)
        blocks: list[torch.Tensor] = []
        if T >= D:
            for _ in range(_KRYLOV_STEPS):
                Y = torch.bmm(unfs, Q)
                Q, _ = torch.linalg.qr(torch.bmm(unfs_t, Y), mode="reduced")
                blocks.append(Q)
            K, _ = torch.linalg.qr(torch.cat(blocks, dim=2), mode="reduced")
            YK = torch.bmm(unfs, K)
            YK64 = YK.to(torch.float64)
            B = torch.bmm(YK64.transpose(1, 2), YK64)
            B = 0.5 * (B + B.transpose(1, 2))
            evals, w = torch.linalg.eigh(B)
            lam_top = evals[:, -k:].flip(1).clamp_min(0.0).to(torch.float32)
            w_top = w[:, :, -k:].flip(2).to(torch.float32)
            v_top = torch.bmm(K, w_top)
            av_top = torch.bmm(YK, w_top)
            gv_top = torch.bmm(unfs_t, av_top)
            res = gv_top - v_top * lam_top.unsqueeze(1)
            scale = lam_top.clamp_min(lam_top[:, :1] * 1e-6 + 1e-12)
            max_col_res = (torch.linalg.vector_norm(res, dim=1) / scale).amax(dim=1)
            u_batch, _ = torch.linalg.qr(av_top, mode="reduced")
            chunk_out = list(u_batch[:, :, :k].unbind(0))
        else:
            for _ in range(_KRYLOV_STEPS):
                Z = torch.bmm(unfs_t, Q)
                Q, _ = torch.linalg.qr(torch.bmm(unfs, Z), mode="reduced")
                blocks.append(Q)
            K, _ = torch.linalg.qr(torch.cat(blocks, dim=2), mode="reduced")
            ZK = torch.bmm(unfs_t, K)
            ZK64 = ZK.to(torch.float64)
            B = torch.bmm(ZK64.transpose(1, 2), ZK64)
            B = 0.5 * (B + B.transpose(1, 2))
            evals, w = torch.linalg.eigh(B)
            lam_top = evals[:, -k:].flip(1).clamp_min(0.0).to(torch.float32)
            w_top = w[:, :, -k:].flip(2).to(torch.float32)
            u_top = torch.bmm(K, w_top)
            az_top = torch.bmm(ZK, w_top)
            gu_top = torch.bmm(unfs, az_top)
            res = gu_top - u_top * lam_top.unsqueeze(1)
            scale = lam_top.clamp_min(lam_top[:, :1] * 1e-6 + 1e-12)
            max_col_res = (torch.linalg.vector_norm(res, dim=1) / scale).amax(dim=1)
            chunk_out = list(u_top[:, :, :k].unbind(0))

        bad = (max_col_res > _KRYLOV_TOL).nonzero(as_tuple=False).flatten().tolist()
        for bi in bad:
            chunk_out[bi] = _exact_gram_basis(unfs[bi], k)
        out.extend(chunk_out)

    return out


class AdaptiveGrouping:
    def __init__(
        self,
        alignment_source: AlignmentSource = "k_only",
        threshold: float | None = None,
        k_top: int = 8,
        min_size: int = 2,
        max_size: int = 8,
    ):
        if alignment_source not in ("k_only", "v_only", "joint"):
            raise ValueError(f"unknown alignment_source: {alignment_source}")
        self.alignment_source = alignment_source
        self.threshold = threshold
        self.k_top = k_top
        self.min_size = min_size
        self.max_size = max_size

    def _token_mode_basis(self, X: torch.Tensor) -> torch.Tensor:
        return _batched_token_mode_bases_same_shape([X], self.k_top)[0]

    def _basis_for_layer(self, layer: dict[str, torch.Tensor]) -> torch.Tensor:
        if self.alignment_source == "k_only":
            return self._token_mode_basis(layer["k"])
        if self.alignment_source == "v_only":
            return self._token_mode_basis(layer["v"])
        Uk = self._token_mode_basis(layer["k"])
        Uv = self._token_mode_basis(layer["v"])
        return torch.cat([Uk, Uv], dim=1)

    def _batched_bases(
        self,
        layers: dict[int, dict[str, torch.Tensor]],
        idxs: list[int],
    ) -> list[torch.Tensor] | None:
        if (
            getattr(self._basis_for_layer, "__func__", None) is not _ORIG_BASIS_FOR_LAYER
            or getattr(self._token_mode_basis, "__func__", None) is not _ORIG_TOKEN_MODE_BASIS
        ):
            return None
        if self.alignment_source in ("k_only", "v_only"):
            key = "k" if self.alignment_source == "k_only" else "v"
            xs = [layers[i][key] for i in idxs]
            ref_shape = xs[0].shape
            ref_dev = xs[0].device
            if all(x.shape == ref_shape and x.device == ref_dev for x in xs):
                return _batched_token_mode_bases_same_shape(xs, self.k_top)
            return None
        ks = [layers[i]["k"] for i in idxs]
        vs = [layers[i]["v"] for i in idxs]
        ref_shape = ks[0].shape
        ref_dev = ks[0].device
        if all(x.shape == ref_shape and x.device == ref_dev for x in ks + vs):
            both = _batched_token_mode_bases_same_shape(ks + vs, self.k_top)
            n = len(idxs)
            return [torch.cat([both[i], both[n + i]], dim=1) for i in range(n)]
        return None

    def assign(
        self,
        layers: dict[int, dict[str, torch.Tensor]],
    ) -> list[list[int]]:
        idxs = sorted(layers.keys())
        if len(idxs) <= 1:
            return [idxs]

        bases = self._batched_bases(layers, idxs)
        if bases is None:
            bases = [self._basis_for_layer(layers[i]) for i in idxs]

        if (
            bases[0].shape[1] > 0
            and all(b.shape == bases[0].shape and b.device == bases[0].device for b in bases)
        ):
            stacked = torch.stack(bases, dim=0)
            M = torch.bmm(stacked[:-1].transpose(1, 2), stacked[1:])
            scores = (M.pow(2).sum(dim=(1, 2)) / stacked.shape[2]).tolist()
        else:
            scores = []
            for a, b in zip(bases[:-1], bases[1:]):
                k = min(a.shape[1], b.shape[1])
                M = a[:, :k].T @ b[:, :k]
                scores.append((torch.linalg.norm(M) ** 2).item() / k)

        tau = self.threshold if self.threshold is not None else float(torch.tensor(scores).median())

        groups: list[list[int]] = [[idxs[0]]]
        for layer_pos in range(1, len(idxs)):
            cur = groups[-1]
            score = scores[layer_pos - 1]
            start_new = (score < tau and len(cur) >= self.min_size) or len(cur) >= self.max_size
            if start_new:
                groups.append([idxs[layer_pos]])
            else:
                cur.append(idxs[layer_pos])

        if len(groups) >= 2 and len(groups[-1]) < self.min_size:
            groups[-2].extend(groups[-1])
            groups.pop()
        return groups


_ORIG_TOKEN_MODE_BASIS = AdaptiveGrouping._token_mode_basis
_ORIG_BASIS_FOR_LAYER = AdaptiveGrouping._basis_for_layer


def parse_grouping_id(
    spec: str | AdaptiveGrouping,
    *,
    alignment_source: str = "k_only",
) -> AdaptiveGrouping:
    if isinstance(spec, AdaptiveGrouping):
        return spec
    if spec == "adaptive":
        return AdaptiveGrouping(alignment_source=alignment_source)
    raise ValueError(f"unknown grouping spec: {spec!r}; only 'adaptive' is supported")
