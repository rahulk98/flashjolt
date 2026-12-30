from __future__ import annotations

import torch

from flashjolt.decompositions import Tucker2Partial, Tucker2PartialMode2LowRank
from flashjolt.decompositions.tucker2_partial_lowrank import resolve_q_cap
from flashjolt.integration.config import CompressedCacheConfig


def _make_tensor(seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(2, 4, 256, 64, generator=g, dtype=torch.float32)


def test_shapes_match_baseline() -> None:
    X = _make_tensor()
    ranks = (X.shape[0], X.shape[1], 16, 16)
    base = Tucker2Partial().fit(X, ranks)
    fast = Tucker2PartialMode2LowRank(q_cap=32).fit(X, ranks)
    assert base.core.shape == fast.core.shape
    assert len(base.factors) == len(fast.factors) == 4
    for bF, fF in zip(base.factors, fast.factors):
        assert bF.shape == fF.shape
    assert base.shape == fast.shape
    assert base.ranks == fast.ranks


def test_tail_mass_matches_omitted_frobenius() -> None:
    X = _make_tensor(seed=1)
    decomp = Tucker2PartialMode2LowRank(q_cap=32)
    sigs = decomp.hosvd_singular_values(X)
    S2 = sigs[2]
    cap = decomp.q_cap
    assert S2.shape[0] == cap + 1
    residual_sq = float(S2[-1].to(torch.float64) ** 2)
    head_sq = float((S2[:-1].to(torch.float64) ** 2).sum())
    expected = float(torch.linalg.vector_norm(X).to(torch.float64) ** 2)
    err = abs(head_sq + residual_sq - expected) / expected
    assert err < 1e-3, f"tail-mass invariant violated: rel err {err:.3e}"


def test_footprint_bytes_identical_at_same_ranks() -> None:
    X = _make_tensor(seed=2)
    ranks = (X.shape[0], X.shape[1], 16, 16)
    base = Tucker2Partial().fit(X, ranks)
    fast = Tucker2PartialMode2LowRank(q_cap=32).fit(X, ranks)
    assert base.footprint_bytes(2) == fast.footprint_bytes(2)


def test_reconstruction_error_within_band() -> None:
    X = _make_tensor(seed=3)
    ranks = (X.shape[0], X.shape[1], 16, 16)
    norm_X = float(torch.linalg.vector_norm(X))

    base = Tucker2Partial().fit(X, ranks)
    fast = Tucker2PartialMode2LowRank(q_cap=32).fit(X, ranks)
    err_base = float(torch.linalg.vector_norm(X - base.reconstruct())) / norm_X
    err_fast = float(torch.linalg.vector_norm(X - fast.reconstruct())) / norm_X
    delta = err_fast - err_base
    assert delta < 0.05, (
        f"q32 reconstruction error delta {delta:+.4f} exceeds 0.05 band "
        f"(base={err_base:.4f}, fast={err_fast:.4f})"
    )


def test_alloc_then_fit_reuses_mode2_basis() -> None:
    X = _make_tensor(seed=4)
    decomp = Tucker2PartialMode2LowRank(q_cap=32)
    _ = decomp.hosvd_singular_values(X)
    assert id(X) in decomp._mode2_cache
    _ = decomp.fit(X, (X.shape[0], X.shape[1], 16, 16))
    assert id(X) not in decomp._mode2_cache, (
        "fit() must pop the cached mode-2 basis to free GPU memory"
    )


def test_max_ranks_caps_mode2_at_q_cap() -> None:
    decomp = Tucker2PartialMode2LowRank(q_cap=32)
    shape = (2, 4, 1024, 128)
    ranks = decomp.max_ranks(shape)
    assert ranks[2] == 32
    assert ranks[0] == 2
    assert ranks[1] == 4
    assert ranks[3] == 128


def test_resolve_q_cap_policy() -> None:
    assert resolve_q_cap(2.0) == 32
    assert resolve_q_cap(3.0) == 32
    assert resolve_q_cap(4.0) == 32
    assert resolve_q_cap(5.0) == 64
    assert resolve_q_cap(8.0) == 64
    assert resolve_q_cap(2.0, override=128) == 128
    assert resolve_q_cap(10.0, override=16) == 16


def test_resolve_q_cap_legacy_positional_override() -> None:
    assert resolve_q_cap(2.0, 128) == 128
    assert resolve_q_cap(8.0, 16) == 16
    raised = False
    try:
        resolve_q_cap(2.0, 32, 2048)
    except TypeError:
        raised = True
    assert raised, "seq_len must be keyword-only"


def test_resolve_q_cap_backward_compatible_small_T() -> None:
    for T in (256, 512, 1024):
        assert resolve_q_cap(2.0, seq_len=T) == 32, T
        assert resolve_q_cap(4.0, seq_len=T) == 32, T
        assert resolve_q_cap(5.0, seq_len=T) == 64, T
        assert resolve_q_cap(8.0, seq_len=T) == 64, T


def test_resolve_q_cap_t_aware_growth() -> None:
    assert resolve_q_cap(2.0, seq_len=2048) == 64
    assert resolve_q_cap(2.0, seq_len=4096) == 128
    assert resolve_q_cap(2.0, seq_len=8192) == 256
    assert resolve_q_cap(8.0, seq_len=2048) == 64
    assert resolve_q_cap(8.0, seq_len=4096) == 128
    assert resolve_q_cap(8.0, seq_len=8192) == 256


def test_resolve_q_cap_monotonic_in_T() -> None:
    prev = 0
    for T in (128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768):
        q = resolve_q_cap(3.0, seq_len=T)
        assert q >= prev, (T, q, prev)
        prev = q


def test_resolve_q_cap_hard_max() -> None:
    assert resolve_q_cap(2.0, seq_len=16384) == 512
    assert resolve_q_cap(2.0, seq_len=32768) == 512
    assert resolve_q_cap(2.0, seq_len=1_000_000) == 512


def test_resolve_q_cap_override_wins_over_T() -> None:
    assert resolve_q_cap(2.0, override=16, seq_len=8192) == 16
    assert resolve_q_cap(8.0, override=100, seq_len=32768) == 100


def test_config_bytes_budget_lowrank_requires_qcap() -> None:
    raised = False
    try:
        CompressedCacheConfig(
            target_compression_ratio=None,
            memory_budget_bytes=1024 * 1024,
            decomposition="tucker2_partial_lowrank",
            q_cap=None,
        )
    except ValueError:
        raised = True
    assert raised, "bytes-budget lowrank without q_cap must raise ValueError"


def test_config_bytes_budget_lowrank_with_explicit_qcap_ok() -> None:
    cfg = CompressedCacheConfig(
        target_compression_ratio=None,
        memory_budget_bytes=1024 * 1024,
        decomposition="tucker2_partial_lowrank",
        q_cap=32,
    )
    assert cfg.budget_mode() == "bytes"
    assert cfg.decomposition == "tucker2_partial_lowrank"
    assert cfg.q_cap == 32


def test_config_ratio_budget_lowrank_default_qcap_ok() -> None:
    cfg = CompressedCacheConfig(
        target_compression_ratio=4.0,
        decomposition="tucker2_partial_lowrank",
    )
    assert cfg.q_cap is None
    assert cfg.decomposition == "tucker2_partial_lowrank"


def test_mode3_gram_singvals_match_exact() -> None:
    X = _make_tensor(seed=5)
    gram = Tucker2PartialMode2LowRank(q_cap=32, mode3_gram=True)
    exact = Tucker2PartialMode2LowRank(q_cap=32, mode3_gram=False)
    S3_gram = gram.hosvd_singular_values(X)[3]
    S3_exact = exact.hosvd_singular_values(X)[3]
    assert S3_gram.shape == S3_exact.shape
    rel = float(
        torch.linalg.vector_norm(S3_gram - S3_exact)
        / torch.linalg.vector_norm(S3_exact)
    )
    assert rel < 1e-4, f"Gram vs exact mode-3 spectrum rel diff {rel:.2e}"
    energy = float((S3_gram.to(torch.float64) ** 2).sum())
    expected = float(torch.linalg.vector_norm(X).to(torch.float64) ** 2)
    assert abs(energy - expected) / expected < 1e-5, (
        "trace identity violated: sum(S3^2) != ||X||_F^2"
    )


def test_mode3_gram_fit_matches_exact_svd_fit() -> None:
    X = _make_tensor(seed=6)
    ranks = (X.shape[0], X.shape[1], 16, 16)
    norm_X = float(torch.linalg.vector_norm(X))

    torch.manual_seed(123)
    rec_gram = Tucker2PartialMode2LowRank(q_cap=32, mode3_gram=True).fit(X, ranks)
    torch.manual_seed(123)
    rec_exact = Tucker2PartialMode2LowRank(q_cap=32, mode3_gram=False).fit(X, ranks)

    err_gram = float(torch.linalg.vector_norm(X - rec_gram.reconstruct())) / norm_X
    err_exact = float(torch.linalg.vector_norm(X - rec_exact.reconstruct())) / norm_X
    assert abs(err_gram - err_exact) < 1e-4, (
        f"Gram-fit error {err_gram:.6f} vs exact-fit error {err_exact:.6f}"
    )


def test_mode3_gram_singvals_length_on_degenerate_shape() -> None:
    g = torch.Generator().manual_seed(7)
    X = torch.randn(1, 1, 2, 64, generator=g, dtype=torch.float32)
    gram = Tucker2PartialMode2LowRank(q_cap=32, mode3_gram=True)
    exact = Tucker2PartialMode2LowRank(q_cap=32, mode3_gram=False)
    S3_gram = gram.hosvd_singular_values(X)[3]
    S3_exact = exact.hosvd_singular_values(X)[3]
    assert S3_gram.shape == S3_exact.shape == (2,)
    assert torch.allclose(S3_gram, S3_exact, rtol=1e-4, atol=1e-6)


def test_config_q_cap_must_be_positive() -> None:
    raised = False
    try:
        CompressedCacheConfig(
            target_compression_ratio=4.0,
            decomposition="tucker2_partial_lowrank",
            q_cap=0,
        )
    except ValueError:
        raised = True
    assert raised, "q_cap=0 must raise ValueError"
