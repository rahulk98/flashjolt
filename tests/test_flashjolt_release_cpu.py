from __future__ import annotations

import ast
import io
import logging
import re
import tokenize
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from flashjolt.kernels import kernel as fj_kernel
from flashjolt.kernels import sm80
from flashjolt.kernels import twopass
from flashjolt.kernels.runtime_plan import ZeroSyncDecodeGuards

KERNEL_NAMES = ("sm80_k_scores", "sm80_softmax", "sm80_v_rank", "sm80_v_res", "sm80_epilogue")
ADA_MAX_DYN_SMEM = 101376


@pytest.fixture
def fresh_sm80(monkeypatch, tmp_path):
    monkeypatch.setenv(sm80.CACHE_ENV, str(tmp_path / "cache"))
    monkeypatch.setattr(sm80, "_LIBS", {})
    monkeypatch.setattr(sm80, "_FUNCS", {})
    monkeypatch.setattr(sm80, "_MODULES", {})
    monkeypatch.setattr(sm80, "_SMEM_SET", {})
    monkeypatch.setattr(sm80, "_READY", {})
    monkeypatch.setattr(sm80, "_REASONS", {})
    monkeypatch.setattr(sm80, "_SMS", {})
    return tmp_path / "cache"


def _fake_cuda(monkeypatch, cap=(8, 0)):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda idx=None: cap)


def test_source_is_next_to_the_module_and_defines_all_five_kernels():
    assert sm80.SOURCE_PATH == Path(sm80.__file__).resolve().parent / "flashjolt_sm80.cu"
    src = sm80.SOURCE_PATH.read_text()
    for name in KERNEL_NAMES:
        assert f"{name}_kernel" in src
    assert "sm80_k_scores_kernel_b##B##_m##M##_r##R" in src
    assert "sm80_v_res_kernel_b##B##_r##R" in src
    assert sm80.V_RANK_KERNEL == ("sm80_v_rank_kernel", "DEF_VRANK()")
    assert sm80.EPILOGUE_KERNEL == ("sm80_epilogue_kernel", "DEF_EPI()")
    assert sm80.SOFTMAX_KERNEL == ("sm80_softmax_kernel", "DEF_SM()")
    for _, decl in (sm80.V_RANK_KERNEL, sm80.EPILOGUE_KERNEL, sm80.SOFTMAX_KERNEL):
        assert f"#define {decl}" in src


@pytest.mark.parametrize("bits_k,mode_id,n_rep", [(0, 0, 1), (2, 0, 4), (4, 2, 4), (8, 4, 8)])
def test_kernel_names_follow_the_macro_expansion(bits_k, mode_id, n_rep):
    name, decl = sm80._k_name(bits_k, mode_id, n_rep)
    assert name == f"sm80_k_scores_kernel_b{bits_k}_m{mode_id}_r{n_rep}"
    assert decl == f"DEF_K({bits_k}, {mode_id}, {n_rep})"
    for bv in (2, 4, 8):
        vname, vdecl = sm80._v_res_name(bv, n_rep)
        assert vname == f"sm80_v_res_kernel_b{bv}_r{n_rep}" and vdecl == f"DEF_VR({bv}, {n_rep})"


def test_descriptor_structs_match_the_device_layout():
    import ctypes

    assert ctypes.sizeof(sm80.KDesc) == 80
    assert ctypes.sizeof(sm80.VResDesc) == 32
    assert ctypes.sizeof(sm80.VRankDesc) == 24


def test_pack_vrank_descs_round_trips_on_cpu():
    import ctypes

    rows = [(0x1000, 37, 5, 2), (0x2000, 4096, 313, 9)]
    raw = sm80.pack_vrank_descs(rows, torch.device("cpu"))
    assert raw.dtype == torch.uint8 and raw.numel() == 24 * len(rows)
    back = (sm80.VRankDesc * len(rows)).from_buffer_copy(bytes(raw.tolist()))
    for d, r in zip(back, rows):
        assert (d.uv_ptr, d.T, d.token_rank_v, d.blocks_per_split, d.pad0) == (*r, 0)


def test_every_k_variant_fits_the_ada_shared_memory_limit():
    worst = max(
        sm80.k_smem_bytes(b, m, r) for b in sm80.SUPPORTED_BITS_K for m in range(5) for r in sm80.SUPPORTED_N_REPS
    )
    assert worst <= ADA_MAX_DYN_SMEM
    assert sm80.epilogue_smem_bytes(1024) <= sm80.DEFAULT_SMEM_LIMIT


@pytest.mark.parametrize(
    "n_kv,batch,max_T,sms,expected",
    [(8, 8, 8192, 108, 216), (8, 1, 10, 108, 8), (8, 1, 0, 108, 8), (32, 64, 8192, 108, 192), (1, 1, 64, 108, 1)],
)
def test_k_grid_matches_the_head_lockstep_launcher(n_kv, batch, max_T, sms, expected):
    w_max = max(1, batch * ((max_T + 63) // 64))
    cph = max(1, min(w_max, (2 * sms) // max(1, n_kv)))
    assert sm80.k_grid(n_kv, batch, max_T, sms) == n_kv * cph == expected


def test_cache_dir_resolution(monkeypatch, tmp_path):
    monkeypatch.setenv(sm80.CACHE_ENV, str(tmp_path / "x"))
    assert sm80.cache_dir() == tmp_path / "x"
    monkeypatch.delenv(sm80.CACHE_ENV)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert sm80.cache_dir() == tmp_path / "xdg" / "flashjolt_sm80"
    monkeypatch.delenv("XDG_CACHE_HOME")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    assert sm80.cache_dir() == tmp_path / "home" / ".cache" / "flashjolt_sm80"


def test_cache_key_is_deterministic_and_sensitive_to_every_input():
    base = (b"src", "DEF_K(8, 0, 4)", "sm_80", (8, 0), (12, 1))
    key = sm80.cache_key(*base)
    assert key == sm80.cache_key(*base)
    assert re.fullmatch(r"[0-9a-f]{64}", key)
    variants = [
        (b"src2", *base[1:]),
        (base[0], "DEF_K(8, 0, 5)", *base[2:]),
        (*base[:2], "compute_80", *base[3:]),
        (*base[:3], (8, 6), base[4]),
        (*base[:4], (12, 4)),
    ]
    keys = {sm80.cache_key(*v) for v in variants}
    assert key not in keys and len(keys) == len(variants)
    assert sm80.cache_key(b"ab", "c", *base[2:]) != sm80.cache_key(b"a", "bc", *base[2:])


def test_compile_target_and_binary_suffix(fresh_sm80):
    assert sm80.compile_target((8, 0), ("sm_75", "sm_80")) == "sm_80"
    assert sm80.compile_target((8, 9), ("sm_80",)) == "compute_80"
    assert sm80.compile_target((9, 0), ()) == "compute_80"
    key = "f" * 64
    assert sm80.binary_path("k", key, "sm_80") == fresh_sm80 / f"k_sm_80_{key[:32]}.cubin"
    assert sm80.binary_path("k", key, "compute_80") == fresh_sm80 / f"k_compute_80_{key[:32]}.ptx"


@pytest.mark.parametrize("arches,suffix", [(("sm_80",), ".cubin"), ((), ".ptx")])
def test_binary_compiles_once_then_hits_the_cache(fresh_sm80, monkeypatch, arches, suffix):
    calls = []
    monkeypatch.setattr(sm80, "nvrtc_arches", lambda: arches)
    monkeypatch.setattr(sm80, "nvrtc_version", lambda: (12, 1))
    monkeypatch.setattr(sm80, "_compile", lambda src, target: calls.append(target) or b"BIN-" + target.encode())
    first = sm80._binary("sm80_v_rank_kernel", "DEF_VRANK()", (8, 0))
    second = sm80._binary("sm80_v_rank_kernel", "DEF_VRANK()", (8, 0))
    assert first == second and len(calls) == 1
    files = sorted(p.name for p in fresh_sm80.iterdir())
    assert len(files) == 1 and files[0].endswith(suffix) and not any(f.endswith(".tmp") for f in files)


def test_unwritable_cache_still_returns_the_binary(fresh_sm80, monkeypatch, caplog):
    monkeypatch.setattr(sm80, "nvrtc_arches", lambda: ("sm_80",))
    monkeypatch.setattr(sm80, "nvrtc_version", lambda: (12, 1))
    monkeypatch.setattr(sm80, "_compile", lambda src, target: b"BIN")

    def deny(path, data):
        raise PermissionError("read-only")

    monkeypatch.setattr(sm80, "_atomic_write", deny)
    with caplog.at_level(logging.WARNING, logger=sm80.logger.name):
        assert sm80._binary("sm80_softmax_kernel", "DEF_SM()", (8, 0)) == b"BIN"
    assert "cannot write kernel cache" in caplog.text


def test_cpu_device_never_touches_nvrtc(fresh_sm80, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("nvrtc loaded on a CPU path")

    monkeypatch.setattr(sm80, "_nvrtc", boom)
    monkeypatch.setattr(sm80, "_function", boom)
    cpu = torch.device("cpu")
    assert not sm80.arch_ok(cpu)
    assert not sm80.prepare_k(8, "int8x3", 4, cpu)
    assert not sm80.prepare_v_res(4, 4, cpu)
    assert not sm80.prepare_v_rank(cpu)
    assert not sm80.prepare_epilogue(cpu)
    assert not sm80.prepare_softmax(cpu)


def test_pre_ampere_gpu_falls_back_without_compiling(fresh_sm80, monkeypatch):
    _fake_cuda(monkeypatch, cap=(7, 5))
    monkeypatch.setattr(sm80, "_function", lambda *a, **k: pytest.fail("compiled on sm_75"))
    dev = torch.device("cuda", 0)
    assert not sm80.prepare_k(8, "int8x3", 4, dev)
    assert not sm80.prepare_v_res(8, 4, dev)
    assert not sm80.prepare_v_rank(dev)
    assert not sm80.prepare_epilogue(dev)
    assert not sm80.prepare_softmax(dev)


@pytest.mark.parametrize(
    "bits_k,rot_mode,n_rep", [(3, "int8x3", 4), (8, "bogus", 4), (8, "int8x3", 9), (4, "int8x3", 0)],
)
def test_unsupported_k_configs_are_rejected_before_compiling(fresh_sm80, monkeypatch, bits_k, rot_mode, n_rep):
    _fake_cuda(monkeypatch)
    monkeypatch.setattr(sm80, "_function", lambda *a, **k: pytest.fail("compiled an unsupported config"))
    assert not sm80.prepare_k(bits_k, rot_mode, n_rep, torch.device("cuda", 0))


def test_missing_nvrtc_falls_back_once_and_records_the_reason(fresh_sm80, monkeypatch, caplog):
    _fake_cuda(monkeypatch)
    monkeypatch.setattr(sm80, "_nvrtc_candidates", lambda: ["/nonexistent/libnvrtc.so.12"])
    tried = []
    real = sm80._nvrtc

    def counting():
        tried.append(1)
        return real()

    monkeypatch.setattr(sm80, "_nvrtc", counting)
    dev = torch.device("cuda", 0)
    with caplog.at_level(logging.WARNING, logger=sm80.logger.name):
        assert not sm80.prepare_k(8, "int8x3", 4, dev)
        assert not sm80.prepare_k(8, "int8x3", 4, dev)
        assert not sm80.prepare_v_rank(dev)
        assert not sm80.prepare_v_rank(dev)
    assert len(tried) == 2
    reasons = sm80.unavailable_reasons()
    assert "Sm80Unavailable" in reasons["sm80_k_scores_kernel_b8_m0_r4"]
    assert "libnvrtc not loadable" in reasons["sm80_v_rank_kernel"]
    assert caplog.text.count("using Triton") == 2


def test_missing_driver_falls_back(fresh_sm80, monkeypatch):
    _fake_cuda(monkeypatch)
    monkeypatch.setattr(sm80, "_binary", lambda name, decl, cap: b"BIN")

    def no_driver():
        raise sm80.Sm80Unavailable("libcuda.so.1 not loadable")

    monkeypatch.setattr(sm80, "_driver", no_driver)
    assert not sm80.prepare_softmax(torch.device("cuda", 0))
    assert not sm80.prepare_v_res(8, 4, torch.device("cuda", 0))


def test_successful_prepare_is_cached_per_device_and_kernel(fresh_sm80, monkeypatch):
    _fake_cuda(monkeypatch)
    built = []
    monkeypatch.setattr(sm80, "_function", lambda name, decl, device, smem: built.append((name, device.index, smem)))
    for _ in range(3):
        assert sm80.prepare_k(8, "int8x3", 4, torch.device("cuda", 0))
        assert sm80.prepare_epilogue(torch.device("cuda", 0))
    assert sm80.prepare_k(8, "int8x3", 4, torch.device("cuda", 1))
    assert [b[:2] for b in built] == [
        ("sm80_k_scores_kernel_b8_m0_r4", 0), ("sm80_epilogue_kernel", 0), ("sm80_k_scores_kernel_b8_m0_r4", 1),
    ]
    assert built[0][2] == sm80.k_smem_bytes(8, 0, 4)


def _sm80_attrs_used(tree: ast.AST) -> set[str]:
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute):
            base = n.value
            name = base.id if isinstance(base, ast.Name) else getattr(base, "attr", None)
            if name in ("sm80", "_sm80"):
                out.add(n.attr)
    return out


def test_twopass_only_calls_sm80_api_that_exists_and_gates_every_kernel():
    src = Path(twopass.__file__).read_text()
    tree = ast.parse(src)
    used = _sm80_attrs_used(tree)
    assert used and all(hasattr(sm80, a) for a in used), sorted(a for a in used if not hasattr(sm80, a))
    for kernel in ("k_scores", "v_res", "v_rank", "epilogue", "softmax"):
        assert f"launch_{kernel}" in used
    for gate in ("prepare_k", "prepare_v_res", "prepare_v_rank", "prepare_epilogue", "prepare_softmax"):
        assert gate in used
    assert not re.search(r"hasattr\([^)]*sm80", src)
    assert "importlib" not in src and "sys.path" not in src
    assert twopass._get_sm80() is sm80


class _FakeSm80:
    ROT_MODE_MAP = sm80.ROT_MODE_MAP
    SUPPORTED_N_REPS = sm80.SUPPORTED_N_REPS

    def __init__(self, ok: bool):
        self.ok = ok
        self.calls = []

    def prepare_k(self, *args):
        self.calls.append(("k", args))
        return self.ok

    def prepare_v_res(self, *args):
        self.calls.append(("v", args))
        return self.ok


def _c0(q=torch.bfloat16, cos=torch.float32, scale=torch.float32):
    return SimpleNamespace(
        query=torch.empty(0, dtype=q), cos=torch.empty(0, dtype=cos), sin=torch.empty(0, dtype=cos),
        residual_k=SimpleNamespace(scale=torch.empty(0, dtype=scale)),
        residual_v=SimpleNamespace(scale=torch.empty(0, dtype=scale)),
    )


@pytest.mark.parametrize("n_rep", [1, 2, 4, 5, 8])
def test_twopass_sm80_gates_defer_to_prepare(monkeypatch, n_rep):
    monkeypatch.setattr(twopass, "_sm80_arch_ok", lambda d: d.type == "cuda")
    dev = torch.device("cuda", 0)
    ok, bad = _FakeSm80(True), _FakeSm80(False)
    assert twopass._can_sm80_k(ok, dev, 128, n_rep, 8, "int8x3", True, _c0())
    assert not twopass._can_sm80_k(bad, dev, 128, n_rep, 8, "int8x3", True, _c0())
    assert ok.calls[0] == ("k", (8, "int8x3", n_rep, dev))
    assert twopass._can_sm80_v(ok, dev, 128, n_rep, 4, _c0())
    assert not twopass._can_sm80_v(bad, dev, 128, n_rep, 4, _c0())
    probe = _FakeSm80(True)
    assert not twopass._can_sm80_k(probe, dev, 64, n_rep, 8, "int8x3", True, _c0())
    assert not twopass._can_sm80_k(probe, dev, 128, n_rep, 8, "int8x3", False, _c0())
    assert not twopass._can_sm80_k(probe, dev, 128, n_rep, 8, "int8x3", True, _c0(q=torch.float16))
    assert not twopass._can_sm80_k(probe, torch.device("cpu"), 128, n_rep, 8, "int8x3", True, _c0())
    assert not twopass._can_sm80_v(probe, dev, 64, n_rep, 4, _c0())
    assert probe.calls == []


def _chunk(k_sm80=1, k_tri=0, vr=(True,), vrk=True, epi=True, max_T=64):
    return SimpleNamespace(
        sm80_k_launches=[0] * k_sm80, triton_k_launches=[0] * k_tri,
        vr_launches=[SimpleNamespace(use_sm80=u) for u in vr],
        vrk_desc_dev=None if vrk is None else object(), vrk_sm80=bool(vrk), epi_sm80=epi, max_T=max_T,
    )


@pytest.mark.parametrize(
    "chunks,expected",
    [
        ([_chunk(), _chunk()], "twopass_sm80"),
        ([_chunk(vrk=None)], "twopass_sm80"),
        ([_chunk(), _chunk(epi=False)], "twopass_mixed"),
        ([_chunk(vrk=False)], "twopass_mixed"),
        ([_chunk(vr=(True, False))], "twopass_mixed"),
        ([_chunk(k_sm80=0, k_tri=1, vr=(False,), vrk=False, epi=False)], "twopass_triton"),
        ([_chunk(k_sm80=0, vr=(), vrk=None, epi=True, max_T=0)], "twopass_triton"),
    ],
)
def test_plan_engine_counts_all_five_kernels(chunks, expected):
    assert twopass.plan_engine(SimpleNamespace(chunks=chunks)) == expected


def test_kernel_plan_engine_delegates_to_twopass(monkeypatch):
    monkeypatch.setattr(fj_kernel, "_get_twopass_module", lambda: twopass)
    plan = SimpleNamespace(twopass_plan=SimpleNamespace(chunks=[_chunk()]), device=torch.device("cuda", 0))
    assert fj_kernel.plan_engine(plan) == "twopass_sm80"
    assert fj_kernel.plan_engine(SimpleNamespace(twopass_plan=None, device=torch.device("cpu"))) == "reference_cpu"


@pytest.mark.parametrize("batch,max_t,expected", [(8, 8192, 8), (47, 8192, 16), (67, 8192, 16), (1, 32768, 1),
                                                   (16, 32768, 4), (3, 200000, 1), (128, 1024, 128)])
def test_chunk_size_bounds_the_per_chunk_workspace(batch, max_t, expected):
    b_c = twopass._chunk_size(batch, max_t)
    assert b_c == expected
    assert b_c == 1 or b_c * max_t <= 16 * 8192


def test_cuda_always_uses_twopass_and_legacy_is_removed():
    assert not hasattr(fj_kernel, "ENGINE_ENV")
    assert not hasattr(fj_kernel, "_fused_decode_kernel")
    assert not hasattr(fj_kernel, "_fused_decode_reduce_kernel")
    assert not hasattr(fj_kernel, "_fused_decode_qrope_kernel")
    assert fj_kernel.plan_engine(SimpleNamespace(twopass_plan=None, device=torch.device("cpu"))) == "reference_cpu"


def test_handle_shares_one_absorbed_core_across_layers_of_a_group():
    from helpers import make_rope

    from flashjolt.integration import CompressedCacheConfig, CompressedKVCache

    cache = CompressedKVCache(
        CompressedCacheConfig(target_compression_ratio=2.0, grouping="adaptive"), model=None, attach=False
    )
    g = torch.Generator().manual_seed(0)
    for i in range(2):
        cache.inject_prefill_layer(i, torch.randn(1, 2, 48, 32, generator=g), torch.randn(1, 2, 48, 32, generator=g))
    cos, sin = make_rope(48, 32)
    cache.inject_prefill_cos_sin(cos[None], sin[None])
    cache.force_compress()
    a, b = cache.flashjolt_factor_handle(0), cache.flashjolt_factor_handle(1)
    assert a.tucker_k.absorbed is b.tucker_k.absorbed
    assert a.tucker_k.absorbed.shape == (2, 2, a.tucker_k.token_rank, 32)
    cache.reset()
    assert not cache._absorbed_k


def test_absorbed_core_equals_core_times_feature_factor():
    from helpers import make_tucker

    g = torch.Generator().manual_seed(0)
    t = make_tucker(3, 2, 10, 16, 4, 6, g)
    expected = torch.stack([
        torch.stack([t.core[s, h] @ t.feature_factor.T for h in range(2)]) for s in range(3)
    ])
    torch.testing.assert_close(t.absorbed_core(), expected)


def test_dispatch_kwargs_default_to_auto_and_exact_int8x3(monkeypatch):
    monkeypatch.delenv(fj_kernel.BACKEND_ENV, raising=False)
    monkeypatch.delenv(fj_kernel.ROT_MODE_ENV, raising=False)
    bf = SimpleNamespace(
        token_factor=torch.empty(0, dtype=torch.bfloat16), absorbed_core=lambda: torch.empty(0, dtype=torch.bfloat16),
    )
    fp = SimpleNamespace(
        token_factor=torch.empty(0, dtype=torch.float32), absorbed_core=lambda: torch.empty(0, dtype=torch.float32),
    )
    assert fj_kernel._twopass_dispatch_kwargs("ieee", bf, bf) == {"backend": "auto", "rot_mode": "int8x3"}
    assert fj_kernel._twopass_dispatch_kwargs("ieee", fp, fp) == {"backend": "auto", "rot_mode": None}
    assert fj_kernel._twopass_dispatch_kwargs("tf32", bf, bf)["rot_mode"] is None
    monkeypatch.setenv(fj_kernel.BACKEND_ENV, "triton")
    monkeypatch.setenv(fj_kernel.ROT_MODE_ENV, "fp16x2")
    assert fj_kernel._twopass_dispatch_kwargs("ieee", bf, bf) == {"backend": "triton", "rot_mode": "fp16x2"}


def _callee_names(fn: ast.AST) -> list[str]:
    out = []
    for n in ast.walk(fn):
        if isinstance(n, ast.Call):
            f = n.func
            out.append(f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else "")
    return out


def _function(tree: ast.AST, name: str) -> ast.AST:
    return next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)


SYNCING_CALLS = {"item", "cpu", "tolist", "numpy", "synchronize", "nonzero", "bool", "int", "float"}


def test_fused_hot_path_has_no_host_syncs_and_uses_the_cached_plan():
    from flashjolt.integration import flashjolt_attention

    tree = ast.parse(Path(flashjolt_attention.__file__).read_text())
    fused = _callee_names(_function(tree, "_fused_forward"))
    wrapped = _callee_names(_function(tree, "wrapped_forward"))
    assert not SYNCING_CALLS & set(fused), SYNCING_CALLS & set(fused)
    assert not SYNCING_CALLS & set(wrapped), SYNCING_CALLS & set(wrapped)
    assert "fused_decode_attention_planned" in fused and "prepare_layer_plan" in fused
    assert "fused_decode_attention" not in fused
    assert "_mask_is_trivial_causal" not in wrapped and "check_mask" in wrapped
    assert "check_position" in fused


class _MaskProbe:
    def __init__(self, ok=True):
        self.evals = 0
        self.ok = ok
        self._version = 0

    def __eq__(self, other):
        self.evals += 1
        return SimpleNamespace(all=lambda: torch.tensor(self.ok))

    __hash__ = object.__hash__


def test_mask_guard_evaluates_each_mask_once_per_version():
    g = ZeroSyncDecodeGuards()
    assert all(g.check_mask(i, None) for i in range(32))
    step1, step2 = _MaskProbe(), _MaskProbe()
    assert all(g.check_mask(i, step1) for i in range(32))
    assert all(g.check_mask(i, step1) for i in range(32))
    assert step1.evals == 1
    step1._version += 1
    assert g.check_mask(0, step1) and step1.evals == 2
    assert all(g.check_mask(i, step2) for i in range(32)) and step2.evals == 1
    padded = _MaskProbe(ok=False)
    assert not g.check_mask(0, padded) and not g.check_mask(5, padded) and padded.evals == 1


class _PosProbe:
    def __init__(self, value):
        self.reads = 0
        self.value = value

    def __getitem__(self, idx):
        self.reads += 1
        return torch.tensor(self.value)


def test_position_guard_reads_position_ids_once_per_prompt():
    g = ZeroSyncDecodeGuards()
    probe = _PosProbe(100)
    assert g.check_position(0, probe, 100) == 100
    for step in range(1, 5):
        assert g.check_position(0, probe, 100 + step) == 100 + step
        for layer in range(1, 4):
            assert g.check_position(layer, probe, 100 + step) == 100 + step
    assert probe.reads == 1
    assert g.check_position(0, None, 200) == 200
    g.reset()
    with pytest.raises(RuntimeError, match="position_ids required"):
        g.check_position(0, None, 7)
    with pytest.raises(RuntimeError, match="query_position"):
        g.check_position(0, _PosProbe(9), 7)


def test_clear_prompt_state_keeps_the_defer_flag_and_resets_guards():
    from flashjolt.integration.flashjolt_attention import FlashJoltInstallation, _RuntimeState

    state = _RuntimeState(cache=None, apply_rotary_pos_emb=None, signature_ok=True, signature_reason="", num_layers=2)
    state.defer_nonfinite = True
    state.layer_plans[0] = object()
    state.engines.update({"twopass_sm80", "twopass_mixed"})
    state.guards.check_position(0, _PosProbe(3), 3)
    inst = FlashJoltInstallation([], state)
    assert inst.engine() == "mixed:twopass_mixed,twopass_sm80"
    inst.clear_prompt_state()
    assert state.defer_nonfinite and not state.layer_plans and inst.engine() is None
    assert not state.guards._position_verified


def _old_pack(codes, bits):
    if bits == 8:
        return codes.reshape(-1).to(torch.uint8)
    vpb = 8 // bits
    flat = codes.reshape(-1).to(torch.int32) + (1 << (bits - 1))
    pad = (-flat.numel()) % vpb
    if pad:
        flat = torch.cat([flat, flat.new_zeros(pad)])
    grouped = flat.reshape(-1, vpb)
    shifts = torch.tensor([bits * i for i in range(vpb)], dtype=torch.int32)
    return (grouped << shifts).sum(dim=1).to(torch.uint8)


def _old_unpack(packed, bits, numel):
    if bits == 8:
        return packed[:numel].to(torch.int8)
    vpb = 8 // bits
    p = packed.to(torch.int32)
    parts = [(p >> (bits * i)) & ((1 << bits) - 1) for i in range(vpb)]
    return (torch.stack(parts, dim=1).reshape(-1)[:numel] - (1 << (bits - 1))).to(torch.int8)


@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize("numel", [1, 7, 128, 1001])
def test_track_b_pack_unpack_is_bit_identical_to_the_original(bits, numel):
    from flashjolt.residuals._quant import pack, unpack

    g = torch.Generator().manual_seed(bits * 1000 + numel)
    lo, hi = (-128, 128) if bits == 8 else (-(1 << (bits - 1)), 1 << (bits - 1))
    codes = torch.randint(lo, hi, (numel,), generator=g, dtype=torch.int8)
    packed = pack(codes, bits)
    assert torch.equal(packed, _old_pack(codes, bits))
    assert torch.equal(unpack(packed, bits, numel), _old_unpack(packed, bits, numel))
    assert torch.equal(unpack(packed, bits, numel), codes)


def test_track_b_shared_rotation_equals_a_fresh_qr():
    from flashjolt.residuals.jl_rotated import JLRotatedResidual

    a, b, c = JLRotatedResidual(4, seed=3), JLRotatedResidual(8, seed=3), JLRotatedResidual(4, seed=4)
    qa = a._rotation(64, "cpu", torch.float32)
    gen = torch.Generator(device="cpu").manual_seed(3)
    fresh, _ = torch.linalg.qr(torch.randn(64, 64, generator=gen))
    assert torch.equal(qa, fresh)
    assert b._rotation(64, torch.device("cpu"), torch.float32) is qa
    assert not torch.equal(c._rotation(64, "cpu", torch.float32), qa)
    assert torch.equal(a._kernel_rotation(64, "cpu", torch.float32), qa)


def test_track_b_rebuild_reassociation_matches_the_original_order():
    from flashjolt.kernels.layout import TuckerGroupFactors
    from flashjolt.kernels.rebuild import _pre_rope

    g = torch.Generator().manual_seed(0)
    n_slots, n_kv, rt, rf, T, d = 3, 4, 6, 10, 33, 16
    core = torch.randn(n_slots, n_kv, rt, rf, generator=g, dtype=torch.float64)
    tf = torch.randn(T, rt, generator=g, dtype=torch.float64)
    ff = torch.randn(d, rf, generator=g, dtype=torch.float64)
    tucker = TuckerGroupFactors(core, tf, ff)
    for slot in range(n_slots):
        c = core[slot].permute(1, 0, 2).reshape(rt, n_kv * rf)
        old = ((tf @ c).reshape(T * n_kv, rf) @ ff.T).reshape(T, n_kv, d).permute(1, 0, 2)
        torch.testing.assert_close(_pre_rope(tucker, None, slot), old, rtol=1e-12, atol=1e-12)


def test_track_b_identity_prefix_reconstruction_matches_full_tucker():
    from flashjolt.decompositions.base import Tucker4DApproximation

    g = torch.Generator().manual_seed(1)
    G, H, T, d, rt, rf = 3, 4, 20, 16, 5, 7
    core = torch.randn(G, H, rt, rf, generator=g)
    u2 = torch.linalg.qr(torch.randn(T, rt, generator=g))[0]
    u3 = torch.linalg.qr(torch.randn(d, rf, generator=g))[0]

    def approx(flag):
        return Tucker4DApproximation(
            core=core.clone(), factors=[torch.eye(G), torch.eye(H), u2.clone(), u3.clone()],
            ranks=(G, H, rt, rf), shape=(G, H, T, d), orig_dtype=torch.float32, _identity_prefix=flag,
        )

    fast, full = approx(True), approx(False)
    ref = full.reconstruct()
    torch.testing.assert_close(fast.reconstruct(), ref, rtol=1e-5, atol=1e-5)
    for s in range(G):
        torch.testing.assert_close(fast.reconstruct_slot(s), ref[s], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(full.reconstruct_slot(s), ref[s], rtol=0, atol=0)


def test_track_b_unfoldings_match_tensorly_exactly():
    import tensorly as tl

    tl.set_backend("pytorch")
    X = torch.randn(2, 3, 5, 7, generator=torch.Generator().manual_seed(2))
    assert torch.equal(X.movedim(2, 0).reshape(X.shape[2], -1), tl.unfold(X, 2))
    assert torch.equal(X.reshape(-1, X.shape[-1]).T, tl.unfold(X, 3))


def _svd_basis(X, k_top):
    T = X.shape[1]
    unf = X.permute(1, 0, 2).reshape(T, -1).to(torch.float32)
    k = min(k_top, T, unf.shape[1])
    return torch.linalg.svd(unf, full_matrices=False)[0][:, :k]


def _planted_layers(n_layers, n_h, T, d_h, rank, n_groups, seed):
    g = torch.Generator().manual_seed(seed)
    bases = [torch.linalg.qr(torch.randn(T, rank, generator=g))[0] for _ in range(n_groups)]
    layers = {}
    for i in range(n_layers):
        U = bases[i * n_groups // n_layers]
        sig = torch.linspace(10.0, 3.0, rank)
        mix = torch.randn(rank, n_h * d_h, generator=g)
        x = (U * sig) @ mix / (n_h * d_h) ** 0.5 + 0.05 * torch.randn(T, n_h * d_h, generator=g)
        x = x.reshape(T, n_h, d_h).permute(1, 0, 2).contiguous()
        layers[i] = {"k": x, "v": x.flip(-1).contiguous()}
    return layers


@pytest.mark.parametrize(
    "T,n_h,d_h,k_top,source",
    [(48, 2, 16, 8, "k_only"), (256, 4, 64, 8, "k_only"), (320, 2, 64, 8, "joint"), (96, 4, 64, 4, "v_only")],
)
def test_track_b_adaptive_grouping_matches_the_exact_svd_reference(T, n_h, d_h, k_top, source):
    from flashjolt.grouping import adaptive

    class SvdReference(adaptive.AdaptiveGrouping):
        def _token_mode_basis(self, X):
            return _svd_basis(X, self.k_top)

    layers = _planted_layers(12, n_h, T, d_h, k_top, 3, seed=T + k_top)
    new = adaptive.AdaptiveGrouping(alignment_source=source, k_top=k_top, min_size=2, max_size=6)
    ref = SvdReference(alignment_source=source, k_top=k_top, min_size=2, max_size=6)
    assert ref._batched_bases(layers, sorted(layers)) is None
    assert new.assign(layers) == ref.assign(layers)
    key = "v" if source == "v_only" else "k"
    for i in (0, 5, 11):
        a = adaptive._batched_token_mode_bases_same_shape([layers[i][key]], k_top)[0]
        b = _svd_basis(layers[i][key], k_top)
        torch.testing.assert_close(a @ a.T, b @ b.T, rtol=0, atol=1e-4)


def test_release_tree_hygiene():
    root = Path(__file__).resolve().parents[1]
    targets = sorted(
        list((root / "src" / "flashjolt").rglob("*.py"))
        + list((root / "src" / "flashjolt").rglob("*.cu"))
        + list((root / "tests").rglob("*.py"))
    )
    assert targets
    for path in targets:
        text = path.read_text()
        rel = str(path.relative_to(root))
        assert text.isascii(), rel
        if path.suffix == ".py":
            tree = ast.parse(text)
            for node in ast.walk(tree):
                if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    assert ast.get_docstring(node) is None, (rel, getattr(node, "name", "<module>"))
            toks = tokenize.generate_tokens(io.StringIO(text).readline)
            assert not [t for t in toks if t.type == tokenize.COMMENT], rel
        else:
            assert "//" not in text and "/*" not in text, rel


class _Factors:
    pass


def _fake_call(tucker_k, slot):
    return SimpleNamespace(
        tucker_k=tucker_k, tucker_v=_Factors(), residual_k=None, residual_v=None, slot=slot,
        cos=_Factors(), sin=_Factors(),
    )


def _plan_builder(monkeypatch):
    built = []

    def fake_prepare(calls, n_rep, **kw):
        built.append(calls[0].slot)
        return SimpleNamespace(refs=twopass._call_refs(calls), static_sig=("sig",))

    monkeypatch.setattr(twopass, "prepare_twopass_plan", fake_prepare)
    monkeypatch.setattr(twopass, "_static_signature", lambda calls: ("sig",))
    monkeypatch.setattr(twopass, "_PLAN_CACHE", {})
    return built


def test_unbatched_loop_reuses_plans_beyond_the_old_global_lru(monkeypatch):
    import gc

    built = _plan_builder(monkeypatch)
    n_seq, n_groups, layers_per_group = 16, 8, 4
    anchors = [[_Factors() for _ in range(n_groups)] for _ in range(n_seq)]
    calls = [[_fake_call(anchors[s][layer // layers_per_group], layer % layers_per_group)
              for layer in range(n_groups * layers_per_group)] for s in range(n_seq)]
    assert n_seq * n_groups * layers_per_group > twopass._PLAN_CACHE_MAX
    for _ in range(3):
        for layer in range(n_groups * layers_per_group):
            for s in range(n_seq):
                twopass._get_or_build_plan([calls[s][layer]], 4, True, torch.float32, "ieee", "int8x3", "auto")
    assert len(built) == n_seq * n_groups * layers_per_group
    assert len(twopass._PLAN_CACHE) == n_seq * n_groups
    del calls, anchors
    gc.collect()
    assert twopass._PLAN_CACHE == {}


def test_plan_is_rebuilt_when_the_factor_object_changes(monkeypatch):
    built = _plan_builder(monkeypatch)
    a = _Factors()
    c1 = _fake_call(a, 0)
    p1 = twopass._get_or_build_plan([c1], 4, True, torch.float32, "ieee", None, "auto")
    assert twopass._get_or_build_plan([c1], 4, True, torch.float32, "ieee", None, "auto") is p1
    c2 = _fake_call(a, 0)
    assert twopass._get_or_build_plan([c2], 4, True, torch.float32, "ieee", None, "auto") is not p1
    assert len(built) == 2
    twopass.clear_plan_cache()
    del a, c1, c2


def test_scratch_isolates_streams_and_active_pool(monkeypatch):
    monkeypatch.setattr(twopass, "_SCRATCH_CACHE", {})
    dev = torch.device("cpu")
    pool_a: dict = {}
    pool_b: dict = {}
    with twopass.use_scratch_pool(pool_a):
        a1 = twopass._scratch(dev, "logits", 16, torch.float32)
        a2 = twopass._scratch(dev, "logits", 16, torch.float32)
        assert a1.data_ptr() == a2.data_ptr()
    with twopass.use_scratch_pool(pool_b):
        b1 = twopass._scratch(dev, "logits", 16, torch.float32)
        assert b1.data_ptr() != a1.data_ptr()
    retained: list[torch.Tensor] = []
    c1 = twopass._scratch(dev, "logits", 16, torch.float32, retain=retained)
    c2 = twopass._scratch(dev, "logits", 64, torch.float32)
    assert c2.data_ptr() != c1.data_ptr()
    assert len(retained) == 1 and retained[0].data_ptr() == c1.data_ptr()


def test_pinned_descriptor_waits_for_slot_event_before_reuse(monkeypatch):
    events = []

    class FakeEvent:
        def __init__(self):
            self.recorded = 0
            self.synced = 0
            events.append(self)

        def record(self, stream=None):
            self.recorded += 1

        def synchronize(self):
            self.synced += 1

    monkeypatch.setattr(torch.cuda, "Event", FakeEvent)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: "stream0")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    p = twopass._PinnedI64([[1, 2], [3, 4]], [], torch.device("cpu"), slots=2)
    p.device = torch.device("cuda", 0)
    p.slots = 2
    p.hosts = [torch.zeros((2, 2), dtype=torch.int64) for _ in range(2)]
    p.dev = torch.zeros((2, 2), dtype=torch.int64)
    p.events = [FakeEvent(), FakeEvent()]
    p.pending = [True, False]
    p.slot = 0
    h1 = p.next_host()
    assert p.slot == 1 and p.events[1].synced == 0
    assert h1.shape == (2, 2)
    p.sync_dev()
    assert p.events[1].recorded == 1 and p.pending[1] is True
    p.next_host()
    assert p.slot == 0 and p.events[0].synced == 1 and p.pending[0] is False


def test_inference_mode_tensors_do_not_crash_version_checks():
    from flashjolt.kernels.runtime_plan import ZeroSyncDecodeGuards

    with torch.inference_mode():
        rot = torch.eye(8, dtype=torch.float32)
        entry = twopass._get_rot_entry(rot)
        assert entry["r"].shape == (8, 8)
        cos = torch.ones((4, 8), dtype=torch.float32)
        sin = torch.zeros((4, 8), dtype=torch.float32)
        assert twopass._is_cos_sym(cos, sin) is True
        guards = ZeroSyncDecodeGuards()
        mask = torch.zeros((1, 1, 1, 4), dtype=torch.float32)
        assert guards.check_mask(0, mask) is True
        mask[0, 0, 0, 0] = -1.0
        assert guards.check_mask(0, mask) is False


def test_align_tail_pair_canonicalizes_mismatched_head_strides():
    tk = torch.arange(2 * 1 * 4, dtype=torch.float32).reshape(2, 1, 4)
    tv_backing = torch.arange(2 * 32 * 4, dtype=torch.float32).reshape(2, 32, 4)
    tv = tv_backing[:, :1, :]
    assert tk.stride(0) != tv.stride(0)
    ak, av, sh = twopass._align_tail_pair(tk, tv, batched=False)
    assert ak.stride(0) == av.stride(0) == sh
    assert torch.equal(ak, tk) and torch.equal(av, tv)

    tk4 = torch.arange(2 * 2 * 1 * 4, dtype=torch.float32).reshape(2, 2, 1, 4)
    tv4_backing = torch.arange(2 * 2 * 32 * 4, dtype=torch.float32).reshape(2, 2, 32, 4)
    tv4 = tv4_backing[:, :, :1, :]
    assert tk4.stride(1) != tv4.stride(1)
    ak4, av4, sh4 = twopass._align_tail_pair(tk4, tv4, batched=True)
    assert ak4.stride(1) == av4.stride(1) == sh4
    assert torch.equal(ak4, tk4) and torch.equal(av4, tv4)


def test_importing_flashjolt_reference_first_has_no_circular_import():
    import subprocess
    import sys

    root = Path(__file__).resolve().parent.parent
    result = subprocess.run(
        [sys.executable, "-c", "import flashjolt.kernels.reference as r; assert callable(r.reconstruct_dense)"],
        cwd=str(root),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_reconstruct_dense_matches_tucker4d_reconstruct_on_large_outliers():
    from flashjolt.decompositions.tucker2_partial import Tucker2Partial
    from flashjolt.kernels.layout import canonicalize_tucker_factors
    from flashjolt.kernels.reference import reconstruct_dense

    g = torch.Generator().manual_seed(0)
    x = torch.randn(1, 8, 142, 128, generator=g, dtype=torch.float32) * 30.0
    approx = Tucker2Partial().fit(x, (1, 8, 32, 64))
    tucker = canonicalize_tucker_factors(approx.core, approx.factors[2], approx.factors[3])
    expected = approx.reconstruct()[0]
    got = reconstruct_dense(tucker, None, 0)
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-6)


def test_sm80_supports_2bit_k_and_v_and_p4_rot_permutation(fresh_sm80, monkeypatch):
    from types import SimpleNamespace
    from flashjolt.residuals._quant import pack, unpack

    assert 2 in sm80.SUPPORTED_BITS_K
    assert 2 in sm80.SUPPORTED_BITS_V
    _fake_cuda(monkeypatch)
    built = []
    monkeypatch.setattr(sm80, "_function", lambda name, decl, device, smem: built.append((name, decl, smem)))
    dev = torch.device("cuda", 0)
    assert sm80.prepare_k(2, "int8x3", 4, dev)
    assert sm80.prepare_k(2, "fp16x2", 4, dev)
    assert sm80.prepare_v_res(2, 4, dev)
    assert sm80.prepare_v_res(2, 8, dev)
    assert ("sm80_k_scores_kernel_b2_m0_r4", "DEF_K(2, 0, 4)", sm80.k_smem_bytes(2, 0, 4)) in built
    assert ("sm80_v_res_kernel_b2_r4", "DEF_VR(2, 4)", 0) in built
    assert ("sm80_v_res_kernel_b2_r8", "DEF_VR(2, 8)", 0) in built

    c0 = SimpleNamespace(
        query=torch.empty(1, dtype=torch.bfloat16),
        cos=torch.empty(1, dtype=torch.bfloat16),
        sin=torch.empty(1, dtype=torch.bfloat16),
        residual_k=SimpleNamespace(scale=torch.empty(1, dtype=torch.float32)),
        residual_v=SimpleNamespace(scale=torch.empty(1, dtype=torch.float32)),
    )
    assert twopass._can_sm80_k(sm80, dev, 128, 4, 2, "int8x3", True, c0)
    assert twopass._can_sm80_v(sm80, dev, 128, 4, 2, c0)

    g = torch.Generator().manual_seed(7)
    rot = torch.randn(128, 128, generator=g, dtype=torch.float32)
    codes = torch.randint(-2, 2, (4, 128), generator=g, dtype=torch.int8)
    packed = pack(codes, 2).reshape(4, 32)
    unpacked = unpack(packed.reshape(-1), 2, 4 * 128).reshape(4, 128).float()
    ref = unpacked @ rot

    p4_codes = torch.cat(
        [((packed.int() >> (2 * s)) & 0x03) - 2 for s in range(4)],
        dim=1,
    ).float()
    for s in range(4):
        b_all = torch.arange(256, dtype=torch.int32)
        tw = (((b_all >> (2 * s)) & 0x03) + 0x7E) ^ 0x80
        tw_signed = torch.where(tw >= 128, tw - 256, tw)
        assert torch.equal(tw_signed, ((b_all >> (2 * s)) & 0x03) - 2)

    q1, q2, q3, (s1, s2, s3, _) = twopass._sm80_rot_tensors_and_scales(rot, 2, "int8x3")
    got_i8 = p4_codes @ (q1.float().T * s1 + q2.float().T * s2 + q3.float().T * s3)
    torch.testing.assert_close(got_i8, ref, rtol=1e-4, atol=1e-4)

    r0, r1, _, (_, _, _, inv_s) = twopass._sm80_rot_tensors_and_scales(rot, 2, "fp16x2")
    got_f16 = (p4_codes @ r0.float().T + p4_codes @ r1.float().T) * inv_s
    torch.testing.assert_close(got_f16, ref, rtol=1e-4, atol=1e-4)

    r_one, _, _, _ = twopass._sm80_rot_tensors_and_scales(rot, 2, "fp16x1")
    got_f16_1 = p4_codes @ r_one.float().T
    torch.testing.assert_close(got_f16_1, ref, rtol=2e-2, atol=2e-2)


def test_nvrtc_candidates_discovers_cu12_and_cu13_wheels(monkeypatch, tmp_path):
    fake_torch_dir = tmp_path / "torch"
    fake_torch_dir.mkdir()
    fake_torch_init = fake_torch_dir / "__init__.py"
    fake_torch_init.write_text("")
    cu13 = tmp_path / "nvidia" / "cu13" / "lib" / "libnvrtc.so.13"
    cu13.parent.mkdir(parents=True)
    cu13.write_text("")
    (cu13.parent / "libnvrtc-builtins.so.13").write_text("")
    monkeypatch.setattr(torch, "__file__", str(fake_torch_init))
    monkeypatch.setattr(torch.version, "cuda", "13.2")
    monkeypatch.delenv(sm80.NVRTC_ENV, raising=False)
    cands = sm80._nvrtc_candidates()
    assert str(cu13) == cands[0]
    assert "libnvrtc.so.13" in cands
    assert "libnvrtc.so.12" in cands
    assert not any("builtins" in c for c in cands)
    monkeypatch.setattr(torch.version, "cuda", "12.6")
    cands12 = sm80._nvrtc_candidates()
    assert cands12.index(str(tmp_path / "nvidia" / "cuda_nvrtc" / "lib" / "libnvrtc.so.12")) < cands12.index(str(cu13))
