from __future__ import annotations

import ctypes
import ctypes.util
import hashlib
import logging
import os
import tempfile
from pathlib import Path

import torch

logger = logging.getLogger(__name__)

SOURCE_PATH = Path(__file__).resolve().parent / "flashjolt_sm80.cu"
CACHE_ENV = "FLASHJOLT_SM80_CACHE"
NVRTC_ENV = "FLASHJOLT_NVRTC"
NVRTC_OPTIONS = ("--std=c++17",)
PORTABLE_TARGET = "compute_80"
MIN_MAJOR = 8
HEAD_DIM = 128
SUPPORTED_N_REPS = tuple(range(1, 9))
SUPPORTED_BITS_K = (0, 2, 4, 8)
SUPPORTED_BITS_V = (2, 4, 8)
K_THREADS = 256
V_RES_THREADS = 128
V_RANK_THREADS = 128
EPI_THREADS = 256
SOFTMAX_THREADS = 512
V_RANK_Q_TILE = 32
K_TILE_TOKENS = 64
DEFAULT_SMEM_LIMIT = 49152
CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8

ROT_MODE_MAP = {
    "int8x3": 0,
    "int8x2": 1,
    "fp16x2": 2,
    "fp16x1": 3,
    "int8x1": 4,
}


class KDesc(ctypes.Structure):
    _fields_ = [
        ("q_ptr", ctypes.c_uint64),
        ("uk_ptr", ctypes.c_uint64),
        ("mk_ptr", ctypes.c_uint64),
        ("packed_k_ptr", ctypes.c_uint64),
        ("scale_k_ptr", ctypes.c_uint64),
        ("cos_ptr", ctypes.c_uint64),
        ("sin_ptr", ctypes.c_uint64),
        ("T", ctypes.c_int32),
        ("token_rank_k", ctypes.c_int32),
        ("slot", ctypes.c_int32),
        ("query_position", ctypes.c_int32),
        ("blocks_per_split", ctypes.c_int32),
        ("out_seq_idx", ctypes.c_int32),
    ]


class VResDesc(ctypes.Structure):
    _fields_ = [
        ("packed_v_ptr", ctypes.c_uint64),
        ("scale_v_ptr", ctypes.c_uint64),
        ("T", ctypes.c_int32),
        ("tokens_per_split", ctypes.c_int32),
        ("out_seq_idx", ctypes.c_int32),
        ("pad0", ctypes.c_int32),
    ]


class VRankDesc(ctypes.Structure):
    _fields_ = [
        ("uv_ptr", ctypes.c_uint64),
        ("T", ctypes.c_int32),
        ("token_rank_v", ctypes.c_int32),
        ("blocks_per_split", ctypes.c_int32),
        ("pad0", ctypes.c_int32),
    ]


class Sm80Unavailable(RuntimeError):
    pass


_LIBS: dict[str, object] = {}
_SMS: dict[int, int] = {}
_FUNCS: dict[tuple[int, str], ctypes.c_void_p] = {}
_MODULES: dict[tuple[int, str], ctypes.c_void_p] = {}
_SMEM_SET: dict[tuple[int, str], int] = {}
_READY: dict[tuple[int, str], bool] = {}
_REASONS: dict[tuple[int, str], str] = {}


def cache_dir() -> Path:
    override = os.environ.get(CACHE_ENV)
    if override:
        return Path(override)
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "flashjolt_sm80"


def compile_target(cap: tuple[int, int], nvrtc_arches: tuple[str, ...]) -> str:
    exact = f"sm_{cap[0]}{cap[1]}"
    return exact if exact in nvrtc_arches else PORTABLE_TARGET


def cache_key(source: bytes, decl: str, target: str, cap: tuple[int, int], nvrtc_version: tuple[int, int]) -> str:
    h = hashlib.sha256()
    for part in (
        source,
        decl.encode(),
        " ".join(NVRTC_OPTIONS).encode(),
        target.encode(),
        f"{cap[0]}.{cap[1]}".encode(),
        f"{nvrtc_version[0]}.{nvrtc_version[1]}".encode(),
    ):
        h.update(len(part).to_bytes(8, "little"))
        h.update(part)
    return h.hexdigest()


def binary_path(name: str, key: str, target: str) -> Path:
    suffix = "ptx" if target.startswith("compute_") else "cubin"
    return cache_dir() / f"{name}_{target}_{key[:32]}.{suffix}"


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _nvrtc_candidates() -> list[str]:
    env_path = os.environ.get(NVRTC_ENV)
    site = Path(torch.__file__).resolve().parent.parent
    cuda_ver = getattr(torch.version, "cuda", None) or ""
    major = cuda_ver.split(".", 1)[0]
    majors = [major] if major.isdigit() else []
    for m in ("12", "13"):
        if m not in majors:
            majors.append(m)
    cands: list[str] = [env_path] if env_path else []
    nvidia_dir = site / "nvidia"
    for m in majors:
        cands.append(str(nvidia_dir / f"cu{m}" / "lib" / f"libnvrtc.so.{m}"))
        cands.append(str(nvidia_dir / "cuda_nvrtc" / "lib" / f"libnvrtc.so.{m}"))
    if nvidia_dir.is_dir():
        for p in sorted(nvidia_dir.glob("*/lib/libnvrtc.so*")):
            if "builtins" not in p.name:
                cands.append(str(p))
    for m in majors:
        cands.append(f"libnvrtc.so.{m}")
    cands.append("libnvrtc.so")
    found = ctypes.util.find_library("nvrtc")
    if found:
        cands.append(found)
    return list(dict.fromkeys(cands))


def _nvrtc():
    lib = _LIBS.get("nvrtc")
    if lib is not None:
        return lib
    errors = []
    for cand in _nvrtc_candidates():
        try:
            lib = ctypes.CDLL(cand)
            break
        except OSError as exc:
            errors.append(f"{cand}: {exc}")
    else:
        raise Sm80Unavailable("libnvrtc not loadable: " + "; ".join(errors))
    vp = ctypes.c_void_p
    lib.nvrtcVersion.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
    lib.nvrtcCreateProgram.argtypes = [
        ctypes.POINTER(vp), ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_int, ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_char_p),
    ]
    lib.nvrtcCompileProgram.argtypes = [vp, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
    lib.nvrtcGetProgramLogSize.argtypes = [vp, ctypes.POINTER(ctypes.c_size_t)]
    lib.nvrtcGetProgramLog.argtypes = [vp, ctypes.c_char_p]
    lib.nvrtcGetPTXSize.argtypes = [vp, ctypes.POINTER(ctypes.c_size_t)]
    lib.nvrtcGetPTX.argtypes = [vp, ctypes.c_char_p]
    lib.nvrtcGetCUBINSize.argtypes = [vp, ctypes.POINTER(ctypes.c_size_t)]
    lib.nvrtcGetCUBIN.argtypes = [vp, ctypes.c_char_p]
    lib.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(vp)]
    _LIBS["nvrtc"] = lib
    return lib


def nvrtc_version() -> tuple[int, int]:
    lib = _nvrtc()
    major, minor = ctypes.c_int(), ctypes.c_int()
    lib.nvrtcVersion(ctypes.byref(major), ctypes.byref(minor))
    return int(major.value), int(minor.value)


def nvrtc_arches() -> tuple[str, ...]:
    cached = _LIBS.get("arches")
    if cached is not None:
        return cached
    lib = _nvrtc()
    arches: tuple[str, ...] = ()
    if hasattr(lib, "nvrtcGetNumSupportedArchs") and hasattr(lib, "nvrtcGetSupportedArchs"):
        lib.nvrtcGetNumSupportedArchs.argtypes = [ctypes.POINTER(ctypes.c_int)]
        n = ctypes.c_int()
        if lib.nvrtcGetNumSupportedArchs(ctypes.byref(n)) == 0 and n.value > 0:
            buf = (ctypes.c_int * n.value)()
            lib.nvrtcGetSupportedArchs.argtypes = [ctypes.POINTER(ctypes.c_int)]
            if lib.nvrtcGetSupportedArchs(buf) == 0:
                arches = tuple(f"sm_{v}" for v in buf)
    _LIBS["arches"] = arches
    return arches


def _compile(source: bytes, target: str) -> bytes:
    lib = _nvrtc()
    prog = ctypes.c_void_p()
    rc = lib.nvrtcCreateProgram(ctypes.byref(prog), source, b"flashjolt_sm80.cu", 0, None, None)
    if rc != 0:
        raise Sm80Unavailable(f"nvrtcCreateProgram failed: {rc}")
    try:
        opts = [f"--gpu-architecture={target}".encode(), *(o.encode() for o in NVRTC_OPTIONS)]
        arr = (ctypes.c_char_p * len(opts))(*opts)
        rc = lib.nvrtcCompileProgram(prog, len(opts), arr)
        if rc != 0:
            size = ctypes.c_size_t()
            lib.nvrtcGetProgramLogSize(prog, ctypes.byref(size))
            log = ctypes.create_string_buffer(max(1, size.value))
            lib.nvrtcGetProgramLog(prog, log)
            raise Sm80Unavailable(f"nvrtcCompileProgram({target}) failed ({rc}): {log.value.decode(errors='replace')}")
        size = ctypes.c_size_t()
        if target.startswith("compute_"):
            lib.nvrtcGetPTXSize(prog, ctypes.byref(size))
            buf = ctypes.create_string_buffer(size.value)
            lib.nvrtcGetPTX(prog, buf)
        else:
            lib.nvrtcGetCUBINSize(prog, ctypes.byref(size))
            buf = ctypes.create_string_buffer(size.value)
            lib.nvrtcGetCUBIN(prog, buf)
        return buf.raw
    finally:
        lib.nvrtcDestroyProgram(ctypes.byref(prog))


def _driver():
    lib = _LIBS.get("cuda")
    if lib is not None:
        return lib
    try:
        lib = ctypes.CDLL("libcuda.so.1")
    except OSError as exc:
        raise Sm80Unavailable(f"libcuda.so.1 not loadable: {exc}") from exc
    vp = ctypes.c_void_p
    lib.cuModuleLoadData.argtypes = [ctypes.POINTER(vp), ctypes.c_char_p]
    lib.cuModuleLoadData.restype = ctypes.c_int
    lib.cuModuleGetFunction.argtypes = [ctypes.POINTER(vp), vp, ctypes.c_char_p]
    lib.cuModuleGetFunction.restype = ctypes.c_int
    lib.cuFuncSetAttribute.argtypes = [vp, ctypes.c_int, ctypes.c_int]
    lib.cuFuncSetAttribute.restype = ctypes.c_int
    lib.cuLaunchKernel.argtypes = [
        vp,
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_uint, vp,
        ctypes.POINTER(vp), ctypes.POINTER(vp),
    ]
    lib.cuLaunchKernel.restype = ctypes.c_int
    _LIBS["cuda"] = lib
    return lib


def _device_index(device: torch.device | None) -> int:
    if device is None or device.index is None:
        return torch.cuda.current_device()
    return int(device.index)


def _binary(name: str, decl: str, cap: tuple[int, int]) -> bytes:
    source = SOURCE_PATH.read_bytes() + b"\n" + decl.encode() + b"\n"
    target = compile_target(cap, nvrtc_arches())
    key = cache_key(source, decl, target, cap, nvrtc_version())
    path = binary_path(name, key, target)
    if path.exists():
        return path.read_bytes()
    data = _compile(source, target)
    try:
        _atomic_write(path, data)
    except OSError as exc:
        logger.warning("FlashJoLT sm80: cannot write kernel cache %s: %s", path, exc)
    return data


def _function(name: str, decl: str, device: torch.device | None, smem_bytes: int) -> ctypes.c_void_p:
    idx = _device_index(device)
    fn = _FUNCS.get((idx, name))
    if fn is None:
        cap = tuple(torch.cuda.get_device_capability(idx))
        data = _binary(name, decl, cap)
        drv = _driver()
        with torch.cuda.device(idx):
            torch.cuda.init()
            torch.empty(1, device=torch.device("cuda", idx))
            mod = ctypes.c_void_p()
            rc = drv.cuModuleLoadData(ctypes.byref(mod), data)
            if rc != 0:
                raise Sm80Unavailable(f"cuModuleLoadData({name}) failed: {rc}")
            fn = ctypes.c_void_p()
            rc = drv.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode())
            if rc != 0:
                raise Sm80Unavailable(f"cuModuleGetFunction({name}) failed: {rc}")
        _MODULES[(idx, name)] = mod
        _FUNCS[(idx, name)] = fn
    if smem_bytes > max(DEFAULT_SMEM_LIMIT, _SMEM_SET.get((idx, name), 0)):
        rc = _driver().cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem_bytes)
        if rc != 0:
            raise Sm80Unavailable(f"cuFuncSetAttribute({name}, {smem_bytes}) failed: {rc}")
        _SMEM_SET[(idx, name)] = smem_bytes
    return fn


def arch_ok(device: torch.device | None = None) -> bool:
    if not torch.cuda.is_available():
        return False
    if device is not None and device.type != "cuda":
        return False
    return torch.cuda.get_device_capability(_device_index(device))[0] >= MIN_MAJOR


def _k_mode_id(bits_k: int, rot_mode: str) -> int:
    return 0 if bits_k == 0 else ROT_MODE_MAP[rot_mode]


def _k_name(bits_k: int, mode_id: int, n_rep: int) -> tuple[str, str]:
    return f"sm80_k_scores_kernel_b{bits_k}_m{mode_id}_r{n_rep}", f"DEF_K({bits_k}, {mode_id}, {n_rep})"


def _v_res_name(bits_v: int, n_rep: int) -> tuple[str, str]:
    return f"sm80_v_res_kernel_b{bits_v}_r{n_rep}", f"DEF_VR({bits_v}, {n_rep})"


V_RANK_KERNEL = ("sm80_v_rank_kernel", "DEF_VRANK()")
EPILOGUE_KERNEL = ("sm80_epilogue_kernel", "DEF_EPI()")
SOFTMAX_KERNEL = ("sm80_softmax_kernel", "DEF_SM()")


def _device_sms(device: torch.device | None) -> int:
    idx = _device_index(device)
    sms = _SMS.get(idx)
    if sms is None:
        sms = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _SMS[idx] = sms
    return sms


def k_grid(n_kv: int, batch: int, max_T: int, sms: int) -> int:
    w_max = max(1, batch * (-(-max_T // K_TILE_TOKENS)))
    cph = max(1, min(w_max, (2 * sms) // max(1, n_kv)))
    return n_kv * cph


def epilogue_smem_bytes(rv_pad: int) -> int:
    return (rv_pad + 512) * 4


def _pin_mk_rows(bits_k: int, mode_id: int, n_rep: int) -> int:
    if bits_k == 0:
        return 256 if n_rep <= 5 else 192
    is_int8 = mode_id in (0, 1, 4)
    n_i8 = 3 if mode_id == 0 else (2 if mode_id == 1 else (1 if mode_id == 4 else 0))
    if is_int8 and (n_i8 <= 2 or n_rep <= 5):
        return 64
    if mode_id == 3:
        return 64
    return 0


def k_smem_bytes(bits_k: int, mode_id: int, n_rep: int) -> int:
    if bits_k == 0:
        rot_bytes = 0
    elif mode_id in (0, 1, 4):
        pieces = 3 if mode_id == 0 else (2 if mode_id == 1 else 1)
        rot_bytes = pieces * 16384
    else:
        pieces = 2 if mode_id == 2 else 1
        rot_bytes = pieces * 32768
    pin_bytes = _pin_mk_rows(bits_k, mode_id, n_rep) * 256
    return rot_bytes + pin_bytes + 12288 + n_rep * 128 * 4 + 4 * 2 * 16 * n_rep * 4


def _ready(key: tuple[int, str], build) -> bool:
    cached = _READY.get(key)
    if cached is not None:
        return cached
    try:
        build()
        ok = True
    except (Sm80Unavailable, OSError, AttributeError, RuntimeError) as exc:
        ok = False
        _REASONS[key] = f"{type(exc).__name__}: {exc}"
        logger.warning("FlashJoLT sm80 kernel %s unavailable, using Triton: %s", key[1], exc)
    _READY[key] = ok
    return ok


def prepare_k(bits_k: int, rot_mode: str, n_rep: int, device: torch.device) -> bool:
    if not arch_ok(device) or bits_k not in SUPPORTED_BITS_K or n_rep not in SUPPORTED_N_REPS:
        return False
    if bits_k > 0 and rot_mode not in ROT_MODE_MAP:
        return False
    mode_id = _k_mode_id(bits_k, rot_mode)
    name, decl = _k_name(bits_k, mode_id, n_rep)
    smem = k_smem_bytes(bits_k, mode_id, n_rep)
    return _ready((_device_index(device), name), lambda: _function(name, decl, device, smem))


def prepare_v_res(bits_v: int, n_rep: int, device: torch.device) -> bool:
    if not arch_ok(device) or bits_v not in SUPPORTED_BITS_V or n_rep not in SUPPORTED_N_REPS:
        return False
    name, decl = _v_res_name(bits_v, n_rep)
    return _ready((_device_index(device), name), lambda: _function(name, decl, device, 0))


def _prepare_fixed(kernel: tuple[str, str], device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    key = (_device_index(device), kernel[0])
    cached = _READY.get(key)
    if cached is not None:
        return cached
    if not arch_ok(device):
        _READY[key] = False
        return False
    return _ready(key, lambda: _function(kernel[0], kernel[1], device, 0))


def prepare_v_rank(device: torch.device) -> bool:
    return _prepare_fixed(V_RANK_KERNEL, device)


def prepare_epilogue(device: torch.device) -> bool:
    return _prepare_fixed(EPILOGUE_KERNEL, device)


def prepare_softmax(device: torch.device) -> bool:
    return _prepare_fixed(SOFTMAX_KERNEL, device)


def pack_vrank_descs(rows: list[tuple], device: torch.device) -> torch.Tensor:
    buf = (VRankDesc * len(rows))()
    for i, r in enumerate(rows):
        buf[i] = VRankDesc(*r, 0)
    raw = torch.frombuffer(memoryview(buf).cast("B"), dtype=torch.uint8).clone()
    return raw.to(device)


def unavailable_reasons() -> dict[str, str]:
    return {name: reason for (_, name), reason in _REASONS.items()}


def _launch(fn, grid: tuple[int, int, int], threads: int, smem: int, device: torch.device, args: tuple) -> None:
    ptrs = (ctypes.c_void_p * len(args))(*(ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args))
    stream = ctypes.c_void_p(torch.cuda.current_stream(device).cuda_stream)
    rc = _driver().cuLaunchKernel(fn, grid[0], grid[1], grid[2], threads, 1, 1, smem, stream, ptrs, None)
    if rc != 0:
        raise RuntimeError(f"cuLaunchKernel failed: {rc}")


def launch_k_scores(
    bits_k: int,
    rot_mode: str,
    n_rep: int,
    causal: bool,
    cos_sym: bool,
    desc_dev: torch.Tensor,
    r0_ptr: int,
    r1_ptr: int,
    r2_ptr: int,
    logits: torch.Tensor,
    n_kv: int,
    n_splits: int,
    batch: int,
    max_T: int,
    sm_scale: float,
    s1: float,
    s2: float,
    s3: float,
    inv_rot_scale: float,
    q_is_bf16: bool,
    cos_is_bf16: bool,
) -> None:
    if n_rep not in SUPPORTED_N_REPS:
        raise ValueError(f"unsupported n_rep={n_rep}")
    mode_id = _k_mode_id(bits_k, rot_mode)
    name, decl = _k_name(bits_k, mode_id, n_rep)
    smem = k_smem_bytes(bits_k, mode_id, n_rep)
    fn = _function(name, decl, logits.device, smem)
    args = (
        ctypes.c_uint64(desc_dev.data_ptr()),
        ctypes.c_uint64(r0_ptr),
        ctypes.c_uint64(r1_ptr),
        ctypes.c_uint64(r2_ptr),
        ctypes.c_uint64(logits.data_ptr()),
        ctypes.c_int32(n_kv),
        ctypes.c_int32(batch),
        ctypes.c_int32(max_T),
        ctypes.c_float(sm_scale),
        ctypes.c_float(s1),
        ctypes.c_float(s2),
        ctypes.c_float(s3),
        ctypes.c_float(inv_rot_scale),
        ctypes.c_int32(int(causal)),
        ctypes.c_int32(int(cos_sym)),
        ctypes.c_int32(int(q_is_bf16)),
        ctypes.c_int32(int(cos_is_bf16)),
    )
    grid = k_grid(n_kv, batch, max_T, _device_sms(logits.device))
    _launch(fn, (grid, 1, 1), K_THREADS, smem, logits.device, args)


def launch_v_res(
    bits_v: int,
    n_rep: int,
    desc_dev: torch.Tensor,
    p_buf: torch.Tensor,
    acc_rot_partial: torch.Tensor,
    n_kv: int,
    n_splits_vr: int,
    batch: int,
    max_T: int,
) -> None:
    if n_rep not in SUPPORTED_N_REPS:
        raise ValueError(f"unsupported n_rep={n_rep}")
    name, decl = _v_res_name(bits_v, n_rep)
    fn = _function(name, decl, p_buf.device, 0)
    args = (
        ctypes.c_uint64(desc_dev.data_ptr()),
        ctypes.c_uint64(p_buf.data_ptr()),
        ctypes.c_uint64(acc_rot_partial.data_ptr()),
        ctypes.c_int32(n_kv),
        ctypes.c_int32(n_splits_vr),
        ctypes.c_int32(max_T),
    )
    _launch(fn, (n_kv, n_splits_vr, batch), V_RES_THREADS, 0, p_buf.device, args)


def launch_v_rank(
    desc_dev: torch.Tensor,
    p_buf: torch.Tensor,
    s_partial: torch.Tensor,
    n_q: int,
    max_T: int,
    rv_pad: int,
    n_rv_tiles: int,
    n_splits_v: int,
    batch: int,
) -> None:
    fn = _function(*V_RANK_KERNEL, p_buf.device, 0)
    args = (
        ctypes.c_uint64(desc_dev.data_ptr()),
        ctypes.c_uint64(p_buf.data_ptr()),
        ctypes.c_uint64(s_partial.data_ptr()),
        ctypes.c_int32(n_q),
        ctypes.c_int32(max_T),
        ctypes.c_int32(rv_pad),
        ctypes.c_int32(n_splits_v),
    )
    n_q_tiles = -(-n_q // V_RANK_Q_TILE)
    _launch(fn, (n_rv_tiles, n_splits_v, batch * n_q_tiles), V_RANK_THREADS, 0, p_buf.device, args)


def launch_epilogue(
    desc_dev: torch.Tensor,
    out_tail: torch.Tensor,
    l_safe: torch.Tensor,
    s_partial: torch.Tensor,
    acc_rot_partial: torch.Tensor,
    out: torch.Tensor,
    n_kv: int,
    n_rep: int,
    rv_pad: int,
    n_splits_v: int,
    n_splits_vr: int,
    batch: int,
) -> None:
    smem = epilogue_smem_bytes(rv_pad)
    fn = _function(*EPILOGUE_KERNEL, out.device, smem)
    args = (
        ctypes.c_uint64(desc_dev.data_ptr()),
        ctypes.c_uint64(out_tail.data_ptr()),
        ctypes.c_uint64(l_safe.data_ptr()),
        ctypes.c_uint64(s_partial.data_ptr()),
        ctypes.c_uint64(acc_rot_partial.data_ptr()),
        ctypes.c_uint64(out.data_ptr()),
        ctypes.c_int32(n_kv),
        ctypes.c_int32(n_rep),
        ctypes.c_int32(rv_pad),
        ctypes.c_int32(n_splits_v),
        ctypes.c_int32(n_splits_vr),
        ctypes.c_int32(int(out.dtype == torch.bfloat16)),
    )
    _launch(fn, (n_kv * n_rep, batch, 1), EPI_THREADS, smem, out.device, args)


def launch_softmax(
    desc_dev: torch.Tensor,
    step_meta: torch.Tensor | None,
    logits: torch.Tensor,
    l_safe: torch.Tensor,
    out_tail: torch.Tensor,
    nonfinite: torch.Tensor,
    n_kv: int,
    n_rep: int,
    max_T: int,
    sm_scale: float,
    causal: bool,
    q_is_bf16: bool,
    batch: int,
) -> None:
    fn = _function(*SOFTMAX_KERNEL, logits.device, 0)
    args = (
        ctypes.c_uint64(desc_dev.data_ptr()),
        ctypes.c_uint64(0 if step_meta is None else step_meta.data_ptr()),
        ctypes.c_int32(0 if step_meta is None else 1),
        ctypes.c_uint64(logits.data_ptr()),
        ctypes.c_uint64(l_safe.data_ptr()),
        ctypes.c_uint64(out_tail.data_ptr()),
        ctypes.c_uint64(nonfinite.data_ptr()),
        ctypes.c_int32(n_kv),
        ctypes.c_int32(n_rep),
        ctypes.c_int32(max_T),
        ctypes.c_float(sm_scale),
        ctypes.c_int32(int(causal)),
        ctypes.c_int32(int(q_is_bf16)),
    )
    _launch(fn, (n_kv * n_rep, batch, 1), SOFTMAX_THREADS, 0, logits.device, args)
