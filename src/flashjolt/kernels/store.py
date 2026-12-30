from __future__ import annotations

import json
from pathlib import Path

import torch

from ..integration.compressed_cache import FlashJoltFactorHandle
from .layout import ResidualPayload, TuckerGroupFactors

MAGIC = b"JOLTFLT1"
ALIGNMENT = 256
_PREFIX = len(MAGIC) + 8


def _aligned(n: int) -> int:
    return -(-n // ALIGNMENT) * ALIGNMENT


def _dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def _layout(tensors: dict[str, torch.Tensor], meta: dict) -> tuple[bytes, list[dict], int, int]:
    entries, offset = [], 0
    for name, t in tensors.items():
        nbytes = t.numel() * t.element_size()
        entries.append({"name": name, "dtype": _dtype_name(t.dtype), "shape": list(t.shape),
                        "offset": offset, "nbytes": nbytes})
        offset = _aligned(offset + nbytes)
    header = json.dumps({"meta": meta, "tensors": entries, "body_nbytes": offset}).encode()
    return header, entries, _aligned(_PREFIX + len(header)), offset


def save_flat(path: Path, tensors: dict[str, torch.Tensor], meta: dict) -> None:
    header, entries, body_start, _ = _layout(tensors, meta)
    with path.open("wb") as f:
        f.write(MAGIC + len(header).to_bytes(8, "little") + header)
        f.write(bytes(body_start - _PREFIX - len(header)))
        for entry, t in zip(entries, tensors.values()):
            flat = t.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
            f.write(flat.numpy().data)
            f.write(bytes(_aligned(entry["nbytes"]) - entry["nbytes"]))


def dense_file_bytes(layers: int, n_kv: int, T: int, head_dim: int, dtype: torch.dtype) -> int:
    spec = torch.empty((1, n_kv, T, head_dim), dtype=dtype, device="meta")
    tensors = {f"k{i}": spec for i in range(layers)} | {f"v{i}": spec for i in range(layers)}
    _, _, body_start, body_nbytes = _layout(tensors, {"layers": layers})
    return body_start + body_nbytes


def staging_buffer(nbytes: int, device: torch.device) -> torch.Tensor:
    return torch.empty(nbytes, dtype=torch.uint8, pin_memory=device.type == "cuda")


def _read_into(f, buffer: memoryview) -> int:
    filled = 0
    while filled < len(buffer):
        n = f.readinto(buffer[filled:])
        if not n:
            break
        filled += n
    return filled


def load_flat(
    path: Path, device: torch.device, staging: torch.Tensor | None = None
) -> tuple[dict[str, torch.Tensor], dict]:
    with path.open("rb", buffering=0) as f:
        prefix = f.read(_PREFIX)
        if prefix[: len(MAGIC)] != MAGIC:
            raise ValueError(f"{path}: bad magic, not a flat JoLT file")
        header_len = int.from_bytes(prefix[len(MAGIC):], "little")
        header_bytes = f.read(header_len)
        if len(header_bytes) != header_len:
            raise ValueError(f"{path}: truncated header")
        header = json.loads(header_bytes)
        body_nbytes = header["body_nbytes"]
        if staging is None:
            staging = staging_buffer(body_nbytes, device)
        if staging.numel() < body_nbytes:
            raise ValueError(f"staging buffer holds {staging.numel()} bytes, file body needs {body_nbytes}")
        f.seek(_aligned(_PREFIX + header_len))
        if _read_into(f, memoryview(staging.numpy())[:body_nbytes]) != body_nbytes:
            raise ValueError(f"{path}: truncated body")
    body = staging[:body_nbytes].to(device, copy=True)
    tensors = {}
    for e in header["tensors"]:
        raw = body[e["offset"]: e["offset"] + e["nbytes"]]
        tensors[e["name"]] = raw.view(getattr(torch, e["dtype"])).reshape(e["shape"])
    return tensors, header["meta"]


def save_dense(path: Path, ks: list[torch.Tensor], vs: list[torch.Tensor]) -> None:
    tensors = {f"k{i}": k for i, k in enumerate(ks)} | {f"v{i}": v for i, v in enumerate(vs)}
    save_flat(path, tensors, {"layers": len(ks)})


def load_dense(path: Path, device: torch.device, staging: torch.Tensor | None = None):
    tensors, meta = load_flat(path, device, staging)
    n = meta["layers"]
    return [tensors[f"k{i}"] for i in range(n)], [tensors[f"v{i}"] for i in range(n)]


def handle_tensors(handle: FlashJoltFactorHandle) -> dict[str, torch.Tensor]:
    out = {}
    for side in ("k", "v"):
        tucker = getattr(handle, f"tucker_{side}")
        out[f"tucker_{side}.core"] = tucker.core
        out[f"tucker_{side}.token_factor"] = tucker.token_factor
        out[f"tucker_{side}.feature_factor"] = tucker.feature_factor
        residual = getattr(handle, f"residual_{side}")
        if residual is not None:
            out[f"residual_{side}.packed"] = residual.packed
            out[f"residual_{side}.scale"] = residual.scale
            out[f"residual_{side}.rotation"] = residual.rotation
    return out


def tensor_identity(t: torch.Tensor) -> tuple:
    return (t.untyped_storage().data_ptr(), t.storage_offset(), t.dtype, tuple(t.shape))


def bf16_factors(handles: list[FlashJoltFactorHandle]) -> list[FlashJoltFactorHandle]:
    cast: dict[tuple, TuckerGroupFactors] = {}

    def quantized(t: TuckerGroupFactors) -> TuckerGroupFactors:
        key = tensor_identity(t.core)
        if key not in cast:
            cast[key] = TuckerGroupFactors(
                core=t.core.to(torch.bfloat16), token_factor=t.token_factor.to(torch.bfloat16),
                feature_factor=t.feature_factor.to(torch.bfloat16),
            )
        return cast[key]

    return [h._replace(tucker_k=quantized(h.tucker_k), tucker_v=quantized(h.tucker_v)) for h in handles]


def save_handles(path: Path, handles: list[FlashJoltFactorHandle]) -> None:
    handles = bf16_factors(handles)
    stored: dict[str, torch.Tensor] = {}
    names: dict[tuple, str] = {}
    entries = []
    for h in handles:
        refs = {}
        for field, t in handle_tensors(h).items():
            name = names.setdefault(tensor_identity(t), f"t{len(names)}")
            stored.setdefault(name, t)
            refs[field] = name
        residuals = {
            side: None if r is None else {"bits": r.bits, "numel": r.numel, "orig_shape": list(r.orig_shape)}
            for side, r in (("k", h.residual_k), ("v", h.residual_v))
        }
        entries.append({"slot": h.slot, "refs": refs, "residuals": residuals})
    save_flat(path, stored, {"handles": entries})


def load_handles(
    path: Path, device: torch.device, staging: torch.Tensor | None = None
) -> list[FlashJoltFactorHandle]:
    tensors, meta = load_flat(path, device, staging)
    handles = []
    for entry in meta["handles"]:
        get = {field: tensors[name] for field, name in entry["refs"].items()}
        tuckers, residuals = {}, {}
        for side in ("k", "v"):
            tuckers[side] = TuckerGroupFactors(
                core=get[f"tucker_{side}.core"],
                token_factor=get[f"tucker_{side}.token_factor"],
                feature_factor=get[f"tucker_{side}.feature_factor"],
            )
            info = entry["residuals"][side]
            residuals[side] = None if info is None else ResidualPayload(
                packed=get[f"residual_{side}.packed"], scale=get[f"residual_{side}.scale"],
                bits=info["bits"], numel=info["numel"], rotation=get[f"residual_{side}.rotation"],
                orig_shape=tuple(info["orig_shape"]),
            )
        handles.append(FlashJoltFactorHandle(tuckers["k"], residuals["k"], tuckers["v"], residuals["v"], entry["slot"]))
    return handles
