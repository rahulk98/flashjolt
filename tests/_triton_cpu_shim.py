import ctypes
import importlib
import sys
import types
from contextlib import contextmanager

import numpy as np
import torch

_CTYPES = {
    torch.float32: (ctypes.c_float, torch.float32),
    torch.bfloat16: (ctypes.c_uint16, torch.bfloat16),
    torch.float16: (ctypes.c_uint16, torch.float16),
    torch.uint8: (ctypes.c_uint8, torch.uint8),
    torch.int32: (ctypes.c_int32, torch.int32),
    torch.int64: (ctypes.c_int64, torch.int64),
}
_pid = [0, 0, 0]


class PointerType:
    def __init__(self, element):
        self.element = element


class Scalar(int):
    def to(self, dtype):
        if isinstance(dtype, PointerType):
            return Pointer(int(self), dtype.element)
        return int(self)


class Pointer:
    def __init__(self, address, element, offsets=0):
        self.address = address
        self.element = element
        self.offsets = offsets

    @property
    def dtype(self):
        return PointerType(self.element)

    def __add__(self, other):
        return Pointer(self.address, self.element, self.offsets + other)

    __radd__ = __add__

    def _view(self, n):
        ctype, dtype = _CTYPES[self.element]
        raw = np.ctypeslib.as_array(ctypes.cast(self.address, ctypes.POINTER(ctype)), shape=(n,))
        out = torch.from_numpy(raw)
        return out.view(dtype) if dtype in (torch.bfloat16, torch.float16) else out


def load(pointer, mask=None, other=0):
    offsets = pointer.offsets
    if not torch.is_tensor(offsets):
        value = pointer._view(int(offsets) + 1)[int(offsets)]
        return Scalar(value.item()) if not value.dtype.is_floating_point else value
    if mask is None:
        mask = torch.ones_like(offsets, dtype=torch.bool)
    mask = mask.expand_as(offsets) if mask.shape != offsets.shape else mask
    safe = torch.where(mask, offsets, torch.zeros_like(offsets)).long()
    values = pointer._view(int(safe.max()) + 1)[safe]
    return torch.where(mask, values, torch.tensor(other, dtype=values.dtype))


def store(pointer, value, mask=None):
    offsets = pointer.offsets.long()
    value = torch.as_tensor(value)
    if value.shape != offsets.shape:
        value = value.expand_as(offsets)
    if mask is None:
        mask = torch.ones_like(offsets, dtype=torch.bool)
    mask = mask.expand_as(offsets)
    if mask.any():
        pointer._view(int(offsets[mask].max()) + 1)[offsets[mask]] = value[mask].to(pointer.element)


def _minmax(op, builtin):
    def apply(a, b):
        if torch.is_tensor(a) or torch.is_tensor(b):
            return op(torch.as_tensor(a), torch.as_tensor(b))
        return builtin(a, b)
    return apply


def dot(a, b, acc=None, input_precision=None):
    assert a.dtype == b.dtype, (a.dtype, b.dtype)
    if a.dtype == torch.bfloat16:
        out = a.float() @ b.float()
    elif input_precision == "tf32":
        out = _tf32(a) @ _tf32(b)
    else:
        out = a @ b
    return out if acc is None else acc + out


def _tf32(x):
    return (x.view(torch.int32) & ~((1 << 13) - 1)).view(torch.float32)


class Kernel:
    def __init__(self, fn):
        self.fn = fn

    def __call__(self, *args, **kwargs):
        return self.fn(*args, **kwargs)

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            kwargs.pop("num_stages", None)
            kwargs.pop("num_warps", None)
            args = [Pointer(a.data_ptr(), a.dtype) if torch.is_tensor(a) else a for a in args]
            dims = list(grid) + [1] * (3 - len(grid))
            for x in range(dims[0]):
                for y in range(dims[1]):
                    for z in range(dims[2]):
                        _pid[:] = [x, y, z]
                        self.fn(*args, **kwargs)
        return launch


def _language():
    tl = types.ModuleType("triton.language")
    tl.constexpr = object
    tl.float32, tl.bfloat16, tl.int32 = torch.float32, torch.bfloat16, torch.int32
    tl.int8, tl.int1 = torch.int8, torch.bool
    tl.pointer_type = PointerType
    tl.program_id = lambda axis: _pid[axis]
    tl.arange = lambda lo, hi: torch.arange(lo, hi)
    tl.zeros = lambda shape, dtype: torch.zeros(shape, dtype=dtype)
    tl.full = lambda shape, value, dtype: torch.full(shape, value, dtype=dtype)
    tl.load, tl.store, tl.dot = load, store, dot
    tl.trans = lambda x: x.T
    tl.where = lambda c, a, b: torch.where(c, torch.as_tensor(a), torch.as_tensor(b))
    tl.exp, tl.abs = torch.exp, torch.abs
    tl.sum = lambda x, axis: x.sum(dim=axis)
    tl.max = lambda x, axis: x.amax(dim=axis)
    tl.maximum = _minmax(torch.maximum, max)
    tl.minimum = _minmax(torch.minimum, min)
    tl.reshape = lambda x, shape: x.reshape(shape)
    tl.multiple_of = lambda x, values: x
    tl.static_range = range
    return tl


@contextmanager
def shimmed_kernel():
    triton = types.ModuleType("triton")
    triton.jit = lambda fn=None, **options: Kernel(fn) if fn is not None else Kernel
    triton.cdiv = lambda a, b: -(-a // b)
    triton.next_power_of_2 = lambda n: 1 if n <= 1 else 1 << (n - 1).bit_length()
    triton.language = _language()
    names = ("flashjolt.kernels.triton_unpack", "flashjolt.kernels.kernel")
    saved = {n: sys.modules.pop(n, None) for n in names}
    sys.modules["triton"], sys.modules["triton.language"] = triton, triton.language
    try:
        importlib.import_module(names[0])
        kernel = importlib.import_module(names[1])
        kernel._require_cuda = lambda tucker_k: None
        kernel._num_sms = lambda device: 4
        kernel.select_backend = lambda device: "triton"
        yield kernel
    finally:
        for n in ("triton", "triton.language", *names):
            sys.modules.pop(n, None)
        for n, module in saved.items():
            if module is not None:
                sys.modules[n] = module
                setattr(sys.modules["flashjolt.kernels"], n.rsplit(".", 1)[1], module)
