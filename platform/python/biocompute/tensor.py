"""BioCompute Tensor: a Python handle to a native strided tensor."""
from __future__ import annotations

import array
import ctypes as C
import json
import math
from typing import Any, Iterable, List, Optional, Sequence, Tuple, Union

from . import _native as N

try:  # numpy is optional; used for fast host interop when present
    import numpy as _np
except Exception:  # pragma: no cover - exercised only without numpy
    _np = None

DTypeLike = Union[str, "dtype"]
Shape = Tuple[int, ...]


class dtype(str):
    """Element type name (a ``str`` subclass, e.g. ``bc.float32 == "float32"``)."""

    _codes = {"float32": 0, "float16": 1, "float64": 2, "int32": 3, "int8": 4}
    _aliases = {"f32": "float32", "float": "float32", "f16": "float16", "half": "float16", "f64": "float64",
                "double": "float64", "i32": "int32", "int": "int32", "i8": "int8"}
    _sizes = {"float32": 4, "float16": 2, "float64": 8, "int32": 4, "int8": 1}
    _formats = {"float32": "f", "float64": "d", "int32": "i", "int8": "b", "float16": "e"}

    def __new__(cls, name: str):
        name = cls._aliases.get(str(name), str(name))
        if name not in cls._codes:
            raise ValueError(f"unknown dtype {name!r}; expected one of {sorted(cls._codes)}")
        return super().__new__(cls, name)

    @property
    def code(self) -> int:
        return self._codes[self]

    @property
    def itemsize(self) -> int:
        return self._sizes[self]

    @property
    def is_floating_point(self) -> bool:
        return self.startswith("float")

    @staticmethod
    def from_code(code: int) -> "dtype":
        for k, v in dtype._codes.items():
            if v == code:
                return dtype(k)
        raise ValueError(code)


float32 = dtype("float32")
float16 = dtype("float16")
float64 = dtype("float64")
int32 = dtype("int32")
int8 = dtype("int8")

_NUMPY_NAMES = {"float32": "float32", "float16": "float16", "float64": "float64", "int32": "int32", "int8": "int8"}


def _fmt_attr(value: Any) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        if math.isnan(value):
            return "nan"
        r = repr(value)
        return r if any(c in r for c in ".e") else r + ".0"
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(str(int(v)) for v in value) + "]"
    if isinstance(value, str):
        if '"' in value or ";" in value:
            raise ValueError("attribute strings may not contain quotes or ';'")
        return f'"{value}"'
    raise TypeError(f"unsupported attribute type {type(value).__name__}")


def attrs_string(attrs: dict) -> str:
    return ";".join(f"{k}={_fmt_attr(v)}" for k, v in attrs.items() if v is not None)


def call(name: str, *inputs: Optional["Tensor"], max_outputs: int = 8, **attrs: Any) -> List["Tensor"]:
    """Run a functional entry or registered operation by name (see ``bc.ops()``)."""
    n = len(inputs)
    arr = (C.c_void_p * max(n, 1))(*[t._h if t is not None else None for t in inputs])
    outs = (C.c_void_p * max_outputs)()
    count = C.c_int(0)
    N.check(N.lib.bc_call(name.encode(), arr, n, attrs_string(attrs).encode(), outs, max_outputs, C.byref(count)))
    return [Tensor._wrap(outs[i]) for i in range(count.value)]


def call1(name: str, *inputs: Optional["Tensor"], **attrs: Any) -> "Tensor":
    return call(name, *inputs, **attrs)[0]


def _infer(data: Any) -> Tuple[List[Any], Shape]:
    if isinstance(data, (int, float, bool)):
        return [data], ()
    if not isinstance(data, (list, tuple)):
        raise TypeError(f"cannot build a tensor from {type(data).__name__}")
    if not data:
        return [], (0,)
    parts = [_infer(x) for x in data]
    sub = parts[0][1]
    if any(p[1] != sub for p in parts):
        raise ValueError("ragged nested sequence: all rows must have the same shape")
    flat: List[Any] = []
    for p in parts:
        flat.extend(p[0])
    return flat, (len(data),) + sub


class Tensor:
    """Strided tensor on a BioCompute device. Created by factories such as
    :func:`biocompute.tensor`, :func:`biocompute.randn` or by operations."""

    __slots__ = ("_h", "__weakref__", "_is_param")

    def __init__(self, data: Any = None, dtype: Optional[DTypeLike] = None, device: Optional[str] = None,
                 requires_grad: bool = False):
        self._h = None
        self._is_param = False
        if data is None:
            raise TypeError("use biocompute.tensor(), zeros(), randn() or from_numpy() to create tensors")
        t = tensor(data, dtype=dtype, device=device, requires_grad=requires_grad)
        self._h, t._h = t._h, None

    @classmethod
    def _wrap(cls, handle: Optional[int]) -> Optional["Tensor"]:
        if not handle:
            return None
        t = object.__new__(cls)
        t._h = handle
        t._is_param = False
        return t

    def __del__(self):
        h = getattr(self, "_h", None)
        if h and N is not None and N.lib is not None:
            N.lib.bc_tensor_free(h)
            self._h = None

    # ---- metadata -----------------------------------------------------------
    def _info(self):
        rank = C.c_int()
        shape = (C.c_int64 * 16)()
        strides = (C.c_int64 * 16)()
        off = C.c_int64()
        dt = C.c_int()
        rg = C.c_int()
        leaf = C.c_int()
        N.check(N.lib.bc_tensor_info(self._h, C.byref(rank), shape, strides, C.byref(off), C.byref(dt), C.byref(rg),
                                     C.byref(leaf)))
        r = rank.value
        return tuple(shape[:r]), tuple(strides[:r]), off.value, dt.value, bool(rg.value), bool(leaf.value)

    @property
    def shape(self) -> Shape:
        return self._info()[0]

    def size(self, dim: Optional[int] = None):
        s = self.shape
        return s if dim is None else s[dim]

    def stride(self) -> Tuple[int, ...]:
        return self._info()[1]

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def dim(self) -> int:
        return self.ndim

    def numel(self) -> int:
        n = 1
        for s in self.shape:
            n *= s
        return n

    @property
    def dtype(self) -> dtype:
        return dtype.from_code(self._info()[3])

    @property
    def device(self) -> str:
        return N.text(N.lib.bc_tensor_device(self._h))

    @property
    def requires_grad(self) -> bool:
        return self._info()[4]

    @requires_grad.setter
    def requires_grad(self, value: bool) -> None:
        self.requires_grad_(value)

    @property
    def is_leaf(self) -> bool:
        return self._info()[5]

    def is_contiguous(self) -> bool:
        shape, strides, *_ = self._info()
        expected = 1
        for s, st in zip(reversed(shape), reversed(strides)):
            if s == 1:
                continue
            if st != expected:
                return False
            expected *= s
        return True

    def identity(self) -> int:
        """Stable id shared by all handles to the same tensor (useful for tied weights)."""
        return int(N.lib.bc_tensor_id(self._h))

    # ---- autograd -------------------------------------------------------------
    def requires_grad_(self, value: bool = True) -> "Tensor":
        N.check(N.lib.bc_tensor_set_requires_grad(self._h, int(value)))
        return self

    @property
    def grad(self) -> Optional["Tensor"]:
        out = C.c_void_p()
        N.check(N.lib.bc_tensor_grad(self._h, C.byref(out)))
        return Tensor._wrap(out.value)

    @grad.setter
    def grad(self, value: Optional["Tensor"]) -> None:
        N.check(N.lib.bc_tensor_set_grad(self._h, value._h if value is not None else None))

    def retain_grad(self) -> None:
        N.check(N.lib.bc_tensor_retain_grad(self._h))

    def backward(self, gradient: Optional["Tensor"] = None, retain_graph: bool = False) -> None:
        N.check(N.lib.bc_tensor_backward(self._h, gradient._h if gradient is not None else None, int(retain_graph)))

    def detach(self) -> "Tensor":
        out = C.c_void_p()
        N.check(N.lib.bc_tensor_detach(self._h, C.byref(out)))
        return Tensor._wrap(out.value)

    # ---- conversion -----------------------------------------------------------
    def to(self, device_or_dtype: Union[str, "Any"] = None, dtype: Optional[DTypeLike] = None) -> "Tensor":
        dev = None
        dt = -1
        target = device_or_dtype
        if hasattr(target, "name") and not isinstance(target, str):  # bc.device object
            target = str(target)
        if isinstance(target, str):
            try:
                dt = globals()["dtype"](target).code
            except ValueError:
                dev = target
        if dtype is not None:
            dt = globals()["dtype"](dtype).code
        out = C.c_void_p()
        N.check(N.lib.bc_tensor_to(self._h, N.encode(dev), dt, C.byref(out)))
        return Tensor._wrap(out.value)

    def cpu(self) -> "Tensor":
        return self.to("cpu")

    def float(self) -> "Tensor":
        return self.to(float32)

    def half(self) -> "Tensor":
        return self.to(float16)

    def double(self) -> "Tensor":
        return self.to(float64)

    def int(self) -> "Tensor":
        return self.to(int32)

    def contiguous(self) -> "Tensor":
        return call1("contiguous", self)

    def clone(self) -> "Tensor":
        return call1("clone", self)

    def _bytes(self) -> bytes:
        n = self.numel() * self.dtype.itemsize
        buf = (C.c_char * max(n, 1))()
        N.check(N.lib.bc_tensor_read(self._h, buf, n))
        return bytes(buf[:n])

    def numpy(self):
        if _np is None:
            raise RuntimeError("numpy is not installed; use tolist()")
        raw = self._bytes()
        return _np.frombuffer(raw, dtype=_NUMPY_NAMES[self.dtype]).reshape(self.shape).copy()

    def tolist(self):
        raw = self._bytes()
        dt = self.dtype
        if dt == "float16":
            import struct
            flat = list(struct.unpack(f"<{len(raw) // 2}e", raw))
        else:
            a = array.array(dtype._formats[dt])
            a.frombytes(raw)
            flat = a.tolist()
        shape = self.shape

        def build(off: int, dims: Sequence[int]):
            if not dims:
                return flat[off]
            step = 1
            for d in dims[1:]:
                step *= d
            return [build(off + i * step, dims[1:]) for i in range(dims[0])]

        return build(0, shape)

    def item(self) -> Union[float, int]:
        if self.numel() != 1:
            raise ValueError(f"item() needs a single element, tensor has shape {self.shape}")
        v = self.reshape([1]).tolist()[0]
        return v

    def copy_from(self, data: Any) -> "Tensor":
        """Overwrite contents in place from a numpy array, list or tensor."""
        if isinstance(data, Tensor):
            copy_(self, data)
            return self
        src = tensor(data, dtype=self.dtype, device="cpu")
        if tuple(src.shape) != tuple(self.shape):
            raise ValueError(f"shape {src.shape} does not match {self.shape}")
        copy_(self, src.to(self.device))
        return self

    # ---- views ----------------------------------------------------------------
    def reshape(self, *shape) -> "Tensor":
        shape = shape[0] if len(shape) == 1 and isinstance(shape[0], (list, tuple)) else shape
        return call1("reshape", self, shape=list(shape))

    view = reshape

    def permute(self, *dims) -> "Tensor":
        dims = dims[0] if len(dims) == 1 and isinstance(dims[0], (list, tuple)) else dims
        return call1("permute", self, dims=list(dims))

    def transpose(self, dim0: int, dim1: int) -> "Tensor":
        return call1("transpose", self, dim0=dim0, dim1=dim1)

    def t(self) -> "Tensor":
        return self.transpose(-2, -1)

    @property
    def T(self) -> "Tensor":
        return self.permute(list(reversed(range(self.ndim))))

    def unsqueeze(self, dim: int) -> "Tensor":
        return call1("unsqueeze", self, dim=dim)

    def squeeze(self, dim: int) -> "Tensor":
        return call1("squeeze", self, dim=dim)

    def flatten(self, start_dim: int = 0, end_dim: int = -1) -> "Tensor":
        return call1("flatten", self, start=start_dim, end=end_dim)

    def expand(self, *shape) -> "Tensor":
        shape = shape[0] if len(shape) == 1 and isinstance(shape[0], (list, tuple)) else shape
        return call1("expand", self, shape=list(shape))

    def __getitem__(self, key) -> "Tensor":
        if not isinstance(key, tuple):
            key = (key,)
        out = self
        dim = 0
        for k in key:
            if k is Ellipsis:
                dim = out.ndim - (len(key) - 1 - key.index(Ellipsis)) + 0
                continue
            if k is None:
                out = out.unsqueeze(dim)
                dim += 1
            elif isinstance(k, int):
                out = call1("select", out, dim=dim, index=k)
            elif isinstance(k, slice):
                start, stop, step = k.start, k.stop, k.step
                n = out.shape[dim]
                out = call1("slice", out, dim=dim, start=0 if start is None else start,
                            end=n if stop is None else stop, step=1 if step is None else step)
                dim += 1
            else:
                raise TypeError("only integers, slices, None and ... are supported as indices")
        return out

    def __setitem__(self, key, value) -> None:
        target = self[key]
        if isinstance(value, Tensor):
            copy_(target, value)
        else:
            fill_(target, float(value))

    # ---- math -------------------------------------------------------------------
    def _binary(self, other, fn: str, scalar_fn, reverse: bool = False) -> "Tensor":
        if isinstance(other, Tensor):
            return call1(fn, other, self) if reverse else call1(fn, self, other)
        if isinstance(other, (int, float)):
            return scalar_fn(float(other))
        return NotImplemented

    def __add__(self, o):
        return self._binary(o, "add", lambda v: call1("add_scalar", self, value=v))

    __radd__ = __add__

    def __sub__(self, o):
        return self._binary(o, "sub", lambda v: call1("add_scalar", self, value=-v))

    def __rsub__(self, o):
        return self._binary(o, "sub", lambda v: call1("add_scalar", call1("neg", self), value=v), reverse=True)

    def __mul__(self, o):
        return self._binary(o, "mul", lambda v: call1("mul_scalar", self, value=v))

    __rmul__ = __mul__

    def __truediv__(self, o):
        return self._binary(o, "div", lambda v: call1("mul_scalar", self, value=1.0 / v))

    def __rtruediv__(self, o):
        return self._binary(o, "div", lambda v: call1("mul_scalar", call1("pow_scalar", self, value=-1.0), value=v),
                            reverse=True)

    def __neg__(self):
        return call1("neg", self)

    def __pow__(self, p):
        if not isinstance(p, (int, float)):
            return NotImplemented
        return call1("pow_scalar", self, value=float(p))

    def __matmul__(self, o):
        return call1("matmul", self, o)

    def __rmatmul__(self, o):
        return call1("matmul", o, self)

    def __iadd__(self, o):
        if isinstance(o, Tensor):
            add_(self, o)
        else:
            add_(self, full(self.shape, float(o), dtype=self.dtype, device=self.device))
        return self

    def __imul__(self, o):
        if not isinstance(o, (int, float)):
            return NotImplemented
        call("scale_", self, factor=float(o), max_outputs=1)
        return self

    def matmul(self, o: "Tensor") -> "Tensor":
        return call1("matmul", self, o)

    def sum(self, dim=None, keepdim: bool = False) -> "Tensor":
        return call1("sum", self, dims=_dims(dim), keepdim=keepdim)

    def mean(self, dim=None, keepdim: bool = False) -> "Tensor":
        return call1("mean", self, dims=_dims(dim), keepdim=keepdim)

    def max(self, dim: int = -1, keepdim: bool = False) -> "Tensor":
        return call1("max", self, dim=dim, keepdim=keepdim)

    def argmax(self, dim: int = -1) -> "Tensor":
        return call1("argmax", self, dim=dim)

    def softmax(self, dim: int = -1) -> "Tensor":
        return call1("softmax", self, dim=dim)

    def log_softmax(self, dim: int = -1) -> "Tensor":
        return call1("log_softmax", self, dim=dim)

    def exp(self) -> "Tensor":
        return call1("exp", self)

    def log(self) -> "Tensor":
        return call1("log", self)

    def sqrt(self) -> "Tensor":
        return call1("sqrt", self)

    def tanh(self) -> "Tensor":
        return call1("tanh", self)

    def relu(self) -> "Tensor":
        return call1("relu", self)

    def abs(self) -> "Tensor":
        return call1("abs", self)

    def zero_(self) -> "Tensor":
        fill_(self, 0.0)
        return self

    def fill_(self, value: float) -> "Tensor":
        fill_(self, value)
        return self

    def copy_(self, src: "Tensor") -> "Tensor":
        copy_(self, src)
        return self

    def add_(self, other: "Tensor", alpha: float = 1.0) -> "Tensor":
        add_(self, other, alpha)
        return self

    def mul_(self, factor: float) -> "Tensor":
        call("scale_", self, factor=float(factor), max_outputs=1)
        return self

    def __len__(self) -> int:
        s = self.shape
        if not s:
            raise TypeError("len() of a 0-d tensor")
        return s[0]

    def __bool__(self) -> bool:
        if self.numel() != 1:
            raise ValueError("truth value of a multi-element tensor is ambiguous")
        return bool(self.item())

    def __float__(self) -> float:
        return float(self.item())

    def __int__(self) -> int:
        return int(self.item())

    def __repr__(self) -> str:
        if self._h is None:
            return "Tensor(<freed>)"
        extra = ", requires_grad=True" if self.requires_grad else ""
        n = self.numel()
        if n <= 64:
            body = repr(self.tolist())
        else:
            body = f"<{n} elements>"
        return f"tensor({body}, shape={self.shape}, dtype={self.dtype}, device={self.device}{extra})"


def _dims(dim) -> Optional[List[int]]:
    if dim is None:
        return None
    if isinstance(dim, int):
        return [dim]
    return list(dim)


def copy_(dst: Tensor, src: Tensor) -> None:
    call("copy_", dst, src, max_outputs=1)


def fill_(dst: Tensor, value: float) -> None:
    call("fill_", dst, value=float(value), max_outputs=1)


def add_(dst: Tensor, src: Tensor, alpha: float = 1.0) -> None:
    call("add_", dst, src, alpha=float(alpha), max_outputs=1)


# ---- factories -------------------------------------------------------------------------
def _resolve_device(device) -> Optional[bytes]:
    if device is None:
        return None
    return str(device).encode()


def _shape(shape) -> List[int]:
    if isinstance(shape, int):
        return [shape]
    return [int(s) for s in shape]


def _factory(fn, shape, dtype_, device, requires_grad, *extra) -> Tensor:
    arr, rank = N.shape_array(_shape(shape))
    out = C.c_void_p()
    N.check(fn(arr, rank, *extra, dtype(dtype_ or float32).code, _resolve_device(device), C.byref(out)))
    t = Tensor._wrap(out.value)
    if requires_grad:
        t.requires_grad_(True)
    return t


def empty(shape, dtype: Optional[DTypeLike] = None, device=None, requires_grad: bool = False) -> Tensor:
    return _factory(N.lib.bc_tensor_empty, shape, dtype, device, requires_grad)


def full(shape, value: float, dtype: Optional[DTypeLike] = None, device=None, requires_grad: bool = False) -> Tensor:
    return _factory(N.lib.bc_tensor_full, shape, dtype, device, requires_grad, C.c_double(value))


def zeros(shape, dtype: Optional[DTypeLike] = None, device=None, requires_grad: bool = False) -> Tensor:
    return full(shape, 0.0, dtype, device, requires_grad)


def ones(shape, dtype: Optional[DTypeLike] = None, device=None, requires_grad: bool = False) -> Tensor:
    return full(shape, 1.0, dtype, device, requires_grad)


def randn(shape, dtype: Optional[DTypeLike] = None, device=None, requires_grad: bool = False) -> Tensor:
    """Standard normal samples (host RNG seeded by :func:`manual_seed`)."""
    return _factory(N.lib.bc_tensor_randn, shape, dtype, device, requires_grad)


def rand(shape, dtype: Optional[DTypeLike] = None, device=None, requires_grad: bool = False) -> Tensor:
    return _factory(N.lib.bc_tensor_rand, shape, dtype, device, requires_grad)


def zeros_like(t: Tensor) -> Tensor:
    return zeros(t.shape, t.dtype, t.device)


def ones_like(t: Tensor) -> Tensor:
    return ones(t.shape, t.dtype, t.device)


def _from_bytes(raw: bytes, src_dtype: dtype, shape: Sequence[int], target: dtype, device, requires_grad) -> Tensor:
    arr, rank = N.shape_array(list(shape))
    out = C.c_void_p()
    buf = C.create_string_buffer(raw, max(len(raw), 1))
    N.check(N.lib.bc_tensor_from_buffer(buf, src_dtype.code, arr, rank, target.code, _resolve_device(device),
                                        C.byref(out)))
    t = Tensor._wrap(out.value)
    if requires_grad:
        t.requires_grad_(True)
    return t


def from_numpy(a, device=None, dtype: Optional[DTypeLike] = None, requires_grad: bool = False) -> Tensor:
    if _np is None:
        raise RuntimeError("numpy is not installed")
    a = _np.ascontiguousarray(a)
    kind = a.dtype.name
    mapping = {"float32": float32, "float64": float64, "float16": float16, "int32": int32, "int8": int8,
               "int64": int32, "bool": int32, "uint8": int32, "int16": int32}
    if kind not in mapping:
        raise TypeError(f"unsupported numpy dtype {kind}")
    src = mapping[kind]
    if kind in ("int64", "bool", "uint8", "int16"):
        if kind == "int64" and a.size and (a.max() > 2**31 - 1 or a.min() < -2**31):
            raise OverflowError("int64 values exceed the int32 range supported by BioCompute")
        a = a.astype(_np.int32)
    target = globals()["dtype"](dtype) if dtype is not None else src
    return _from_bytes(a.tobytes(), src, a.shape, target, device, requires_grad)


def tensor(data: Any, dtype: Optional[DTypeLike] = None, device=None, requires_grad: bool = False) -> Tensor:
    """Create a tensor from nested lists, scalars, numpy arrays or another tensor."""
    if isinstance(data, Tensor):
        t = data.detach().to(device) if device is not None else data.detach().clone()
        if dtype is not None:
            t = t.to(dtype)
        return t.requires_grad_(True) if requires_grad else t
    if _np is not None and isinstance(data, _np.ndarray):
        return from_numpy(data, device=device, dtype=dtype, requires_grad=requires_grad)
    flat, shape = _infer(data)
    is_int = all(isinstance(v, (int, bool)) for v in flat) and flat
    target = globals()["dtype"](dtype) if dtype is not None else (int32 if is_int else float32)
    if is_int and not target.is_floating_point:
        raw = array.array("i", [int(v) for v in flat]).tobytes()
        src = int32
    else:
        raw = array.array("d", [float(v) for v in flat]).tobytes()
        src = float64
    return _from_bytes(raw, src, shape, target, device, requires_grad)


def manual_seed(seed: int) -> None:
    """Seed the native host RNG used by randn/rand and dropout masks."""
    N.check(N.lib.bc_manual_seed(int(seed) & 0xFFFFFFFFFFFFFFFF))


def manual_seed_state() -> str:
    return N.text(N.lib.bc_rng_state())


def set_manual_seed_state(state: str) -> None:
    N.check(N.lib.bc_set_rng_state(state.encode()))


def arange(start: int, end: Optional[int] = None, dtype: Optional[DTypeLike] = None, device=None) -> Tensor:
    if end is None:
        start, end = 0, start
    return tensor(list(range(start, end)), dtype=dtype or int32, device=device)


__all__ = [
    "Tensor", "dtype", "float32", "float16", "float64", "int32", "int8", "tensor", "from_numpy", "empty",
    "zeros", "ones", "full", "randn", "rand", "zeros_like", "ones_like", "arange", "call", "call1", "copy_",
    "fill_", "add_", "manual_seed", "manual_seed_state", "set_manual_seed_state",
]
