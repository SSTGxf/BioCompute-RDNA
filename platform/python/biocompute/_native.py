"""ctypes binding to the BioCompute native library (stable C ABI, biocompute.h)."""
from __future__ import annotations

import ctypes as C
import os
import sys
from pathlib import Path
from typing import List, Optional, Sequence

ABI_VERSION = 1

_ERROR_NAMES = {
    1: "InvalidArgument", 2: "ShapeMismatch", 3: "DTypeMismatch", 4: "DeviceMismatch", 5: "Unsupported",
    6: "OutOfMemory", 7: "DeviceLost", 8: "IOError", 9: "Internal", 10: "Interrupted", 11: "VersionMismatch",
}


class BioComputeError(RuntimeError):
    """Raised for every native failure. ``code`` is the bc_status value."""

    def __init__(self, message: str, code: int = 9):
        super().__init__(message)
        self.code = code
        self.kind = _ERROR_NAMES.get(code, "Internal")

    def __str__(self) -> str:  # pragma: no cover - formatting only
        return f"[{self.kind}] {self.args[0]}"


class UnsupportedError(BioComputeError):
    pass


class OutOfMemoryError(BioComputeError):
    pass


class DeviceLostError(BioComputeError):
    pass


def _library_candidates() -> List[Path]:
    names = {"win32": ["biocompute.dll", "libbiocompute.dll"], "darwin": ["libbiocompute.dylib"]}.get(
        sys.platform, ["libbiocompute.so", "libbiocompute.so.0"])
    out: List[Path] = []
    env = os.environ.get("BIOCOMPUTE_LIBRARY")
    if env:
        out.append(Path(env))
    here = Path(__file__).resolve().parent
    roots = [here, here / "lib", here.parent, here.parent.parent / "build", here.parent.parent.parent / "build",
             here.parent.parent.parent / "build" / "platform", Path.cwd()]
    for root in roots:
        for sub in ("", "Release", "bin", "lib"):
            for n in names:
                out.append(root / sub / n)
    return out


def _load() -> C.CDLL:
    tried = []
    for cand in _library_candidates():
        if cand.is_file():
            if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
                os.add_dll_directory(str(cand.parent))
            try:
                return C.CDLL(str(cand))
            except OSError as exc:  # pragma: no cover - platform specific
                tried.append(f"{cand}: {exc}")
        else:
            tried.append(str(cand))
    raise ImportError(
        "BioCompute native library not found. Build it (cmake -S platform -B build && cmake --build build) "
        "or set BIOCOMPUTE_LIBRARY to the path of biocompute.dll / libbiocompute.so.\nSearched:\n  "
        + "\n  ".join(tried[:12]))


lib = _load()

P = C.c_void_p
I64P = C.POINTER(C.c_int64)

_SIGNATURES = {
    "bc_abi_version": ([], C.c_int),
    "bc_version": ([], C.c_char_p),
    "bc_last_error": ([], C.c_char_p),
    "bc_last_error_code": ([], C.c_int),
    "bc_manual_seed": ([C.c_uint64], C.c_int),
    "bc_rng_state": ([], C.c_char_p),
    "bc_set_rng_state": ([C.c_char_p], C.c_int),
    "bc_set_fallback_policy": ([C.c_int], C.c_int),
    "bc_grad_enabled": ([], C.c_int),
    "bc_set_grad_enabled": ([C.c_int], C.c_int),
    "bc_ops_json": ([], C.c_char_p),
    "bc_functions_json": ([], C.c_char_p),
    "bc_devices_json": ([], C.c_char_p),
    "bc_set_default_device": ([C.c_char_p], C.c_int),
    "bc_device_stats_json": ([C.c_char_p], C.c_char_p),
    "bc_device_reset_stats": ([C.c_char_p], C.c_int),
    "bc_device_synchronize": ([C.c_char_p], C.c_int),
    "bc_device_reset": ([C.c_char_p], C.c_int),
    "bc_device_set_memory_limit": ([C.c_char_p, C.c_uint64], C.c_int),
    "bc_device_release_cached": ([C.c_char_p], C.c_int),
    "bc_transfer_probe_json": ([C.c_char_p, C.c_uint64], C.c_char_p),
    "bc_tensor_empty": ([I64P, C.c_int, C.c_int, C.c_char_p, C.POINTER(P)], C.c_int),
    "bc_tensor_full": ([I64P, C.c_int, C.c_double, C.c_int, C.c_char_p, C.POINTER(P)], C.c_int),
    "bc_tensor_randn": ([I64P, C.c_int, C.c_int, C.c_char_p, C.POINTER(P)], C.c_int),
    "bc_tensor_rand": ([I64P, C.c_int, C.c_int, C.c_char_p, C.POINTER(P)], C.c_int),
    "bc_tensor_from_buffer": ([P, C.c_int, I64P, C.c_int, C.c_int, C.c_char_p, C.POINTER(P)], C.c_int),
    "bc_tensor_free": ([P], None),
    "bc_tensor_info": ([P, C.POINTER(C.c_int), I64P, I64P, I64P, C.POINTER(C.c_int), C.POINTER(C.c_int),
                        C.POINTER(C.c_int)], C.c_int),
    "bc_tensor_device": ([P], C.c_char_p),
    "bc_tensor_id": ([P], C.c_uint64),
    "bc_tensor_read": ([P, P, C.c_size_t], C.c_int),
    "bc_tensor_write": ([P, P, C.c_size_t], C.c_int),
    "bc_tensor_set_requires_grad": ([P, C.c_int], C.c_int),
    "bc_tensor_grad": ([P, C.POINTER(P)], C.c_int),
    "bc_tensor_set_grad": ([P, P], C.c_int),
    "bc_tensor_retain_grad": ([P], C.c_int),
    "bc_tensor_backward": ([P, P, C.c_int], C.c_int),
    "bc_tensor_detach": ([P, C.POINTER(P)], C.c_int),
    "bc_tensor_to": ([P, C.c_char_p, C.c_int, C.POINTER(P)], C.c_int),
    "bc_tensor_assign": ([P, P], C.c_int),
    "bc_call": ([C.c_char_p, C.POINTER(P), C.c_int, C.c_char_p, C.POINTER(P), C.c_int, C.POINTER(C.c_int)], C.c_int),
    "bc_checkpoint_save": ([C.c_char_p, C.POINTER(C.c_char_p), C.POINTER(P), C.c_int, C.c_char_p], C.c_int),
    "bc_checkpoint_open": ([C.c_char_p, C.POINTER(P)], C.c_int),
    "bc_checkpoint_close": ([P], None),
    "bc_checkpoint_header_json": ([P], C.c_char_p),
    "bc_checkpoint_load": ([P, C.c_char_p, C.c_char_p, C.POINTER(P)], C.c_int),
}

for _name, (_args, _res) in _SIGNATURES.items():
    _fn = getattr(lib, _name)
    _fn.argtypes = _args
    _fn.restype = _res

_abi = lib.bc_abi_version()
if _abi != ABI_VERSION:
    raise ImportError(f"BioCompute native ABI {_abi} does not match the Python SDK (expects {ABI_VERSION}); "
                      "rebuild the native library and the package from the same revision")

NATIVE_VERSION = lib.bc_version().decode()


def error() -> BioComputeError:
    code = lib.bc_last_error_code()
    msg = lib.bc_last_error().decode(errors="replace") or "unknown error"
    cls = {5: UnsupportedError, 6: OutOfMemoryError, 7: DeviceLostError}.get(code, BioComputeError)
    return cls(msg, code)


def check(status: int) -> None:
    if status != 0:
        raise error()


def text(raw: Optional[bytes]) -> str:
    return raw.decode(errors="replace") if raw else ""


def shape_array(shape: Sequence[int]):
    arr = (C.c_int64 * max(len(shape), 1))(*[int(s) for s in shape])
    return arr, len(shape)


def encode(s: Optional[str]) -> Optional[bytes]:
    return None if s is None else s.encode()
