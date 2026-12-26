"""BioCompute: an independent AI compute framework (tensors, autograd, nn,
training, inference) on a backend-independent device layer. Vulkan is the
primary GPU backend; Apex Tech plugs in as the acceleration engine.

    import biocompute as bc
    device = bc.device("gpu:0")          # or "cpu"
    x = bc.randn((128, 640), device=device)
"""
from __future__ import annotations

import json as _json
from typing import Dict, List, Optional

from . import _native
from ._native import BioComputeError, DeviceLostError, OutOfMemoryError, UnsupportedError
from .tensor import (Tensor, dtype, float16, float32, float64, int8, int32, arange, empty, from_numpy, full,
                     manual_seed, ones, ones_like, rand, randn, tensor, zeros, zeros_like, call as _call)
from .autograd import enable_grad, gradcheck, is_grad_enabled, no_grad, set_grad_enabled
from .functional import (cat, cross_entropy, exp, gelu, layer_norm, linear, log, log_softmax, matmul, mean,
                         mse_loss, relu, rms_norm, scaled_dot_product_attention, silu, softmax, sqrt, sum, tanh)
from . import functional, nn, optim, data, train, inference, checkpoint, biollm

__version__ = _native.NATIVE_VERSION
ABI_VERSION = _native.ABI_VERSION

save = checkpoint.save
load = checkpoint.load


class Device:
    """A compute device handle (``bc.device("gpu:0")``). Usable wherever a device string is accepted."""

    def __init__(self, spec: str = "cpu"):
        spec = str(spec)
        if ":" not in spec:
            spec += ":0"
        kind, idx = spec.split(":", 1)
        kind = {"vulkan": "gpu", "vk": "gpu"}.get(kind, kind)
        if kind not in ("cpu", "gpu") or not idx.isdigit():
            raise ValueError(f"invalid device {spec!r}; expected cpu, cpu:N, gpu:N or vulkan:N")
        self.name = f"{kind}:{idx}"
        if kind == "gpu":
            found = [d for d in devices() if d["device"] == self.name]
            if not found:
                status = _json.loads(_native.text(_native.lib.bc_devices_json())).get("vulkan_status", "")
                raise UnsupportedError(f"{self.name} is not available ({status}). Available: "
                                       f"{[d['device'] for d in devices()]}", 5)

    def __str__(self) -> str:
        return self.name

    def __repr__(self) -> str:
        return f"device({self.name!r})"

    def __eq__(self, other) -> bool:
        return str(self) == str(other)

    def __hash__(self) -> int:
        return hash(self.name)

    @property
    def type(self) -> str:
        return self.name.split(":")[0]

    @property
    def capabilities(self) -> dict:
        for d in devices():
            if d["device"] == self.name:
                return d["capabilities"]
        return devices()[0]["capabilities"] if self.type == "cpu" else {}

    def stats(self) -> dict:
        return _json.loads(_native.text(_native.lib.bc_device_stats_json(self.name.encode())))

    def reset_stats(self) -> None:
        _native.check(_native.lib.bc_device_reset_stats(self.name.encode()))

    def synchronize(self) -> None:
        _native.check(_native.lib.bc_device_synchronize(self.name.encode()))

    def set_memory_limit(self, bytes_: int) -> None:
        _native.check(_native.lib.bc_device_set_memory_limit(self.name.encode(), int(bytes_)))

    def empty_cache(self) -> None:
        _native.check(_native.lib.bc_device_release_cached(self.name.encode()))

    def reset(self) -> None:
        """Recreate the device context after a device-lost error."""
        _native.check(_native.lib.bc_device_reset(self.name.encode()))

    def probe_transfer(self, nbytes: int = 16 << 20) -> dict:
        return _json.loads(_native.text(_native.lib.bc_transfer_probe_json(self.name.encode(), int(nbytes))))


def device(spec: str = "cpu") -> Device:
    return Device(spec)


def devices() -> List[dict]:
    """Every usable device with its capability report."""
    return _json.loads(_native.text(_native.lib.bc_devices_json()))["devices"]


def system_info() -> dict:
    info = _json.loads(_native.text(_native.lib.bc_devices_json()))
    info["python_sdk_abi"] = ABI_VERSION
    return info


def is_gpu_available() -> bool:
    return any(d["kind"] == "vulkan" for d in devices())


def set_default_device(dev) -> None:
    _native.check(_native.lib.bc_set_default_device(str(dev).encode()))


def set_fallback_policy(policy: str) -> None:
    """``"allow"`` (default), ``"warn"`` or ``"error"`` when an op must fall back to the CPU."""
    _native.check(_native.lib.bc_set_fallback_policy({"allow": 0, "warn": 1, "error": 2}[policy]))


def ops() -> List[dict]:
    """Registered native operations (kernels per backend, differentiability)."""
    return _json.loads(_native.text(_native.lib.bc_ops_json()))


def check_version(minimum: str) -> None:
    """Raise if the native library is older than ``minimum`` (e.g. "0.9.7")."""
    def key(v: str):
        return [int(p) for p in v.split("-")[0].split(".")]
    if key(__version__) < key(minimum):
        raise RuntimeError(f"BioCompute {__version__} is older than required {minimum}")


__all__ = [
    "Tensor", "Device", "device", "devices", "system_info", "is_gpu_available", "set_default_device",
    "set_fallback_policy", "ops", "check_version", "dtype", "float16", "float32", "float64", "int8", "int32",
    "tensor", "from_numpy", "empty", "zeros", "ones", "full", "randn", "rand", "arange", "zeros_like", "ones_like",
    "manual_seed", "no_grad", "enable_grad", "is_grad_enabled", "set_grad_enabled", "gradcheck", "matmul", "linear",
    "softmax", "log_softmax", "sum", "mean", "exp", "log", "sqrt", "tanh", "relu", "gelu", "silu", "layer_norm",
    "rms_norm", "cat", "cross_entropy", "mse_loss", "scaled_dot_product_attention", "functional", "nn", "optim",
    "data", "train", "inference", "checkpoint", "biollm", "save", "load", "BioComputeError", "UnsupportedError",
    "OutOfMemoryError", "DeviceLostError", "__version__",
]
