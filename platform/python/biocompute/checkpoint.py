"""Native checkpoint files (format documented in checkpoint.hpp; shared with C++)."""
from __future__ import annotations

import ctypes as C
import json
from typing import Dict, Iterable, Optional, Tuple

from . import _native as N
from .tensor import Tensor


def save(path: str, tensors: Dict[str, Tensor], metadata: Optional[dict] = None) -> None:
    """Atomically write named tensors (+ JSON metadata) with per-tensor CRC32."""
    names = list(tensors)
    arr_names = (C.c_char_p * max(len(names), 1))(*[n.encode() for n in names])
    arr = (C.c_void_p * max(len(names), 1))(*[tensors[n]._h for n in names])
    N.check(N.lib.bc_checkpoint_save(str(path).encode(), arr_names, arr, len(names),
                                     json.dumps(metadata or {}, allow_nan=True).encode()))


class Checkpoint:
    """Reader. ``header`` holds format info, ``metadata`` the user dictionary."""

    def __init__(self, path: str):
        h = C.c_void_p()
        N.check(N.lib.bc_checkpoint_open(str(path).encode(), C.byref(h)))
        self._h = h.value
        self.path = str(path)
        self.header = json.loads(N.text(N.lib.bc_checkpoint_header_json(self._h)))
        self.metadata = self.header.get("metadata", {})

    def names(self):
        return [t["name"] for t in self.header["tensors"]]

    def load(self, name: str, device: Optional[str] = None) -> Tensor:
        out = C.c_void_p()
        N.check(N.lib.bc_checkpoint_load(self._h, name.encode(), N.encode(device), C.byref(out)))
        return Tensor._wrap(out.value)

    def load_all(self, prefix: str = "", device: Optional[str] = None) -> Dict[str, Tensor]:
        return {n[len(prefix):]: self.load(n, device) for n in self.names() if n.startswith(prefix)}

    def close(self) -> None:
        if getattr(self, "_h", None):
            N.lib.bc_checkpoint_close(self._h)
            self._h = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def load(path: str, device: Optional[str] = None) -> Tuple[Dict[str, Tensor], dict]:
    with Checkpoint(path) as c:
        return c.load_all("", device), c.metadata
