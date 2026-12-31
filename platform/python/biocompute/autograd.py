"""Gradient-mode control and numerical gradient checking."""
from __future__ import annotations

import contextlib
import random
from typing import Callable, List, Sequence

from ._native import lib


def is_grad_enabled() -> bool:
    return bool(lib.bc_grad_enabled())


def set_grad_enabled(enabled: bool) -> bool:
    """Set the thread's grad mode; returns the previous mode."""
    return bool(lib.bc_set_grad_enabled(int(enabled)))


@contextlib.contextmanager
def no_grad():
    """Disable gradient recording (inference, optimizer updates)."""
    prev = set_grad_enabled(False)
    try:
        yield
    finally:
        set_grad_enabled(prev)


@contextlib.contextmanager
def enable_grad():
    prev = set_grad_enabled(True)
    try:
        yield
    finally:
        set_grad_enabled(prev)


def gradcheck(fn: Callable[..., "Tensor"], inputs: Sequence["Tensor"], eps: float = 1e-6, atol: float = 1e-5,
              rtol: float = 1e-3) -> float:
    """Compare analytic gradients of ``sum(fn(*inputs) * w)`` with central differences.

    Inputs are copied to float64 on the CPU reference backend. Returns the
    maximum absolute error; raises AssertionError on mismatch.
    """
    from .tensor import tensor, float64

    xs = [tensor(t.detach().to("cpu").tolist(), dtype=float64, requires_grad=t.requires_grad) for t in inputs]
    out = fn(*xs)
    rng = random.Random(1234)
    w = tensor([rng.gauss(0, 1) for _ in range(out.numel())], dtype=float64).reshape(list(out.shape) or [1]).reshape(
        list(out.shape))
    scal = lambda o: (o.to(float64) * w).sum()  # noqa: E731
    loss = scal(out)
    loss.backward()
    worst = 0.0
    for x in xs:
        if not x.requires_grad:
            continue
        analytic = x.grad.tolist() if x.ndim else [x.grad.item()]
        flat_a = _flatten(analytic)
        base = _flatten(x.detach().tolist() if x.ndim else [x.item()])
        for i in range(len(base)):
            with no_grad():
                v = list(base)
                v[i] = base[i] + eps
                x.copy_from(_reshape(v, x.shape))
                fp = scal(fn(*xs)).item()
                v[i] = base[i] - eps
                x.copy_from(_reshape(v, x.shape))
                fm = scal(fn(*xs)).item()
                x.copy_from(_reshape(base, x.shape))
            num = (fp - fm) / (2 * eps)
            err = abs(num - flat_a[i])
            worst = max(worst, err)
            if err > atol + rtol * abs(num):
                raise AssertionError(f"gradcheck: element {i}: analytic {flat_a[i]} vs numeric {num}")
    return worst


def _flatten(x) -> List[float]:
    if isinstance(x, list):
        out: List[float] = []
        for v in x:
            out.extend(_flatten(v))
        return out
    return [x]


def _reshape(flat: List[float], shape):
    if not shape:
        return flat[0]
    step = 1
    for d in shape[1:]:
        step *= d
    return [_reshape(flat[i * step:(i + 1) * step], shape[1:]) for i in range(shape[0])]
