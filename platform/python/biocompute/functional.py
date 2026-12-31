"""Functional operations (``biocompute.nn.functional``). All are differentiable
unless noted, run on the tensors' device and dispatch to native kernels."""
from __future__ import annotations

from typing import Optional, Sequence

from .tensor import Tensor, call, call1, _dims


def add(a: Tensor, b: Tensor) -> Tensor: return call1("add", a, b)
def sub(a: Tensor, b: Tensor) -> Tensor: return call1("sub", a, b)
def mul(a: Tensor, b: Tensor) -> Tensor: return call1("mul", a, b)
def div(a: Tensor, b: Tensor) -> Tensor: return call1("div", a, b)
def neg(x: Tensor) -> Tensor: return call1("neg", x)
def exp(x: Tensor) -> Tensor: return call1("exp", x)
def log(x: Tensor) -> Tensor: return call1("log", x)
def sqrt(x: Tensor) -> Tensor: return call1("sqrt", x)
def rsqrt(x: Tensor) -> Tensor: return call1("rsqrt", x)
def tanh(x: Tensor) -> Tensor: return call1("tanh", x)
def sigmoid(x: Tensor) -> Tensor: return call1("sigmoid", x)
def abs(x: Tensor) -> Tensor: return call1("abs", x)
def square(x: Tensor) -> Tensor: return call1("square", x)
def relu(x: Tensor) -> Tensor: return call1("relu", x)
def silu(x: Tensor) -> Tensor: return call1("silu", x)


def gelu(x: Tensor, approximate: str = "none") -> Tensor:
    """GELU; ``approximate="tanh"`` selects the tanh approximation."""
    return call1("gelu", x, approximate=approximate)


def pow(x: Tensor, p: float) -> Tensor: return call1("pow_scalar", x, value=float(p))


def clamp(x: Tensor, min: Optional[float] = None, max: Optional[float] = None) -> Tensor:
    return call1("clamp", x, min=None if min is None else float(min), max=None if max is None else float(max))


def matmul(a: Tensor, b: Tensor) -> Tensor:
    """Batched matrix product with broadcasting of batch dimensions."""
    return call1("matmul", a, b)


def linear(x: Tensor, weight: Tensor, bias: Optional[Tensor] = None) -> Tensor:
    """``x @ weight.T + bias`` with weight shaped [out_features, in_features]."""
    return call1("linear", x, weight, bias) if bias is not None else call1("linear", x, weight)


def sum(x: Tensor, dim=None, keepdim: bool = False) -> Tensor:
    return call1("sum", x, dims=_dims(dim), keepdim=keepdim)


def mean(x: Tensor, dim=None, keepdim: bool = False) -> Tensor:
    return call1("mean", x, dims=_dims(dim), keepdim=keepdim)


def max(x: Tensor, dim: int = -1, keepdim: bool = False) -> Tensor:
    """Maximum values along ``dim`` (no gradient)."""
    return call1("max", x, dim=dim, keepdim=keepdim)


def argmax(x: Tensor, dim: int = -1) -> Tensor: return call1("argmax", x, dim=dim)
def softmax(x: Tensor, dim: int = -1) -> Tensor: return call1("softmax", x, dim=dim)
def log_softmax(x: Tensor, dim: int = -1) -> Tensor: return call1("log_softmax", x, dim=dim)


def cat(tensors: Sequence[Tensor], dim: int = 0) -> Tensor:
    return call1("cat", *tensors, dim=dim)


def layer_norm(x: Tensor, weight: Optional[Tensor] = None, bias: Optional[Tensor] = None, eps: float = 1e-5) -> Tensor:
    return call1("layer_norm", x, weight, bias, eps=float(eps))


def rms_norm(x: Tensor, weight: Optional[Tensor] = None, eps: float = 1e-6) -> Tensor:
    return call1("rms_norm", x, weight, eps=float(eps))


def embedding(indices: Tensor, weight: Tensor) -> Tensor:
    return call1("embedding", indices, weight)


def dropout(x: Tensor, p: float = 0.5, training: bool = True) -> Tensor:
    """Inverted dropout. Masks come from a counter-based hash, identical on every device."""
    if not training or p == 0:
        return x
    return call1("dropout", x, p=float(p), training=True)


def cross_entropy(logits: Tensor, targets: Tensor, ignore_index: int = -100) -> Tensor:
    """Mean cross entropy over rows of ``logits`` [..., C] with int32 targets [...]."""
    return call1("cross_entropy", logits, targets, ignore_index=ignore_index)


def mse_loss(input: Tensor, target: Tensor) -> Tensor:
    return call1("mse_loss", input, target)


def scaled_dot_product_attention(q: Tensor, k: Tensor, v: Tensor, attn_mask: Optional[Tensor] = None,
                                 dropout_p: float = 0.0, is_causal: bool = False, training: bool = False) -> Tensor:
    args = [q, k, v] + ([attn_mask] if attn_mask is not None else [])
    return call1("scaled_dot_product_attention", *args, causal=is_causal, dropout_p=float(dropout_p), training=training)


def sum_to(x: Tensor, shape: Sequence[int]) -> Tensor:
    return call1("sum_to", x, shape=list(shape))


def nonfinite_count(x: Tensor) -> Tensor:
    return call1("nonfinite_count", x)


__all__ = [n for n in dir() if not n.startswith("_") and n not in ("annotations", "Optional", "Sequence", "Tensor",
                                                                     "call", "call1")]
