"""BioCompute NN: modules with PyTorch-style parameter naming.

Parameter names match the native C++ modules and BioLLM's BioGPT, so state
dicts and native checkpoints interchange by name.
"""
from __future__ import annotations

import math
from collections import OrderedDict
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

from .. import functional as F
from .._native import lib, check
from ..tensor import Tensor, call1, copy_, rand, randn, zeros, ones, tensor, int32
from ..autograd import no_grad, is_grad_enabled as _grad_enabled
from ..functional import cross_entropy, mse_loss  # re-exported: bc.nn.mse_loss

functional = F


class Parameter(Tensor):
    """Marker type returned by :func:`parameter`; behaves like a Tensor."""


def parameter(t: Tensor) -> Tensor:
    t = t.detach()
    t.requires_grad_(True)
    t._is_param = True
    return t


class Module:
    """Base class. Assigning a Tensor created with :func:`parameter` (or any
    module) as an attribute registers it."""

    def __init__(self) -> None:
        object.__setattr__(self, "_parameters", OrderedDict())
        object.__setattr__(self, "_modules", OrderedDict())
        object.__setattr__(self, "training", True)

    def __setattr__(self, name: str, value) -> None:
        params = self.__dict__.get("_parameters")
        if params is None:
            raise RuntimeError("call Module.__init__() before assigning attributes")
        if isinstance(value, Module):
            self._modules[name] = value
        elif isinstance(value, Tensor) and getattr(value, "_is_param", False):
            params[name] = value
        elif value is None and name in params:
            params[name] = None
        object.__setattr__(self, name, value)

    def forward(self, *args, **kwargs):
        raise NotImplementedError(f"{type(self).__name__}.forward")

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def named_parameters(self, prefix: str = "") -> Iterator[Tuple[str, Tensor]]:
        for n, p in self._parameters.items():
            if p is not None:
                yield prefix + n, p
        for n, m in self._modules.items():
            yield from m.named_parameters(prefix + n + ".")

    def parameters(self) -> List[Tensor]:
        seen, out = set(), []
        for _, p in self.named_parameters():
            if p.identity() not in seen:
                seen.add(p.identity())
                out.append(p)
        return out

    def named_modules(self, prefix: str = "") -> Iterator[Tuple[str, "Module"]]:
        yield prefix.rstrip("."), self
        for n, m in self._modules.items():
            yield from m.named_modules(prefix + n + ".")

    def children(self) -> List["Module"]:
        return list(self._modules.values())

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def train(self, mode: bool = True) -> "Module":
        object.__setattr__(self, "training", mode)
        for m in self._modules.values():
            m.train(mode)
        return self

    def eval(self) -> "Module":
        return self.train(False)

    def to(self, device=None, dtype=None) -> "Module":
        """Move/cast parameters in place (Python objects and optimizer references stay valid)."""
        for p in self.parameters():
            moved = p.detach().to(str(device) if device is not None else None, dtype)
            check(lib.bc_tensor_assign(p._h, moved._h))
        return self

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.grad = None

    def state_dict(self) -> "OrderedDict[str, Tensor]":
        return OrderedDict((n, p.detach()) for n, p in self.named_parameters())

    def load_state_dict(self, state: Dict[str, Tensor], strict: bool = True) -> List[str]:
        missing = []
        own = dict(self.named_parameters())
        with no_grad():
            for n, p in own.items():
                if n not in state:
                    missing.append(n)
                    continue
                src = state[n]
                if tuple(src.shape) != tuple(p.shape):
                    raise ValueError(f"{n}: shape {src.shape} does not match {p.shape}")
                copy_(p, src.to(p.device).to(p.dtype))
        if strict:
            unexpected = [k for k in state if k not in own]
            if missing or unexpected:
                raise KeyError(f"missing={missing} unexpected={unexpected}")
        return missing

    def __repr__(self) -> str:
        lines = [f"{type(self).__name__}("]
        for n, m in self._modules.items():
            lines.append(f"  ({n}): " + repr(m).replace("\n", "\n  "))
        lines.append(")")
        return "\n".join(lines) if self._modules else f"{type(self).__name__}()"


def _uniform(shape, bound: float, device) -> Tensor:
    with no_grad():
        return parameter((rand(shape, device=device) * 2.0 - 1.0) * bound)


class Linear(Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True, device=None):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        bound = 1.0 / math.sqrt(in_features)
        self.weight = _uniform((out_features, in_features), bound, device)
        self.bias = _uniform((out_features,), bound, device) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        q = self.__dict__.get("qweight")
        if q is not None and not (x.requires_grad and _grad_enabled()):
            from ..tensor import call1 as _c
            shape = list(x.shape)
            y = _c("linear_int8", x.reshape(-1, self.in_features), q, self.__dict__["qscale"],
                   self.bias.detach() if self.bias is not None else None)
            return y.reshape(shape[:-1] + [self.out_features])
        return F.linear(x, self.weight, self.bias)

    def quantize_int8(self) -> None:
        """Weight-only per-output-channel INT8 for inference (CPU kernel; other devices fall back)."""
        from ..tensor import call as _call
        with no_grad():
            q, s = _call("quantize_int8_rows", self.weight.detach().contiguous())
        object.__setattr__(self, "qweight", q)
        object.__setattr__(self, "qscale", s)

    def dequantize(self) -> None:
        object.__setattr__(self, "qweight", None)
        object.__setattr__(self, "qscale", None)

    def __repr__(self) -> str:
        return f"Linear(in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None})"


class Embedding(Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, device=None):
        super().__init__()
        self.weight = parameter(randn((num_embeddings, embedding_dim), device=device))

    def forward(self, indices: Tensor) -> Tensor:
        return F.embedding(indices, self.weight)


class LayerNorm(Module):
    def __init__(self, dim: int, eps: float = 1e-5, elementwise_affine: bool = True, device=None):
        super().__init__()
        self.eps = eps
        self.weight = parameter(ones((dim,), device=device)) if elementwise_affine else None
        self.bias = parameter(zeros((dim,), device=device)) if elementwise_affine else None

    def forward(self, x: Tensor) -> Tensor:
        return F.layer_norm(x, self.weight, self.bias, self.eps)


class RMSNorm(Module):
    def __init__(self, dim: int, eps: float = 1e-6, device=None):
        super().__init__()
        self.eps = eps
        self.weight = parameter(ones((dim,), device=device))

    def forward(self, x: Tensor) -> Tensor:
        return F.rms_norm(x, self.weight, self.eps)


class Dropout(Module):
    def __init__(self, p: float = 0.5):
        super().__init__()
        self.p = p

    def forward(self, x: Tensor) -> Tensor:
        return F.dropout(x, self.p, self.training)


class GELU(Module):
    def __init__(self, approximate: str = "none"):
        super().__init__()
        self.approximate = approximate

    def forward(self, x: Tensor) -> Tensor:
        return F.gelu(x, self.approximate)


class ReLU(Module):
    def forward(self, x: Tensor) -> Tensor:
        return F.relu(x)


class SiLU(Module):
    def forward(self, x: Tensor) -> Tensor:
        return F.silu(x)


class Softmax(Module):
    def __init__(self, dim: int = -1):
        super().__init__()
        self.dim = dim

    def forward(self, x: Tensor) -> Tensor:
        return F.softmax(x, self.dim)


class Sequential(Module):
    def __init__(self, *modules: Module):
        super().__init__()
        if len(modules) == 1 and isinstance(modules[0], (list, tuple)):
            modules = tuple(modules[0])
        for i, m in enumerate(modules):
            setattr(self, str(i), m)

    def __getitem__(self, i: int) -> Module:
        return list(self._modules.values())[i]

    def __len__(self) -> int:
        return len(self._modules)

    def append(self, m: Module) -> "Sequential":
        setattr(self, str(len(self._modules)), m)
        return self

    def forward(self, x: Tensor) -> Tensor:
        for m in self._modules.values():
            x = m(x)
        return x


class MultiheadAttention(Module):
    """Causal multi-head self-attention with separate key/query/value projections
    (BioLLM ``CausalSelfAttention`` layout) and optional KV cache."""

    def __init__(self, dim: int, heads: int, dropout: float = 0.0, causal: bool = True, qkv_bias: bool = False,
                 device=None):
        super().__init__()
        if dim % heads:
            raise ValueError("dim must be divisible by heads")
        self.dim, self.heads, self.p, self.causal = dim, heads, dropout, causal
        self.key = Linear(dim, dim, qkv_bias, device)
        self.query = Linear(dim, dim, qkv_bias, device)
        self.value = Linear(dim, dim, qkv_bias, device)
        self.proj = Linear(dim, dim, True, device)

    def _split(self, t: Tensor) -> Tensor:
        b, n, _ = t.shape
        return t.reshape(b, n, self.heads, self.dim // self.heads).permute(0, 2, 1, 3)

    def _merge(self, t: Tensor) -> Tensor:
        b, _, n, _ = t.shape
        return t.permute(0, 2, 1, 3).reshape(b, n, self.dim)

    def forward(self, x: Tensor, cache: Optional[dict] = None, pos: int = 0) -> Tensor:
        q, k, v = self._split(self.query(x)), self._split(self.key(x)), self._split(self.value(x))
        if cache is not None:
            n = x.shape[1]
            with no_grad():
                copy_(cache["k"][:, :, pos:pos + n], k)
                copy_(cache["v"][:, :, pos:pos + n], v)
            k, v = cache["k"][:, :, :pos + n], cache["v"][:, :, :pos + n]
            y = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
            return self.proj(self._merge(y))
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.p, is_causal=self.causal, training=self.training)
        return F.dropout(self.proj(self._merge(y)), self.p, self.training)


class TransformerBlock(Module):
    """Pre-norm block: x + attn(ln1(x)); x + mlp(ln2(x))."""

    def __init__(self, dim: int, heads: int, dropout: float = 0.0, mlp_ratio: int = 4, device=None):
        super().__init__()
        self.ln1 = LayerNorm(dim, device=device)
        self.attn = MultiheadAttention(dim, heads, dropout, True, False, device)
        self.ln2 = LayerNorm(dim, device=device)
        self.mlp = Sequential(Linear(dim, mlp_ratio * dim, device=device), GELU(),
                              Linear(mlp_ratio * dim, dim, device=device), Dropout(dropout))

    def forward(self, x: Tensor, cache: Optional[dict] = None, pos: int = 0) -> Tensor:
        x = x + self.attn(self.ln1(x), cache, pos)
        return x + self.mlp(self.ln2(x))


class TransformerLM(Module):
    """Decoder-only language model compatible with BioLLM Sinclair (BioGPT)."""

    def __init__(self, vocab_size: int = 8000, block_size: int = 128, n_layer: int = 10, n_head: int = 10,
                 n_embd: int = 640, dropout: float = 0.1, tie_weights: bool = True, device=None):
        super().__init__()
        self.config = dict(vocab_size=vocab_size, block_size=block_size, n_layer=n_layer, n_head=n_head,
                           n_embd=n_embd, dropout=dropout, tie_weights=tie_weights)
        self.token_emb = Embedding(vocab_size, n_embd, device)
        self.pos_emb = Embedding(block_size, n_embd, device)
        self.drop = Dropout(dropout)
        self.blocks = Sequential(*[TransformerBlock(n_embd, n_head, dropout, 4, device) for _ in range(n_layer)])
        self.ln_f = LayerNorm(n_embd, device=device)
        self.head = Linear(n_embd, vocab_size, bias=False, device=device)
        with no_grad():  # BioGPT init: N(0, 0.02) weights, zero biases
            for name, p in self.named_parameters():
                if ".ln" in name or name.startswith("ln_"):
                    continue
                copy_(p, zeros(p.shape, device=p.device) if name.endswith("bias")
                      else randn(p.shape, device=p.device) * 0.02)
        if tie_weights:
            self.head.weight = self.token_emb.weight

    @staticmethod
    def from_config(cfg: dict, device=None) -> "TransformerLM":
        cfg = cfg.get("model", cfg)
        keys = ("vocab_size", "block_size", "n_layer", "n_head", "n_embd", "dropout", "tie_weights")
        return TransformerLM(**{k: cfg[k] for k in keys if k in cfg}, device=device)

    @property
    def device(self) -> str:
        return self.token_emb.weight.device

    def forward(self, idx: Tensor, targets: Optional[Tensor] = None, cache: Optional[dict] = None):
        b, n = idx.shape
        pos = cache["length"] if cache is not None else 0
        if pos + n > self.config["block_size"]:
            raise ValueError(f"sequence length {pos + n} exceeds block_size {self.config['block_size']}")
        positions = tensor(list(range(pos, pos + n)), dtype=int32, device=idx.device)
        x = self.token_emb(idx) + self.pos_emb(positions)
        x = self.drop(x)
        for i, blk in enumerate(self.blocks._modules.values()):
            x = blk(x, cache["layers"][i] if cache is not None else None, pos)
        logits = self.head(self.ln_f(x))
        if cache is not None:
            cache["length"] = pos + n
        if targets is None:
            return logits
        v = self.config["vocab_size"]
        return logits, F.cross_entropy(logits.reshape(-1, v), targets.reshape(-1))

    def make_cache(self, batch: int, capacity: Optional[int] = None) -> dict:
        cap = min(capacity or self.config["block_size"], self.config["block_size"])
        hd = self.config["n_embd"] // self.config["n_head"]
        shape = (batch, self.config["n_head"], cap, hd)
        layers = [{"k": zeros(shape, device=self.device), "v": zeros(shape, device=self.device)}
                  for _ in range(self.config["n_layer"])]
        return {"layers": layers, "length": 0, "capacity": cap, "batch": batch}


# ---- custom layer registration -------------------------------------------------------
_REGISTRY: Dict[str, Callable[..., Module]] = {}


def register_module(name: str, factory: Optional[Callable[..., Module]] = None):
    """Register a layer type for :func:`build`. Usable as a decorator."""
    def deco(f):
        _REGISTRY[name] = f
        return f
    return deco(factory) if factory is not None else deco


for _cls in (Linear, Embedding, LayerNorm, RMSNorm, Dropout, GELU, ReLU, SiLU, Softmax, MultiheadAttention,
             TransformerBlock, TransformerLM):
    register_module(_cls.__name__, _cls)


def build(spec) -> Module:
    """Build modules from ``{"type": "Linear", "in_features": 4, ...}`` or a list (Sequential)."""
    if isinstance(spec, list):
        return Sequential(*[build(s) for s in spec])
    spec = dict(spec)
    kind = spec.pop("type")
    if kind == "Sequential":
        return build(spec.get("layers", []))
    if kind not in _REGISTRY:
        raise KeyError(f"unknown module type {kind!r}; registered: {sorted(_REGISTRY)}")
    return _REGISTRY[kind](**spec)


__all__ = ["Module", "Parameter", "parameter", "Linear", "Embedding", "LayerNorm", "RMSNorm", "Dropout", "GELU",
           "ReLU", "SiLU", "Softmax", "Sequential", "MultiheadAttention", "TransformerBlock", "TransformerLM",
           "register_module", "build", "functional", "cross_entropy", "mse_loss"]
