"""Optimizers, learning-rate schedules, gradient clipping and loss scaling.

Updates run as fused native kernels on the parameters' device."""
from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence, Union

from .autograd import no_grad
from .tensor import Tensor, call, call1, zeros

ParamsLike = Union[Iterable[Tensor], Iterable[dict]]


class Optimizer:
    def __init__(self, params: ParamsLike, defaults: dict):
        params = list(params)
        if not params:
            raise ValueError("optimizer got an empty parameter list")
        if isinstance(params[0], dict):
            self.param_groups = [dict(defaults, **g) for g in params]
        else:
            self.param_groups = [dict(defaults, params=params)]
        for g in self.param_groups:
            g["params"] = list(g["params"])
        seen = set()
        for g in self.param_groups:
            for p in g["params"]:
                if p.identity() in seen:
                    raise ValueError("a parameter appears in more than one group")
                seen.add(p.identity())
        self.state: Dict[int, dict] = {}
        self.steps = 0

    @property
    def lr(self) -> float:
        return self.param_groups[0]["lr"]

    @lr.setter
    def lr(self, value: float) -> None:
        for g in self.param_groups:
            g["lr"] = value

    def parameters(self) -> List[Tensor]:
        return [p for g in self.param_groups for p in g["params"]]

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.grad = None

    def step(self) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    def state_tensors(self) -> Dict[str, Tensor]:
        out = {}
        for i, p in enumerate(self.parameters()):
            for k, v in self.state.get(i, {}).items():
                if isinstance(v, Tensor):
                    out[f"{i}.{k}"] = v
        return out

    def load_state_tensors(self, tensors: Dict[str, Tensor]) -> None:
        params = self.parameters()
        for key, t in tensors.items():
            i, k = key.split(".", 1)
            p = params[int(i)]
            self.state.setdefault(int(i), {})[k] = t.to(p.device).clone()

    def state_dict(self) -> dict:
        return {"name": type(self).__name__, "steps": self.steps,
                "groups": [{k: v for k, v in g.items() if k != "params"} for g in self.param_groups]}

    def load_state_dict(self, state: dict) -> None:
        if state.get("name") != type(self).__name__:
            raise ValueError(f"optimizer state is for {state.get('name')}, not {type(self).__name__}")
        self.steps = int(state.get("steps", 0))
        for g, s in zip(self.param_groups, state.get("groups", [])):
            g.update(s)


class AdamW(Optimizer):
    """Decoupled weight decay Adam (fused kernel). BioLLM Sinclair uses betas=(0.9, 0.95)."""

    def __init__(self, params: ParamsLike, lr: float = 1e-3, betas=(0.9, 0.999), eps: float = 1e-8,
                 weight_decay: float = 0.01):
        if lr < 0 or not 0 <= betas[0] < 1 or not 0 <= betas[1] < 1 or eps <= 0 or weight_decay < 0:
            raise ValueError("invalid AdamW hyperparameters")
        super().__init__(params, dict(lr=lr, betas=tuple(betas), eps=eps, weight_decay=weight_decay))

    def step(self) -> None:
        self.steps += 1
        i = 0
        with no_grad():
            for g in self.param_groups:
                b1, b2 = g["betas"]
                bc1, bc2 = 1 - b1 ** self.steps, 1 - b2 ** self.steps
                for p in g["params"]:
                    grad = p.grad
                    if grad is not None:
                        st = self.state.setdefault(i, {})
                        if "exp_avg" not in st:
                            st["exp_avg"] = zeros(p.shape, p.dtype, p.device)
                            st["exp_avg_sq"] = zeros(p.shape, p.dtype, p.device)
                        call("adamw_", p, grad, st["exp_avg"], st["exp_avg_sq"], max_outputs=1, lr=float(g["lr"]),
                             beta1=float(b1), beta2=float(b2), eps=float(g["eps"]),
                             weight_decay=float(g["weight_decay"]), bc1=float(bc1), bc2=float(bc2))
                    i += 1


class SGD(Optimizer):
    def __init__(self, params: ParamsLike, lr: float = 1e-2, momentum: float = 0.0, dampening: float = 0.0,
                 weight_decay: float = 0.0, nesterov: bool = False):
        if nesterov and (momentum <= 0 or dampening != 0):
            raise ValueError("Nesterov momentum requires momentum > 0 and zero dampening")
        super().__init__(params, dict(lr=lr, momentum=momentum, dampening=dampening, weight_decay=weight_decay,
                                      nesterov=nesterov))

    def step(self) -> None:
        self.steps += 1
        i = 0
        with no_grad():
            for g in self.param_groups:
                for p in g["params"]:
                    grad = p.grad
                    if grad is not None:
                        st = self.state.setdefault(i, {})
                        buf = None
                        first = "momentum_buffer" not in st
                        if g["momentum"]:
                            if first:
                                st["momentum_buffer"] = zeros(p.shape, p.dtype, p.device)
                            buf = st["momentum_buffer"]
                        call("sgd_", p, grad, buf, max_outputs=1, lr=float(g["lr"]), momentum=float(g["momentum"]),
                             dampening=float(g["dampening"]), weight_decay=float(g["weight_decay"]),
                             nesterov=bool(g["nesterov"]), first=first)
                    i += 1


def decay_groups(model, weight_decay: float) -> List[dict]:
    """Biases and 1-D norm weights get no weight decay."""
    decay, no_decay = [], []
    for p in model.parameters():
        (no_decay if p.ndim < 2 else decay).append(p)
    groups = []
    if decay:
        groups.append({"params": decay, "weight_decay": weight_decay})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return groups


# ---- schedules ---------------------------------------------------------------------------
class LRScheduler:
    def lr_at(self, step: int) -> float:  # pragma: no cover - abstract
        raise NotImplementedError

    def apply(self, optimizer: Optimizer, step: int) -> float:
        lr = self.lr_at(step)
        optimizer.lr = lr
        return lr


class ConstantLR(LRScheduler):
    def __init__(self, lr: float):
        self.lr = lr

    def lr_at(self, step: int) -> float:
        return self.lr


class StepLR(LRScheduler):
    def __init__(self, lr: float, step_size: int, gamma: float = 0.1):
        self.lr, self.step_size, self.gamma = lr, step_size, gamma

    def lr_at(self, step: int) -> float:
        return self.lr * self.gamma ** (step // max(1, self.step_size))


class WarmupCosine(LRScheduler):
    """Identical to BioLLM src/train.py ``lr_at``: linear warmup then cosine to min_lr."""

    def __init__(self, lr: float, min_lr: float, warmup_steps: int, total_steps: int):
        self.lr, self.min_lr, self.warmup, self.total = lr, min_lr, warmup_steps, total_steps

    def lr_at(self, step: int) -> float:
        if step < self.warmup:
            return self.lr * step / max(1, self.warmup)
        progress = min(1.0, (step - self.warmup) / max(1, self.total - self.warmup))
        return self.min_lr + (self.lr - self.min_lr) * 0.5 * (1 + math.cos(math.pi * progress))


class LinearWarmup(LRScheduler):
    def __init__(self, lr: float, warmup_steps: int):
        self.lr, self.warmup = lr, warmup_steps

    def lr_at(self, step: int) -> float:
        return self.lr * step / max(1, self.warmup) if step < self.warmup else self.lr


def clip_grad_norm_(parameters: Iterable[Tensor], max_norm: float) -> Optional[Tensor]:
    """Scale gradients in place to a global L2 norm <= max_norm (computed on device).
    Returns the pre-clip norm as a 1-element tensor (``.item()`` synchronizes)."""
    if max_norm <= 0:
        raise ValueError("max_norm must be positive")
    params = [p for p in parameters if p.grad is not None]
    if not params:
        return None
    with no_grad():
        grads = [p.grad for p in params]
        dev = grads[0].device
        total = None
        for gr in grads:
            s = call1("sum", call1("square", gr.float())).reshape(1)
            if s.device != dev:
                s = s.to(dev)
            total = s if total is None else total + s
        for gr in grads:
            call("clip_scale_", gr, total if gr.device == dev else total.to(gr.device), max_outputs=1,
                 max_norm=float(max_norm))
        return call1("sqrt", total)


class GradScaler:
    """Dynamic loss scaling: skips steps with Inf/NaN gradients and backs off."""

    def __init__(self, init_scale: float = 65536.0, growth_factor: float = 2.0, backoff_factor: float = 0.5,
                 growth_interval: int = 2000, enabled: bool = True):
        self.scale_value, self.growth, self.backoff, self.interval = init_scale, growth_factor, backoff_factor, \
            growth_interval
        self.enabled = enabled
        self._good = 0
        self.skipped = 0
        self._unscaled = False
        self._found_inf = False

    def scale(self, loss: Tensor) -> Tensor:
        return loss * self.scale_value if self.enabled else loss

    def unscale_(self, optimizer: Optimizer) -> bool:
        if not self.enabled or self._unscaled:
            return not self._found_inf
        bad = 0.0
        with no_grad():
            for p in optimizer.parameters():
                g = p.grad
                if g is None:
                    continue
                g.mul_(1.0 / self.scale_value)
                bad += call1("nonfinite_count", g).item()
        self._found_inf = bad > 0
        self._unscaled = True
        return not self._found_inf

    def step(self, optimizer: Optimizer) -> bool:
        if not self.enabled:
            optimizer.step()
            return True
        ok = self.unscale_(optimizer)
        if ok:
            optimizer.step()
            self._good += 1
            if self._good >= self.interval:
                self.scale_value = min(self.scale_value * self.growth, 2.0 ** 24)
                self._good = 0
        else:
            self.skipped += 1
            self._good = 0
            self.scale_value = max(self.scale_value * self.backoff, 1.0)
        self._unscaled = False
        self._found_inf = False
        return ok

    def state_dict(self) -> dict:
        return {"scale": self.scale_value, "good": self._good, "skipped": self.skipped}

    def load_state_dict(self, s: dict) -> None:
        self.scale_value, self._good, self.skipped = s["scale"], s["good"], s["skipped"]


__all__ = ["Optimizer", "AdamW", "SGD", "decay_groups", "LRScheduler", "ConstantLR", "StepLR", "WarmupCosine",
           "LinearWarmup", "clip_grad_norm_", "GradScaler"]
