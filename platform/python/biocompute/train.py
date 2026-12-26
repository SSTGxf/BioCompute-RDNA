"""Generic training loop: accumulation, clipping, schedules, validation,
JSONL metrics, checkpoints, exact resume and safe interruption."""
from __future__ import annotations

import json
import math
import os
import random
import signal
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional

from . import checkpoint as ckpt
from .autograd import no_grad
from .optim import GradScaler, LRScheduler, Optimizer, clip_grad_norm_
from .tensor import Tensor, manual_seed_state, set_manual_seed_state


@dataclass
class TrainConfig:
    max_steps: int = 100
    grad_accum: int = 1
    grad_clip: float = 1.0
    log_every: int = 10
    eval_every: int = 0
    checkpoint_every: int = 0
    checkpoint_path: str = ""
    metrics_path: str = ""
    stop_file: str = ""
    loss_scaling: bool = False
    seed: int = 42
    tokens_per_step: int = 0
    extra: dict = field(default_factory=dict)


@dataclass
class StepMetrics:
    step: int
    loss: float
    lr: float
    grad_norm: float
    step_ms: float
    tokens_per_second: float
    skipped: bool


class Trainer:
    """``loss_fn(step, micro) -> scalar loss``; ``eval_fn(step) -> float``."""

    def __init__(self, model, optimizer: Optimizer, scheduler: Optional[LRScheduler] = None,
                 config: Optional[TrainConfig] = None):
        self.model, self.opt, self.sched = model, optimizer, scheduler
        self.cfg = config or TrainConfig()
        self.scaler = GradScaler(enabled=self.cfg.loss_scaling)
        self.rng = random.Random(self.cfg.seed)
        self.step = 0
        self.history: List[StepMetrics] = []
        self.on_step: List[Callable[[StepMetrics], None]] = []
        self.on_eval: List[Callable[[int, float], None]] = []
        self._stop = False

    def request_stop(self) -> None:
        self._stop = True

    def _metrics(self, record: dict) -> None:
        if self.cfg.metrics_path:
            with open(self.cfg.metrics_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")

    def fit(self, loss_fn: Callable[[int, int], Tensor], eval_fn: Optional[Callable[[int], float]] = None) -> int:
        cfg = self.cfg
        self.model.train()
        self._metrics({"type": "start", "step": self.step, "config": asdict(cfg),
                       "parameters": self.model.num_parameters()})
        interrupted = False
        previous = signal.getsignal(signal.SIGINT)

        def handler(signum, frame):
            self._stop = True

        try:
            signal.signal(signal.SIGINT, handler)
        except ValueError:  # not on the main thread
            previous = None
        try:
            while self.step < cfg.max_steps:
                if self._stop or (cfg.stop_file and os.path.exists(cfg.stop_file)):
                    interrupted = True
                    break
                t0 = time.perf_counter()
                if self.sched is not None:
                    self.sched.apply(self.opt, self.step)
                self.opt.zero_grad()
                total = None
                for micro in range(cfg.grad_accum):
                    loss = loss_fn(self.step, micro)
                    (self.scaler.scale(loss) * (1.0 / cfg.grad_accum)).backward()
                    d = loss.detach()
                    total = d if total is None else total + d
                norm = None
                ok = True
                if cfg.loss_scaling:
                    ok = self.scaler.unscale_(self.opt)
                    if ok and cfg.grad_clip > 0:
                        norm = clip_grad_norm_(self.opt.parameters(), cfg.grad_clip)
                    ok = self.scaler.step(self.opt)
                else:
                    if cfg.grad_clip > 0:
                        norm = clip_grad_norm_(self.opt.parameters(), cfg.grad_clip)
                    self.opt.step()
                self.step += 1
                log_now = self.step % cfg.log_every == 0 or self.step == cfg.max_steps
                loss_v = total.item() / cfg.grad_accum if log_now else math.nan
                norm_v = norm.item() if (log_now and norm is not None) else math.nan
                ms = (time.perf_counter() - t0) * 1000
                m = StepMetrics(self.step, loss_v, self.opt.lr, norm_v, ms,
                                cfg.tokens_per_step / (ms / 1000) if cfg.tokens_per_step and ms > 0 else 0.0, not ok)
                self.history.append(m)
                if log_now:
                    self._metrics(dict(type="step", **asdict(m)))
                for cb in self.on_step:
                    cb(m)
                if eval_fn is not None and cfg.eval_every and self.step % cfg.eval_every == 0:
                    self.model.eval()
                    with no_grad():
                        v = float(eval_fn(self.step))
                    self.model.train()
                    self._metrics({"type": "eval", "step": self.step, "val_loss": v})
                    for cb in self.on_eval:
                        cb(self.step, v)
                if cfg.checkpoint_path and cfg.checkpoint_every and self.step % cfg.checkpoint_every == 0 \
                        and self.step < cfg.max_steps:
                    self.save(f"{cfg.checkpoint_path}.step{self.step}")
        finally:
            if previous is not None:
                signal.signal(signal.SIGINT, previous)
        if cfg.checkpoint_path:
            self.save(cfg.checkpoint_path)
        self._metrics({"type": "interrupted" if interrupted else "finished", "step": self.step})
        self._stop = False
        return self.step

    def save(self, path: str, extra: Optional[dict] = None) -> None:
        tensors: Dict[str, Tensor] = {"model." + n: p for n, p in self.model.named_parameters()}
        tensors.update({"optim." + k: v for k, v in self.opt.state_tensors().items()})
        meta = {"kind": "training_state", "step": self.step, "optimizer": self.opt.state_dict(),
                "scaler": self.scaler.state_dict(), "rng": self.rng.getstate(), "native_rng": manual_seed_state(),
                "config": asdict(self.cfg), "extra": extra or {},
                "model_config": getattr(self.model, "config", None)}
        meta["rng"] = [meta["rng"][0], list(meta["rng"][1]), meta["rng"][2]]
        ckpt.save(path, tensors, meta)

    def resume(self, path: str) -> dict:
        with ckpt.Checkpoint(path) as c:
            meta = c.metadata
            if meta.get("kind") != "training_state":
                raise ValueError(f"{path} is not a training-state checkpoint")
            device = self.model.parameters()[0].device
            self.model.load_state_dict(c.load_all("model.", device))
            self.opt.load_state_dict(meta["optimizer"])
            self.opt.load_state_tensors(c.load_all("optim.", device))
        self.scaler.load_state_dict(meta["scaler"])
        r = meta["rng"]
        self.rng.setstate((r[0], tuple(r[1]), r[2]))
        if meta.get("native_rng"):
            set_manual_seed_state(meta["native_rng"])
        self.step = int(meta["step"])
        return meta


__all__ = ["TrainConfig", "StepMetrics", "Trainer"]
