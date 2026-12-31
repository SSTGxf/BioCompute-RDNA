"""Inference: sampling, KV-cached batched generation with streaming, quantization."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

from .autograd import no_grad
from .tensor import Tensor, int32, tensor


@dataclass
class SamplingConfig:
    greedy: bool = False
    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    max_new_tokens: int = 32
    eos_token: int = -1
    seed: int = 0
    use_cache: bool = True


def sampling_distribution(logits: Sequence[float], cfg: SamplingConfig) -> List[float]:
    """Probabilities after temperature, top-k and top-p filtering."""
    n = len(logits)
    if cfg.greedy or cfg.temperature <= 0:
        best = max(range(n), key=lambda i: logits[i])
        return [1.0 if i == best else 0.0 for i in range(n)]
    z = [l / cfg.temperature for l in logits]
    order = sorted(range(n), key=lambda i: -z[i])
    keep = min(cfg.top_k, n) if cfg.top_k > 0 else n
    m = z[order[0]]
    w = [math.exp(z[order[r]] - m) for r in range(keep)]
    total = sum(w)
    if cfg.top_p < 1.0:
        acc, cut = 0.0, keep
        for r in range(keep):
            acc += w[r] / total
            if acc >= cfg.top_p:
                cut = r + 1
                break
        keep = cut
        w = w[:keep]
        total = sum(w)
    p = [0.0] * n
    for r in range(keep):
        p[order[r]] = w[r] / total
    return p


def sample(logits: Sequence[float], cfg: SamplingConfig, rng: random.Random) -> int:
    p = sampling_distribution(logits, cfg)
    if cfg.greedy or cfg.temperature <= 0:
        return max(range(len(p)), key=lambda i: p[i])
    u, acc, last = rng.random(), 0.0, 0
    for i, v in enumerate(p):
        if v <= 0:
            continue
        acc += v
        last = i
        if u < acc:
            return i
    return last


def generate(model, prompts: Sequence[Sequence[int]], cfg: Optional[SamplingConfig] = None,
             on_token: Optional[Callable[[int, int], bool]] = None, **overrides) -> List[List[int]]:
    """Continue each prompt. Equal-length prompts decode as one batch; ``on_token(seq, token)``
    streams tokens and may return False to stop that sequence."""
    cfg = cfg or SamplingConfig()
    for k, v in overrides.items():
        setattr(cfg, k, v)
    vocab, ctx = model.config["vocab_size"], model.config["block_size"]
    rng = random.Random(cfg.seed)
    groups: Dict[int, List[int]] = {}
    for i, p in enumerate(prompts):
        if not p:
            raise ValueError("empty prompt")
        if any(t < 0 or t >= vocab for t in p):
            raise ValueError("prompt token outside the vocabulary")
        groups.setdefault(len(p), []).append(i)
    out: List[List[int]] = [list(p) for p in prompts]
    was_training = model.training
    model.eval()
    device = model.device
    try:
        with no_grad():
            for length, ids in groups.items():
                seqs = [list(prompts[i]) for i in ids]
                done = [False] * len(ids)
                use_cache = cfg.use_cache and length + cfg.max_new_tokens <= ctx
                cache = model.make_cache(len(ids), length + cfg.max_new_tokens) if use_cache else None

                def last_rows(logits: Tensor) -> List[List[float]]:
                    t = logits.shape[1]
                    return logits[:, t - 1].tolist()

                if use_cache:
                    rows = last_rows(model(tensor(seqs, dtype=int32, device=device), cache=cache))
                for step in range(cfg.max_new_tokens):
                    if not use_cache:
                        window = min(len(seqs[0]), ctx)
                        rows = last_rows(model(tensor([s[-window:] for s in seqs], dtype=int32, device=device)))
                    nxt = [sample(r, cfg, rng) for r in rows]
                    for b, tok in enumerate(nxt):
                        if done[b]:
                            continue
                        seqs[b].append(tok)
                        if on_token is not None and on_token(ids[b], tok) is False:
                            done[b] = True
                        if cfg.eos_token >= 0 and tok == cfg.eos_token:
                            done[b] = True
                    if all(done):
                        break
                    if use_cache and step + 1 < cfg.max_new_tokens:
                        rows = last_rows(model(tensor([[t] for t in nxt], dtype=int32, device=device), cache=cache))
                for b, i in enumerate(ids):
                    out[i] = seqs[b]
    finally:
        model.train(was_training)
    return out


def quantize(model, scheme: str = "int8_weight_only") -> None:
    """Apply weight-only quantization to every Linear layer.

    ``int8_weight_only`` is implemented and validated against float32 in the
    test suite; ``int4_weight_only`` is an interface placeholder and raises.
    """
    from .nn import Linear

    if scheme == "int4_weight_only":
        raise NotImplementedError("INT4 weight-only quantization is not implemented")
    if scheme != "int8_weight_only":
        raise ValueError(f"unknown quantization scheme {scheme!r}")
    for _, m in model.named_modules():
        if isinstance(m, Linear):
            m.quantize_int8()


__all__ = ["SamplingConfig", "sampling_distribution", "sample", "generate", "quantize"]
