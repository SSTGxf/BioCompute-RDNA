"""BioLLM integration: Sinclair configuration import, tokenizer compatibility,
checkpoint conversion and Apex Tech weight interchange.

Nothing here imports PyTorch except :func:`convert_torch_checkpoint`, which is
an optional offline migration step.
"""
from __future__ import annotations

import array
import json
import re
import struct
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .tensor import Tensor, float32, tensor

# BioLLM src/tokenizer.py pre-tokenization pattern (GPT-2 style).
_BPE_PATTERN = re.compile(r"'s|'t|'re|'ve|'m|'ll|'d| ?\w+| ?\d+| ?[^\s\w]+|\s+(?!\S)|\s+")
SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<sep>", "<unk>"]


class SinclairTokenizer:
    """Reads BioLLM ``tokenizer.json`` (type "bpe") and reproduces BioLLM's
    lowest-rank-merge encoding exactly (validated against BioLLM's module)."""

    def __init__(self, vocab: Dict[str, int], merges: Sequence[Tuple[str, str]]):
        self.vocab = dict(vocab)
        self.merge_ranks = {tuple(m): i for i, m in enumerate(merges)}
        self.itos = {i: t for t, i in self.vocab.items()}
        self.unk_id = self.vocab.get("<unk>", 4)
        self.bos_id = self.vocab.get("<bos>", 1)
        self.eos_id = self.vocab.get("<eos>", 2)
        self._cache: Dict[str, List[str]] = {}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @staticmethod
    def load(path: str) -> "SinclairTokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("type") != "bpe":
            raise ValueError(f"{path} is not a BioLLM BPE tokenizer (type={data.get('type')!r})")
        ids = sorted(data["vocab"].values())
        if ids != list(range(len(ids))):
            raise ValueError("tokenizer ids are not contiguous")
        return SinclairTokenizer(data["vocab"], [tuple(m) for m in data["merges"]])

    def _encode_word(self, word: str) -> List[str]:
        hit = self._cache.get(word)
        if hit is not None:
            return hit
        toks = tuple(word)
        while len(toks) >= 2:
            best, best_rank = None, None
            for a, b in zip(toks, toks[1:]):
                r = self.merge_ranks.get((a, b))
                if r is not None and (best_rank is None or r < best_rank):
                    best, best_rank = (a, b), r
            if best is None:
                break
            a, b = best
            out, i = [], 0
            while i < len(toks):
                if i < len(toks) - 1 and toks[i] == a and toks[i + 1] == b:
                    out.append(a + b)
                    i += 2
                else:
                    out.append(toks[i])
                    i += 1
            toks = tuple(out)
        res = list(toks)
        if len(self._cache) < 200000:
            self._cache[word] = res
        return res

    def encode(self, text: str) -> List[int]:
        ids: List[int] = []
        for word in _BPE_PATTERN.findall(text):
            ids.extend(self.vocab.get(t, self.unk_id) for t in self._encode_word(word))
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        return "".join(self.itos.get(int(i), "") for i in ids)


def load_yaml(path: str) -> dict:
    """Load a BioLLM YAML config (PyYAML if installed, else a small nested-mapping parser)."""
    text = Path(path).read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore
        return yaml.safe_load(text)
    except ImportError:
        pass
    root: dict = {}
    stack = [(-1, root)]
    for raw in text.splitlines():
        line = raw.split(" #")[0].rstrip() if not raw.lstrip().startswith("#") else ""
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        key, _, value = line.strip().partition(":")
        while stack and stack[-1][0] >= indent:
            stack.pop()
        parent = stack[-1][1]
        value = value.strip()
        if not value:
            parent[key] = {}
            stack.append((indent, parent[key]))
            continue
        if value.startswith(("'", '"')) and value.endswith(value[0]):
            parent[key] = value[1:-1]
            continue
        for conv in (int, float):
            try:
                parent[key] = conv(value)
                break
            except ValueError:
                continue
        else:
            parent[key] = {"true": True, "false": False, "null": None}.get(value.lower(), value)
    return root


def model_config(cfg: dict, vocab_size: Optional[int] = None) -> dict:
    """TransformerLM configuration from a BioLLM YAML dict (vocab from tokenizer)."""
    m = dict(cfg.get("model", cfg))
    vocab = vocab_size or m.get("vocab_size") or cfg.get("tokenizer", {}).get("vocab_size")
    if not vocab:
        raise ValueError("vocab_size missing: pass the tokenizer's vocab size")
    return {"vocab_size": int(vocab), "block_size": int(m["block_size"]), "n_layer": int(m["n_layer"]),
            "n_head": int(m["n_head"]), "n_embd": int(m["n_embd"]), "dropout": float(m.get("dropout", 0.0)),
            "tie_weights": True}


def training_config(cfg: dict) -> dict:
    """Sinclair training hyperparameters mapped to BioCompute Train names."""
    t = cfg.get("training", {})
    return {"max_steps": int(t.get("steps", 500)), "batch_size": int(t.get("batch_size", 8)),
            "lr": float(t.get("lr", 3e-4)), "min_lr": float(t.get("min_lr", 0.0)),
            "warmup_steps": int(t.get("warmup_steps", 50)), "weight_decay": float(t.get("weight_decay", 0.01)),
            "grad_clip": float(t.get("grad_clip", 1.0)), "betas": (0.9, 0.95), "log_every": int(t.get("log_every", 25)),
            "eval_every": int(t.get("eval_every", 100)), "val_frac": float(t.get("val_frac", 0.05)),
            "seed": int(cfg.get("seed", 42))}


def encode_corpus(tokenizer: SinclairTokenizer, text_path: str, out_path: str) -> int:
    ids = tokenizer.encode(Path(text_path).read_text(encoding="utf-8"))
    a = array.array("I", ids)
    if sys.byteorder != "little":
        a.byteswap()
    Path(out_path).write_bytes(a.tobytes())
    return len(ids)


# ---- Apex Tech V2 weight interchange ---------------------------------------------------
def apex_v2_layout(cfg: dict) -> List[Tuple[str, Tuple[int, ...]]]:
    """Tensor order of Apex Tech V2 ``--initial`` weight files (tools/biocompute_cli.py convert)."""
    d, v, t, n = cfg["n_embd"], cfg["vocab_size"], cfg["block_size"], cfg["n_layer"]
    items: List[Tuple[str, Tuple[int, ...]]] = [("token_emb.weight", (v, d)), ("pos_emb.weight", (t, d))]
    for i in range(n):
        b = f"blocks.{i}."
        items += [(b + "ln1.weight", (d,)), (b + "ln1.bias", (d,)), (b + "attn.query.weight", (d, d)),
                  (b + "attn.key.weight", (d, d)), (b + "attn.value.weight", (d, d)), (b + "attn.proj.weight", (d, d)),
                  (b + "attn.proj.bias", (d,)), (b + "ln2.weight", (d,)), (b + "ln2.bias", (d,)),
                  (b + "mlp.0.weight", (4 * d, d)), (b + "mlp.0.bias", (4 * d,)), (b + "mlp.2.weight", (d, 4 * d)),
                  (b + "mlp.2.bias", (d,))]
    items += [("ln_f.weight", (d,)), ("ln_f.bias", (d,))]
    return items


def read_apex_weights(path: str, cfg: dict, device: Optional[str] = None) -> Dict[str, Tensor]:
    """Read an Apex V2 initial-weights file into a TransformerLM state dict (tied head added)."""
    raw = Path(path).read_bytes()
    layout = apex_v2_layout(cfg)
    total = sum(_numel(s) for _, s in layout)
    if len(raw) != total * 4:
        raise ValueError(f"{path}: {len(raw)} bytes, expected {total * 4} for this configuration")
    out: Dict[str, Tensor] = {}
    off = 0
    from .tensor import _from_bytes
    for name, shape in layout:
        n = _numel(shape) * 4
        out[name] = _from_bytes(raw[off:off + n], float32, shape, float32, device, False)
        off += n
    out["head.weight"] = out["token_emb.weight"]
    return out


def write_apex_weights(path: str, model) -> int:
    """Export a TransformerLM to the Apex V2 initial-weights format (``--initial``)."""
    sd = dict(model.named_parameters())
    if sd["head.weight"].identity() != sd["token_emb.weight"].identity():
        raise ValueError("Apex Tech V2 requires a tied output head")
    dest = Path(path)
    if dest.exists():
        raise FileExistsError(dest)
    written = 0
    with dest.open("xb") as f:
        for name, shape in apex_v2_layout(model.config):
            t = sd[name]
            if tuple(t.shape) != shape:
                raise ValueError(f"{name}: shape {t.shape} != {shape}")
            data = t.detach().to("cpu").to(float32)._bytes()
            if sys.byteorder != "little":
                a = array.array("f")
                a.frombytes(data)
                a.byteswap()
                data = a.tobytes()
            f.write(data)
            written += t.numel()
    return written


def convert_torch_checkpoint(pt_path: str, out_path: str) -> dict:
    """Optional offline migration of a BioLLM PyTorch checkpoint to a native model bundle.

    Requires PyTorch only for this conversion. Parameter names are identical,
    so the mapping is one-to-one; optimizer state is not imported.
    """
    import torch  # noqa: F401  (optional dependency)
    from . import checkpoint
    obj = torch.load(pt_path, map_location="cpu", weights_only=True)
    sd = obj["model_state"] if "model_state" in obj else obj
    cfg = model_config(obj.get("config", {}), int(sd["token_emb.weight"].shape[0]))
    tensors = {k: tensor(v.detach().float().contiguous().numpy()) for k, v in sd.items()}
    meta = {"kind": "model", "architecture": "TransformerLM", "config": cfg,
            "extra": {"source": str(pt_path), "source_step": obj.get("step")}}
    checkpoint.save(out_path, tensors, meta)
    return {"parameters": sum(t.numel() for k, t in tensors.items() if k != "head.weight"), "config": cfg}


def save_model(path: str, model, extra: Optional[dict] = None) -> None:
    """Native model bundle readable by C++ ``inference::load_model`` and :func:`load_model`."""
    from . import checkpoint
    meta = {"kind": "model", "architecture": "TransformerLM", "config": model.config, "extra": extra or {}}
    checkpoint.save(path, {n: p for n, p in model.named_parameters()}, meta)


def load_model(path: str, device: Optional[str] = None):
    from . import checkpoint
    from .nn import TransformerLM
    with checkpoint.Checkpoint(path) as c:
        meta = c.metadata
        kind = meta.get("kind")
        if kind == "model":
            cfg, prefix = meta["config"], ""
        elif kind == "training_state" and meta.get("model_config"):
            cfg, prefix = meta["model_config"], "model."
        else:
            raise ValueError(f"{path} does not contain a TransformerLM")
        model = TransformerLM.from_config(cfg, device=device)
        model.load_state_dict(c.load_all(prefix, device))
    return model.eval()


def _numel(shape) -> int:
    n = 1
    for s in shape:
        n *= s
    return n


__all__ = ["SinclairTokenizer", "load_yaml", "model_config", "training_config", "encode_corpus", "apex_v2_layout",
           "read_apex_weights", "write_apex_weights", "convert_torch_checkpoint", "save_model", "load_model"]
