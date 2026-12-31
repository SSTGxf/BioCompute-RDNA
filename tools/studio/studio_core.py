"""BioCompute Studio non-UI logic (no Tk import; unit-testable headless).

Command builders for the native ``biocompute_lm`` tool, parsers for its
real stdout format, parameter counting, checkpoint scanning, settings and
benchmark history persistence.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence


def home_dir() -> Path:
    """%LOCALAPPDATA%/BioCompute on Windows, ~/.biocompute elsewhere."""
    if os.name == "nt" and os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "BioCompute"
    return Path.home() / ".biocompute"


# ---- settings -----------------------------------------------------------------------
@dataclass
class StudioSettings:
    cli: str = ""              # biocompute_lm executable
    library: str = ""          # native library (BIOCOMPUTE_LIBRARY)
    biollm_root: str = ""
    work_dir: str = ""
    device: str = "cpu"
    extra: Dict[str, str] = field(default_factory=dict)

    @staticmethod
    def path(base: Optional[Path] = None) -> Path:
        return (base or home_dir()) / "studio_settings.json"

    def save(self, base: Optional[Path] = None) -> Path:
        p = self.path(base)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        os.replace(tmp, p)
        return p

    @staticmethod
    def load(base: Optional[Path] = None) -> "StudioSettings":
        p = StudioSettings.path(base)
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return StudioSettings()
        known = {k: v for k, v in data.items() if k in StudioSettings.__dataclass_fields__}
        return StudioSettings(**known)


def find_cli(settings: StudioSettings, repo_root: Optional[Path] = None) -> Optional[str]:
    """Explicit setting first, then next to the Studio / build folders, then PATH."""
    if settings.cli and Path(settings.cli).is_file():
        return settings.cli
    name = "biocompute_lm.exe" if os.name == "nt" else "biocompute_lm"
    here = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    roots = [here, here.parent]
    if repo_root:
        roots += [repo_root / "build", repo_root / "build" / "platform", repo_root / "build" / "platform" / "examples",
                  repo_root / "build" / "examples", repo_root / "package"]
    for r in roots:
        for sub in ("", "Release", "bin", "examples", "examples/Release"):
            c = r / sub / name
            if c.is_file():
                return str(c)
    from shutil import which
    return which(name)


# ---- model arithmetic ---------------------------------------------------------------
def parameter_count(vocab_size: int, block_size: int, n_layer: int, n_head: int, n_embd: int,
                    tie_weights: bool = True) -> int:
    """Exact TransformerLM (Sinclair layout) parameter count."""
    C, V, T, L = int(n_embd), int(vocab_size), int(block_size), int(n_layer)
    per_layer = 4 * C + 3 * C * C + C * C + C + 4 * C * C + 4 * C + 4 * C * C + C
    return V * C + T * C + L * per_layer + 2 * C + (0 if tie_weights else V * C)


def validate_config(cfg: Dict) -> List[str]:
    errors = []
    for k in ("vocab_size", "block_size", "n_layer", "n_head", "n_embd"):
        v = cfg.get(k)
        if not isinstance(v, int) or v <= 0:
            errors.append(f"{k} must be a positive integer")
    d = cfg.get("dropout", 0.0)
    if not isinstance(d, (int, float)) or not 0 <= d < 1:
        errors.append("dropout must be in [0, 1)")
    if not errors and cfg["n_embd"] % cfg["n_head"]:
        errors.append("n_embd must be divisible by n_head")
    return errors


# ---- command builders -----------------------------------------------------------------
@dataclass
class TrainOptions:
    config: str
    train: str
    out: str
    val: str = ""
    device: str = "cpu"
    steps: int = 500
    batch: int = 8
    accum: int = 1
    lr: float = 3e-4
    min_lr: float = 3e-5
    warmup: int = 50
    weight_decay: float = 0.01
    clip: float = 1.0
    log_every: int = 25
    eval_every: int = 100
    checkpoint_every: int = 0
    metrics: str = ""
    stop_file: str = ""
    resume: str = ""
    loss_scaling: bool = False
    seed: int = 42


def train_command(cli: str, o: TrainOptions) -> List[str]:
    cmd = [cli, "train", "--config", o.config, "--train", o.train, "--out", o.out, "--device", o.device,
           "--steps", str(o.steps), "--batch", str(o.batch), "--accum", str(o.accum), "--lr", repr(float(o.lr)),
           "--min-lr", repr(float(o.min_lr)), "--warmup", str(o.warmup), "--weight-decay", repr(float(o.weight_decay)),
           "--clip", repr(float(o.clip)), "--log-every", str(o.log_every), "--seed", str(o.seed)]
    if o.val:
        cmd += ["--val", o.val, "--eval-every", str(o.eval_every)]
    if o.checkpoint_every:
        cmd += ["--checkpoint-every", str(o.checkpoint_every)]
    if o.metrics:
        cmd += ["--metrics", o.metrics]
    if o.stop_file:
        cmd += ["--stop-file", o.stop_file]
    if o.resume:
        cmd += ["--resume", o.resume]
    if o.loss_scaling:
        cmd.append("--loss-scaling")
    return cmd


def generate_command(cli: str, model: str, prompt_ids: Sequence[int], device: str = "cpu", max_new: int = 64,
                     temperature: float = 0.8, top_k: int = 40, top_p: float = 1.0, greedy: bool = False,
                     int8: bool = False, seed: int = 0) -> List[str]:
    if not prompt_ids:
        raise ValueError("prompt encodes to no tokens")
    cmd = [cli, "generate", "--model", model, "--prompt-ids", ",".join(str(int(t)) for t in prompt_ids),
           "--device", device, "--max-new", str(max_new), "--temperature", repr(float(temperature)),
           "--top-k", str(top_k), "--top-p", repr(float(top_p)), "--seed", str(seed)]
    if greedy:
        cmd.append("--greedy")
    if int8:
        cmd.append("--int8")
    return cmd


def bench_command(cli: str, device: str = "cpu", size: int = 512, repeats: int = 5) -> List[str]:
    return [cli, "bench", "--device", device, "--size", str(size), "--repeats", str(repeats)]


def export_command(cli: str, checkpoint: str, out: str) -> List[str]:
    return [cli, "export", "--checkpoint", checkpoint, "--out", out]


def apex_export_command(cli: str, model: str, out: str) -> List[str]:
    return [cli, "apex-export", "--model", model, "--out", out]


def apex_import_command(cli: str, weights: str, config: str, out: str) -> List[str]:
    return [cli, "apex-import", "--weights", weights, "--config", config, "--out", out]


# ---- output parsing (exact biocompute_lm stdout formats) ------------------------------
_KV = re.compile(r"(\w+)=(\S+)")


def _num(v: str):
    try:
        f = float(v)
    except ValueError:
        return v
    return int(f) if re.fullmatch(r"-?\d+", v) else f


def parse_line(line: str) -> Optional[Dict]:
    """Classify one line of biocompute_lm output.

    Returns {"type": "step"|"eval"|"checkpoint"|"token"|"result"|"finished"|"header"|"resumed", ...}
    or None for unrecognised lines.
    """
    line = line.strip()
    if not line:
        return None
    if line.startswith("token "):
        parts = line.split()
        if len(parts) == 2 and re.fullmatch(r"-?\d+", parts[1]):
            return {"type": "token", "id": int(parts[1])}
        return None
    if line.startswith("result "):
        try:
            return {"type": "result", **json.loads(line[7:])}
        except ValueError:
            return None
    if line.startswith("eval "):
        kv = {k: _num(v) for k, v in _KV.findall(line)}
        return {"type": "eval", **kv} if "val_loss" in kv else None
    if line.startswith("checkpoint "):
        return {"type": "checkpoint", **{k: _num(v) for k, v in _KV.findall(line)}}
    if line.startswith("step="):
        kv = {k: _num(v) for k, v in _KV.findall(line)}
        return {"type": "step", **kv} if "loss" in kv else None
    if line.startswith("finished_step="):
        step = line.split()[0].split("=", 1)[1]
        out = {"type": "finished", "step": _num(step)}
        m = re.search(r"wall_seconds=(\S+)", line)
        if m:
            out["wall_seconds"] = _num(m.group(1))
        m = re.search(r"device_stats=(\{.*\})\s*$", line)
        if m:
            try:
                out["device_stats"] = json.loads(m.group(1))
            except ValueError:
                pass
        return out
    if line.startswith("resumed_step="):
        return {"type": "resumed", "step": _num(line.split("=", 1)[1])}
    if line.startswith("device="):
        kv = dict(_KV.findall(line))
        name = re.search(r'name="([^"]*)"', line)
        return {"type": "header", "device": kv.get("device"), "name": name.group(1) if name else "",
                "parameters": _num(kv.get("parameters", "0")), "train_tokens": _num(kv.get("train_tokens", "0"))}
    return None


def read_metrics_jsonl(path: str) -> List[Dict]:
    out = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except ValueError:
                    continue
    except OSError:
        pass
    return out


def latest_metrics(records: List[Dict]) -> Dict:
    """Latest step and eval records (only finite values reported by the run)."""
    latest: Dict = {}
    for r in records:
        t = r.get("type")
        if t == "step" and isinstance(r.get("loss"), (int, float)) and r["loss"] == r["loss"]:
            latest["step"] = r
        elif t == "eval":
            latest["eval"] = r
        elif t in ("finished", "interrupted", "start"):
            latest["state"] = t
    return latest


# ---- checkpoints ----------------------------------------------------------------------
def checkpoint_summary(path: str) -> Dict:
    """Header-level summary of a .bcpt file (no tensor payloads loaded)."""
    from biocompute.checkpoint import Checkpoint

    with Checkpoint(path) as c:
        h = c.header
        meta = c.metadata
        tensors = h.get("tensors", [])
        cfg = meta.get("config") if meta.get("kind") == "model" else meta.get("model_config")
        if cfg is None and isinstance(meta.get("extra"), dict):
            cfg = meta["extra"].get("model_config")
        tied = bool(cfg.get("tie_weights", True)) if isinstance(cfg, dict) else False
        names = {t["name"] for t in tensors}
        params = 0
        for t in tensors:
            name = t["name"]
            if not (name.startswith("model.") or meta.get("kind") == "model"):
                continue
            bare = name[6:] if name.startswith("model.") else name
            if tied and bare == "head.weight" and (("model.token_emb.weight" in names) or ("token_emb.weight" in names)):
                continue
            n = 1
            for s in t["shape"]:
                n *= int(s)
            params += n
        return {"path": str(path), "kind": meta.get("kind", "unknown"), "step": meta.get("step"),
                "config": cfg, "tensors": len(tensors), "parameters": params,
                "format_version": h.get("format_version"), "biocompute": h.get("biocompute"),
                "bytes": Path(path).stat().st_size}


def verify_checkpoint(path: str) -> int:
    """Load every tensor (native CRC check). Returns the tensor count; raises on corruption."""
    from biocompute.checkpoint import Checkpoint

    with Checkpoint(path) as c:
        names = c.names()
        for n in names:
            c.load(n)
    return len(names)


def scan_checkpoints(folder: str) -> List[Dict]:
    out = []
    for p in sorted(Path(folder).glob("*.bcpt*")):
        if p.suffix == ".partial" or not p.is_file():
            continue
        try:
            out.append(checkpoint_summary(str(p)))
        except Exception as exc:  # report unreadable files instead of hiding them
            out.append({"path": str(p), "error": str(exc)})
    return out


def periodic_checkpoints(run_path: str) -> List[Dict]:
    """run.bcpt.stepN files for a run, sorted by step."""
    p = Path(run_path)
    found = []
    for c in p.parent.glob(p.name + ".step*"):
        m = re.fullmatch(re.escape(p.name) + r"\.step(\d+)", c.name)
        if m and c.is_file():
            found.append({"path": str(c), "step": int(m.group(1)), "bytes": c.stat().st_size})
    found.sort(key=lambda r: r["step"])
    if p.is_file():
        found.append({"path": str(p), "step": None, "bytes": p.stat().st_size})
    return found


# ---- benchmark history ----------------------------------------------------------------
def bench_history_path(base: Optional[Path] = None) -> Path:
    return (base or home_dir()) / "studio_bench_history.jsonl"


def append_bench(result: Dict, base: Optional[Path] = None) -> Dict:
    rec = dict(result)
    rec["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    p = bench_history_path(base)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def read_bench_history(base: Optional[Path] = None) -> List[Dict]:
    return read_metrics_jsonl(str(bench_history_path(base)))


def parse_bench_output(stdout: str) -> Dict:
    for line in reversed(stdout.strip().splitlines()):
        line = line.strip()
        if line.startswith("{"):
            data = json.loads(line)
            if "gflops" in data:
                return data
    raise ValueError("benchmark produced no result line")


def fmt(value, digits: int = 4) -> str:
    """Display helper: '—' for missing/NaN values; never invents numbers."""
    if value is None:
        return "—"
    if isinstance(value, float):
        if value != value:
            return "—"
        return f"{value:.{digits}g}"
    return str(value)
