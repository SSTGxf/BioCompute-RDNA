"""BioCompute Studio — desktop workbench for the BioCompute Platform.

Run: python tools/studio/biocompute_studio.py
Every number shown comes from the native runtime, the biocompute_lm tool or
files those wrote. Missing values are shown as "—".
"""
from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Callable, Dict, List, Optional

HERE = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
REPO = Path(__file__).resolve().parents[2]
for extra in (HERE, REPO / "platform" / "python", HERE / "python"):
    if extra.is_dir() and str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import studio_core as core  # noqa: E402

BG = "#10151e"; PANEL = "#182231"; TEXT = "#edf3f9"; MUTED = "#9aaec2"; ACCENT = "#58cfc0"; WARN = "#e8b85c"

SETTINGS = core.StudioSettings.load()
if getattr(sys, "frozen", False) and "BIOCOMPUTE_LIBRARY" not in os.environ:
    _bundled = Path(sys.executable).resolve().parent / ("biocompute.dll" if os.name == "nt" else "libbiocompute.so")
    if _bundled.is_file():
        os.environ["BIOCOMPUTE_LIBRARY"] = str(_bundled)
if SETTINGS.library and Path(SETTINGS.library).is_file():
    os.environ.setdefault("BIOCOMPUTE_LIBRARY", SETTINGS.library)

bc = None
SDK_ERROR = ""
try:  # the Studio stays usable (CLI pages) when the native library is missing
    import biocompute as bc  # type: ignore  # noqa: E402
except Exception as exc:  # pragma: no cover - depends on installation
    SDK_ERROR = f"{type(exc).__name__}: {exc}"


def sdk_ready() -> bool:
    return bc is not None


# ---- background job plumbing ------------------------------------------------------------
class Jobs:
    """Runs subprocesses / callables off the UI thread; results come back via a polled queue."""

    def __init__(self, root: tk.Tk, log: Callable[[str], None]):
        self.root, self.log, self.q = root, log, queue.Queue()
        self.procs: Dict[str, subprocess.Popen] = {}
        root.after(100, self._poll)

    def _poll(self):
        try:
            while True:
                fn = self.q.get_nowait()
                try:
                    fn()
                except Exception as exc:  # keep the UI alive
                    self.log(f"[studio] callback error: {exc}")
        except queue.Empty:
            pass
        self.root.after(100, self._poll)

    def ui(self, fn: Callable[[], None]):
        self.q.put(fn)

    def thread(self, work: Callable[[], object], done: Callable[[object], None], fail: Optional[Callable] = None):
        def run():
            try:
                res = work()
                self.ui(lambda: done(res))
            except Exception as exc:
                msg = f"{type(exc).__name__}: {exc}"
                self.ui(lambda: (fail or (lambda m: self.log("[error] " + m)))(msg))
        threading.Thread(target=run, daemon=True).start()

    def process(self, name: str, cmd: List[str], on_line: Callable[[str], None], on_exit: Callable[[int], None]):
        if name in self.procs and self.procs[name].poll() is None:
            raise RuntimeError(f"a {name} job is already running")
        self.log("$ " + " ".join(cmd))
        env = dict(os.environ)
        if SETTINGS.library:
            env["BIOCOMPUTE_LIBRARY"] = SETTINGS.library
        flags = 0x08000000 if os.name == "nt" else 0  # CREATE_NO_WINDOW
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                             env=env, creationflags=flags)
        self.procs[name] = p

        def pump():
            assert p.stdout is not None
            for line in p.stdout:
                self.ui(lambda l=line.rstrip("\n"): on_line(l))
            code = p.wait()
            self.ui(lambda: on_exit(code))
        threading.Thread(target=pump, daemon=True).start()

    def running(self, name: str) -> bool:
        p = self.procs.get(name)
        return p is not None and p.poll() is None


# ---- page infrastructure ------------------------------------------------------------------
class Page(ttk.Frame):
    title = "Page"
    experimental = False

    def __init__(self, master, app: "Studio"):
        super().__init__(master, padding=16)
        self.app = app
        head = ttk.Frame(self)
        head.pack(fill="x")
        ttk.Label(head, text=self.title, style="H.TLabel").pack(side="left")
        if self.experimental:
            ttk.Label(head, text="  EXPERIMENTAL", foreground=WARN).pack(side="left")
        self.build()

    def build(self):
        pass

    def on_show(self):
        pass

    # helpers
    def note(self, text: str, parent=None, color=MUTED):
        lbl = ttk.Label(parent or self, text=text, foreground=color, wraplength=860, justify="left")
        lbl.pack(anchor="w", pady=(4, 8))
        return lbl

    def sdk_missing(self, parent=None) -> bool:
        if sdk_ready():
            return False
        self.note("BioCompute native library unavailable:\n" + SDK_ERROR +
                  "\nSet the library path in Settings and restart Studio.", parent, WARN)
        return True

    def path_row(self, parent, label: str, var: tk.StringVar, save=False, dir_=False, types=None):
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=2)
        ttk.Label(row, text=label, width=22).pack(side="left")
        ttk.Entry(row, textvariable=var).pack(side="left", fill="x", expand=True)

        def browse():
            if dir_:
                v = filedialog.askdirectory()
            elif save:
                v = filedialog.asksaveasfilename(filetypes=types or [("All", "*.*")])
            else:
                v = filedialog.askopenfilename(filetypes=types or [("All", "*.*")])
            if v:
                var.set(v)
        ttk.Button(row, text="…", width=3, command=browse).pack(side="left", padx=4)

    def field(self, parent, label: str, var: tk.Variable, width=12):
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=1)
        ttk.Label(row, text=label, width=22).pack(side="left")
        ttk.Entry(row, textvariable=var, width=width).pack(side="left")

    def table(self, parent, columns: List[str], height=8) -> ttk.Treeview:
        tv = ttk.Treeview(parent, columns=columns, show="headings", height=height)
        for c in columns:
            tv.heading(c, text=c)
            tv.column(c, width=max(80, 900 // len(columns)), anchor="w")
        tv.pack(fill="both", expand=True, pady=6)
        return tv

    def text_box(self, parent, height=10) -> tk.Text:
        t = tk.Text(parent, height=height, bg=PANEL, fg=TEXT, insertbackground=TEXT, relief="flat", wrap="word")
        t.pack(fill="both", expand=True, pady=6)
        return t

    def cli(self) -> Optional[str]:
        c = core.find_cli(SETTINGS, REPO)
        if not c:
            messagebox.showerror("biocompute_lm not found", "Set the biocompute_lm executable path in Settings.")
        return c

    def device_choices(self) -> List[str]:
        if not sdk_ready():
            return ["cpu"]
        try:
            return [d["device"] for d in bc.devices()]
        except Exception:
            return ["cpu"]


class Chart(tk.Canvas):
    """Line chart of real (step, value) series; draws nothing for empty series."""

    def __init__(self, master, height=240):
        super().__init__(master, bg=PANEL, height=height, highlightthickness=0)
        self.series: Dict[str, List] = {}
        self.colors = {"loss": ACCENT, "val_loss": WARN}
        self.bind("<Configure>", lambda e: self.redraw())

    def set(self, name: str, points: List):
        self.series[name] = points
        self.redraw()

    def redraw(self):
        self.delete("all")
        w, h = max(self.winfo_width(), 50), max(self.winfo_height(), 50)
        pts = [p for s in self.series.values() for p in s]
        if not pts:
            self.create_text(w / 2, h / 2, text="No metrics reported yet", fill=MUTED)
            return
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        x1 = x1 if x1 > x0 else x0 + 1
        y1 = y1 if y1 > y0 else y0 + 1e-9
        pad = 36
        sx = lambda x: pad + (x - x0) / (x1 - x0) * (w - 2 * pad)  # noqa: E731
        sy = lambda y: h - pad - (y - y0) / (y1 - y0) * (h - 2 * pad)  # noqa: E731
        self.create_text(pad, 12, text=f"{y1:.4g}", fill=MUTED, anchor="w")
        self.create_text(pad, h - 12, text=f"{y0:.4g}  (step {x0}–{x1})", fill=MUTED, anchor="w")
        lx = w - 160
        for i, (name, s) in enumerate(self.series.items()):
            c = self.colors.get(name, TEXT)
            self.create_text(lx, 12 + 14 * i, text=name, fill=c, anchor="w")
            if len(s) == 1:
                x, y = sx(s[0][0]), sy(s[0][1])
                self.create_oval(x - 3, y - 3, x + 3, y + 3, fill=c, outline=c)
            for a, b in zip(s, s[1:]):
                self.create_line(sx(a[0]), sy(a[1]), sx(b[0]), sy(b[1]), fill=c, width=2)


# ---- pages -------------------------------------------------------------------------------------
class DashboardPage(Page):
    title = "Dashboard"

    def build(self):
        self.info = ttk.Label(self, text="", justify="left")
        self.info.pack(anchor="w", pady=6)
        self.dev_table = self.table(self, ["device", "name", "api", "profile", "memory GiB", "software"], 5)
        self.run = ttk.Label(self, text="", justify="left")
        self.run.pack(anchor="w", pady=6)
        ttk.Button(self, text="Refresh", command=self.on_show).pack(anchor="w")

    def on_show(self):
        if not sdk_ready():
            self.info.config(text="Native library unavailable: " + SDK_ERROR, foreground=WARN)
        else:
            try:
                info = bc.system_info()
                self.info.config(text=f"BioCompute {bc.__version__}   ABI {bc.ABI_VERSION}   "
                                      f"Vulkan: {info.get('vulkan_status')}")
                self.dev_table.delete(*self.dev_table.get_children())
                for d in info["devices"]:
                    c = d["capabilities"]
                    self.dev_table.insert("", "end", values=(d["device"], c["name"], c["api"], c["profile"],
                                                             f"{c.get('memory_bytes', 0) / 2**30:.1f}",
                                                             "yes" if c.get("software") else "no"))
            except Exception as exc:
                self.info.config(text=f"Device query failed: {exc}", foreground=WARN)
        tr = self.app.pages.get("Training")
        state = "running" if self.app.jobs.running("train") else "idle"
        m = core.latest_metrics(core.read_metrics_jsonl(tr.metrics_path())) if tr else {}
        st, ev = m.get("step", {}), m.get("eval", {})
        self.run.config(text=f"Training job: {state}   last run state: {m.get('state', '—')}\n"
                             f"Step {core.fmt(st.get('step'))}   loss {core.fmt(st.get('loss'))}   "
                             f"lr {core.fmt(st.get('lr'))}   tokens/s {core.fmt(st.get('tokens_per_second'))}   "
                             f"val_loss {core.fmt(ev.get('val_loss'))}")


class ModelsPage(Page):
    title = "Models"

    def build(self):
        self.folder = tk.StringVar(value=SETTINGS.work_dir or str(Path.cwd()))
        self.path_row(self, "Checkpoint folder", self.folder, dir_=True)
        bar = ttk.Frame(self)
        bar.pack(fill="x")
        ttk.Button(bar, text="Scan", command=self.scan).pack(side="left")
        ttk.Button(bar, text="Verify selected (load + CRC)", command=self.verify).pack(side="left", padx=6)
        self.tv = self.table(self, ["file", "kind", "step", "parameters", "tensors", "MiB", "config"], 12)
        self.status = ttk.Label(self, text="")
        self.status.pack(anchor="w")
        self.sdk_missing()

    def scan(self):
        if not sdk_ready():
            return
        self.tv.delete(*self.tv.get_children())
        for r in core.scan_checkpoints(self.folder.get()):
            if "error" in r:
                self.tv.insert("", "end", iid=r["path"], values=(Path(r["path"]).name, "unreadable", "—", "—", "—",
                                                                  "—", r["error"][:80]))
                continue
            cfg = r.get("config") or {}
            desc = ", ".join(f"{k}={cfg[k]}" for k in ("n_layer", "n_head", "n_embd", "vocab_size") if k in cfg)
            self.tv.insert("", "end", iid=r["path"], values=(Path(r["path"]).name, r["kind"], core.fmt(r["step"]),
                                                              f"{r['parameters']:,}", r["tensors"],
                                                              f"{r['bytes'] / 2**20:.1f}", desc))
        self.status.config(text=f"{len(self.tv.get_children())} checkpoint file(s)")

    def verify(self):
        sel = self.tv.selection()
        if not sel or not sdk_ready():
            return
        path = sel[0]
        self.status.config(text=f"Verifying {Path(path).name}…")
        self.app.jobs.thread(lambda: core.verify_checkpoint(path),
                             lambda n: self.status.config(text=f"{Path(path).name}: {n} tensors loaded, CRC OK"),
                             lambda m: self.status.config(text=f"{Path(path).name}: FAILED — {m}", foreground=WARN))


class ArchitecturePage(Page):
    title = "Architecture"

    def build(self):
        self.vars = {k: tk.StringVar(value=str(v)) for k, v in
                     dict(vocab_size=8000, block_size=128, n_layer=10, n_head=10, n_embd=640, dropout=0.1).items()}
        self.tied = tk.BooleanVar(value=True)
        for k, v in self.vars.items():
            self.field(self, k, v)
            v.trace_add("write", lambda *_: self.update_count())
        ttk.Checkbutton(self, text="Tie output head to token embedding (Sinclair)", variable=self.tied,
                        command=self.update_count).pack(anchor="w")
        self.count = ttk.Label(self, text="", font=("Segoe UI", 13, "bold"))
        self.count.pack(anchor="w", pady=8)
        bar = ttk.Frame(self)
        bar.pack(fill="x")
        ttk.Button(bar, text="Load Sinclair config (BioLLM YAML)…", command=self.load_yaml).pack(side="left")
        ttk.Button(bar, text="Save model.json…", command=self.save).pack(side="left", padx=6)
        self.note("Layout: token + learned position embeddings, pre-norm blocks (LayerNorm, causal attention with "
                  "separate key/query/value, GELU MLP x4), final LayerNorm, head tied to the embedding.")
        self.update_count()

    def model_config(self) -> Dict:
        cfg = {}
        for k, v in self.vars.items():
            s = v.get().strip()
            cfg[k] = float(s) if k == "dropout" else int(s)
        cfg["tie_weights"] = bool(self.tied.get())
        return cfg

    def update_count(self):
        try:
            cfg = self.model_config()
        except ValueError:
            self.count.config(text="Invalid number", foreground=WARN)
            return
        errs = core.validate_config(cfg)
        if errs:
            self.count.config(text="; ".join(errs), foreground=WARN)
            return
        n = core.parameter_count(cfg["vocab_size"], cfg["block_size"], cfg["n_layer"], cfg["n_head"],
                                 cfg["n_embd"], cfg["tie_weights"])
        self.count.config(text=f"{n:,} parameters  (~{n * 4 / 2**20:.0f} MiB FP32 weights, "
                               f"~{n * 16 / 2**20:.0f} MiB with AdamW state + gradients)", foreground=ACCENT)

    def load_yaml(self):
        if self.sdk_missing():
            return
        start = Path(SETTINGS.biollm_root) / "configs" if SETTINGS.biollm_root else None
        p = filedialog.askopenfilename(initialdir=str(start) if start and start.is_dir() else None,
                                       filetypes=[("YAML", "*.yaml *.yml")])
        if not p:
            return
        try:
            y = bc.biollm.load_yaml(p)
            vocab = y.get("tokenizer", {}).get("vocab_size") or int(self.vars["vocab_size"].get())
            mc = bc.biollm.model_config(y, vocab)
            for k in self.vars:
                self.vars[k].set(str(mc[k]))
        except Exception as exc:
            messagebox.showerror("Config import failed", str(exc))

    def save(self):
        try:
            cfg = self.model_config()
        except ValueError as exc:
            messagebox.showerror("Invalid configuration", str(exc))
            return
        errs = core.validate_config(cfg)
        if errs:
            messagebox.showerror("Invalid configuration", "\n".join(errs))
            return
        p = filedialog.asksaveasfilename(defaultextension=".json", initialfile="model.json",
                                         filetypes=[("JSON", "*.json")])
        if p:
            Path(p).write_text(json.dumps(cfg, indent=2), encoding="utf-8")
            self.app.pages["Training"].config_path.set(p)
            self.app.log(f"[architecture] saved {p}")


class DatasetsPage(Page):
    title = "Datasets"

    def build(self):
        root = Path(SETTINGS.biollm_root) if SETTINGS.biollm_root else None
        self.tok = tk.StringVar(value=str(root / "model" / "sinclair-v0.1" / "tokenizer.json") if root else "")
        self.text = tk.StringVar(value=str(root / "data" / "corpus.txt") if root else "")
        self.outdir = tk.StringVar(value=SETTINGS.work_dir)
        self.val = tk.StringVar(value="0.05")
        self.path_row(self, "Tokenizer (tokenizer.json)", self.tok, types=[("JSON", "*.json")])
        self.path_row(self, "Text corpus", self.text, types=[("Text", "*.txt"), ("All", "*.*")])
        self.path_row(self, "Output folder", self.outdir, dir_=True)
        self.field(self, "Validation fraction", self.val)
        ttk.Button(self, text="Tokenize and split", command=self.run).pack(anchor="w", pady=6)
        self.status = ttk.Label(self, text="", justify="left")
        self.status.pack(anchor="w")
        self.note("Encoding uses biocompute.biollm.SinclairTokenizer, which reproduces BioLLM's BPE exactly. "
                  "The split is contiguous (last fraction = validation), written as little-endian uint32 .u32.")
        self.sdk_missing()

    def run(self):
        if not sdk_ready():
            return
        tok, text, out = self.tok.get(), self.text.get(), Path(self.outdir.get() or ".")
        try:
            frac = float(self.val.get())
            assert 0 < frac < 0.5
        except Exception:
            messagebox.showerror("Invalid fraction", "Validation fraction must be between 0 and 0.5")
            return
        self.status.config(text="Encoding… (pure Python BPE; large corpora take a few minutes)")

        def work():
            t0 = time.perf_counter()
            tk_ = bc.biollm.SinclairTokenizer.load(tok)
            ids = tk_.encode(Path(text).read_text(encoding="utf-8"))
            cut = int(len(ids) * (1 - frac))
            out.mkdir(parents=True, exist_ok=True)
            bc.data.TokenDataset(ids[:cut], tk_.vocab_size).save(str(out / "train.u32"))
            bc.data.TokenDataset(ids[cut:], tk_.vocab_size).save(str(out / "val.u32"))
            return len(ids), cut, tk_.vocab_size, time.perf_counter() - t0

        def done(r):
            n, cut, vocab, secs = r
            self.status.config(text=f"{n:,} tokens (vocab {vocab}) in {secs:.1f} s → train.u32 {cut:,}, "
                                    f"val.u32 {n - cut:,} in {out}")
            tp = self.app.pages["Training"]
            tp.train_path.set(str(out / "train.u32"))
            tp.val_path.set(str(out / "val.u32"))
            self.app.log(f"[datasets] {n} tokens written to {out}")
        self.app.jobs.thread(work, done, lambda m: self.status.config(text="Failed: " + m, foreground=WARN))


class TrainingPage(Page):
    title = "Training"

    def build(self):
        wd = Path(SETTINGS.work_dir or ".")
        self.config_path = tk.StringVar(value=str(wd / "model.json"))
        self.train_path = tk.StringVar(value=str(wd / "train.u32"))
        self.val_path = tk.StringVar(value=str(wd / "val.u32"))
        self.out_path = tk.StringVar(value=str(wd / "run.bcpt"))
        self.resume_path = tk.StringVar(value="")
        cols = ttk.Frame(self)
        cols.pack(fill="x")
        left, right = ttk.Frame(cols), ttk.Frame(cols)
        left.pack(side="left", fill="x", expand=True)
        right.pack(side="left", padx=16)
        self.path_row(left, "Model config", self.config_path, types=[("JSON", "*.json")])
        self.path_row(left, "Train tokens", self.train_path, types=[("Tokens", "*.u32")])
        self.path_row(left, "Validation tokens", self.val_path, types=[("Tokens", "*.u32")])
        self.path_row(left, "Output checkpoint", self.out_path, save=True)
        self.path_row(left, "Resume from (optional)", self.resume_path)
        self.opts = {k: tk.StringVar(value=v) for k, v in dict(
            steps="500", batch="8", accum="1", lr="3e-4", min_lr="3e-5", warmup="50", weight_decay="0.01",
            clip="1.0", log_every="10", eval_every="100", checkpoint_every="100", seed="42").items()}
        for k, v in self.opts.items():
            self.field(right, k, v, 10)
        self.device = tk.StringVar(value=SETTINGS.device)
        row = ttk.Frame(right)
        row.pack(fill="x")
        ttk.Label(row, text="device", width=22).pack(side="left")
        self.dev_box = ttk.Combobox(row, textvariable=self.device, values=self.device_choices(), width=8)
        self.dev_box.pack(side="left")
        self.scaling = tk.BooleanVar(value=False)
        ttk.Checkbutton(right, text="Dynamic loss scaling (experimental)", variable=self.scaling).pack(anchor="w")
        bar = ttk.Frame(self)
        bar.pack(fill="x", pady=6)
        self.start_btn = ttk.Button(bar, text="Start training", command=self.start)
        self.start_btn.pack(side="left")
        ttk.Button(bar, text="Stop safely (checkpoint)", command=self.stop).pack(side="left", padx=6)
        self.live = ttk.Label(bar, text="step —   loss —   val_loss —   tokens/s —")
        self.live.pack(side="left", padx=12)
        self.chart = Chart(self)
        self.chart.pack(fill="both", expand=True)
        self.log_box = self.text_box(self, 8)
        self.loss: List = []
        self.val: List = []

    def metrics_path(self) -> str:
        return str(Path(self.out_path.get()).with_suffix(".jsonl"))

    def stop_path(self) -> str:
        return str(Path(self.out_path.get()).with_suffix(".stop"))

    def start(self):
        cli = self.cli()
        if not cli:
            return
        try:
            o = {k: v.get() for k, v in self.opts.items()}
            opts = core.TrainOptions(
                config=self.config_path.get(), train=self.train_path.get(),
                val=self.val_path.get() if Path(self.val_path.get()).is_file() else "", out=self.out_path.get(),
                device=self.device.get(), steps=int(o["steps"]), batch=int(o["batch"]), accum=int(o["accum"]),
                lr=float(o["lr"]), min_lr=float(o["min_lr"]), warmup=int(o["warmup"]),
                weight_decay=float(o["weight_decay"]), clip=float(o["clip"]), log_every=int(o["log_every"]),
                eval_every=int(o["eval_every"]), checkpoint_every=int(o["checkpoint_every"]),
                metrics=self.metrics_path(), stop_file=self.stop_path(), resume=self.resume_path.get(),
                loss_scaling=self.scaling.get(), seed=int(o["seed"]))
        except ValueError as exc:
            messagebox.showerror("Invalid option", str(exc))
            return
        try:
            os.remove(self.stop_path())
        except OSError:
            pass
        self.loss, self.val = [], []
        self.chart.set("loss", [])
        self.chart.set("val_loss", [])
        self.live.config(text="step —   loss —   val_loss —   tokens/s —")
        try:
            self.app.jobs.process("train", core.train_command(cli, opts), self.on_line, self.on_exit)
            self.start_btn.state(["disabled"])
        except Exception as exc:
            messagebox.showerror("Cannot start", str(exc))

    def stop(self):
        if self.app.jobs.running("train"):
            Path(self.stop_path()).write_text("stop", encoding="utf-8")
            self.app.log("[training] stop requested; the run checkpoints and exits after the current step")

    def on_line(self, line: str):
        self.log_box.insert("end", line + "\n")
        self.log_box.see("end")
        self.app.log("[train] " + line)
        r = core.parse_line(line)
        if not r:
            return
        if r["type"] == "step":
            self.loss.append((r["step"], r["loss"]))
            self.chart.set("loss", self.loss)
        elif r["type"] == "eval":
            self.val.append((r["step"], r["val_loss"]))
            self.chart.set("val_loss", self.val)
        if r["type"] in ("step", "eval"):
            last = self.loss[-1] if self.loss else (None, None)
            lastv = self.val[-1][1] if self.val else None
            tps = r.get("tokens_per_second") if r["type"] == "step" else None
            self.live.config(text=f"step {core.fmt(last[0])}   loss {core.fmt(last[1])}   val_loss {core.fmt(lastv)}"
                                  + (f"   tokens/s {core.fmt(tps)}" if tps is not None else ""))

    def on_exit(self, code: int):
        self.start_btn.state(["!disabled"])
        self.app.log(f"[training] process exited with code {code}")
        self.app.pages["Checkpoints"].refresh()


class InferencePage(Page):
    title = "Inference"

    def build(self):
        root = Path(SETTINGS.biollm_root) if SETTINGS.biollm_root else None
        self.model = tk.StringVar(value=str(Path(SETTINGS.work_dir or ".") / "run.bcpt"))
        self.tok = tk.StringVar(value=str(root / "model" / "sinclair-v0.1" / "tokenizer.json") if root else "")
        self.path_row(self, "Model / checkpoint", self.model, types=[("BioCompute", "*.bcpt*"), ("All", "*.*")])
        self.path_row(self, "Tokenizer", self.tok, types=[("JSON", "*.json")])
        opts = ttk.Frame(self)
        opts.pack(fill="x")
        self.o = {k: tk.StringVar(value=v) for k, v in
                  dict(max_new="64", temperature="0.8", top_k="40", top_p="1.0", seed="0").items()}
        for k, v in self.o.items():
            self.field(opts, k, v, 8)
        self.greedy, self.int8 = tk.BooleanVar(value=False), tk.BooleanVar(value=False)
        self.device = tk.StringVar(value=SETTINGS.device)
        ttk.Checkbutton(opts, text="Greedy", variable=self.greedy).pack(anchor="w")
        ttk.Checkbutton(opts, text="INT8 weight-only (CPU kernel; GPU falls back to CPU)",
                        variable=self.int8).pack(anchor="w")
        row = ttk.Frame(opts)
        row.pack(anchor="w")
        ttk.Label(row, text="device", width=22).pack(side="left")
        ttk.Combobox(row, textvariable=self.device, values=self.device_choices(), width=8).pack(side="left")
        ttk.Label(self, text="Prompt").pack(anchor="w")
        self.prompt = tk.Text(self, height=3, bg=PANEL, fg=TEXT, insertbackground=TEXT, relief="flat")
        self.prompt.pack(fill="x")
        self.prompt.insert("1.0", "Mitochondria are")
        ttk.Button(self, text="Generate", command=self.generate).pack(anchor="w", pady=6)
        self.out = self.text_box(self, 10)
        self.status = ttk.Label(self, text="")
        self.status.pack(anchor="w")
        self.tokenizer = None
        self.ids: List[int] = []

    def generate(self):
        cli = self.cli()
        if not cli or self.sdk_missing():
            return
        try:
            self.tokenizer = bc.biollm.SinclairTokenizer.load(self.tok.get())
            ids = self.tokenizer.encode(self.prompt.get("1.0", "end").rstrip("\n"))
            o = {k: v.get() for k, v in self.o.items()}
            cmd = core.generate_command(cli, self.model.get(), ids, self.device.get(), int(o["max_new"]),
                                        float(o["temperature"]), int(o["top_k"]), float(o["top_p"]),
                                        self.greedy.get(), self.int8.get(), int(o["seed"]))
        except Exception as exc:
            messagebox.showerror("Cannot generate", str(exc))
            return
        self.ids = list(ids)
        self.out.delete("1.0", "end")
        self.out.insert("end", self.tokenizer.decode(ids))
        self.status.config(text=f"Prompt: {len(ids)} tokens")
        try:
            self.app.jobs.process("generate", cmd, self.on_line,
                                  lambda c: c and self.status.config(text=f"generate exited with code {c}"))
        except Exception as exc:
            messagebox.showerror("Busy", str(exc))

    def on_line(self, line: str):
        r = core.parse_line(line)
        if r is None:
            self.app.log("[generate] " + line)
            return
        if r["type"] == "token" and self.tokenizer is not None:
            before = self.tokenizer.decode(self.ids)
            self.ids.append(r["id"])
            after = self.tokenizer.decode(self.ids)
            self.out.insert("end", after[len(before):])
            self.out.see("end")
        elif r["type"] == "result":
            self.status.config(text=f"{r.get('generated')} tokens in {core.fmt(r.get('seconds'))} s "
                                    f"({core.fmt(r.get('tokens_per_second'))} tokens/s) on {r.get('device')}"
                                    + (" — INT8" if r.get("int8") else ""))


class HardwarePage(Page):
    title = "Hardware"

    def build(self):
        if self.sdk_missing():
            return
        self.tv = self.table(self, ["device", "name", "api", "driver", "subgroup", "fp16 storage", "fp64", "timestamps"], 4)
        bar = ttk.Frame(self)
        bar.pack(fill="x")
        self.device = tk.StringVar(value=SETTINGS.device)
        ttk.Combobox(bar, textvariable=self.device, values=self.device_choices(), width=8).pack(side="left")
        ttk.Button(bar, text="Self-test vs CPU reference", command=self.selftest).pack(side="left", padx=6)
        ttk.Button(bar, text="Probe host↔device transfer", command=self.probe).pack(side="left")
        self.out = self.text_box(self, 12)

    def on_show(self):
        if not sdk_ready():
            return
        self.tv.delete(*self.tv.get_children())
        for d in bc.devices():
            c = d["capabilities"]
            self.tv.insert("", "end", values=(d["device"], c["name"], c["api"], c["driver"], c["subgroup_size"],
                                              c["fp16_storage"], c["fp64_compute"], c["timestamps"]))

    def selftest(self):
        dev = self.device.get()

        def work():
            d = bc.device(dev)
            bc.manual_seed(0)
            a, b = bc.randn((65, 33)), bc.randn((33, 17))
            ref, got = (a @ b).tolist(), (a.to(d) @ b.to(d)).tolist()
            err = max(abs(x - y) for r1, r2 in zip(ref, got) for x, y in zip(r1, r2))
            model = bc.nn.Sequential(bc.nn.Linear(16, 32), bc.nn.GELU(), bc.nn.Linear(32, 4)).to(d)
            opt = bc.optim.AdamW(model.parameters(), lr=1e-2)
            x, y = bc.randn((64, 16), device=d), bc.randn((64, 4), device=d)
            losses = []
            for _ in range(30):
                opt.zero_grad()
                loss = bc.nn.mse_loss(model(x), y)
                loss.backward()
                opt.step()
                losses.append(loss.item())
            return {"device": dev, "matmul_max_abs_error_vs_cpu": err, "train_loss_first": losses[0],
                    "train_loss_last": losses[-1], "passed": err < 1e-3 and losses[-1] < losses[0]}
        self.out.insert("end", f"Running self-test on {dev}…\n")
        self.app.jobs.thread(work, lambda r: self.out.insert("end", json.dumps(r, indent=2) + "\n"),
                             lambda m: self.out.insert("end", "FAILED: " + m + "\n"))

    def probe(self):
        dev = self.device.get()
        self.out.insert("end", f"Probing transfers to {dev} (16 MiB, best of 3)…\n")
        self.app.jobs.thread(lambda: bc.device(dev).probe_transfer(),
                             lambda r: self.out.insert("end", json.dumps(r, indent=2) + "\n"),
                             lambda m: self.out.insert("end", "FAILED: " + m + "\n"))


class ApexPage(Page):
    title = "Apex Tech"

    def build(self):
        self.note("Apex Tech is the acceleration and compilation engine underneath BioCompute (current V2.2 "
                  "training runtime). The full Apex controls — Sinclair training with biocompute_apex_v2, GEMM "
                  "benchmarks, tuning, telemetry — remain in Control Center V1, unchanged.", color=TEXT)
        ttk.Button(self, text="Open Control Center V1", command=self.open_cc).pack(anchor="w", pady=6)
        ttk.Label(self, text="Weight interchange (Apex V2 --initial format)", style="Sub.TLabel").pack(anchor="w",
                                                                                                    pady=(12, 2))
        self.model = tk.StringVar()
        self.weights = tk.StringVar()
        self.config_var = tk.StringVar(value=str(Path(SETTINGS.work_dir or ".") / "model.json"))
        self.path_row(self, "BioCompute model", self.model, types=[("BioCompute", "*.bcpt*")])
        self.path_row(self, "Apex weights (.bin)", self.weights, save=True)
        self.path_row(self, "Model config", self.config_var, types=[("JSON", "*.json")])
        bar = ttk.Frame(self)
        bar.pack(fill="x")
        ttk.Button(bar, text="Export model → Apex weights", command=lambda: self.run("export")).pack(side="left")
        ttk.Button(bar, text="Import Apex weights → model", command=lambda: self.run("import")).pack(side="left", padx=6)
        self.out = self.text_box(self, 6)

    def open_cc(self):
        cc = REPO / "tools" / "control_center.py"
        exe = HERE / "BioCompute-Control-Center.exe"
        cmd = [str(exe)] if exe.is_file() else [sys.executable, str(cc)]
        if not exe.is_file() and not cc.is_file():
            messagebox.showerror("Not found", "Control Center V1 was not found next to Studio or in the repository.")
            return
        subprocess.Popen(cmd, cwd=str(cc.parent if cc.is_file() else HERE))
        self.app.log("[apex] launched " + " ".join(cmd))

    def run(self, mode: str):
        cli = self.cli()
        if not cli:
            return
        if mode == "export":
            cmd = core.apex_export_command(cli, self.model.get(), self.weights.get())
        else:
            out = filedialog.asksaveasfilename(defaultextension=".bcpt", filetypes=[("BioCompute", "*.bcpt")])
            if not out:
                return
            cmd = core.apex_import_command(cli, self.weights.get(), self.config_var.get(), out)
        self.app.jobs.process("apex", cmd, lambda l: self.out.insert("end", l + "\n"),
                              lambda c: self.out.insert("end", f"(exit {c})\n"))


class CatalystPage(Page):
    title = "Catalyst"

    def build(self):
        ttk.Label(self, text="Not available in this build", foreground=WARN,
                  font=("Segoe UI", 14, "bold")).pack(anchor="w", pady=8)
        self.note("Catalyst, the automated optimization system, is not integrated with BioCompute Platform yet. "
                  "There are no Catalyst controls here because nothing would run behind them. Kernel candidate "
                  "tuning for Apex Tech remains available in Control Center V1 (Apex Tech page).", color=TEXT)


class MemoryPage(Page):
    title = "Memory & Profiling"

    def build(self):
        if self.sdk_missing():
            return
        self.note("Statistics of devices used by this Studio process (self-tests, probes, tokenization). A training "
                  "or generation subprocess reports its own memory in the 'device_stats' line at the end of its "
                  "log on the Training page.")
        bar = ttk.Frame(self)
        bar.pack(fill="x")
        self.device = tk.StringVar(value=SETTINGS.device)
        ttk.Combobox(bar, textvariable=self.device, values=self.device_choices(), width=8).pack(side="left")
        ttk.Button(bar, text="Refresh", command=self.on_show).pack(side="left", padx=6)
        ttk.Button(bar, text="Reset counters", command=self.reset).pack(side="left")
        ttk.Button(bar, text="Release cached blocks", command=self.release).pack(side="left", padx=6)
        self.summary = ttk.Label(self, text="", justify="left")
        self.summary.pack(anchor="w", pady=6)
        self.tv = self.table(self, ["op", "calls", "host ms", "ms / call"], 14)

    def _dev(self):
        return bc.device(self.device.get())

    def on_show(self):
        if not sdk_ready():
            return
        try:
            s = self._dev().stats()
        except Exception as exc:
            self.summary.config(text=str(exc), foreground=WARN)
            return
        mib = lambda b: f"{b / 2**20:.2f} MiB"  # noqa: E731
        self.summary.config(text=f"in use {mib(s['bytes_in_use'])}   peak {mib(s['peak_bytes'])}   cached "
                                 f"{mib(s['bytes_cached'])}   allocations {s['allocations']}   cache hits "
                                 f"{s['cache_hits']}\nsubmissions {s['submissions']}   dispatches {s['dispatches']}   "
                                 f"CPU fallbacks {s['fallbacks']}   measured GPU ms {s['gpu_ms']:.2f}   uploads "
                                 f"{mib(s['upload_bytes'])}   downloads {mib(s['download_bytes'])}")
        self.tv.delete(*self.tv.get_children())
        for op, v in sorted(s["ops"].items(), key=lambda kv: -kv[1]["host_ms"]):
            self.tv.insert("", "end", values=(op, v["calls"], f"{v['host_ms']:.3f}",
                                              f"{v['host_ms'] / max(v['calls'], 1):.4f}"))

    def reset(self):
        self._dev().reset_stats()
        self.on_show()

    def release(self):
        self._dev().empty_cache()
        self.on_show()


class CheckpointsPage(Page):
    title = "Checkpoints"

    def build(self):
        self.tv = self.table(self, ["file", "step", "MiB"], 10)
        bar = ttk.Frame(self)
        bar.pack(fill="x")
        ttk.Button(bar, text="Refresh", command=self.refresh).pack(side="left")
        ttk.Button(bar, text="Resume training from selected", command=self.resume).pack(side="left", padx=6)
        ttk.Button(bar, text="Export selected as model bundle", command=self.export).pack(side="left")
        self.out = self.text_box(self, 5)

    def on_show(self):
        self.refresh()

    def refresh(self):
        tp = self.app.pages.get("Training")
        if tp is None:
            return
        self.tv.delete(*self.tv.get_children())
        for r in core.periodic_checkpoints(tp.out_path.get()):
            self.tv.insert("", "end", iid=r["path"], values=(Path(r["path"]).name,
                                                             "final/latest" if r["step"] is None else r["step"],
                                                             f"{r['bytes'] / 2**20:.1f}"))

    def resume(self):
        sel = self.tv.selection()
        if sel:
            self.app.pages["Training"].resume_path.set(sel[0])
            self.app.show("Training")

    def export(self):
        sel = self.tv.selection()
        cli = self.cli() if sel else None
        if not cli:
            return
        out = filedialog.asksaveasfilename(defaultextension=".bcpt", initialfile="model.bcpt",
                                           filetypes=[("BioCompute", "*.bcpt")])
        if out:
            self.app.jobs.process("export", core.export_command(cli, sel[0], out),
                                  lambda l: self.out.insert("end", l + "\n"),
                                  lambda c: self.out.insert("end", f"(exit {c})\n"))


class BenchmarkPage(Page):
    title = "Benchmark History"

    def build(self):
        bar = ttk.Frame(self)
        bar.pack(fill="x")
        self.device = tk.StringVar(value=SETTINGS.device)
        self.size = tk.StringVar(value="512")
        ttk.Combobox(bar, textvariable=self.device, values=self.device_choices(), width=8).pack(side="left")
        ttk.Label(bar, text=" size ").pack(side="left")
        ttk.Entry(bar, textvariable=self.size, width=6).pack(side="left")
        ttk.Button(bar, text="Run platform GEMM benchmark", command=self.run).pack(side="left", padx=6)
        ttk.Button(bar, text="Open evidence JSON…", command=self.open_evidence).pack(side="left")
        self.note("Measures the BioCompute platform reference GEMM (not the Apex Tech kernels). History file: "
                  + str(core.bench_history_path()))
        self.tv = self.table(self, ["timestamp", "device", "name", "size", "GFLOP/s", "s / matmul"], 10)
        self.evidence = self.text_box(self, 8)

    def on_show(self):
        self.tv.delete(*self.tv.get_children())
        for r in reversed(core.read_bench_history()):
            self.tv.insert("", "end", values=(r.get("timestamp", "—"), r.get("device"), r.get("name"), r.get("size"),
                                              core.fmt(r.get("gflops")), core.fmt(r.get("seconds_per_matmul"))))

    def run(self):
        cli = self.cli()
        if not cli:
            return
        try:
            cmd = core.bench_command(cli, self.device.get(), int(self.size.get()))
        except ValueError:
            return
        lines: List[str] = []

        def done(code):
            if code:
                self.app.log(f"[bench] failed with code {code}")
                return
            try:
                core.append_bench(core.parse_bench_output("\n".join(lines)))
            except ValueError as exc:
                self.app.log(f"[bench] {exc}")
            self.on_show()
        self.app.jobs.process("bench", cmd, lines.append, done)

    def open_evidence(self):
        paths = filedialog.askopenfilenames(filetypes=[("JSON", "*.json")])
        for p in paths:
            try:
                data = json.loads(Path(p).read_text(encoding="utf-8"))
                self.evidence.insert("end", f"== {p}\n{json.dumps(data, indent=2)[:4000]}\n")
            except Exception as exc:
                self.evidence.insert("end", f"== {p}: unreadable ({exc})\n")


class SettingsPage(Page):
    title = "Settings & Logs"

    def build(self):
        self.vars = {k: tk.StringVar(value=getattr(SETTINGS, k)) for k in
                     ("cli", "library", "biollm_root", "work_dir", "device")}
        self.path_row(self, "biocompute_lm executable", self.vars["cli"])
        self.path_row(self, "Native library", self.vars["library"])
        self.path_row(self, "BioLLM repository", self.vars["biollm_root"], dir_=True)
        self.path_row(self, "Work folder", self.vars["work_dir"], dir_=True)
        self.field(self, "Default device", self.vars["device"])
        ttk.Button(self, text="Save settings", command=self.save).pack(anchor="w", pady=6)
        found = core.find_cli(SETTINGS, REPO)
        self.note(f"Detected biocompute_lm: {found or 'not found'}. Settings file: {core.StudioSettings.path()}. "
                  "Library changes apply after restarting Studio.")
        bar = ttk.Frame(self)
        bar.pack(fill="x")
        ttk.Button(bar, text="Save log…", command=self.save_log).pack(side="left")
        ttk.Button(bar, text="Clear", command=lambda: self.log_box.delete("1.0", "end")).pack(side="left", padx=6)
        self.log_box = self.text_box(self, 14)

    def save(self):
        for k, v in self.vars.items():
            setattr(SETTINGS, k, v.get())
        p = SETTINGS.save()
        self.app.log(f"[settings] saved {p}")

    def save_log(self):
        p = filedialog.asksaveasfilename(defaultextension=".log", filetypes=[("Log", "*.log *.txt")])
        if p:
            Path(p).write_text(self.log_box.get("1.0", "end"), encoding="utf-8")

    def append(self, line: str):
        self.log_box.insert("end", line + "\n")
        self.log_box.see("end")


PAGES = [DashboardPage, ModelsPage, ArchitecturePage, DatasetsPage, TrainingPage, InferencePage, HardwarePage,
         ApexPage, CatalystPage, MemoryPage, CheckpointsPage, BenchmarkPage, SettingsPage]


class Studio:
    def __init__(self, root: tk.Tk):
        self.root = root
        version = bc.__version__ if sdk_ready() else "native library unavailable"
        root.title(f"BioCompute Studio • {version}")
        root.geometry("1280x820")
        root.minsize(1040, 700)
        root.configure(bg=BG)
        st = ttk.Style()
        st.theme_use("clam")
        st.configure(".", background=BG, foreground=TEXT, fieldbackground=PANEL, font=("Segoe UI", 10))
        st.configure("TButton", background=PANEL, foreground=TEXT, padding=6)
        st.map("TButton", background=[("active", "#294451")])
        st.configure("H.TLabel", font=("Segoe UI", 20, "bold"), foreground=ACCENT)
        st.configure("Sub.TLabel", font=("Segoe UI", 12, "bold"), foreground=TEXT)
        st.configure("Treeview", background=PANEL, fieldbackground=PANEL, foreground=TEXT)
        st.configure("Nav.TButton", anchor="w", padding=(14, 8))
        self._pending_log: List[str] = []
        self.jobs = Jobs(root, self.log)
        side = ttk.Frame(root, padding=(8, 16))
        side.pack(side="left", fill="y")
        ttk.Label(side, text="BIOCOMPUTE\nSTUDIO", style="H.TLabel").pack(anchor="w", pady=(0, 16))
        body = ttk.Frame(root)
        body.pack(side="left", fill="both", expand=True)
        self.pages: Dict[str, Page] = {}
        for cls in PAGES:
            page = cls(body, self)
            self.pages[cls.title.split(" &")[0] if cls is SettingsPage else cls.title] = page
            ttk.Button(side, text=cls.title, style="Nav.TButton", width=22,
                       command=lambda t=cls.title: self.show(t)).pack(fill="x", pady=1)
        for line in self._pending_log:
            self.pages["Settings"].append(line)
        self.current: Optional[Page] = None
        self.show("Dashboard")
        root.protocol("WM_DELETE_WINDOW", self.close)

    def page(self, title: str) -> Page:
        return self.pages.get(title) or self.pages[title.split(" &")[0]]

    def show(self, title: str):
        if self.current is not None:
            self.current.pack_forget()
        self.current = self.page(title)
        self.current.pack(fill="both", expand=True)
        try:
            self.current.on_show()
        except Exception as exc:
            self.log(f"[studio] {title}: {exc}")

    def log(self, line: str):
        stamped = time.strftime("%H:%M:%S ") + line
        settings = getattr(self, "pages", {}).get("Settings")
        if settings is None:
            self._pending_log.append(stamped)
        else:
            settings.append(stamped)

    def close(self):
        if self.jobs.running("train") and not messagebox.askyesno(
                "Training running", "A training job is running. Request a safe stop and close Studio?"):
            return
        if self.jobs.running("train"):
            self.pages["Training"].stop()
        self.root.destroy()


def main():
    root = tk.Tk()
    Studio(root)
    root.mainloop()


if __name__ == "__main__":
    main()
