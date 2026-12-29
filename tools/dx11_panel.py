"""Control Center page: unified backends, DirectX 11 (Project Fermi), Catalyst and Trinity.

Every number shown comes from biocompute_backend output, nvidia-smi or Trinity. Anything a
backend or driver does not report is shown as "unavailable", never estimated.
"""
import csv
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

HOME = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "BioCompute"
HISTORY = HOME / "dx11-history.jsonl"
MUTED = "#9aaec2"
PANEL = "#182231"
TEXT = "#edf3f9"


def find_backend_exe(build):
    root = Path(build or ".").resolve()
    for folder in (root / "Release", root, root / "Debug", Path(__file__).resolve().parent.parent):
        for n in ("biocompute_backend.exe", "biocompute_backend"):
            if (folder / n).is_file():
                return str(folder / n)
    return None


def tools_python():
    return os.environ.get("BIOCOMPUTE_PYTHON", "python" if getattr(sys, "frozen", False) else sys.executable)


def nvidia_smi():
    exe = shutil.which("nvidia-smi") or next((p for p in (r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",) if os.path.isfile(p)), None)
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "--query-gpu=name,temperature.gpu,clocks.gr,clocks.mem,utilization.gpu,memory.used,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    rows = []
    for line in out.strip().splitlines():
        cells = [c.strip() for c in line.split(",")]
        if len(cells) >= 7:
            rows.append(dict(zip(("name", "temp_c", "core_mhz", "mem_mhz", "util_pct", "mem_used_mib", "mem_total_mib"),
                                 [c if c and "N/A" not in c and "Not Supported" not in c else "unavailable" for c in cells])))
    return rows


class DX11Panel:
    def __init__(self, page, app):
        self.app, self.page = app, page
        self.events = queue.Queue()
        self.proc = None
        self.rows = []
        self.last_doc = None
        prefs = getattr(app, "prefs", {})
        self.backend = tk.StringVar(value=prefs.get("dx11_backend", "auto"))
        self.adapter = tk.StringVar(value=prefs.get("dx11_adapter", "auto"))
        self.target = tk.StringVar(value=prefs.get("dx11_target", "Local"))
        self.trinity_config = tk.StringVar(value=prefs.get("trinity_config", ""))
        self.trinity_dir = tk.StringVar(value=prefs.get("trinity_dir", ""))
        self.node = tk.StringVar(value=prefs.get("trinity_node", ""))
        self.peak = tk.StringVar(value=prefs.get("dx11_peak", ""))
        self.budget = tk.StringVar(value=prefs.get("dx11_budget", "1024"))
        self.level = tk.StringVar(value="quick")
        self.cache = tk.StringVar(value=prefs.get("dx11_cache", str(HOME / "dx11-kernel-cache.tsv")))
        self.live = tk.StringVar(value="Idle")
        self.memory = tk.StringVar(value="Memory: no run yet")
        self.telemetry = tk.StringVar(value="Telemetry: not polled")
        self.caps = tk.StringVar(value="Refresh adapters to see capabilities.")
        self.build(page)
        page.after(200, self.poll)
        page.after(3000, self.poll_telemetry)

    # ---- layout -----------------------------------------------------------------------------
    def build(self, p):
        ttk.Label(p, text="Backends · DirectX 11 · Catalyst · Trinity", style="Heading.TLabel").pack(anchor="w")
        ttk.Label(p, text="One engine, several backends. Software adapters (WARP, lavapipe) are never used for hardware results.",
                  foreground=MUTED, wraplength=980).pack(anchor="w", pady=(0, 8))
        top = ttk.Frame(p); top.pack(fill="x")
        left = ttk.Frame(top); left.pack(side="left", fill="both", expand=True)
        row = ttk.Frame(left); row.pack(fill="x", pady=2)
        ttk.Label(row, text="Backend", width=16).pack(side="left")
        for label, value in (("Automatic", "auto"), ("Vulkan", "vulkan"), ("DirectX 11", "dx11")):
            ttk.Radiobutton(row, text=label, value=value, variable=self.backend).pack(side="left", padx=6)
        row = ttk.Frame(left); row.pack(fill="x", pady=2)
        ttk.Label(row, text="Run on", width=16).pack(side="left")
        ttk.Radiobutton(row, text="This computer", value="Local", variable=self.target).pack(side="left", padx=6)
        ttk.Radiobutton(row, text="Trinity worker", value="Trinity", variable=self.target).pack(side="left", padx=6)
        self.node_box = ttk.Combobox(row, textvariable=self.node, width=22)
        self.node_box.pack(side="left", padx=6)
        row = ttk.Frame(left); row.pack(fill="x", pady=2)
        for label, var, w in (("Adapter selector", self.adapter, 18), ("Peak GFLOP/s (optional)", self.peak, 9), ("Budget MiB", self.budget, 7)):
            ttk.Label(row, text=label).pack(side="left", padx=(0, 4)); ttk.Entry(row, textvariable=var, width=w).pack(side="left", padx=(0, 12))
        cols = ("backend", "index", "name", "vendor", "vram", "driver", "kind")
        self.adapters = ttk.Treeview(left, columns=cols, show="headings", height=5)
        for c, h, w in zip(cols, ("Backend", "#", "Adapter", "Vendor:Device", "VRAM MiB", "Driver", "Type"), (70, 30, 300, 100, 80, 230, 120)):
            self.adapters.heading(c, text=h); self.adapters.column(c, width=w, anchor="w")
        self.adapters.pack(fill="x", pady=4)
        self.adapters.bind("<<TreeviewSelect>>", self.pick_adapter)
        ttk.Label(left, textvariable=self.caps, foreground=MUTED, wraplength=900).pack(anchor="w")
        bar = ttk.Frame(p); bar.pack(fill="x", pady=6)
        for text, cmd in (("Refresh adapters", self.refresh), ("Validate", lambda: self.run("validate")), ("Memory test", lambda: self.run("memtest")),
                          ("Quick benchmark", lambda: self.run("quick")), ("Full Fermi suite", lambda: self.run("suite")),
                          ("Stability 30 min", lambda: self.run("stress")), ("Stop", self.stop)):
            ttk.Button(bar, text=text, command=cmd).pack(side="left", padx=(0, 6))
        bar = ttk.Frame(p); bar.pack(fill="x", pady=2)
        ttk.Label(bar, text="Catalyst level").pack(side="left")
        ttk.Combobox(bar, textvariable=self.level, values=("quick", "standard", "exhaustive"), state="readonly", width=11).pack(side="left", padx=6)
        ttk.Label(bar, text="Kernel cache").pack(side="left")
        ttk.Entry(bar, textvariable=self.cache, width=48).pack(side="left", padx=6)
        ttk.Button(bar, text="Run Catalyst optimisation", command=lambda: self.run("catalyst")).pack(side="left", padx=6)
        status = ttk.Frame(p); status.pack(fill="x", pady=4)
        ttk.Label(status, textvariable=self.live, font=("Segoe UI", 13, "bold")).pack(anchor="w")
        ttk.Label(status, textvariable=self.memory, foreground=MUTED).pack(anchor="w")
        ttk.Label(status, textvariable=self.telemetry, foreground=MUTED, wraplength=980).pack(anchor="w")
        cols = ("shape", "kernel", "workload", "status", "gflops", "gpu", "e2e", "err")
        self.table = ttk.Treeview(p, columns=cols, show="headings", height=9)
        for c, h, w in zip(cols, ("Shape", "Kernel", "Workload", "Status", "GFLOP/s", "GPU ms", "End-to-end ms", "Max rel err"), (150, 70, 220, 90, 90, 90, 110, 90)):
            self.table.heading(c, text=h); self.table.column(c, width=w, anchor="w")
        self.table.pack(fill="both", expand=True)
        low = ttk.Frame(p); low.pack(fill="x", pady=6)
        tri = ttk.Frame(low); tri.pack(side="left", fill="both", expand=True)
        ttk.Label(tri, text="Trinity workers").pack(anchor="w")
        row = ttk.Frame(tri); row.pack(fill="x")
        ttk.Entry(row, textvariable=self.trinity_config, width=40).pack(side="left")
        ttk.Button(row, text="control.json…", command=lambda: self.trinity_config.set(filedialog.askopenfilename(filetypes=[("Trinity config", "*.json")]) or self.trinity_config.get())).pack(side="left", padx=4)
        ttk.Button(row, text="Refresh workers", command=self.refresh_workers).pack(side="left")
        self.workers = ttk.Treeview(tri, columns=("node", "online", "profiles"), show="headings", height=4)
        for c, h, w in (("node", "Node", 120), ("online", "Online", 60), ("profiles", "BioCompute profiles", 380)):
            self.workers.heading(c, text=h); self.workers.column(c, width=w, anchor="w")
        self.workers.pack(fill="x")
        hist = ttk.Frame(low); hist.pack(side="left", fill="both", expand=True, padx=(12, 0))
        ttk.Label(hist, text="Benchmark history").pack(anchor="w")
        self.history = tk.Listbox(hist, height=5, bg=PANEL, fg=TEXT)
        self.history.pack(fill="x")
        row = ttk.Frame(hist); row.pack(fill="x", pady=4)
        ttk.Button(row, text="Export JSON…", command=self.export_json).pack(side="left")
        ttk.Button(row, text="Export CSV…", command=self.export_csv).pack(side="left", padx=6)
        self.load_history()

    # ---- actions ----------------------------------------------------------------------------
    def exe(self):
        build = self.app.vars["build"].get() if hasattr(self.app, "vars") else "."
        path = find_backend_exe(build)
        if not path:
            messagebox.showerror("DirectX 11", "biocompute_backend was not found in the build/package folder (Settings).")
        return path

    def device_args(self):
        args = ["--backend", self.backend.get(), "--adapter", self.adapter.get() or "auto", "--budget-mib", self.budget.get() or "1024"]
        if self.peak.get().strip():
            args += ["--peak-gflops", self.peak.get().strip(), "--peak-source", "user-specified in Control Center"]
        return args

    def save_prefs(self):
        prefs = getattr(self.app, "prefs", None)
        if isinstance(prefs, dict):
            prefs.update(dx11_backend=self.backend.get(), dx11_adapter=self.adapter.get(), dx11_target=self.target.get(),
                         trinity_config=self.trinity_config.get(), trinity_node=self.node.get(), dx11_peak=self.peak.get(),
                         dx11_budget=self.budget.get(), dx11_cache=self.cache.get())

    def refresh(self):
        exe = self.exe()
        if not exe:
            return
        def work():
            try:
                out = subprocess.run([exe, "list", "--json"], capture_output=True, text=True, timeout=60,
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
                self.events.put(("adapters", json.loads(out)))
            except Exception as exc:  # noqa: BLE001 - shown to the operator
                self.events.put(("error", "Adapter inventory failed: %s" % exc))
        threading.Thread(target=work, daemon=True).start()

    def pick_adapter(self, _):
        sel = self.adapters.selection()
        if not sel:
            return
        backend, index = self.adapters.item(sel[0], "values")[:2]
        if backend in ("dx11", "vulkan"):
            self.backend.set(backend)
            self.adapter.set(index)

    def command(self, kind):
        exe = self.exe()
        if not exe:
            return None
        dev = self.device_args()
        cache = ["--tuning-cache", self.cache.get()] if self.cache.get() else []
        if kind == "validate":
            return [exe, "validate"] + dev
        if kind == "memtest":
            return [exe, "memtest"] + dev
        if kind == "quick":
            return [exe, "bench", "--suite", "quick"] + dev + cache
        if kind == "suite":
            out = HOME / ("dx11-bench-" + time.strftime("%Y%m%d-%H%M%S"))
            return [exe, "bench", "--suite", "fermi", "--out", str(out)] + dev + cache
        if kind == "stress":
            return [exe, "stress", "--minutes", "30", "--kernel", "auto"] + dev + cache
        if kind == "catalyst":
            tool = Path(__file__).resolve().parent / "catalyst_dx11.py"
            out = HOME / ("catalyst-dx11-" + time.strftime("%Y%m%d-%H%M%S"))
            return [tools_python(), str(tool), "sweep", "--exe", exe, "--level", self.level.get(), "--out", str(out), "--cache", self.cache.get(),
                    "--backend", self.backend.get(), "--adapter", self.adapter.get() or "auto", "--budget-mib", self.budget.get() or "1024"]
        return None

    def run(self, kind):
        if self.app.busy or self.proc:
            messagebox.showinfo("Busy", "A workload is already running.")
            return
        self.save_prefs()
        if self.target.get() == "Trinity":
            return self.run_remote(kind)
        cmd = self.command(kind)
        if not cmd:
            return
        self.start(cmd, kind)

    def run_remote(self, kind):
        profile = {"validate": "biocompute_dx11_validate", "memtest": "biocompute_dx11_memtest", "quick": "biocompute_dx11_quick",
                   "suite": "biocompute_dx11_suite_a", "stress": "biocompute_dx11_stress30", "catalyst": "biocompute_dx11_tune"}[kind]
        if not self.trinity_config.get() or not self.node.get():
            messagebox.showerror("Trinity", "Choose the Trinity control.json and a worker node first.")
            return
        tool = Path(__file__).resolve().parent / "trinity_bridge.py"
        cmd = [tools_python(), str(tool), "run", self.node.get(), profile, "--config", self.trinity_config.get()]
        if self.trinity_dir.get():
            cmd += ["--trinity-dir", self.trinity_dir.get()]
        self.start(cmd, "remote " + kind)

    def start(self, cmd, label):
        self.rows.clear()
        for item in self.table.get_children():
            self.table.delete(item)
        self.app.busy = True
        self.app.status.set("DX11 " + label + " running")
        self.app.log.insert("end", "\n" + subprocess.list2cmdline(cmd) + "\n")
        self.live.set("Running " + label + " …")
        def work():
            try:
                self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                                             bufsize=1, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                for line in self.proc.stdout:
                    self.events.put(("line", line))
                self.events.put(("done", (label, self.proc.wait())))
            except Exception as exc:  # noqa: BLE001
                self.events.put(("error", str(exc)))
                self.events.put(("done", (label, 1)))
        threading.Thread(target=work, daemon=True).start()

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()

    def refresh_workers(self):
        if not self.trinity_config.get():
            messagebox.showerror("Trinity", "Choose the Trinity control.json on this (host) computer.")
            return
        tool = Path(__file__).resolve().parent / "trinity_bridge.py"
        cmd = [tools_python(), str(tool), "discover", "--config", self.trinity_config.get()]
        if self.trinity_dir.get():
            cmd += ["--trinity-dir", self.trinity_dir.get()]
        def work():
            try:
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=120, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                self.events.put(("workers", json.loads(p.stdout)) if p.returncode == 0 else ("error", p.stderr.strip()))
            except Exception as exc:  # noqa: BLE001
                self.events.put(("error", "Trinity: %s" % exc))
        threading.Thread(target=work, daemon=True).start()

    # ---- event loop -------------------------------------------------------------------------
    def poll(self):
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == "line":
                    self.app.log.insert("end", value)
                    self.app.log.see("end")
                    if value.startswith("BCJSON "):
                        self.handle(json.loads(value[7:]))
                    elif value.startswith(("minute ", "PASSED", "FAILED")):
                        self.live.set(value.strip())
                elif kind == "adapters":
                    self.show_adapters(value)
                elif kind == "workers":
                    self.show_workers(value)
                elif kind == "error":
                    self.live.set(value)
                elif kind == "done":
                    label, code = value
                    self.proc = None
                    self.app.busy = False
                    self.app.status.set("DX11 %s finished (exit %s)" % (label, code))
                    if code and not self.live.get().startswith(("PASSED", "FAILED")):
                        self.live.set("%s finished with exit code %s (see Diagnostics)" % (label, code))
                    self.record(label, code)
        except queue.Empty:
            pass
        except (ValueError, KeyError) as exc:
            self.live.set("Could not parse output: %s" % exc)
        self.page.after(200, self.poll)

    def handle(self, doc):
        if doc.get("progress") == "case":
            g = doc.get("gflops")
            self.live.set("%s  %s  %s" % (doc.get("shape"), doc.get("kernel"), ("%.1f GFLOP/s" % g) if g else doc.get("status")))
            return
        if doc.get("progress") == "stress":
            self.live.set("Stability minute %s: %.1f GFLOP/s  (telemetry: %s)" % (doc.get("minute"), doc.get("gflops") or 0, doc.get("telemetry")))
            return
        if doc.get("progress"):
            return
        self.last_doc = doc
        results = doc.get("results") or []
        if "f9" in doc:
            results = results + [doc["f9"]]
        for r in results:
            self.rows.append(r)
            gf = r.get("gflops")
            self.table.insert("", "end", values=("%sx%sx%s" % (r["m"], r["n"], r["k"]), r["kernel"], r.get("workload", ""), r["status"],
                                                 "%.2f" % gf if isinstance(gf, (int, float)) else "-",
                                                 "%.3f" % r["gpu_ms_median"] if isinstance(r.get("gpu_ms_median"), (int, float)) else "unavailable",
                                                 "%.3f" % r["end_to_end_ms_median"] if isinstance(r.get("end_to_end_ms_median"), (int, float)) else "-",
                                                 "%.1e" % (r.get("max_rel_err") or 0)))
        mem = doc.get("memory")
        if mem:
            self.memory.set("Memory: peak %.1f MiB in use of %.0f MiB budget; %s reuses, %s device allocations, %s failures%s" % (
                mem["peak_in_use_bytes"] / 2**20, mem["budget_bytes"] / 2**20, mem["reuses"], mem["raw_allocations"], mem["failures"],
                "" if mem.get("os_budget_bytes") else "; OS video-memory budget unavailable"))
        cls = doc.get("validation_class")
        if cls and cls != "physical-hardware":
            self.live.set("Results are %s, not physical hardware evidence." % cls)

    def show_adapters(self, doc):
        for item in self.adapters.get_children():
            self.adapters.delete(item)
        for a in doc.get("adapters", []):
            kind = "software" if a["software"] else "integrated" if a["integrated"] else "discrete"
            self.adapters.insert("", "end", values=(a["backend"], a["index"], a["name"], "%s:%s" % (a["vendor_id"], a["device_id"]),
                                                    a["dedicated_vram_bytes"] >> 20, a["driver_version"], kind))
        notes = "; ".join(doc.get("notes", []))
        ranking = ", ".join(doc.get("auto_ranking", [])) or "no hardware adapter"
        self.caps.set("Automatic choice order: %s.%s Kernel version %s." % (ranking, (" Notes: " + notes + ".") if notes else "", doc.get("kernel_version")))

    def show_workers(self, nodes):
        for item in self.workers.get_children():
            self.workers.delete(item)
        names = []
        for n in nodes:
            names.append(n["node"])
            self.workers.insert("", "end", values=(n["node"], "yes" if n.get("online") else "no", ", ".join(n.get("biocompute_profiles") or []) or "none approved"))
        self.node_box["values"] = names

    def poll_telemetry(self):
        def work():
            rows = nvidia_smi()
            if not rows:
                self.telemetry.set("Telemetry: unavailable (Direct3D 11 exposes no sensors; nvidia-smi not found or unsupported)")
            else:
                self.telemetry.set("Telemetry (nvidia-smi): " + "  |  ".join(
                    "%s: %s °C, core %s MHz, memory %s MHz, load %s %%, VRAM %s/%s MiB" % (
                        r["name"], r["temp_c"], r["core_mhz"], r["mem_mhz"], r["util_pct"], r["mem_used_mib"], r["mem_total_mib"]) for r in rows))
        threading.Thread(target=work, daemon=True).start()
        self.page.after(5000, self.poll_telemetry)

    # ---- history and export -----------------------------------------------------------------
    def record(self, label, code):
        if not self.last_doc:
            return
        HOME.mkdir(parents=True, exist_ok=True)
        ad = self.last_doc.get("adapter")
        entry = {"when": time.strftime("%Y-%m-%d %H:%M"), "label": label, "exit": code,
                 "adapter": ad.get("name") if isinstance(ad, dict) else ad, "class": self.last_doc.get("validation_class"),
                 "best": max((r.get("gflops") or 0 for r in self.rows if r.get("status") == "ok"), default=0), "doc": self.last_doc}
        with open(HISTORY, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        self.last_doc = None
        self.load_history()

    def load_history(self):
        self.history.delete(0, "end")
        try:
            for line in HISTORY.read_text(encoding="utf-8").splitlines()[-50:]:
                h = json.loads(line)
                self.history.insert("end", "%s  %-14s best %.1f GFLOP/s  %s  [%s]" % (h["when"], h["label"], h.get("best") or 0, h.get("adapter"), h.get("class")))
        except (OSError, ValueError):
            pass

    def export_json(self):
        path = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON", "*.json")])
        if path:
            Path(path).write_text(json.dumps(self.rows, indent=2), encoding="utf-8")

    def export_csv(self):
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if not path or not self.rows:
            return
        keys = sorted({k for r in self.rows for k in r})
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(self.rows)
