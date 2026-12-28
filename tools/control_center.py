"""BioCompute Control Center V1 (Apex Tech V3.1 modes). Windows standalone packaging via PyInstaller."""
import json
import os
from pathlib import Path
import queue
import re
import subprocess
import threading
import tempfile
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from dataclasses import asdict
from endurance_report import connect,inventory,pick_sensors,finite_value
from apex_profile_report import build as build_profile
from dx11_panel import DX11Panel
import platform
import time
from biocompute_cli import (Settings,VERSION,APEX,train_command,benchmark_command,
    generate_command,load_yaml,export_corpus,read_ids,write_ids,BPE,exe)

BG="#10151e"; PANEL="#182231"; TEXT="#edf3f9"; MUTED="#9aaec2"; ACCENT="#58cfc0"
HOME=Path(os.environ.get("LOCALAPPDATA",Path.home()))/"BioCompute"
FIELDS={"build":"Build/shader directory","device":"Vulkan adapter index","batch":"Microbatch size","context":"Context",
        "width":"Embedding width","heads":"Attention heads","layers":"Transformer layers","vocab":"Vocabulary",
        "steps":"Total optimizer steps","dropout":"Dropout","lr":"Learning rate","min_lr":"Minimum LR","warmup":"Warmup steps",
        "schedule":"Schedule horizon (0 = fixed LR)","accumulation":"Gradient accumulation","decay":"Weight decay","clip":"Gradient clip",
        "interval":"Periodic checkpoint steps","budget_mib":"Engine allocation limit (MiB, 0 = unlimited)"}
class App:
    def __init__(self,root):
        self.root=root;root.title("BioCompute Control Center • "+VERSION);root.geometry("1180x790");root.minsize(980,700)
        root.configure(bg=BG);style=ttk.Style();style.theme_use("clam")
        style.configure(".",background=BG,foreground=TEXT,fieldbackground=PANEL,font=("Segoe UI",10))
        style.configure("TButton",background=PANEL,foreground=TEXT,padding=8)
        style.map("TButton",background=[("active","#294451")])
        style.configure("TNotebook",background=BG);style.configure("TNotebook.Tab",padding=(16,10))
        style.configure("Heading.TLabel",font=("Segoe UI",23,"bold"),foreground=ACCENT)
        self.events=queue.Queue();self.proc=None;self.busy=False;self.stopfile=None;self.temp=None;self.finished=None
        self.points=[];self.settings=Settings();self.prefs={};self.sensor_busy=False
        HOME.mkdir(parents=True,exist_ok=True)
        try:
            payload=json.loads((HOME/"settings.json").read_text(encoding="utf-8"))
            self.settings=Settings(**payload["engine"]).validate();self.prefs=payload.get("paths",{})
        except (OSError,ValueError,TypeError,KeyError):pass
        self.vars={k:tk.StringVar(value=str(getattr(self.settings,k))) for k in FIELDS}
        self.pool=tk.BooleanVar(value=self.settings.pooled);self.opt=tk.BooleanVar(value=self.settings.optimized)
        self.sensor_id=tk.StringVar(value=self.prefs.get("sensor_id",""));self.sensor_name=tk.StringVar(value=self.prefs.get("sensor_name",""));self.sensor_status=tk.StringVar(value="No sensor adapter selected")
        self.cache=tk.BooleanVar(value=bool(self.settings.cache_file) or not self.prefs.get("cache_disabled",False));self.recompute=tk.BooleanVar(value=self.settings.recompute);self.autotune=tk.BooleanVar(value=self.settings.autotune);self.mixed=tk.BooleanVar(value=self.settings.mixed);self.fast=tk.BooleanVar(value=self.settings.fast_path);self.qkv=tk.BooleanVar(value=self.settings.fused_qkv);self.nativehalf=tk.BooleanVar(value=self.settings.native_half);self.gpuprof=tk.BooleanVar(value=self.settings.profile_gpu);self.rdna4=tk.BooleanVar(value=self.settings.rdna4);self.matrix=tk.BooleanVar(value=self.settings.matrix);self.wave=tk.StringVar(value=str(self.settings.matrix_wave));self.v22=tk.BooleanVar(value=self.settings.v22);self.async_ckpt=tk.BooleanVar(value=self.settings.async_checkpoint);self.deep22=tk.BooleanVar(value=self.settings.deep_v22);self.graph=tk.BooleanVar(value=self.settings.graph_replay);self.kprof=tk.BooleanVar(value=self.settings.profile_kernels);self.dynscale=tk.BooleanVar(value=self.settings.dynamic_scale)
        self.backend=tk.StringVar(value="V3" if self.settings.apex_v3 else "V2.2");self.v31=tk.BooleanVar(value=self.settings.apex_v31);self.f16acc=tk.BooleanVar(value=self.settings.f16_accumulate);self.matrixauto=tk.BooleanVar(value=self.settings.matrix_auto);self.kprofile=tk.StringVar(value=self.settings.kernel_profile);self.mode=tk.StringVar(value=self.prefs.get("mode","Standard"));self.hotspot_limit=tk.StringVar(value=str(self.prefs.get("hotspot_limit_c",0)));self.guard_status=tk.StringVar(value="Thermal stop: off");self.fallback_status=tk.StringVar(value="No fallback reported");self.kernel_rows={};self.wholestep=tk.BooleanVar(value=self.settings.whole_step);self.run_lines=[];self.gemm_rows=[];self.last_training_log=""
        self.paths={k:tk.StringVar(value=self.prefs.get(k,"")) for k in ("train","val","output","resume","initial","tokenizer","prompt","checkpoint")}
        top=ttk.Frame(root,padding=18);top.pack(fill="x")
        ttk.Label(top,text="BIOCOMPUTE",style="Heading.TLabel").pack(side="left")
        ttk.Label(top,text=f"  {VERSION}  /  APEX TECH {APEX}  /  CONTROL CENTER V1",foreground=MUTED).pack(side="left",padx=14)
        self.status=tk.StringVar(value="Idle • RX 5700 XT / RX 9070 XT");ttk.Label(top,textvariable=self.status).pack(side="right")
        nb=ttk.Notebook(root);nb.pack(fill="both",expand=True,padx=18,pady=(0,12))
        pages={name:ttk.Frame(nb,padding=15) for name in ("Overview","Hardware","Training","Apex Tech","Apex V3","Apex V3.1","Backends / DX11","Memory","Benchmark","Generate","Diagnostics","Settings")}
        for name,page in pages.items():nb.add(page,text=name)
        p=pages["Overview"];self.title(p,"Compute overview","Live values come from engine output; physical sensors require an external provider.")
        self.metrics={k:tk.StringVar(value="—") for k in ("device","parameters","step","loss","lr","tokens_per_second","validation_loss","allocated_bytes_including_staging","end_to_end_tokens_per_second","profile_sync_submissions","fused_steps","apex_v3_calls","v31_fp16_calls","vram_process_usage_peak_bytes","barriers_elided","matrix_auto")}
        cards=ttk.Frame(p);cards.pack(fill="x")
        for i,(k,v) in enumerate(self.metrics.items()):
            cell=ttk.Frame(cards,padding=10);cell.grid(row=i//4,column=i%4,sticky="nsew")
            cards.columnconfigure(i%4,weight=1)
            ttk.Label(cell,text=k.replace("_"," ").upper(),foreground=MUTED).pack(anchor="w")
            ttk.Label(cell,textvariable=v,font=("Segoe UI",13,"bold"),wraplength=225).pack(anchor="w")
        self.chart=tk.Canvas(p,bg=PANEL,height=230,highlightthickness=0);self.chart.pack(fill="both",expand=True,pady=12)
        self.chart.bind("<Configure>",lambda _:self.draw())
        p=pages["Hardware"];self.title(p,"Hardware and telemetry","Vulkan inventory and optional LibreHardwareMonitor live sensors. Match the WMI adapter manually to the selected Vulkan device.")
        ttk.Button(p,text="Refresh Vulkan adapter inventory",command=self.inventory).pack(anchor="w",pady=5)
        ttk.Button(p,text="List LibreHardwareMonitor adapters",command=self.sensor_inventory).pack(anchor="w",pady=5)
        for label,var in (("Sensor hardware identifier",self.sensor_id),("Expected GPU name (exact)",self.sensor_name)):
            row=ttk.Frame(p);row.pack(fill="x",pady=5);ttk.Label(row,text=label,width=30).pack(side="left");ttk.Entry(row,textvariable=var).pack(side="left",fill="x",expand=True)
        ttk.Label(p,textvariable=self.sensor_status,wraplength=850).pack(anchor="w",pady=8)
        self.sensor_values={k:tk.StringVar(value="Unavailable") for k in ("edge_c","hotspot_c","core_mhz","memory_mhz","load_pct","power_w")}
        for k,v in self.sensor_values.items():
            row=ttk.Frame(p);row.pack(fill="x",pady=4);ttk.Label(row,text=k,width=22).pack(side="left");ttk.Label(row,textvariable=v).pack(side="left")
        p=pages["Training"];self.title(p,"Native Sinclair training","Select separate tokenized corpora. Stop safely saves a checkpoint at an optimizer step boundary.")
        for key,label in (("train","Training tokens (.u32)"),("val","Validation tokens (.u32)"),("output","New checkpoint (.bin)"),("resume","Resume checkpoint (optional)"),("initial","Imported raw FP32 weights (optional)")):
            self.path_row(p,key,label,save=key=="output")
        box=ttk.Frame(p);box.pack(fill="x",pady=8)
        self.field_grid(box,("batch","steps","lr","min_lr","warmup","schedule","accumulation","interval","dropout","decay","clip"),3)
        bar=ttk.Frame(p);bar.pack(fill="x",pady=6)
        ttk.Button(bar,text="Start / Resume",command=self.train).pack(side="left")
        ttk.Button(bar,text="Stop & checkpoint",command=self.stop).pack(side="left",padx=8)
        ttk.Button(bar,text="Encode corpus…",command=self.encode).pack(side="left",padx=8)
        ttk.Button(bar,text="Load Sinclair YAML…",command=self.yaml).pack(side="left")
        p=pages["Apex Tech"];self.title(p,"Apex Tech V2.2","Choose the actual FP32 native dispatch path. No unimplemented switch is presented as functional.")
        ttk.Checkbutton(p,text="Optimized aligned GEMM (vector / legacy v6 where eligible)",variable=self.opt).pack(anchor="w",pady=12)
        ttk.Label(p,text="Off = scalar direct-transpose reference. Unaligned operations automatically use scalar fallback.",wraplength=820).pack(anchor="w")
        ttk.Checkbutton(p,text="Runtime shape autotune (first-use scalar validation and timing)",variable=self.autotune).pack(anchor="w",pady=8)
        ttk.Checkbutton(p,text="Apex V2.1 fast path (experimental until physical validation)",variable=self.fast).pack(anchor="w",pady=8)
        ttk.Checkbutton(p,text="Experimental packed FP16 inputs / FP32 accumulation (nonfinite fallback)",variable=self.mixed).pack(anchor="w",pady=8)
        ttk.Checkbutton(p,text="Experimental combined QKV projection (requires fast path)",variable=self.qkv).pack(anchor="w",pady=4)
        ttk.Checkbutton(p,text="Experimental native FP16 products (requires mixed precision)",variable=self.nativehalf).pack(anchor="w",pady=4)
        ttk.Checkbutton(p,text="GPU timestamp profiling (not for speed comparisons)",variable=self.gpuprof).pack(anchor="w",pady=4)
        ttk.Label(p,text="Autotune and mixed precision are mutually exclusive. Native FP16 products require device support; split-K training and wavefront overrides remain unavailable.",wraplength=850,foreground=MUTED).pack(anchor="w",pady=20)
        ttk.Checkbutton(p,text="RX 9070 XT profile (requires fast path and matching adapter)",variable=self.rdna4).pack(anchor="w",pady=4)
        ttk.Checkbutton(p,text="Experimental cooperative matrix training (requires RDNA4 and mixed)",variable=self.matrix).pack(anchor="w",pady=4)
        ttk.Combobox(p,textvariable=self.wave,values=("32","64"),state="readonly",width=8).pack(anchor="w")
        ttk.Checkbutton(p,text="V2.2 backward kernels (requires fast path; RDNA4 profile off)",variable=self.v22).pack(anchor="w",pady=4)
        ttk.Checkbutton(p,text="Deep V2.2 attention, gradient fusion and buffer reuse (requires V2.2)",variable=self.deep22).pack(anchor="w",pady=4)
        ttk.Checkbutton(p,text="Reusable FP32 execution graphs (requires deep V2.2; no recompute/profiling; tuning only with Apex V3)",variable=self.graph).pack(anchor="w",pady=4)
        ttk.Checkbutton(p,text="Per-kernel diagnostic timestamps (serialized; no graph/autotune)",variable=self.kprof).pack(anchor="w",pady=4)
        ttk.Checkbutton(p,text="Experimental adaptive loss scaling (V2.2 mixed; separate checkpoint precision state)",variable=self.dynscale).pack(anchor="w",pady=4)
        p=pages["Apex V3"];self.title(p,"Apex Tech V3","Register-blocked V3 GEMMs, tuning together with graph replay, and a whole-step graph with a GPU-side optimizer. Every metric shown comes from runtime output.")
        row=ttk.Frame(p);row.pack(anchor="w",pady=6);ttk.Label(row,text="Training backend",width=22).pack(side="left")
        for label in ("V2.2","V3"):ttk.Radiobutton(row,text="Apex "+label,value=label,variable=self.backend).pack(side="left",padx=8)
        ttk.Checkbutton(p,text="Whole-step graph: forward, backward and AdamW in one submission (V3, accumulation 1)",variable=self.wholestep).pack(anchor="w",pady=4)
        ttk.Checkbutton(p,text="Correctness-gated shape autotuning with persistent winners (works with graph replay on V3)",variable=self.autotune).pack(anchor="w",pady=4)
        bar=ttk.Frame(p);bar.pack(anchor="w",pady=10)
        ttk.Button(bar,text="Apply V3 stock FP32 preset",command=self.v3_preset).pack(side="left")
        ttk.Button(bar,text="Validate V3 kernels",command=self.v3_validate).pack(side="left",padx=8)
        ttk.Button(bar,text="Sinclair GEMM benchmark (V2 vs V3)",command=self.v3_benchmark).pack(side="left")
        ttk.Button(bar,text="Export diagnostic report…",command=self.export_report).pack(side="left",padx=8)
        self.v3_status=tk.StringVar(value="No V3 benchmark yet in this session.");ttk.Label(p,textvariable=self.v3_status,foreground=MUTED,wraplength=950).pack(anchor="w",pady=4)
        self.v3_table=ttk.Treeview(p,columns=("shape","best","gflops","v2","speedup"),show="headings",height=12)
        for col,head,width in (("shape","M x N x K / layout",220),("best","Fastest valid kernel",200),("gflops","GFLOP/s",110),("v2","V2 default GFLOP/s",150),("speedup","Speedup",100)):
            self.v3_table.heading(col,text=head);self.v3_table.column(col,width=width,anchor="w")
        self.v3_table.pack(fill="both",expand=True,pady=6)
        ttk.Label(p,text="Software Vulkan (llvmpipe/Lavapipe) numbers describe the CPU, not the GPU. Only stock-clock physical runs count toward release targets.",foreground=MUTED,wraplength=950).pack(anchor="w")
        p=pages["Apex V3.1"];self.title(p,"Apex Tech V3.1 operating modes","Choose a mode, then Start on the Training page. Every metric here comes from runtime output; nothing is estimated.")
        modes=(("Standard","Stable V2.2 deep path, graph replay, background checkpoints."),
               ("Performance","V3.1 FP32: V3 kernels, barrier elision, whole-step graph, tuning with persistent winners."),
               ("Adaptive","Performance plus a Catalyst hardware kernel profile for this exact GPU and driver."),
               ("Experimental","Packed FP16 (optional FP16 accumulation), dynamic loss scaling, cooperative matrix only if measured faster."))
        for name,text in modes:
            row=ttk.Frame(p);row.pack(fill="x",pady=2);ttk.Radiobutton(row,text=name,value=name,variable=self.mode,command=self.apply_mode).pack(side="left");ttk.Label(row,text=text,foreground=MUTED).pack(side="left",padx=10)
        ttk.Checkbutton(p,text="Experimental: FP16 accumulation (v_pk_fma_f16, about 2x arithmetic on RDNA 1; folded into FP32 every 16 steps)",variable=self.f16acc).pack(anchor="w",pady=2)
        ttk.Checkbutton(p,text="Experimental: cooperative matrix auto (measured at start, kept only if correct and faster)",variable=self.matrixauto).pack(anchor="w",pady=2)
        row=ttk.Frame(p);row.pack(fill="x",pady=4);ttk.Label(row,text="Kernel profile (Adaptive)",width=26).pack(side="left");ttk.Entry(row,textvariable=self.kprofile).pack(side="left",fill="x",expand=True)
        ttk.Button(row,text="Browse",command=lambda:self.kprofile.set(filedialog.askopenfilename(filetypes=[("Kernel profile","*.txt")]) or self.kprofile.get())).pack(side="left",padx=4)
        bar=ttk.Frame(p);bar.pack(anchor="w",pady=6)
        ttk.Button(bar,text="Run Catalyst hardware tuning…",command=self.catalyst_tune).pack(side="left")
        ttk.Button(bar,text="Cooperative-matrix probe",command=self.matrix_probe).pack(side="left",padx=8)
        ttk.Label(p,textvariable=self.fallback_status,wraplength=950).pack(anchor="w",pady=4)
        ttk.Label(p,textvariable=self.guard_status,foreground=MUTED).pack(anchor="w")
        self.kernel_table=ttk.Treeview(p,columns=("shape","flags","precision","kernel","source"),show="headings",height=8)
        for col,head,width in (("shape","Shape (MxNxK)",180),("flags","Layout",70),("precision","Precision",110),("kernel","Selected kernel",220),("source","Chosen by",120)):
            self.kernel_table.heading(col,text=head);self.kernel_table.column(col,width=width,anchor="w")
        self.kernel_table.pack(fill="both",expand=True,pady=4)
        ttk.Label(p,text="Benchmark history (this computer)").pack(anchor="w")
        self.history=tk.Listbox(p,height=5,bg=PANEL,fg=TEXT);self.history.pack(fill="x");self.load_history()
        p=pages["Memory"];self.title(p,"Memory manager","Allocation cap includes staging; it is not a measurement of total system VRAM usage.")
        self.field_grid(p,("budget_mib",),1)
        ttk.Checkbutton(p,text="Background checkpoint writer (one host snapshot, up to 1 GiB)",variable=self.async_ckpt).pack(anchor="w",pady=8)
        ttk.Checkbutton(p,text="Enable device-local pooled allocation",variable=self.pool).pack(anchor="w",pady=12)
        ttk.Checkbutton(p,text="Persist Vulkan pipeline compilation cache",variable=self.cache).pack(anchor="w",pady=8)
        ttk.Checkbutton(p,text="Activation checkpointing (recompute layer activations)",variable=self.recompute).pack(anchor="w",pady=12)
        ttk.Label(p,textvariable=self.metrics["allocated_bytes_including_staging"]).pack(anchor="w")
        p=pages["Benchmark"];self.title(p,"Apex benchmark","Runs verified GEMM benchmarks. Native FP16 is a benchmark mode, not native training precision.")
        self.prec=tk.StringVar(value="fp32");self.shape=tk.StringVar(value="128 640 640");self.choice=tk.StringVar(value="auto");self.bbatch=tk.StringVar(value="1")
        for label,var in (("Precision",self.prec),("M N K",self.shape),("Candidate (auto/baseline/0..35)",self.choice),("Dispatch batch",self.bbatch)):
            row=ttk.Frame(p);row.pack(fill="x",pady=5);ttk.Label(row,text=label,width=34).pack(side="left")
            if var is self.prec:ttk.Combobox(row,textvariable=var,values=("fp32","packed","native"),state="readonly").pack(side="left")
            else:ttk.Entry(row,textvariable=var).pack(side="left")
        ttk.Button(p,text="Run benchmark",command=self.benchmark).pack(anchor="w",pady=10)
        ttk.Button(p,text="Run small native smoke test",command=self.smoke).pack(anchor="w")
        p=pages["Generate"];self.title(p,"Native text generation","Greedy token generation from a native checkpoint and the matching BPE tokenizer.")
        self.path_row(p,"checkpoint","Native checkpoint");self.path_row(p,"tokenizer","Saved tokenizer.json")
        ttk.Label(p,text="Prompt").pack(anchor="w");ttk.Entry(p,textvariable=self.paths["prompt"]).pack(fill="x",pady=5)
        self.count=tk.StringVar(value="16");ttk.Entry(p,textvariable=self.count,width=8).pack(anchor="w")
        ttk.Button(p,text="Generate",command=self.generate).pack(anchor="w",pady=8)
        self.generated=tk.Text(p,height=7,bg=PANEL,fg=TEXT,insertbackground=TEXT,wrap="word");self.generated.pack(fill="both",expand=True)
        p=pages["Diagnostics"];self.title(p,"Diagnostics","Real process output, validation results and benchmark records.")
        self.log=tk.Text(p,bg=PANEL,fg=TEXT,insertbackground=TEXT,wrap="none",height=17,font=("Consolas",10));self.log.pack(fill="both",expand=True)
        ttk.Button(p,text="Save logs…",command=self.save_log).pack(anchor="w",pady=5)
        p=pages["Settings"];self.title(p,"Runtime settings","Saved locally; changes apply to the next launched workload.")
        row=ttk.Frame(p);row.pack(fill="x",pady=4);ttk.Label(row,text="Thermal stop: hotspot limit °C (0 = off; needs a matched sensor)",width=60).pack(side="left");ttk.Entry(row,textvariable=self.hotspot_limit,width=8).pack(side="left")
        self.field_grid(p,("build","device","context","width","heads","layers","vocab"),2)
        ttk.Button(p,text="Choose build directory…",command=self.choose_build).pack(anchor="w",pady=5)
        ttk.Button(p,text="Save settings",command=self.save).pack(anchor="w",pady=5)
        ttk.Label(p,text="RX 9070 XT work is frozen. Physical sensors require an explicitly matched LibreHardwareMonitor provider. Driver heap budgets are available via Hardware inventory.",foreground=MUTED,wraplength=850).pack(anchor="w",pady=12)
        self.dx11=DX11Panel(pages["Backends / DX11"],self)
        root.protocol("WM_DELETE_WINDOW",self.close);root.after(100,self.poll);root.after(2000,self.telemetry)
    def title(self,p,title,description):
        ttk.Label(p,text=title,style="Heading.TLabel").pack(anchor="w",pady=(0,5));ttk.Label(p,text=description,foreground=MUTED,wraplength=950).pack(anchor="w",pady=(0,13))
    def field_grid(self,p,keys,cols):
        box=ttk.Frame(p);box.pack(fill="x")
        for i,k in enumerate(keys):
            cell=ttk.Frame(box,padding=(4,5));cell.grid(row=i//cols,column=i%cols,sticky="ew");box.columnconfigure(i%cols,weight=1)
            ttk.Label(cell,text=FIELDS[k]).pack(anchor="w");ttk.Entry(cell,textvariable=self.vars[k]).pack(fill="x")
    def path_row(self,p,key,label,save=False):
        row=ttk.Frame(p);row.pack(fill="x",pady=3);ttk.Label(row,text=label,width=34).pack(side="left")
        ttk.Entry(row,textvariable=self.paths[key]).pack(side="left",fill="x",expand=True)
        def browse():
            path=(filedialog.asksaveasfilename if save else filedialog.askopenfilename)()
            if path:self.paths[key].set(path)
        ttk.Button(row,text="Browse",command=browse).pack(side="left",padx=5)
    def cfg(self):
        defaults=Settings();vals={}
        for k,v in self.vars.items():vals[k]=type(getattr(defaults,k))(v.get())
        return Settings(**vals,pooled=self.pool.get(),optimized=self.opt.get(),recompute=self.recompute.get(),autotune=self.autotune.get(),mixed=self.mixed.get(),fast_path=self.fast.get(),fused_qkv=self.qkv.get(),native_half=self.nativehalf.get(),profile_gpu=self.gpuprof.get(),rdna4=self.rdna4.get(),matrix=self.matrix.get(),matrix_wave=int(self.wave.get()),v22=self.v22.get(),async_checkpoint=self.async_ckpt.get(),deep_v22=self.deep22.get(),graph_replay=self.graph.get(),profile_kernels=self.kprof.get(),dynamic_scale=self.dynscale.get(),apex_v3=self.backend.get()=="V3"and not self.v31.get(),whole_step=self.wholestep.get(),apex_v31=self.v31.get(),f16_accumulate=self.f16acc.get(),matrix_auto=self.matrixauto.get(),kernel_profile=self.kprofile.get().strip(),cache_file=str(HOME/f"pipeline-{vals['device']}.bin") if self.cache.get() else "").validate()
    def save(self):
        try:
            self.dx11.save_prefs()
            payload={"engine":asdict(self.cfg()),"paths":{**{k:v.get() for k,v in self.paths.items()},**{k:v for k,v in self.prefs.items() if k.startswith(("dx11_","trinity_"))},"sensor_id":self.sensor_id.get(),"sensor_name":self.sensor_name.get(),"cache_disabled":not self.cache.get(),"mode":self.mode.get(),"hotspot_limit_c":float(self.hotspot_limit.get() or 0)}}
            tmp=HOME/"settings.tmp";tmp.write_text(json.dumps(payload,indent=2),encoding="utf-8");tmp.replace(HOME/"settings.json");self.status.set("Settings saved")
        except Exception as exc:messagebox.showerror("Settings",str(exc))
    def choose_build(self):
        p=filedialog.askdirectory()
        if p:self.vars["build"].set(p)
    def yaml(self):
        p=filedialog.askopenfilename(filetypes=[("YAML","*.yaml *.yml"),("All files","*")])
        if not p:return
        try:
            s=load_yaml(p,self.cfg())
            for k in FIELDS:self.vars[k].set(str(getattr(s,k)))
        except Exception as exc:messagebox.showerror("YAML",str(exc))
    def encode(self):
        if self.busy:return
        tok=self.paths["tokenizer"].get() or filedialog.askopenfilename(title="Saved tokenizer JSON")
        if not tok:return
        source=filedialog.askopenfilename(title="Corpus text")
        if not source:return
        output=filedialog.asksaveasfilename(defaultextension=".u32")
        if not output:return
        self.busy=True;self.status.set("Encoding corpus…")
        def job():
            try:self.events.put(("log",f"Encoded {export_corpus(tok,source,output)} tokens → {output}\n"));self.events.put(("done",0))
            except Exception as exc:self.events.put(("log",str(exc)+"\n"));self.events.put(("done",1))
        threading.Thread(target=job,daemon=True).start()
    def launch(self,make,label,callback=None,stoppable=False):
        if self.busy:messagebox.showinfo("Busy","A workload is already running.");return
        self.temp=tempfile.TemporaryDirectory(prefix="biocompute-ui-");base=Path(self.temp.name)
        try:cmd=make(base)
        except Exception as exc:self.temp.cleanup();self.temp=None;messagebox.showerror(label,str(exc));return
        self.busy=True;self.finished=callback;self.stopfile=base/"stop" if stoppable else None;self.run_lines=[];self.run_label=label
        if label=="Native training":
            for item in self.kernel_table.get_children():self.kernel_table.delete(item)
            self.kernel_rows={};self.fallback_status.set("No fallback reported")
        self.status.set(label+" running");self.points=[];self.draw()
        self.log.insert("end","\n"+subprocess.list2cmdline(cmd)+"\n")
        def job():
            try:
                kw={"creationflags":getattr(subprocess,"CREATE_NO_WINDOW",0)} if os.name=="nt" else {}
                self.proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding="utf-8",errors="replace",bufsize=1,**kw)
                for line in self.proc.stdout:self.events.put(("log",line))
                self.events.put(("done",self.proc.wait()))
            except Exception as exc:self.events.put(("log",str(exc)+"\n"));self.events.put(("done",1))
        threading.Thread(target=job,daemon=True).start()
    def apply_mode(self):
        """Four operating modes. Standard is the V2.2 fallback; the others build on it."""
        mode=self.mode.get();common=((self.fast,True),(self.v22,True),(self.deep22,True),(self.async_ckpt,True),(self.rdna4,False),(self.matrix,False),(self.recompute,False),(self.kprof,False),(self.gpuprof,False),(self.qkv,False),(self.nativehalf,False))
        for var,value in common:var.set(value)
        self.backend.set("V2.2");self.vars["accumulation"].set("1")
        if mode=="Standard":
            for var,value in ((self.graph,True),(self.v31,False),(self.wholestep,False),(self.autotune,False),(self.mixed,False),(self.dynscale,False),(self.f16acc,False),(self.matrixauto,False)):var.set(value)
            self.kprofile.set("")
        elif mode in("Performance","Adaptive"):
            for var,value in ((self.graph,True),(self.v31,True),(self.wholestep,True),(self.autotune,True),(self.mixed,False),(self.dynscale,False),(self.f16acc,False),(self.matrixauto,False)):var.set(value)
            if mode=="Performance":self.kprofile.set("")
            elif not self.kprofile.get():messagebox.showinfo("Adaptive mode","Choose a kernel profile, or run Catalyst hardware tuning to create one.")
        else:
            for var,value in ((self.graph,False),(self.v31,True),(self.wholestep,False),(self.autotune,False),(self.mixed,True),(self.dynscale,True)):var.set(value)
            self.kprofile.set("")
        try:self.cfg();self.status.set(mode+" mode applied (save settings to keep it)")
        except ValueError as exc:messagebox.showerror("Mode",str(exc))
    def catalyst_tune(self):
        out=filedialog.askdirectory(title="Empty folder for the tuning results")
        if not out:return
        tools=Path(__file__).resolve().parent
        def make(b):
            s=self.cfg();return [os.environ.get("BIOCOMPUTE_PYTHON","python"),str(tools/"catalyst_adapter.py"),"sweep","--build",str(Path(s.build).resolve()),"--device",str(s.device),"--out",str(Path(out)/"sweep"),"--precisions","fp32,fp16","--subgroups","0,32,64"]
        def done():
            r=subprocess.run([os.environ.get("BIOCOMPUTE_PYTHON","python"),str(tools/"catalyst_adapter.py"),"export-profile","--winners",str(Path(out)/"sweep"/"winners.json"),"--out",str(Path(out)/"profile")],capture_output=True,text=True)
            prof=Path(out)/"profile"/"kernel-profile.txt"
            if prof.is_file():self.kprofile.set(str(prof));self.status.set("Kernel profile ready; select Adaptive mode")
            else:messagebox.showerror("Catalyst",r.stdout+r.stderr)
        self.launch(make,"Catalyst hardware tuning",done)
    def matrix_probe(self):
        def done():
            verdict=next((l.split("=",1)[1].strip() for l in self.run_lines if l.startswith("matrix_verdict=")),"unknown")
            self.fallback_status.set("Cooperative matrix verdict: "+verdict+" (details in Diagnostics)")
        self.launch(lambda b:[exe(self.cfg(),"biocompute_apex_v3_gemm"),"matrix",str(Path(self.cfg().build).resolve()),str(self.cfg().device),"5","--sinclair"],"Cooperative-matrix probe",done)
    def load_history(self):
        self.history.delete(0,"end")
        try:
            for line in (HOME/"benchmark-history.jsonl").read_text(encoding="utf-8").splitlines()[-50:]:
                h=json.loads(line);pk=h.get("peak_gflops",{})
                self.history.insert("end",f"{h.get('when','?')}  FP32 {pk.get('fp32') or 0:.0f}  FP16/32 {pk.get('fp16_acc32') or 0:.0f}  FP16/16 {pk.get('fp16_acc16') or 0:.0f} GFLOP/s  {h.get('device','')}")
        except (OSError,ValueError):pass
    def v3_preset(self):
        # Stock FP32 candidate matching compare_v095.py --v3-experiment full.
        for var,value in ((self.fast,True),(self.v22,True),(self.deep22,True),(self.graph,True),(self.async_ckpt,True),(self.wholestep,True),
                          (self.mixed,False),(self.nativehalf,False),(self.rdna4,False),(self.matrix,False),(self.recompute,False),
                          (self.kprof,False),(self.gpuprof,False),(self.dynscale,False),(self.qkv,False)):var.set(value)
        self.backend.set("V3");self.vars["accumulation"].set("1");self.status.set("Apex V3 stock FP32 preset applied (not saved)")
    def v3_validate(self):
        self.launch(lambda b:[exe(self.cfg(),"biocompute_apex_v3_gemm"),"test",str(Path(self.cfg().build).resolve()),str(self.cfg().device)],"V3 kernel validation")
    def v3_benchmark(self):
        def done():
            self.gemm_rows=[json.loads(l) for l in self.run_lines if l.startswith("{")]
            report=build_profile("",self.gemm_rows)["workloads"]["gemm_benchmark"]
            report.setdefault("shapes",[]);report.setdefault("invalid_kernels",[])
            for item in self.v3_table.get_children():self.v3_table.delete(item)
            for r in report["shapes"]:
                best=max((r[f] for f in ("fp32","fp16_acc32","fp16_acc16") if f in r),key=lambda x:x["gflops"],default=None)
                if best:self.v3_table.insert("","end",values=(f"{r['m']} x {r['n']} x {r['k']} / {r['flags']}",best["kernel"],f"{best['gflops']:.1f}",f"{r['fp32']['gflops']:.1f} (FP32)" if "fp32" in r else "—",f"{r['fp32_best_vs_v2_default']:.2f}x" if r.get("fp32_best_vs_v2_default") else "—"))
            self.v3_status.set(f"{len(report['shapes'])} shapes measured; invalid kernels: {', '.join(report['invalid_kernels']) or 'none'}. Timing: GPU timestamps where available.")
            try:
                with open(HOME/"benchmark-history.jsonl","a",encoding="utf-8") as h:h.write(json.dumps({"when":time.strftime("%Y-%m-%d %H:%M"),"device":self.metrics["device"].get(),"peak_gflops":report.get("peak_gflops",{}),"shapes":len(report["shapes"])})+"\n")
                self.load_history()
            except OSError:pass
        self.launch(lambda b:[exe(self.cfg(),"biocompute_apex_v3_gemm"),"bench",str(Path(self.cfg().build).resolve()),str(self.cfg().device),"5","--sinclair"],"Sinclair GEMM benchmark",done)
    def export_report(self):
        path=filedialog.asksaveasfilename(defaultextension=".json",filetypes=[("JSON","*.json")])
        if not path:return
        try:
            report=build_profile(self.last_training_log,self.gemm_rows,None,"",Path(self.cfg().build).resolve())
            report["exported_by"]="BioCompute Control Center "+VERSION+" / Apex "+APEX
            report["exported_at_unix"]=time.time();report["host"]={"platform":platform.platform(),"python":platform.python_version()}
            report["settings"]=asdict(self.cfg())
            report["sensors"]={k:v.get() for k,v in self.sensor_values.items()}
            report["note"]="Measured runtime output only; unavailable values are null. Software Vulkan results are not GPU measurements."
            Path(path).write_text(json.dumps(report,indent=2),encoding="utf-8");self.status.set("Diagnostic report saved")
        except Exception as exc:messagebox.showerror("Diagnostic report",str(exc))
    def train(self):
        self.launch(lambda b:train_command(self.cfg(),*(self.paths[k].get() for k in ("train","val","output")),b/"options.txt",self.paths["resume"].get(),self.paths["initial"].get(),b/"stop"),"Native training",stoppable=True)
    def stop(self):
        if self.busy and self.stopfile:self.stopfile.touch();self.status.set("Stop requested • checkpoint at next step")
        else:messagebox.showinfo("Stop","Safe stop is available only during native corpus training.")
    def benchmark(self):
        self.launch(lambda b:benchmark_command(self.cfg(),self.prec.get(),tuple(map(int,self.shape.get().split())),self.choice.get(),5,int(self.bbatch.get())),"Benchmark")
    def inventory(self):
        self.launch(lambda b:[exe(self.cfg(),"biocompute_info")],"Vulkan inventory")
    def sensor_inventory(self):
        if self.sensor_busy:return
        self.sensor_busy=True
        def work():
            try:
                import pythoncom
                pythoncom.CoInitialize()
                try:self.events.put(("log",json.dumps(inventory(connect()),indent=2)+"\n"))
                finally:pythoncom.CoUninitialize()
                self.events.put(("sensor_done",("Adapter inventory in Diagnostics",{})))
            except Exception as exc:self.events.put(("sensor_done",("Sensor unavailable: "+str(exc),{})))
        threading.Thread(target=work,daemon=True).start()
    def telemetry(self):
        self.root.after(2000,self.telemetry)
        ident=self.sensor_id.get().strip();name=self.sensor_name.get().strip()
        if not ident or not name:
            self.sensor_status.set("No sensor adapter selected")
            for v in self.sensor_values.values():v.set("Unavailable")
            return
        if self.sensor_busy:return
        self.sensor_busy=True
        def work():
            try:
                import pythoncom
                pythoncom.CoInitialize()
                try:
                    wmi=connect()
                    matches=[x for x in inventory(wmi) if x["id"]==ident and x["name"].casefold()==name.casefold()]
                    if len(matches)!=1:raise ValueError("Sensor adapter identifier/name mismatch")
                    rows=[{"id":str(x.Identifier),"name":str(x.Name),"type":str(x.SensorType),"value":finite_value(x.Value)} for x in wmi.ExecQuery("SELECT * FROM Sensor") if str(x.Parent)==ident]
                    data=pick_sensors(rows)
                    self.events.put(("sensor_done",(name+" • live provider readings",data)))
                finally:pythoncom.CoUninitialize()
            except Exception as exc:self.events.put(("sensor_done",("Sensor unavailable: "+str(exc),{})))
        threading.Thread(target=work,daemon=True).start()
    def smoke(self):
        def make(b):
            s=self.cfg();return [exe(s,"biocompute_apex_v2"),"2","4","8","2","2","16","3",str(Path(s.build).resolve()),str(s.device),"0",".001"]
        self.launch(make,"Native smoke")
    def generate(self):
        holder={}
        def make(b):
            s=self.cfg();tok=BPE(self.paths["tokenizer"].get());holder["tok"]=tok
            if len(tok.vocab)!=s.vocab:raise ValueError("Tokenizer vocabulary mismatch")
            write_ids(b/"prompt.u32",tok.encode(self.paths["prompt"].get()));holder["output"]=b/"out.u32"
            return generate_command(s,self.paths["checkpoint"].get(),b/"prompt.u32",b/"out.u32",int(self.count.get()),b/"options.txt")
        def done():
            self.generated.delete("1.0","end");self.generated.insert("end",holder["tok"].decode(read_ids(holder["output"])))
        self.launch(make,"Native generation",done)
    def save_log(self):
        p=filedialog.asksaveasfilename(defaultextension=".log")
        if p:Path(p).write_text(self.log.get("1.0","end"),encoding="utf-8")
    def draw(self):
        c=self.chart;c.delete("all");w=max(1,c.winfo_width());h=max(1,c.winfo_height())
        c.create_text(16,12,text="TRAINING LOSS  /  reported optimizer steps",fill=MUTED,anchor="nw")
        if not self.points:return
        points=self.points[-200:];lo=min(points);hi=max(points);span=max(hi-lo,1e-6)
        xy=[(20+i*(w-40)/max(1,len(points)-1),h-24-(x-lo)/span*max(1,h-65)) for i,x in enumerate(points)]
        if len(xy)>1:c.create_line(*[v for p in xy for v in p],fill=ACCENT,width=2)
        c.create_text(w-12,12,text=f"{points[-1]:.4f}",anchor="ne",fill=TEXT)
    def poll(self):
        try:
            while True:
                kind,value=self.events.get_nowait()
                if kind=="log":
                    self.log.insert("end",value);self.log.see("end");self.run_lines.append(value)
                    m=re.match(r"runtime_kernel=(\S+) flags=(\d+) precision=(\S+) kernel=(\S+) source=(\S+)",value)
                    if m and (m.group(1),m.group(2),m.group(3)) not in self.kernel_rows:
                        self.kernel_rows[(m.group(1),m.group(2),m.group(3))]=self.kernel_table.insert("","end",values=m.groups())
                    for marker,text in (("precision_fallback=fp32","Precision fell back to FP32 after a nonfinite step"),("matrix_auto=disabled","Cooperative matrix disabled at startup"),("kernel_profile_rejected=","A kernel profile entry was rejected; the built-in kernel is used"),("loss_scale_retry=","Loss scale reduced after an overflow; step retried")):
                        if marker in value:self.fallback_status.set(text+": "+value.strip()[:200])
                    if value.startswith("device="):self.metrics["device"].set(value.split(" vendor=")[0][7:])
                    for k,v in re.findall(r"(\w+)=([^\s]+)",value):
                        if k in self.metrics and k!="device":self.metrics[k].set(v)
                        if k=="loss":
                            try:self.points.append(float(v));self.draw()
                            except ValueError:pass
                elif kind=="sensor_done":
                    self.sensor_busy=False;label,data=value;self.sensor_status.set(label)
                    # Apex Guard thermal stop: only with an operator-set limit and a real matched reading.
                    try:limit=float(self.hotspot_limit.get() or 0)
                    except ValueError:limit=0
                    hot=data.get("hotspot_c",{}).get("value") if data else None
                    if limit<=0:self.guard_status.set("Thermal stop: off")
                    elif hot is None:self.guard_status.set("Thermal stop: limit set but no hotspot reading (telemetry unavailable)")
                    else:
                        self.guard_status.set(f"Thermal stop: hotspot {hot:.1f} C, limit {limit:.0f} C")
                        if hot>=limit and self.busy and self.stopfile and not self.stopfile.exists():
                            self.stopfile.touch();self.status.set(f"Thermal limit reached ({hot:.1f} C): stopping at the next step boundary");self.log.insert("end",f"apex_guard_thermal_stop=1 hotspot_c={hot:.1f} limit_c={limit:.0f}\n")
                    for k,var in self.sensor_values.items():
                        row=data.get(k,{});v=row.get("value");var.set(f"{v:.2f} ({row.get('name','')})" if v is not None else "Unavailable")
                else:
                    self.status.set("Completed" if value==0 else f"Failed / skipped (exit {value})")
                    if getattr(self,"run_label","")=="Native training":self.last_training_log="".join(self.run_lines)
                    if value==0 and self.finished:
                        try:self.finished()
                        except Exception as exc:messagebox.showerror("Output",str(exc))
                    if self.temp:self.temp.cleanup()
                    self.temp=self.proc=self.stopfile=self.finished=None;self.busy=False
        except queue.Empty:pass
        self.root.after(100,self.poll)
    def close(self):
        if self.busy:messagebox.showinfo("Workload running","Stop safely or allow the workload to complete before closing.");return
        self.root.destroy()
if __name__=="__main__":
    root=tk.Tk();App(root);root.mainloop()
