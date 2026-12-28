"""BioCompute Control Center V1. Windows standalone packaging via PyInstaller."""
import json
import sys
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
        self.root=root;root.title("BioCompute Control Center V1 • Supernova RC");root.geometry("1180x790");root.minsize(980,700)
        root.configure(bg=BG);style=ttk.Style();style.theme_use("clam")
        style.configure(".",background=BG,foreground=TEXT,fieldbackground=PANEL,font=("Segoe UI",10))
        style.configure("TButton",background=PANEL,foreground=TEXT,padding=8)
        style.map("TButton",background=[("active","#294451")])
        style.configure("TNotebook",background=BG);style.configure("TNotebook.Tab",padding=(16,10))
        style.configure("Heading.TLabel",font=("Segoe UI",23,"bold"),foreground=ACCENT)
        self.events=queue.Queue();self.proc=None;self.busy=False;self.stopfile=None;self.temp=None;self.finished=None
        self.points=[];self.settings=Settings();self.prefs={}
        HOME.mkdir(parents=True,exist_ok=True)
        try:
            prefs=HOME/"classic.json"
            if not prefs.exists():prefs=HOME/"settings.json"
            payload=json.loads(prefs.read_text(encoding="utf-8"))
            self.settings=Settings(**payload["engine"]).validate();self.prefs=payload.get("paths",{})
        except (OSError,ValueError,TypeError,KeyError):pass
        folder=Path(sys.executable).parent
        if getattr(sys,"frozen",False) and self.settings.build=="build" and (folder/"biocompute_apex_v2.exe").is_file():
            self.settings.build=str(folder)
        source=Path(__file__).resolve().parents[1]/"build43"
        if not getattr(sys,"frozen",False) and self.settings.build=="build" and (source/"Release"/"biocompute_apex_v2.exe").exists():
            self.settings.build=str(source)
        self.modes=("Classic FP32","Supernova FP32","Supernova mixed","Supernova packed")
        mode=self.prefs.get("mode",self.modes[1])
        self.mode=tk.StringVar(value=mode if mode in self.modes else self.modes[1])
        self.offload=tk.BooleanVar(value=self.prefs.get("offload",False))
        self.replay=tk.BooleanVar(value=self.prefs.get("attention_replay",False))
        self.padded=tk.BooleanVar(value=self.prefs.get("padded",False))
        self.threads=tk.StringVar(value=str(self.prefs.get("threads",4)))
        self.vars={k:tk.StringVar(value=str(getattr(self.settings,k))) for k in FIELDS}
        self.pool=tk.BooleanVar(value=self.settings.pooled);self.opt=tk.BooleanVar(value=self.settings.optimized)
        self.paths={k:tk.StringVar(value=self.prefs.get(k,"")) for k in ("train","val","output","resume","initial","tokenizer","prompt","checkpoint")}
        top=ttk.Frame(root,padding=18);top.pack(fill="x")
        ttk.Label(top,text="BIOCOMPUTE",style="Heading.TLabel").pack(side="left")
        ttk.Label(top,text=f"  APEX 4.3  /  SUPERNOVA RC  /  CONTROL CENTER V1",foreground=MUTED).pack(side="left",padx=14)
        self.status=tk.StringVar(value="Idle • RX 5700 XT research target");ttk.Label(top,textvariable=self.status).pack(side="right")
        nb=ttk.Notebook(root);nb.pack(fill="both",expand=True,padx=18,pady=(0,12))
        pages={name:ttk.Frame(nb,padding=15) for name in ("Overview","Training","Apex Tech","Memory","Benchmark","Generate","Diagnostics","Settings")}
        for name,page in pages.items():nb.add(page,text=name)
        p=pages["Overview"];self.title(p,"Compute overview","Live values come from engine output; physical sensors require an external provider.")
        self.metrics={k:tk.StringVar(value="—") for k in ("device","parameters","step","loss","lr","tokens_per_second","validation_loss","allocated_bytes_including_staging")}
        cards=ttk.Frame(p);cards.pack(fill="x")
        for i,(k,v) in enumerate(self.metrics.items()):
            cell=ttk.Frame(cards,padding=10);cell.grid(row=i//4,column=i%4,sticky="nsew")
            cards.columnconfigure(i%4,weight=1)
            ttk.Label(cell,text=k.replace("_"," ").upper(),foreground=MUTED).pack(anchor="w")
            ttk.Label(cell,textvariable=v,font=("Segoe UI",13,"bold"),wraplength=225).pack(anchor="w")
        self.chart=tk.Canvas(p,bg=PANEL,height=230,highlightthickness=0);self.chart.pack(fill="both",expand=True,pady=12)
        self.chart.bind("<Configure>",lambda _:self.draw())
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
        p=pages["Apex Tech"];self.title(p,"Apex 4.3 • Supernova","Select a training mode, then use Start / Resume on the Training tab.")
        ttk.Combobox(p,textvariable=self.mode,values=self.modes,state="readonly",width=32).pack(anchor="w",pady=8)
        ttk.Checkbutton(p,text="Optimized aligned GEMM",variable=self.opt).pack(anchor="w",pady=6)
        ttk.Checkbutton(p,text="V6 padded shared memory experiment (mixed or packed)",variable=self.padded).pack(anchor="w",pady=6)
        ttk.Checkbutton(p,text="Zero CPU AdamW • keep optimizer moments in system RAM",variable=self.offload).pack(anchor="w",pady=6)
        ttk.Checkbutton(p,text="Recompute attention probabilities during backward",variable=self.replay).pack(anchor="w",pady=6)
        row=ttk.Frame(p);row.pack(anchor="w",pady=6)
        ttk.Label(row,text="CPU threads").pack(side="left")
        ttk.Spinbox(row,from_=1,to=64,width=5,textvariable=self.threads).pack(side="left",padx=12)
        ttk.Label(p,text="CPU offload uses synchronous checkpoints and transfers weights and gradients every step. Benchmark it before long runs.",wraplength=780,foreground=MUTED).pack(anchor="w",pady=12)
        ttk.Button(p,text="Run Zero CPU self-test",command=lambda:self.launch(lambda b:[exe(self.cfg(),"zero_test")],"Zero")).pack(anchor="w")
        p=pages["Memory"];self.title(p,"Memory manager","Allocation cap includes staging; it is not a measurement of total system VRAM usage.")
        self.field_grid(p,("budget_mib",),1)
        ttk.Checkbutton(p,text="Enable device-local pooled allocation",variable=self.pool).pack(anchor="w",pady=12)
        ttk.Label(p,textvariable=self.metrics["allocated_bytes_including_staging"]).pack(anchor="w")
        p=pages["Benchmark"];self.title(p,"Apex benchmark","Runs verified GEMM benchmarks. Training precision is configured on the Apex Tech tab.")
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
        self.field_grid(p,("build","device","context","width","heads","layers","vocab"),2)
        ttk.Button(p,text="Choose build directory…",command=self.choose_build).pack(anchor="w",pady=5)
        ttk.Button(p,text="Save settings",command=self.save).pack(anchor="w",pady=5)
        ttk.Label(p,text="RX 9070 XT work is frozen. Temperature, power, clocks and total VRAM: unavailable without a matched telemetry provider.",foreground=MUTED,wraplength=850).pack(anchor="w",pady=12)
        root.protocol("WM_DELETE_WINDOW",self.close);root.after(100,self.poll)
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
        return Settings(**vals,pooled=self.pool.get(),optimized=self.opt.get()).validate()
    def save(self):
        try:
            payload={"engine":asdict(self.cfg()),"paths":{k:v.get() for k,v in self.paths.items()}}
            payload["paths"].update(attention_replay=self.replay.get(),mode=self.mode.get(),offload=self.offload.get(),padded=self.padded.get(),threads=self.threads.get())
            tmp=HOME/"classic.tmp";tmp.write_text(json.dumps(payload,indent=2),encoding="utf-8");tmp.replace(HOME/"classic.json");self.status.set("Settings saved")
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
        self.busy=True;self.finished=callback;self.stopfile=base/"stop" if stoppable else None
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
    def training_command(self,b):
        path=b/"options.txt"
        cmd=train_command(self.cfg(),*(self.paths[k].get() for k in ("train","val","output")),path,self.paths["resume"].get(),self.paths["initial"].get(),b/"stop")
        mode=self.modes.index(self.mode.get())
        if self.padded.get() and mode<2:raise ValueError("V6 requires Supernova mixed or packed precision")
        if (self.offload.get() or self.replay.get()) and not mode:raise ValueError("Offload and attention replay require Supernova")
        if mode:
            threads=int(self.threads.get())
            if not 1<=threads<=64:raise ValueError("Choose 1 to 64 threads")
            with path.open("a",encoding="utf8") as f:
                print("apex_v43="+str(mode),"zero_adam="+str(int(self.offload.get())),
                      "zero_threads="+str(threads),"gemm_v6="+str(int(self.padded.get())),"attention_replay="+str(int(self.replay.get())),sep="\n",file=f)
        return cmd
    def train(self):
        self.launch(self.training_command,"Native training",stoppable=True)
    def stop(self):
        if self.busy and self.stopfile:self.stopfile.touch();self.status.set("Stop requested • checkpoint at next step")
        else:messagebox.showinfo("Stop","Safe stop is available only during native corpus training.")
    def benchmark(self):
        self.launch(lambda b:benchmark_command(self.cfg(),self.prec.get(),tuple(map(int,self.shape.get().split())),self.choice.get(),5,int(self.bbatch.get())),"Benchmark")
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
                    self.log.insert("end",value);self.log.see("end")
                    if value.startswith("device="):self.metrics["device"].set(value.split(" vendor=")[0][7:])
                    for k,v in re.findall(r"(\w+)=([^\s]+)",value):
                        if k in self.metrics and k!="device":self.metrics[k].set(v)
                        if k=="loss":
                            try:self.points.append(float(v));self.draw()
                            except ValueError:pass
                else:
                    self.status.set("Completed" if value==0 else f"Failed / skipped (exit {value})")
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
