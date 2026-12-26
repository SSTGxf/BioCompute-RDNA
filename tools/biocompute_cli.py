"""BioCompute v0.9.7.1 CLI / Control Center process API. No torch in native execution."""
import argparse
import array
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, asdict

VERSION = "0.9.7.1"
APEX = "V3.1"

@dataclass
class Settings:
    build: str = "build"
    device: int = 0
    batch: int = 1
    context: int = 128
    width: int = 640
    heads: int = 10
    layers: int = 10
    vocab: int = 8000
    steps: int = 100
    dropout: float = .1
    lr: float = .0003
    min_lr: float = .00003
    warmup: int = 10
    schedule: int = 100
    accumulation: int = 1
    decay: float = .01
    clip: float = 1.
    interval: int = 25
    budget_mib: int = 6144
    pooled: bool = True
    optimized: bool = True
    recompute: bool = False
    autotune: bool = False
    mixed: bool = False
    fast_path: bool = False
    profile_gpu: bool = False
    fused_qkv: bool = False
    native_half: bool = False
    rdna4: bool = False
    matrix: bool = False
    matrix_wave: int = 32
    v22: bool = False
    async_checkpoint: bool = False
    deep_v22: bool = False
    graph_replay: bool = False
    profile_kernels: bool = False
    dynamic_scale: bool = False
    apex_v3: bool = False
    whole_step: bool = False
    apex_v31: bool = False
    f16_accumulate: bool = False
    matrix_auto: bool = False
    kernel_profile: str = ""
    cache_file: str = ""

    def validate(self):
        bounds = {"device":(0,1024),"batch":(1,8),"context":(1,128),"width":(1,640),
                  "heads":(1,32),"layers":(1,10),"vocab":(2,8000),"steps":(1,100000),
                  "warmup":(0,100000),"schedule":(0,100000),"accumulation":(1,32),
                  "interval":(0,100000),"budget_mib":(0,65536)}
        for key,(lo,hi) in bounds.items():
            v=getattr(self,key)
            if type(v) is not int or not lo<=v<=hi: raise ValueError(f"{key}: expected {lo}..{hi}")
        if self.width%self.heads or self.batch*self.context>1024: raise ValueError("Invalid head or batch dimensions")
        for key,lo,hi in [("dropout",0,.49999),("lr",1e-10,.1),("min_lr",0,self.lr),("decay",0,1),("clip",1e-10,1e6)]:
            v=getattr(self,key)
            if not math.isfinite(v) or not lo<=v<=hi: raise ValueError(f"Invalid {key}")
        if self.warmup>self.schedule: raise ValueError("Warmup exceeds schedule horizon")
        if any(type(getattr(self,k)) is not bool for k in ("pooled","optimized","recompute","autotune","mixed","fast_path","profile_gpu","fused_qkv","native_half","rdna4","matrix","v22","async_checkpoint","deep_v22","graph_replay","profile_kernels","dynamic_scale","apex_v3","whole_step","apex_v31","f16_accumulate","matrix_auto")) or (self.autotune and self.mixed) or (self.native_half and not self.mixed) or (self.fused_qkv and not self.fast_path): raise ValueError("Invalid kernel/pool toggle or conflicting mixed/autotune modes")
        if (self.rdna4 and not self.fast_path) or (self.matrix and (not self.rdna4 or not self.mixed or self.native_half)) or self.matrix_wave not in (32,64): raise ValueError("Invalid RDNA4/matrix settings")
        if (self.v22 and (not self.fast_path or self.rdna4)) or (self.async_checkpoint and not self.fast_path): raise ValueError("V2.2 requires fast path; RDNA4 specialization stays on V2.1")
        if (self.deep_v22 and not self.v22) or (self.graph_replay and (not self.deep_v22 or self.mixed or (self.autotune and not (self.apex_v3 or (self.apex_v31 and not self.mixed))) or self.recompute or self.profile_gpu or self.profile_kernels)): raise ValueError('Graph replay requires deep V2.2 FP32 without recompute or profiling; autotune with graph replay requires Apex V3')
        if self.apex_v3 and (not self.deep_v22 or self.mixed or self.rdna4): raise ValueError('Apex V3 requires deep V2.2 FP32 on the non-RDNA4 profile')
        if self.apex_v31 and (not self.deep_v22 or self.rdna4): raise ValueError('Apex V3.1 requires deep V2.2 on the non-RDNA4 profile')
        if self.f16_accumulate and not (self.apex_v31 and self.mixed): raise ValueError('FP16 accumulation requires Apex V3.1 with mixed precision')
        if self.matrix_auto and not (self.apex_v31 and self.mixed and not self.matrix and not self.native_half): raise ValueError('Cooperative-matrix auto mode requires Apex V3.1 mixed precision')
        if self.kernel_profile and not (self.apex_v3 or self.apex_v31): raise ValueError('A kernel profile requires Apex V3 or V3.1')
        if self.kernel_profile and ("\n" in self.kernel_profile or "\r" in self.kernel_profile): raise ValueError('Invalid kernel profile path')
        if self.whole_step and (not (self.apex_v3 or (self.apex_v31 and not self.mixed)) or self.accumulation!=1 or self.dynamic_scale or self.recompute or self.profile_kernels or self.profile_gpu): raise ValueError('Whole-step graph requires Apex V3, accumulation 1 and no recompute, dynamic scaling or profiling')
        if self.profile_kernels and self.autotune: raise ValueError('Kernel profiling and autotuning are incompatible')
        if self.dynamic_scale and (not self.v22 or not self.mixed or self.graph_replay): raise ValueError('Dynamic loss scaling requires V2.2 mixed training')
        return self

def exe(s,name):
    root=Path(s.build).resolve()
    names=[name+".exe",name] if os.name=="nt" else [name]
    for folder in (root/"Release",root,root/"Debug"):
        for n in names:
            p=folder/n
            if p.is_file(): return str(p)
    raise FileNotFoundError(f"Build executable not found: {name} in {root}")

def native(s):
    s.validate()
    return [exe(s,"biocompute_apex_v2"),*map(str,(s.batch,s.context,s.width,s.heads,s.layers,s.vocab,s.steps)),
            str(Path(s.build).resolve()),str(s.device),str(s.dropout),str(s.lr)]

def options_file(s,path,initial="",stop=""):
    s.validate()
    values={k:getattr(s,k) for k in ("accumulation","warmup","schedule","min_lr","decay","clip","interval","budget_mib","pooled","optimized","recompute","autotune","mixed","fast_path","profile_gpu","fused_qkv","native_half","rdna4","matrix","matrix_wave","v22","async_checkpoint","deep_v22","graph_replay","profile_kernels","dynamic_scale","apex_v3","whole_step","apex_v31","f16_accumulate","matrix_auto")}
    if s.kernel_profile: values["kernel_profile"]=str(Path(s.kernel_profile).resolve())
    if s.cache_file: values["cache_file"]=str(Path(s.cache_file).resolve())
    if initial: values["initial_weights"]=str(Path(initial).resolve())
    if stop: values["stop_file"]=str(Path(stop).resolve())
    if any("\n" in str(v) or "\r" in str(v) for v in values.values()): raise ValueError("Invalid option path")
    Path(path).write_text("".join(f"{k}={int(v) if isinstance(v,bool) else v}\n" for k,v in values.items()),encoding="utf-8")
    return ["--options",str(Path(path).resolve())]

def train_command(s,train,val,output,options,resume="",initial="",stop=""):
    train,val,output=map(lambda p:Path(p).resolve(),(train,val,output))
    if not train.is_file() or not val.is_file() or train.samefile(val): raise ValueError("Separate existing train/validation token files required")
    if output.exists(): raise FileExistsError(output)
    if resume and initial: raise ValueError("Choose resume OR initial weights")
    for p in (resume,initial):
        if p and not Path(p).is_file(): raise FileNotFoundError(p)
    return native(s)+["--corpus",str(train),str(val),str(output)]+([str(Path(resume).resolve())] if resume else [])+options_file(s,options,initial,stop)

def benchmark_command(s,precision="fp32",shape=(128,640,640),choice="auto",repeats=5,batch=1):
    s.validate()
    if precision not in ("fp32","packed","native") or len(shape)!=3 or any(not 1<=int(x)<=1024 for x in shape) or not 3<=int(repeats)<=100 or not 1<=int(batch)<=16: raise ValueError("Invalid benchmark precision/shape")
    if choice not in ("auto","baseline") and not (str(choice).isdigit() and 0<=int(choice)<36): raise ValueError("Invalid candidate")
    return [exe(s,"biocompute_apex"),precision,*map(str,shape),str(Path(s.build).resolve()),str(s.device),str(choice),str(repeats),str(batch),"plain","42"]

def generate_command(s,checkpoint,prompt,output,count,options):
    if not 1<=int(count)<=1024:raise ValueError("Generation count must be 1..1024")
    if not Path(checkpoint).is_file() or not Path(prompt).is_file() or Path(output).exists(): raise ValueError("Existing model/prompt and new output required")
    cfg=Settings(**asdict(s));cfg.batch=1;cfg.accumulation=1;cfg.mixed=False;cfg.autotune=False;cfg.native_half=False;cfg.matrix=False;cfg.dynamic_scale=False
    return native(cfg)+["--generate",str(Path(checkpoint).resolve()),str(Path(prompt).resolve()),str(Path(output).resolve()),str(int(count))]+options_file(cfg,options)

def load_yaml(path,settings=None):
    import yaml
    with Path(path).open(encoding="utf-8") as f: c=yaml.safe_load(f)
    m,t=c["model"],c["training"]; s=settings or Settings()
    for k,v in {"context":m["block_size"],"width":m["n_embd"],"heads":m["n_head"],"layers":m["n_layer"],
                "vocab":m.get("vocab_size",c["tokenizer"]["vocab_size"]),"dropout":m.get("dropout",0),
                "batch":t["batch_size"],"steps":t["steps"],"lr":t["lr"],"min_lr":t.get("min_lr",0),
                "warmup":t.get("warmup_steps",50),"schedule":t["steps"],"decay":t.get("weight_decay",.01),
                "clip":t.get("grad_clip",1)}.items():setattr(s,k,v)
    return s.validate()

PATTERN=re.compile(r"'s|'t|'re|'ve|'m|'ll|'d| ?\w+| ?\d+| ?[^\s\w]+|\s+(?!\S)|\s+")
class BPE:
    """Reads BioLLM's saved vocabulary and ranked merges; no model dependency."""
    def __init__(self,path):
        d=json.loads(Path(path).read_text(encoding="utf-8"))
        if d["type"]!="bpe":raise ValueError("Sinclair BPE tokenizer required")
        self.vocab=d["vocab"];self.ranks={tuple(p):i for i,p in enumerate(d["merges"])}
        self.itos={v:k for k,v in self.vocab.items()}
        if set(self.itos)!=set(range(len(self.vocab))): raise ValueError("Noncontiguous tokenizer IDs")
    def encode(self,text):
        result=[]
        for word in PATTERN.findall(text):
            tokens=list(word)
            while len(tokens)>1:
                pairs=[(self.ranks[(a,b)],a,b) for a,b in zip(tokens,tokens[1:]) if (a,b) in self.ranks]
                if not pairs:break
                _,a,b=min(pairs);merged=[];i=0
                while i<len(tokens):
                    if i+1<len(tokens) and tokens[i]==a and tokens[i+1]==b:merged.append(a+b);i+=2
                    else:merged.append(tokens[i]);i+=1
                tokens=merged
            result.extend(self.vocab.get(x,self.vocab.get("<unk>",4)) for x in tokens)
        return result
    def decode(self,ids):return "".join(self.itos[i] for i in ids)

def write_ids(path,ids):
    a=array.array("I",ids)
    if a.itemsize!=4:raise RuntimeError("uint32 unavailable")
    if sys.byteorder!="little":a.byteswap()
    with Path(path).open("xb") as f:a.tofile(f)

def read_ids(path):
    a=array.array("I");a.frombytes(Path(path).read_bytes())
    if sys.byteorder!="little":a.byteswap()
    return a.tolist()

def export_corpus(tokenizer,source,output):
    tok=BPE(tokenizer);ids=tok.encode(Path(source).read_text(encoding="utf-8"))
    write_ids(output,ids);return len(ids)

def convert_checkpoint(source,output):
    # Optional offline migration only; native runtime never imports torch.
    import torch
    obj=torch.load(source,map_location="cpu",weights_only=True)
    sd=obj["model_state"];cfg=obj["config"]["model"];n=int(cfg["n_layer"]);d=int(cfg["n_embd"]);v=int(cfg["vocab_size"]);t=int(cfg["block_size"])
    items=[("token_emb.weight",(v,d)),("pos_emb.weight",(t,d))]
    for i in range(n):
        base=f"blocks.{i}."
        items.extend((base+k,shape) for k,shape in [
          ("ln1.weight",(d,)),("ln1.bias",(d,)),("attn.query.weight",(d,d)),("attn.key.weight",(d,d)),
          ("attn.value.weight",(d,d)),("attn.proj.weight",(d,d)),("attn.proj.bias",(d,)),
          ("ln2.weight",(d,)),("ln2.bias",(d,)),("mlp.0.weight",(4*d,d)),("mlp.0.bias",(4*d,)),
          ("mlp.2.weight",(d,4*d)),("mlp.2.bias",(d,))])
    items.extend([("ln_f.weight",(d,)),("ln_f.bias",(d,))])
    if not torch.equal(sd["head.weight"],sd["token_emb.weight"]):raise ValueError("Output head is not tied")
    if set(sd)!=({k for k,_ in items}|{"head.weight"}):raise ValueError("Unexpected checkpoint tensor names")
    for key,shape in items:
        if tuple(sd[key].shape)!=shape or not torch.isfinite(sd[key]).all():raise ValueError(f"Invalid tensor {key}")
    dest=Path(output)
    if dest.exists():raise FileExistsError(dest)
    with dest.open("xb") as f:
        for key,_ in items:
            a=sd[key].detach().float().contiguous().numpy().astype("<f4",copy=False);f.write(a.tobytes())
    return {"parameters":sum(sd[k].numel() for k,_ in items),"source_step":obj.get("step"),"optimizer":"fresh"}

def main():
    p=argparse.ArgumentParser(description="BioCompute Native Runtime API V1")
    sub=p.add_subparsers(dest="action",required=True)
    for action in ("train","generate","benchmark","info"):
        q=sub.add_parser(action);q.add_argument("--settings",type=Path);q.add_argument("--build");q.add_argument("--config",type=Path)
        if action=="train":
            for k in ("train","val","output"):q.add_argument("--"+k,required=True)
            q.add_argument("--resume",default="");q.add_argument("--initial",default="")
        elif action=="generate":
            for k in ("checkpoint","tokenizer","prompt"):q.add_argument("--"+k,required=True)
            q.add_argument("--count",type=int,default=32)
        elif action=="benchmark":q.add_argument("--precision",choices=("fp32","packed","native"),default="fp32")
    q=sub.add_parser("encode");q.add_argument("tokenizer");q.add_argument("source");q.add_argument("output")
    q=sub.add_parser("convert");q.add_argument("source");q.add_argument("output")
    a=p.parse_args()
    if a.action=="encode":print("tokens=",export_corpus(a.tokenizer,a.source,a.output));return 0
    if a.action=="convert":print(json.dumps(convert_checkpoint(a.source,a.output)));return 0
    s=Settings(**json.loads(a.settings.read_text())) if a.settings else Settings()
    if a.config:s=load_yaml(a.config,s)
    if a.build:s.build=a.build
    if a.action=="info":print(json.dumps(asdict(s.validate()),indent=2));return 0
    with tempfile.TemporaryDirectory(prefix="biocompute-") as td:
        root=Path(td);opts=root/"options.txt"
        if a.action=="train":cmd=train_command(s,a.train,a.val,a.output,opts,a.resume,a.initial)
        elif a.action=="benchmark":cmd=benchmark_command(s,a.precision)
        else:
            tok=BPE(a.tokenizer)
            if len(tok.vocab)!=s.vocab:raise ValueError("Tokenizer vocabulary mismatch")
            write_ids(root/"prompt.u32",tok.encode(a.prompt))
            cmd=generate_command(s,a.checkpoint,root/"prompt.u32",root/"out.u32",a.count,opts)
        code=subprocess.call(cmd)
        if code==0 and a.action=="generate":print(tok.decode(read_ids(root/"out.u32")))
        return code
if __name__=="__main__":raise SystemExit(main())
