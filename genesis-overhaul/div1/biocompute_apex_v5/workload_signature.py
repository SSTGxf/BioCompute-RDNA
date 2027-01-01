"""Deterministic workload signature (offline, stdlib only)."""
from __future__ import annotations
import hashlib, json
from dataclasses import dataclass, asdict

REQUIRED = ("batch","context","width","layers","heads","vocab","dtype","device_class")

@dataclass(frozen=True)
class Workload:
    batch:int; context:int; width:int; layers:int; heads:int; vocab:int
    dtype:str="fp32"; device_class:str="rdna1"
    def validate(self):
        for k in ("batch","context","width","layers","heads","vocab"):
            v=getattr(self,k)
            if not isinstance(v,int) or v<=0: raise ValueError(f"{k} must be positive int")
        if self.width % self.heads: raise ValueError("width must divide by heads")
        if self.dtype not in ("fp32","fp16","bf16"): raise ValueError("unsupported dtype")
        return self
    @property
    def tokens_per_step(self): return self.batch*self.context
    def canonical(self): return json.dumps(asdict(self.validate()),sort_keys=True,separators=(",",":"))
    def signature(self): return "wl1:"+hashlib.sha256(self.canonical().encode()).hexdigest()

def signature_from_dict(d:dict)->str:
    missing=[k for k in REQUIRED if k not in d]
    if missing: raise ValueError(f"missing workload fields: {missing}")
    return Workload(**{k:d[k] for k in REQUIRED}).signature()

# Locked Momentum baseline shape from memory (100-step, not 1000-step gate)
BASELINE_WORKLOAD = Workload(batch=8,context=128,width=640,layers=10,heads=10,vocab=8000)
