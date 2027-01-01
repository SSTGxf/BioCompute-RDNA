"""Memory arena planner: lifetime-aware reuse, alignment, budget check."""
from __future__ import annotations
from dataclasses import dataclass

def align_up(n,a):
    if a<=0 or a&(a-1): raise ValueError("alignment must be power of two")
    return (n+a-1)//a*a

@dataclass(frozen=True)
class Allocation:
    name:str; size_bytes:int; first_use:int; last_use:int; alignment:int=256
    def validate(self):
        if self.size_bytes<=0: raise ValueError(f"{self.name}: size>0 required")
        if self.last_use<self.first_use: raise ValueError(f"{self.name}: bad lifetime")
        align_up(1,self.alignment); return self

@dataclass
class Placement:
    name:str; offset:int; size_bytes:int; aligned_size:int

class ArenaPlanner:
    """Greedy first-fit over free blocks whose lifetimes have ended. Deterministic order:
    sort by (first_use, -size, name). Not optimal packing; reports peak/fragmentation honestly."""
    def __init__(self,budget_bytes:int):
        if budget_bytes<=0: raise ValueError("budget>0")
        self.budget=budget_bytes
    def plan(self, allocs):
        allocs=sorted([a.validate() for a in allocs],key=lambda a:(a.first_use,-a.size_bytes,a.name))
        if len({a.name for a in allocs})!=len(allocs): raise ValueError("duplicate allocation name")
        free=[]  # (offset, aligned_size, available_after_step)
        placements=[]; high=0
        for a in allocs:
            need=align_up(a.size_bytes,a.alignment)
            # reusable if previous occupant last_use < this first_use
            cand=[f for f in free if f[2]<a.first_use and f[1]>=need and f[0]%a.alignment==0]
            if cand:
                cand.sort(key=lambda f:(f[1],f[0])); off,sz,_=cand[0]; free.remove(cand[0])
                if sz>need: free.append((off+need,sz-need,a.last_use))
            else:
                off=align_up(high,a.alignment); high=off+need
            placements.append(Placement(a.name,off,a.size_bytes,need))
            free.append((off,need,a.last_use))
        peak=high
        live_peak=0
        for step in sorted({a.first_use for a in allocs}):
            live=sum(align_up(a.size_bytes,a.alignment) for a in allocs if a.first_use<=step<=a.last_use)
            live_peak=max(live_peak,live)
        return {"placements":placements,"peak_bytes":peak,"live_peak_bytes":live_peak,
                "fragmentation_bytes":peak-live_peak,"budget_bytes":self.budget,
                "fits":peak<=self.budget,"headroom_bytes":self.budget-peak}
