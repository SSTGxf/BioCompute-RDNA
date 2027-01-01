#!/usr/bin/env python3
"""Genesis Phase II Div I BioCompute registry/planning (offline, stdlib only).

Mirrors src/genesis_registry.hpp so Catalyst/profile tooling and the C++
runtime agree on workload signatures, candidate57 gating, arena planning
and checkpoint manifests. No GPU access, no clock/voltage/power control.
candidate57 is historical only: 12997.1 tok/s, MFU 44.836, 838/1000
endurance incomplete, not deployed, never selectable or promotable in-place.
"""
from __future__ import annotations
import hashlib, json
from dataclasses import dataclass, field

@dataclass(frozen=True)
class Workload:
    batch: int; context: int; width: int; layers: int; heads: int; vocab: int
    dtype: str = "fp32"; device_class: str = "rdna1"
    def validate(self):
        for k in ("batch","context","width","layers","heads","vocab"):
            v = getattr(self, k)
            if not isinstance(v, int) or v <= 0: raise ValueError(f"{k} must be positive int")
        if self.width % self.heads: raise ValueError("width must divide by heads")
        if self.dtype not in ("fp32","fp16","bf16"): raise ValueError("unsupported dtype")
        return self
    def canonical(self):
        d = {"batch":self.batch,"context":self.context,"device_class":self.device_class,
             "dtype":self.dtype,"heads":self.heads,"layers":self.layers,
             "vocab":self.vocab,"width":self.width}
        return json.dumps(d, sort_keys=True, separators=(",",":"))
    def signature(self):
        return "wl1:" + hashlib.sha256(self.canonical().encode()).hexdigest()

BASELINE_WORKLOAD = Workload(8,128,640,10,10,8000)

@dataclass
class KernelRecord:
    id: str; workload_signature: str = ""; precision: str = "fp32"
    m: int = 0; n: int = 0; k: int = 0; flags: int = 0; slot: int = 0
    tok_per_s: float = 0.0; mfu_percent: float = 0.0
    endurance_steps: int = 0; endurance_required: int = 1000
    correctness_passed: bool = False; classification: str = "candidate"
    notes: str = ""
    def gate(self, min_tok_per_s=0.0):
        r = []
        if self.classification == "historical": r.append("historical_only_not_deployed")
        if self.classification == "rejected": r.append("rejected")
        if self.classification == "candidate": r.append("candidate_not_qualified")
        if not self.correctness_passed: r.append("correctness_not_passed")
        if self.endurance_steps < self.endurance_required:
            r.append(f"endurance_incomplete_{self.endurance_steps}/{self.endurance_required}")
        if min_tok_per_s and self.tok_per_s < min_tok_per_s: r.append("below_tok_per_s_gate")
        return r
    def selectable(self, min_tok_per_s=0.0): return not self.gate(min_tok_per_s)

CANDIDATE57 = KernelRecord(
    id="candidate57", workload_signature="historical:unspecified",
    tok_per_s=12997.1, mfu_percent=44.836, endurance_steps=838,
    classification="historical",
    notes="Historical only; 838/1000 endurance incomplete; not deployed.")

class KernelRegistry:
    def __init__(self):
        self._by_id = {"candidate57": CANDIDATE57}
    def upsert(self, rec):
        cur = self._by_id.get(rec.id)
        if cur and cur.classification == "historical" and rec.classification == "qualified":
            raise ValueError("historical record cannot be promoted without a new qualification run/id")
        self._by_id[rec.id] = rec; return rec
    def get(self, kid): return self._by_id.get(kid)
    def select_for_execution(self, kid):
        rec = self.get(kid)
        if rec is None: raise ValueError(f"unknown kernel {kid}")
        reasons = rec.gate()
        if reasons: raise ValueError(f"kernel {kid} not selectable: {' '.join(reasons)}")
        return rec
    def register_candidate(self, rec):
        rec.classification = "candidate"; return self.upsert(rec)
    def mark_validated(self, kid, ok):
        rec = self.get(kid)
        if rec is None: raise ValueError(f"unknown kernel {kid}")
        if rec.classification == "historical":
            raise ValueError("historical record cannot be validated in-place")
        rec.correctness_passed = bool(ok)
        if not ok: rec.classification = "rejected"
        return rec
    def export_json(self):
        return [vars(self._by_id[k]) for k in sorted(self._by_id)]

def align_up(n, a):
    if a <= 0 or a & (a-1): raise ValueError("alignment must be power of two")
    return (n + a - 1)//a*a

def plan_arena(allocs, budget_bytes=0):
    """allocs: list of dicts name/size_bytes/first_use/last_use[/alignment]."""
    items = []
    for a in allocs:
        if a["size_bytes"] <= 0: raise ValueError(f"{a['name']}: size>0 required")
        if a["last_use"] < a["first_use"]: raise ValueError(f"{a['name']}: bad lifetime")
        items.append(dict(a, alignment=a.get("alignment", 256)))
    items.sort(key=lambda a: (a["first_use"], -a["size_bytes"], a["name"]))
    if len({a["name"] for a in items}) != len(items): raise ValueError("duplicate allocation name")
    free, placements, high = [], [], 0
    for a in items:
        need = align_up(a["size_bytes"], a["alignment"])
        cand = [f for f in free if f[2] < a["first_use"] and f[1] >= need and f[0] % a["alignment"] == 0]
        if cand:
            cand.sort(key=lambda f: (f[1], f[0])); off, sz, _ = cand[0]; free.remove(cand[0])
            if sz > need: free.append((off+need, sz-need, a["last_use"]))
        else:
            off = align_up(high, a["alignment"]); high = off + need
        placements.append({"name":a["name"],"offset":off,"size_bytes":a["size_bytes"],"aligned_size":need})
        free.append((off, need, a["last_use"]))
    live_peak = 0
    for a in items:
        live = sum(align_up(b["size_bytes"], b["alignment"]) for b in items
                   if b["first_use"] <= a["first_use"] <= b["last_use"])
        live_peak = max(live_peak, live)
    return {"placements":placements,"peak_bytes":high,"live_peak_bytes":live_peak,
            "fragmentation_bytes":high-live_peak,"budget_bytes":budget_bytes,
            "fits":(not budget_bytes or high <= budget_bytes),
            "headroom_bytes":budget_bytes-high}

def estimate_transformer(w: Workload, mixed=False, accumulation=False):
    w.validate()
    B,T,D,L,V = w.batch,w.context,w.width,w.layers,w.vocab
    R,H,P = B*T,4*D,B*w.heads*T*T
    params = D*(V+T) + L*(12*D*D+13*D) + 2*D
    param_state = params*4*(7 if accumulation else 5)
    activations = L*(11*R*D+2*R*H+2*P)*4
    logits = (R*V+R*D+R*H)*4
    scratch = max(V*D,H*D,R*V,R*H,P)*4*(3 if mixed else 2)
    return {"params":params,"param_state_bytes":param_state,
            "activation_bytes":activations,"logits_bytes":logits,
            "scratch_bytes":scratch,
            "total_bytes":param_state+activations+logits+scratch}

FORBIDDEN_KNOBS = {"clock_mhz","voltage_mv","power_limit","driver","vbios","threshold","merge_to_main"}
ALLOWED_KNOBS = {"tile_m","tile_n","tile_k","workgroup","unroll","vector_width","use_fp16_accum"}
def validate_catalyst_proposal(p):
    e = []
    if p.get("schema_version") != 1: e.append("bad_schema_version")
    for k in ("candidate_id","workload_signature","knobs"):
        if k not in p: e.append(f"missing:{k}")
    knobs = p.get("knobs", {})
    if not isinstance(knobs, dict) or not knobs: e.append("knobs_must_be_nonempty_object")
    else:
        for k,v in knobs.items():
            if k in FORBIDDEN_KNOBS: e.append(f"forbidden_knob:{k}")
            elif k not in ALLOWED_KNOBS: e.append(f"unknown_knob:{k}")
            elif isinstance(v,(int,float)) and v <= 0: e.append(f"nonpositive_knob:{k}")
    if p.get("auto_apply") or p.get("auto_merge"): e.append("auto_apply_merge_forbidden")
    if p.get("candidate_id") == "candidate57": e.append("candidate57_historical_not_reusable")
    return {"ok": not e, "errors": e}
