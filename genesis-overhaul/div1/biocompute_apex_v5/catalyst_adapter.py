"""Catalyst adapter schema: proposals/results, thresholds cannot be relaxed by adapter."""
from __future__ import annotations
import json
SCHEMA_VERSION=1
ALLOWED_KNOBS={"tile_m","tile_n","tile_k","workgroup","unroll","vector_width","use_fp16_accum"}
FORBIDDEN={"clock_mhz","voltage_mv","power_limit","driver","vbios","threshold","merge_to_main"}

def validate_proposal(p:dict):
    e=[]
    if p.get("schema_version")!=SCHEMA_VERSION: e.append("bad_schema_version")
    for k in ("candidate_id","workload_signature","knobs"):
        if k not in p: e.append(f"missing:{k}")
    knobs=p.get("knobs",{})
    if not isinstance(knobs,dict) or not knobs: e.append("knobs_must_be_nonempty_object")
    else:
        for k,v in knobs.items():
            if k in FORBIDDEN: e.append(f"forbidden_knob:{k}")
            elif k not in ALLOWED_KNOBS: e.append(f"unknown_knob:{k}")
            elif isinstance(v,(int,float)) and v<=0: e.append(f"nonpositive_knob:{k}")
    if p.get("auto_apply") or p.get("auto_merge"): e.append("auto_apply_merge_forbidden")
    return {"ok":not e,"errors":e}

def validate_result(r:dict, baseline_tok_per_s:float, min_gain_fraction=0.0):
    e=[]
    for k in ("candidate_id","workload_signature","tok_per_s","mfu_percent","correctness_passed","endurance_steps"):
        if k not in r: e.append(f"missing:{k}")
    if e: return {"ok":False,"errors":e,"improved":False}
    improved=bool(r["correctness_passed"] and r["tok_per_s"]>baseline_tok_per_s*(1+min_gain_fraction))
    # Improvement claim without correctness/endurance is flagged, never accepted
    if r.get("claimed_improvement") and not improved: e.append("unsubstantiated_improvement_claim")
    return {"ok":not e,"errors":e,"improved":improved,
            "gain_fraction":(r["tok_per_s"]/baseline_tok_per_s-1) if baseline_tok_per_s else None}

def proposal_json_schema():
    return {"$schema":"https://json-schema.org/draft/2020-12/schema","title":"CatalystAdapterProposal",
      "type":"object","required":["schema_version","candidate_id","workload_signature","knobs"],
      "properties":{"schema_version":{"const":1},"candidate_id":{"type":"string"},
        "workload_signature":{"type":"string"},"knobs":{"type":"object",
        "propertyNames":{"enum":sorted(ALLOWED_KNOBS)}}},
      "additionalProperties":True}
