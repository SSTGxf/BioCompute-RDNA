#!/usr/bin/env python3
"""Offline Catalyst benchmarking profile schema and validation for BioCompute-RDNA.

Pure standard library. No GPU access, no clock/voltage/power control.
A profile records *what was measured* so Catalyst, humans, and CI all read
the same contract. Physical numbers in a profile are evidence copied from a
campaign ledger, never produced by this module.
"""
from __future__ import annotations
import json, math, sys
from pathlib import Path

SCHEMA_VERSION = 1
REQUIRED = ("schema_version", "profile_id", "project", "hardware", "workload",
            "candidate", "result", "gates", "classification")
CLASSIFICATIONS = {"implemented", "compiled", "tested_offline",
                   "physical_pending", "physical_confirmed"}

def _num(v): return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)

def validate_profile(p: dict) -> list[str]:
    """Return a list of errors; empty means valid."""
    e: list[str] = []
    if not isinstance(p, dict): return ["profile must be a JSON object"]
    for k in REQUIRED:
        if k not in p: e.append(f"missing required field: {k}")
    if e: return e
    if p["schema_version"] != SCHEMA_VERSION:
        e.append(f"schema_version must be {SCHEMA_VERSION}")
    if p["classification"] not in CLASSIFICATIONS:
        e.append(f"classification must be one of {sorted(CLASSIFICATIONS)}")
    hw, wl, cand, res, gates = (p["hardware"], p["workload"], p["candidate"],
                                p["result"], p["gates"])
    for name, sec, keys in (
        ("hardware", hw, ("gpu", "arch")),
        ("workload", wl, ("model", "batch", "context", "width", "layers", "heads", "vocab", "steps")),
        ("candidate", cand, ("id", "precision")),
        ("result", res, ("tokens_per_sec", "mfu_percent")),
        ("gates", gates, ("correctness", "confirmation_runs")),
    ):
        if not isinstance(sec, dict):
            e.append(f"{name} must be an object"); continue
        for k in keys:
            if k not in sec: e.append(f"missing {name}.{k}")
    if e: return e
    if cand["precision"] not in ("fp32", "mixed", "packed_fp16"):
        e.append("candidate.precision must be fp32|mixed|packed_fp16")
    for k in ("batch", "context", "width", "layers", "heads", "vocab", "steps"):
        if not (isinstance(wl[k], int) and wl[k] > 0):
            e.append(f"workload.{k} must be a positive integer")
    if wl["width"] % wl["heads"]:
        e.append("workload.width must be divisible by workload.heads")
    for k in ("tokens_per_sec", "mfu_percent"):
        if not (_num(res[k]) and res[k] > 0): e.append(f"result.{k} must be positive")
    if _num(res.get("mfu_percent")) and res["mfu_percent"] > 100:
        e.append("result.mfu_percent cannot exceed 100")
    if gates["correctness"] not in ("pass", "fail", "not_run"):
        e.append("gates.correctness must be pass|fail|not_run")
    if not (isinstance(gates["confirmation_runs"], int) and gates["confirmation_runs"] >= 0):
        e.append("gates.confirmation_runs must be a non-negative integer")
    # A physical claim needs evidence: correctness pass + at least one confirmation.
    if p["classification"] == "physical_confirmed":
        if gates["correctness"] != "pass":
            e.append("physical_confirmed requires gates.correctness == pass")
        if gates["confirmation_runs"] < 1:
            e.append("physical_confirmed requires >=1 confirmation run")
    # Unknown kernel knobs must be explicit nulls, never invented numbers.
    kernel = cand.get("kernel")
    if kernel is not None and not isinstance(kernel, dict):
        e.append("candidate.kernel must be an object or null")
    return e

def improvement_percent(candidate: float, baseline: float) -> float:
    if baseline <= 0: raise ValueError("baseline must be positive")
    return (candidate / baseline - 1.0) * 100.0

def mfu_percent(tokens_per_sec: float, flops_per_token: float, peak_flops: float) -> float:
    """MFU under a stated FLOP convention and nominal peak. Caller states both."""
    if min(tokens_per_sec, flops_per_token, peak_flops) <= 0:
        raise ValueError("all inputs must be positive")
    return tokens_per_sec * flops_per_token / peak_flops * 100.0

def packed_fp16_headroom(fp32_mfu: float, fp16_mfu: float) -> dict:
    """Offline arithmetic only: how far packed FP16 sits above FP32 MFU.

    RDNA1 packed FP16 (dot2 / VOP3P) has roughly 2x FP32 throughput on paper,
    so MFU quoted against the FP32 peak can approach 200% in theory. This
    helper never claims a measured gain; it frames the investigation in
    docs/PACKED-FP16-INVESTIGATION.md.
    """
    return {"fp32_mfu": fp32_mfu, "fp16_mfu": fp16_mfu,
            "delta_points": round(fp16_mfu - fp32_mfu, 2),
            "relative_percent": round(improvement_percent(fp16_mfu, fp32_mfu), 2),
            "theoretical_fp16_ceiling_vs_fp32_peak_percent": 200.0}

def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: catalyst_profile.py <profile.json>"); return 2
    p = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    errors = validate_profile(p)
    if errors:
        print("INVALID"); [print(" -", x) for x in errors]; return 1
    print(f"OK {p['profile_id']} {p['result']['tokens_per_sec']} tok/s "
          f"MFU {p['result']['mfu_percent']}% [{p['classification']}]")
    return 0

if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
