"""Apex V3 profiler report: turn native runtime logs and V3 GEMM benchmarks into one JSON report.

Every number in the report is copied or derived from measured runtime output. Anything the
runtime did not measure is recorded as null with a reason, never estimated.

    python tools/apex_profile_report.py --log run.log [--gemm gemm.jsonl] --out report.json
"""
import argparse
import json
import math
import pathlib
import re

# Pipeline slots used by biocompute_apex_v2 (see src/engine.cpp and src/apex_v2.cpp).
KERNELS = {
    132: "apex_v2_gemm (scalar FP32 GEMM)", 133: "apex_v2_ops (norm, GELU, CE, AdamW, reductions)",
    134: "apex_v2_attention", 135: "apex_v2_vector (default V2 GEMM)", 136: "apex_v2_half",
    137: "apex_v21_attention (scores)", 138: "apex_v21_gemm64", 139: "apex_v21_qkv_split",
    140: "apex_v21_native_half", 141: "apex_v21_attention_value", 142: "apex_v22_norm_grad",
    143: "apex_v22_qkv_join", 144: "apex_v22_gemm32x64", 145: "apex_v22_gemm64x64",
    146: "apex_v22_softmax_dropout", 147: "apex_v22_bias_grad", 148: "apex_v22_attention_value",
    149: "apex_v22_gemm_ping", 150: "apex_v22_gemm_split", 151: "apex_v22_split_reduce",
    152: "apex_v3_gemm 64x64", 153: "apex_v3_gemm 128x64", 154: "apex_v3_gemm 64x128",
    155: "apex_v3_gemm 128x128", 156: "apex_v3_gemm 32x32", 157: "apex_v3_gemm 64x64 split-K4",
    158: "apex_v3_gemm 128x64 split-K4", 159: "apex_v3_split_reduce", 160: "apex_v3_optimizer",
}
GEMM_SLOTS = {132, 135, 136, 138, 140, 144, 145, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159}

def fields(text):
    out = {}
    for key, value in re.findall(r"\b([a-z][a-z0-9_]*)=([^\s]+)", text):
        try:
            number = float(value)
        except ValueError:
            continue
        if math.isfinite(number):
            out[key] = number  # last occurrence wins: final summary lines follow progress lines
    return out

def kernel_table(text):
    rows = []
    for slot, count, ms in re.findall(r"kernel_profile_id=(\d+) dispatches=(\d+) gpu_ms=([0-9.eE+-]+)", text):
        rows.append({"slot": int(slot), "name": KERNELS.get(int(slot), "engine slot %s" % slot),
                     "dispatches": int(count), "gpu_ms": float(ms), "gemm": int(slot) in GEMM_SLOTS})
    total = sum(r["gpu_ms"] for r in rows)
    for r in rows:
        r["share"] = r["gpu_ms"] / total if total > 0 else None
    rows.sort(key=lambda r: -r["gpu_ms"])
    return rows, total

def step_rates(text):
    return [float(x) for x in re.findall(r"^step=\d+ loss=[^ ]+ lr=[^ ]+ tokens_per_second=([0-9.eE+-]+)", text, re.M)]

def unavailable(reason):
    return {"value": None, "reason": reason}

def build(log_text, gemm_rows):
    f = fields(log_text)
    rows, kernel_total = kernel_table(log_text)
    phases = {k[len("profile_"):-2]: f[k] for k in f if k.startswith("profile_") and k.endswith("_s")}
    tokens = f.get("training_tokens")
    steps = len(step_rates(log_text))
    report = {
        "schema": "biocompute-apex-profile-1",
        "passed": bool(re.search(r"^PASS\s*$", log_text, re.M)),
        "configuration": {k: f.get(k) for k in ("parameters", "layers", "heads", "width", "batch", "context", "vocab",
                                                 "fast_path", "apex_v22", "deep_v22", "graph_replay", "apex_v3", "whole_step",
                                                 "async_checkpoint", "native_half_active", "rdna4_profile")},
        "device": {"name": (re.search(r"^device=(.*?) vendor=", log_text, re.M) or [None, None])[1],
                   "gpu_profile": (re.search(r"gpu_profile=(\S+)", log_text) or [None, None])[1],
                   "subgroup_size": f.get("subgroup_size"), "max_shared_bytes": f.get("max_shared_bytes"),
                   "local_heap_bytes": f.get("local_heap_bytes"), "timestamp_bits": f.get("timestamp_bits")},
        "throughput": {
            "end_to_end_tokens_per_second": f.get("end_to_end_tokens_per_second"),
            "training_tokens": tokens, "steps": steps,
            "training_wall_seconds": f.get("training_wall_seconds"),
            "wall_seconds_including_validation": f.get("training_wall_seconds_including_validation"),
            "last_step_running_tokens_per_second": (step_rates(log_text) or [None])[-1],
        },
        "phases_seconds": phases,
        "synchronization": {"host_submissions": f.get("profile_sync_submissions"),
                            "host_wait_ms": f.get("profile_sync_wall_ms"),
                            "host_wait_ms_per_step": (f["profile_sync_wall_ms"] / steps) if steps and "profile_sync_wall_ms" in f else None,
                            "graph_records": f.get("graph_records"), "graph_replays": f.get("graph_replays"),
                            "fused_steps": f.get("fused_steps")},
        "dispatch": {"descriptor_hits": f.get("descriptor_hits"), "descriptor_allocations": f.get("descriptor_allocations"),
                     "apex_v3_gemm_calls": f.get("apex_v3_calls")},
        "memory": {"allocated_bytes_including_staging": f.get("allocated_bytes_including_staging"),
                   "buffers": f.get("buffers"), "device_allocations": f.get("allocations"),
                   "arena_blocks": f.get("arena_blocks"), "activation_aliases": f.get("activation_aliases")},
        "transfers": {"small_async_uploads": f.get("small_uploads"), "async_checkpoint_snapshots": f.get("async_snapshots"),
                      "direct_checkpoint_snapshots": f.get("direct_snapshots"),
                      "checkpoint_snapshot_seconds": f.get("checkpoint_snapshot_s"),
                      "checkpoint_disk_seconds_overlapped": f.get("checkpoint_disk_s"),
                      "pcie_bytes": unavailable("The runtime does not count bus bytes; Vulkan exposes no PCIe counter")},
        "kernels": {"rows": rows, "serialized_gpu_ms": kernel_total if rows else None,
                    "gemm_share": (sum(r["gpu_ms"] for r in rows if r["gemm"]) / kernel_total) if kernel_total else None,
                    "note": "From profile_kernels=1: a barrier and timestamps around every dispatch, so totals are serialized and slower than normal execution. Use for proportions, not throughput." if rows else "Kernel profiling was not enabled for this run (profile_kernels=1; incompatible with graph replay and whole-step)."},
        "gpu_utilization": unavailable("Vulkan does not expose utilization; use matched LibreHardwareMonitor telemetry (tools/endurance_report.py) if authorized"),
        "gemm_benchmark": None,
    }
    if gemm_rows:
        best = {}
        for r in gemm_rows:
            key = (r["m"], r["n"], r["k"], r["flags"])
            if r["valid"] and (key not in best or r["median_ms"] < best[key]["median_ms"]):
                best[key] = r
        shapes = []
        for key, b in sorted(best.items()):
            default = next((r for r in gemm_rows if (r["m"], r["n"], r["k"], r["flags"]) == key and r["kernel"] == "v2_default"), None)
            shapes.append({"m": key[0], "n": key[1], "k": key[2], "flags": key[3], "best_kernel": b["kernel"],
                           "best_gflops": b["gflops"], "v2_default_gflops": default["gflops"] if default else None,
                           "speedup_vs_v2_default": (default["median_ms"] / b["median_ms"]) if default and b["median_ms"] > 0 else None,
                           "timing": b["timing"]})
        invalid = sorted({r["kernel"] for r in gemm_rows if not r["valid"]})
        report["gemm_benchmark"] = {"shapes": shapes, "invalid_kernels": invalid, "rows": gemm_rows}
    return report

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--log", type=pathlib.Path, help="biocompute_apex_v2 stdout log")
    p.add_argument("--gemm", type=pathlib.Path, help="biocompute_apex_v3_gemm bench output (JSON lines)")
    p.add_argument("--out", type=pathlib.Path, required=True)
    a = p.parse_args()
    if not a.log and not a.gemm:
        p.error("Provide --log and/or --gemm")
    text = a.log.read_text(encoding="utf-8", errors="replace") if a.log else ""
    rows = []
    if a.gemm:
        for line in a.gemm.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("{"):
                rows.append(json.loads(line))
    report = build(text, rows)
    a.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Report:", a.out)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
