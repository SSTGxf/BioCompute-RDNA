"""Apex Profiler V2: structured JSON and Markdown reports from BioCompute runtime output.

Inputs (any combination):
  --log run.log            biocompute_apex_v2 stdout (training or synthetic workload)
  --gemm bench.jsonl       biocompute_apex_v3_gemm bench output (FP32 and FP16 rows)
  --matrix matrix.jsonl    biocompute_apex_v3_gemm matrix output (cooperative matrix probe)
  --package DIR            package folder with SOURCE_COMMIT.txt / BUILD_INFO.txt

Rules this report follows:
  * The report kind is explicit (gemm_benchmark, training, combined). A GEMM-only report is
    never marked failed because training fields are absent: each workload has its own status
    (passed, failed, not_run).
  * Every number is copied or derived from measured output. Values the runtime did not
    measure are null with a reason; a measured zero stays zero.
  * FP32, FP16 (FP32-accumulate and FP16-accumulate separately) and cooperative-matrix
    throughput are reported separately; timing source (GPU timestamp or host) and relative
    MAD accompany every median.

    python tools/apex_profile_report.py --gemm bench.jsonl --log train.log --package . --out report.json --markdown report.md
"""
import argparse
import json
import math
import pathlib
import re
import statistics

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
    162: "apex_v31_f16 128x128 acc32", 163: "apex_v31_f16 128x128 acc16", 164: "apex_v31_f16 128x64 acc32",
    165: "apex_v31_f16 128x64 acc16", 166: "apex_v31_f16 64x64 acc32", 167: "apex_v31_f16 64x64 acc16",
    170: "apex_v31_matrix (cooperative matrix)",
}
GEMM_SLOTS = {132, 135, 136, 138, 140, 144, 145, 149, 150, 151, *range(152, 160), *range(162, 168), 170}

def unavailable(reason):
    return {"value": None, "reason": reason}

def fields(text):
    out = {}
    for key, value in re.findall(r"\b([a-z][a-z0-9_]*)=([^\s]+)", text):
        try:
            number = float(value)
        except ValueError:
            out.setdefault("_text", {})[key] = value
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

def selected_kernels(text):
    out = []
    for shape, flags, precision, kernel, source in re.findall(r"runtime_kernel=(\S+) flags=(\d+) precision=(\S+) kernel=(\S+) source=(\S+)", text):
        out.append({"shape": shape, "flags": int(flags), "precision": precision, "kernel": kernel, "source": source})
    for shape, flags, cand, ms in re.findall(r"runtime_tune=(\S+) flags=(\d+) candidate=(-?\d+) measured_ms=(\S+)", text):
        out.append({"shape": shape, "flags": int(flags), "precision": "fp32", "kernel": "candidate_" + cand, "source": "tuned_now", "measured_ms": float(ms)})
    return out

def device_section(text):
    f = fields(text)
    t = f.get("_text", {})
    return {"name": (re.search(r"^device=(.*?) vendor=", text, re.M) or [None, None])[1],
            "gpu_profile": t.get("gpu_profile"), "device_uuid": t.get("device_uuid"), "driver_uuid": t.get("driver_uuid"),
            "vendor": f.get("vendor"), "driver_version": f.get("driver"), "api_version": f.get("api_version"),
            "subgroup_size": f.get("subgroup_size"), "subgroup_min": f.get("subgroup_min"), "subgroup_max": f.get("subgroup_max"),
            "max_shared_bytes": f.get("max_shared_bytes"), "local_heap_bytes": f.get("local_heap_bytes"),
            "timestamp_bits": f.get("timestamp_bits"), "native_fp16_available": f.get("native_fp16_available"),
            "cooperative_matrix_feature": f.get("cooperative_matrix_feature")}

def training_section(text):
    f = fields(text)
    t = f.get("_text", {})
    passed = bool(re.search(r"^PASS\s*$", text, re.M))
    rates = [float(x) for x in re.findall(r"^step=\d+ loss=[^ ]+ lr=[^ ]+ tokens_per_second=([0-9.eE+-]+)", text, re.M)]
    losses = [float(x) for x in re.findall(r"^step=\d+ loss=([^ ]+) ", text, re.M)]
    steps = len(losses)
    train_s, tokens = f.get("training_wall_seconds"), f.get("training_tokens")
    vram = f.get("vram_process_usage_peak_bytes", t.get("vram_process_usage_peak_bytes"))
    precision = ("fp16_matrix" if t.get("matrix_auto") == "enabled" else
                 "fp16_acc16" if f.get("f16_accumulate") == 1 and f.get("apex_v31_fp16") == 1 else
                 "fp16_acc32" if f.get("apex_v31_fp16") == 1 else "fp16_legacy" if f.get("native_half_active") is not None and "mixed=1" in text else "fp32")
    return {
        "status": "passed" if passed else "failed",
        "error": None if passed else (re.findall(r"^(?!step=)[A-Z][^\n=]{8,}$", text, re.M) or [None])[-1],
        "failed_after_step": f.get("fatal_error_after_step"),
        "configuration": {k: f.get(k) for k in ("parameters", "layers", "heads", "width", "batch", "context", "vocab",
                                                 "fast_path", "apex_v22", "deep_v22", "graph_replay", "apex_v3", "whole_step",
                                                 "async_checkpoint", "apex_v31_fp16", "f16_accumulate", "rdna4_profile")},
        "precision": precision,
        "precision_fallback": "precision_fallback=fp32" in text,
        "matrix_auto": t.get("matrix_auto"),
        "steps": steps,
        "loss": {"first": losses[0] if losses else None, "last": losses[-1] if losses else None,
                 "final_forward": f.get("final_loss"), "validation": f.get("validation_loss")},
        "throughput": {
            "training_only_tokens_per_second": (tokens / train_s) if tokens and train_s else None,
            "end_to_end_tokens_per_second": f.get("end_to_end_tokens_per_second"),
            "seconds_per_step": (train_s / steps) if train_s and steps else None,
            "last_step_running_tokens_per_second": rates[-1] if rates else None,
            "training_tokens": tokens, "training_wall_seconds": train_s,
            "wall_seconds_including_validation": f.get("training_wall_seconds_including_validation")},
        "phases_seconds": {k[len("profile_"):-2]: f[k] for k in f if k.startswith("profile_") and k.endswith("_s")},
        "synchronization": {"host_submissions": f.get("profile_sync_submissions"), "host_wait_ms": f.get("profile_sync_wall_ms"),
                            "host_wait_ms_per_step": (f["profile_sync_wall_ms"] / steps) if steps and "profile_sync_wall_ms" in f else None,
                            "graph_records": f.get("graph_records"), "graph_replays": f.get("graph_replays"),
                            "fused_steps": f.get("fused_steps"), "barriers_elided": f.get("barriers_elided")},
        "kernels": {"selected": selected_kernels(text), "apex_v3_gemm_calls": f.get("apex_v3_calls"),
                    "v31_fp16_calls": f.get("v31_fp16_calls"), "matrix_calls": f.get("matrix_calls"),
                    "profile_kernel_calls": f.get("profile_kernel_calls"),
                    "profile_entries_accepted": len(re.findall(r"kernel_profile_accepted=", text)),
                    "profile_entries_rejected": len(re.findall(r"kernel_profile_rejected=", text))},
        "memory": {"vram_process_usage_peak_bytes": int(vram) if isinstance(vram, float) else unavailable("driver does not expose VK_EXT_memory_budget" if vram == "unavailable" else "not reported by this runtime version"),
                   "allocated_bytes_including_staging": f.get("allocated_bytes_including_staging"),
                   "buffers": f.get("buffers"), "device_allocations": f.get("allocations"), "arena_blocks": f.get("arena_blocks"),
                   "activation_aliases": f.get("activation_aliases")},
        "transfers": {"small_async_uploads": f.get("small_uploads"), "async_checkpoint_snapshots": f.get("async_snapshots"),
                      "direct_checkpoint_snapshots": f.get("direct_snapshots"),
                      "checkpoint_snapshot_seconds": f.get("checkpoint_snapshot_s"), "checkpoint_disk_seconds_overlapped": f.get("checkpoint_disk_s"),
                      "pcie_bytes": unavailable("not counted by the runtime; Vulkan exposes no PCIe counter")},
        "checkpoint_integrity": t.get("checkpoint_integrity"),
    }

def summarize_gemm(rows):
    by = {}
    for r in rows:
        by.setdefault((r["m"], r["n"], r["k"], r["flags"]), []).append(r)
    shapes, families = [], {"fp32": [], "fp16_acc32": [], "fp16_acc16": []}
    pre_v3 = lambda k: k.startswith("v2") or k.startswith("v22")
    for key, rs in sorted(by.items()):
        valid = [r for r in rs if r.get("valid")]
        default = next((r for r in rs if r["kernel"] == "v2_default" and r.get("valid")), None)
        entry = {"m": key[0], "n": key[1], "k": key[2], "flags": key[3]}
        for fam in families:
            cand = [r for r in valid if r.get("precision", "fp32") == fam]
            if cand:
                b = max(cand, key=lambda r: r["gflops"])
                entry[fam] = {"kernel": b["kernel"], "gflops": b["gflops"], "median_ms": b["median_ms"], "relative_mad": b.get("relative_mad"), "timing": b["timing"]}
                families[fam].append(b["gflops"])
        fp32 = [r for r in valid if r.get("precision", "fp32") == "fp32"]
        if fp32 and default:
            best = max(fp32, key=lambda r: r["gflops"])
            old = [r for r in fp32 if pre_v3(r["kernel"])]
            v3 = [r for r in fp32 if r["kernel"].startswith("v3")]
            entry["fp32_best_vs_v2_default"] = best["gflops"] / default["gflops"]
            if old and v3:
                entry["fp32_best_v3_vs_best_pre_v3"] = max(r["gflops"] for r in v3) / max(r["gflops"] for r in old)
        if fp32 and entry.get("fp16_acc16"):
            entry["fp16_acc16_vs_best_fp32"] = entry["fp16_acc16"]["gflops"] / max(r["gflops"] for r in fp32)
        if fp32 and entry.get("fp16_acc32"):
            entry["fp16_acc32_vs_best_fp32"] = entry["fp16_acc32"]["gflops"] / max(r["gflops"] for r in fp32)
        shapes.append(entry)
    def mean(key):
        v = [s[key] for s in shapes if key in s]
        return {"mean_ratio": statistics.mean(v), "max_ratio": max(v), "shapes": len(v)} if v else None
    return {"shapes": shapes,
            "peak_gflops": {fam: (max(v) if v else None) for fam, v in families.items()},
            "fp32_best_vs_v2_default": mean("fp32_best_vs_v2_default"),
            "fp32_best_v3_vs_best_pre_v3": mean("fp32_best_v3_vs_best_pre_v3"),
            "fp16_acc16_vs_best_fp32": mean("fp16_acc16_vs_best_fp32"),
            "fp16_acc32_vs_best_fp32": mean("fp16_acc32_vs_best_fp32"),
            "invalid_kernels": sorted({r["kernel"] for r in rows if not r.get("valid")}),
            "timing_sources": sorted({r["timing"] for r in rows})}

def summarize_matrix(rows, text):
    probes = [r for r in rows if r.get("matrix")]
    verdict = (re.search(r"matrix_verdict=(\S+)", text) or [None, None])[1]
    supported = [r for r in probes if r.get("supported")]
    return {"status": "passed" if verdict else "failed", "verdict": verdict,
            "supported": bool(supported), "results": probes,
            "peak_gflops": max((r["gflops"] for r in supported if r.get("valid")), default=None),
            "note": "Cooperative matrix on RDNA 1 is compiled to FP32-rate v_fma_mix_f32 (no matrix hardware; RGA gfx1010); kept only if measured faster and correct."}

def source_section(package):
    out = {"commit": None, "tree": None, "build": None}
    if not package:
        out["note"] = "no --package given"
        return out
    commit = package / "SOURCE_COMMIT.txt"
    if commit.is_file():
        text = commit.read_text(encoding="utf-8", errors="replace").strip()
        out["commit"] = text.split()[0] if text else None
        out["tree"] = "dirty" if "uncommitted" in text else "clean"
    info = package / "BUILD_INFO.txt"
    if info.is_file():
        out["build"] = dict(line.split("=", 1) for line in info.read_text(encoding="utf-8", errors="replace").splitlines() if "=" in line)
    return out

def build(log_text, gemm_rows, matrix_rows=None, matrix_text="", package=None):
    kinds = [k for k, present in (("gemm_benchmark", gemm_rows), ("training", log_text), ("matrix_probe", matrix_rows)) if present]
    report = {"schema": "biocompute-apex-profile-2",
              "kind": kinds[0] if len(kinds) == 1 else "combined" if kinds else "empty",
              "workloads": {}, "source": source_section(package)}
    if log_text:
        report["device"] = device_section(log_text)
        t = training_section(log_text)
        rows, total = kernel_table(log_text)
        t["kernel_profile"] = {"rows": rows, "serialized_gpu_ms": total if rows else None,
                               "gemm_share": (sum(r["gpu_ms"] for r in rows if r["gemm"]) / total) if total else None,
                               "note": "profile_kernels=1 serializes every dispatch; use for proportions, not throughput." if rows else "kernel profiling not enabled for this run"}
        report["workloads"]["training"] = t
    else:
        report["workloads"]["training"] = {"status": "not_run"}
    if gemm_rows:
        g = summarize_gemm(gemm_rows)
        g["status"] = "passed" if not g["invalid_kernels"] or any(r.get("valid") for r in gemm_rows) else "failed"
        g["rows"] = gemm_rows
        report["workloads"]["gemm_benchmark"] = g
    else:
        report["workloads"]["gemm_benchmark"] = {"status": "not_run"}
    if matrix_rows is not None and (matrix_rows or matrix_text):
        report["workloads"]["matrix_probe"] = summarize_matrix(matrix_rows, matrix_text)
    else:
        report["workloads"]["matrix_probe"] = {"status": "not_run"}
    report["gpu_utilization"] = unavailable("Vulkan does not expose utilization; use matched LibreHardwareMonitor telemetry if authorized")
    report["overall"] = ("failed" if any(w.get("status") == "failed" for w in report["workloads"].values())
                         else "passed" if any(w.get("status") == "passed" for w in report["workloads"].values()) else "not_run")
    return report

def fmt(x, digits=1):
    if x is None:
        return "n/a"
    if isinstance(x, float):
        return f"{x:,.{digits}f}"
    return str(x)

def markdown(r):
    lines = [f"# Apex profile ({r['kind']})", "", f"Overall: **{r['overall']}**", ""]
    src = r["source"]
    lines.append(f"Source: {src.get('commit') or 'unknown'} ({src.get('tree') or 'tree state unknown'})")
    if r.get("device"):
        d = r["device"]
        lines.append(f"Device: {d.get('name')} (driver {fmt(d.get('driver_version'), 0)}, subgroup {fmt(d.get('subgroup_min'), 0)}-{fmt(d.get('subgroup_max'), 0)}, native FP16 {fmt(d.get('native_fp16_available'), 0)})")
    lines.append("")
    lines.append("| Workload | Status |\n|---|---|")
    for name, w in r["workloads"].items():
        lines.append(f"| {name} | {w.get('status')} |")
    g = r["workloads"].get("gemm_benchmark", {})
    if g.get("shapes"):
        lines += ["", "## GEMM throughput (GFLOP/s, best valid kernel per precision)", "",
                  "| M x N x K / flags | FP32 | FP16 acc32 | FP16 acc16 | FP32 best / V2 default |", "|---|---|---|---|---|"]
        for s in g["shapes"]:
            cell = lambda fam: f"{fmt(s[fam]['gflops'])} ({s[fam]['kernel']})" if fam in s else "n/a"
            lines.append(f"| {s['m']} x {s['n']} x {s['k']} / {s['flags']} | {cell('fp32')} | {cell('fp16_acc32')} | {cell('fp16_acc16')} | {fmt(s.get('fp32_best_vs_v2_default'), 2)} |")
        pk = g["peak_gflops"]
        lines += ["", f"Peak: FP32 {fmt(pk['fp32'])}, FP16 acc32 {fmt(pk['fp16_acc32'])}, FP16 acc16 {fmt(pk['fp16_acc16'])} GFLOP/s. Timing: {', '.join(g['timing_sources'])}."]
        for key, label in (("fp32_best_vs_v2_default", "Best FP32 vs V2 default"), ("fp32_best_v3_vs_best_pre_v3", "Best V3 vs best pre-V3"),
                           ("fp16_acc16_vs_best_fp32", "FP16 acc16 vs best FP32"), ("fp16_acc32_vs_best_fp32", "FP16 acc32 vs best FP32")):
            if g.get(key):
                lines.append(f"- {label}: mean {g[key]['mean_ratio']:.3f}x, max {g[key]['max_ratio']:.3f}x over {g[key]['shapes']} shapes")
        if g["invalid_kernels"]:
            lines.append(f"- Invalid kernels (rejected): {', '.join(g['invalid_kernels'])}")
    m = r["workloads"].get("matrix_probe", {})
    if m.get("status") not in (None, "not_run"):
        lines += ["", f"## Cooperative matrix: verdict **{m.get('verdict')}**, supported {m.get('supported')}, peak {fmt(m.get('peak_gflops'))} GFLOP/s"]
    t = r["workloads"].get("training", {})
    if t.get("status") not in (None, "not_run"):
        tp, ls, sy, mem = t["throughput"], t["loss"], t["synchronization"], t["memory"]
        vram = mem["vram_process_usage_peak_bytes"]
        lines += ["", "## Training", "",
                  f"- Status: {t['status']}" + (f" ({t['error']})" if t.get("error") else ""),
                  f"- Precision: {t['precision']}" + (" (fell back to FP32)" if t["precision_fallback"] else ""),
                  f"- Steps: {t['steps']}; loss {fmt(ls['first'], 5)} -> {fmt(ls['last'], 5)}; validation {fmt(ls['validation'], 5)}",
                  f"- Tokens/s: training-only {fmt(tp['training_only_tokens_per_second'])}, end-to-end {fmt(tp['end_to_end_tokens_per_second'])}; {fmt(tp['seconds_per_step'], 4)} s/step",
                  f"- Host submissions {fmt(sy['host_submissions'], 0)}, graph replays {fmt(sy['graph_replays'], 0)}, fused steps {fmt(sy['fused_steps'], 0)}, barriers elided {fmt(sy['barriers_elided'], 0)}",
                  f"- VRAM peak (driver-reported process usage): {fmt(vram / 2**20, 0) + ' MiB' if isinstance(vram, int) else 'unavailable'}"]
        kinds = {}
        for k in t["kernels"]["selected"]:
            kinds.setdefault(k["precision"], set()).add(k["kernel"])
        if kinds:
            lines.append("- Kernels selected: " + "; ".join(f"{p}: {', '.join(sorted(v))}" for p, v in kinds.items()))
    lines += ["", "Values marked n/a or unavailable were not measured. Software Vulkan results are not GPU measurements."]
    return "\n".join(lines) + "\n"

def read_rows(path):
    if not path:
        return [], ""
    text = path.read_text(encoding="utf-8", errors="replace")
    return [json.loads(l) for l in text.splitlines() if l.startswith("{")], text

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--log", type=pathlib.Path)
    p.add_argument("--gemm", type=pathlib.Path)
    p.add_argument("--matrix", type=pathlib.Path)
    p.add_argument("--package", type=pathlib.Path)
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--markdown", type=pathlib.Path)
    a = p.parse_args()
    if not (a.log or a.gemm or a.matrix):
        p.error("Provide --log, --gemm and/or --matrix")
    text = a.log.read_text(encoding="utf-8", errors="replace") if a.log else ""
    gemm, _ = read_rows(a.gemm)
    matrix, mtext = read_rows(a.matrix)
    report = build(text, gemm, matrix if a.matrix else None, mtext, a.package)
    a.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if a.markdown:
        a.markdown.write_text(markdown(report), encoding="utf-8")
    print("Report:", a.out, "overall:", report["overall"])
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
