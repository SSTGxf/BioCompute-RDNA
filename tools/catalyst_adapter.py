"""Apex Adaptive: optional Catalyst integration for BioCompute Apex V3.

Two commands. Neither changes GPU clocks, power or drivers, and Catalyst is optional.

  sweep  Correctness-gated search over the Apex V3 GEMM parameter space (workgroup shape,
         GEMM tile, register blocking, LDS depth, split-K, required subgroup size). Every
         candidate is compiled from shaders/apex_v3_gemm.comp, validated against the scalar
         reference on each shape, then timed with GPU timestamps. Invalid, unsupported or
         slower candidates are rejected. Winners persist in winners.json with the device and
         shader identity; a later sweep re-measures the previous winners and keeps them
         (rollback) whenever no new candidate beats them, and flags regressions.

  plan   Writes Catalyst configurations: an application benchmark comparing the V2.2 full
         control with Apex V3 on measured end-to-end tokens/s (CATALYST_METRICS protocol),
         and a GEMM benchmark of the sweep winner against the built-in V3 kernel.

    python tools/catalyst_adapter.py sweep --build package --out sweep-1 --subgroups 0,32,64
    python tools/catalyst_adapter.py sweep --build package --out sweep-2 --baseline sweep-1/winners.json
    python tools/catalyst_adapter.py plan --build package --out catalyst [--winners sweep-1/winners.json]
    python <Catalyst>/catalyst.py --app-benchmark catalyst/apex-v3-training.json --report result.json
"""
import argparse
import hashlib
import itertools
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time

SINCLAIR = [(1024, 640, 640, 2), (1024, 1920, 640, 2), (1024, 2560, 640, 6), (1024, 640, 2560, 6), (1024, 8000, 640, 2),
            (640, 2560, 1024, 1), (2560, 640, 1024, 1), (640, 640, 1024, 1), (1920, 640, 1024, 1), (8000, 640, 1024, 1),
            (1024, 2560, 640, 0), (1024, 640, 2560, 0), (1024, 640, 640, 0), (1024, 640, 1920, 0), (1024, 640, 8000, 0)]
# Representative subset for the first search stage: square, wide output, deep reduction, transposed A.
STAGE1 = [(1024, 640, 640, 2), (1024, 2560, 640, 6), (1024, 640, 8000, 0), (640, 2560, 1024, 1)]
QUICK = [(68, 76, 84, 0), (36, 260, 520, 6)]

def executable(build, name):
    for folder in (build, build / "Release", build.parent):
        for candidate in (name + ".exe", name):
            path = folder / candidate
            if path.is_file():
                return path.resolve()
    raise FileNotFoundError(f"{name} not found under {build}")

def find_glslc(explicit):
    if explicit:
        return explicit
    sdk = os.environ.get("VULKAN_SDK")
    for path in ([pathlib.Path(sdk) / "Bin" / "glslc.exe", pathlib.Path(sdk) / "bin" / "glslc"] if sdk else []):
        if path.is_file():
            return str(path)
    found = shutil.which("glslc")
    if not found:
        raise FileNotFoundError("glslc not found: install the Vulkan SDK or pass --glslc")
    return found

def sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()

def device_identity(build, device):
    out = subprocess.run([str(executable(build, "biocompute_info"))], capture_output=True, text=True, timeout=120).stdout
    ident = {"index": device}
    for line in out.splitlines():
        m = re.match(r"adapter_index=(\d+) (.*)", line)
        if not m or int(m.group(1)) != device:
            continue
        rest = m.group(2)
        name = re.match(r"device=(.+?) vendor=", rest)
        if name:
            ident["name"] = name.group(1)
        for key in ("vendor", "device_id", "driver", "max_shared_bytes", "max_workgroup_invocations", "subgroup_min", "subgroup_max", "subgroup_required_compute"):
            v = re.search(r"\b" + key + r"=(\S+)", rest)
            if v:
                ident[key] = v.group(1)
    return ident

def space(max_shared, max_invocations):
    """Every variant the shader's contract allows on this device."""
    out = []
    for bm, bn, tm, tn, bk, split in itertools.product((32, 64, 128), (32, 64, 128), (4, 8), (4, 8), (8, 16, 32), (1, 2, 4)):
        if tm > bm or tn > bn:
            continue
        threads = (bm // tm) * (bn // tn)
        if not 64 <= threads <= min(256, max_invocations) or tm * tn > 64:
            continue
        if bk * (bm + bn) * 4 > max_shared:
            continue
        out.append({"bm": bm, "bn": bn, "tm": tm, "tn": tn, "bk": bk, "split": split})
    return out

def name(v, subgroup):
    return f"{v['bm']}x{v['bn']}_t{v['tm']}x{v['tn']}_k{v['bk']}_s{v['split']}_w{subgroup}"

def compile_variant(glslc, shader, v, folder):
    spv = folder / (name(v, 0).rsplit("_w", 1)[0] + ".spv")
    if not spv.exists():
        defines = [f"-D{k.upper()}={v[k]}" for k in ("bm", "bn", "tm", "tn", "bk", "split")]
        r = subprocess.run([glslc, "--target-env=vulkan1.1", "-O", *defines, str(shader), "-o", str(spv)], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError("glslc failed for " + name(v, 0) + ": " + r.stderr[-400:])
    return spv

def measure(tool, build, device, spv, v, subgroup, shape, repeats):
    m, n, k, flags = shape
    if k < v["split"]:
        return {"supported": False, "reason": "k below split"}
    cmd = [str(tool), "variant", str(build), str(device), str(spv), str(v["bm"]), str(v["bn"]), str(v["split"]), str(subgroup), str(repeats), str(m), str(n), str(k), str(flags)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    rows = [json.loads(l) for l in r.stdout.splitlines() if l.startswith("{")]
    if r.returncode == 77 or (rows and rows[-1].get("supported") is False):
        return {"supported": False, "reason": (rows[-1].get("reason") if rows else "unsupported")}
    if not rows:
        return {"supported": True, "valid": False, "reason": "no result; exit %d: %s" % (r.returncode, (r.stdout + r.stderr)[-300:])}
    return rows[-1]

def builtin(tool, build, device, repeats, shapes):
    """Best built-in kernel (V2, V2.2 or the seven V3 configurations) per shape."""
    best = {}
    for shape in shapes:
        r = subprocess.run([str(tool), "bench", str(build), str(device), str(repeats), *map(str, shape)], capture_output=True, text=True, timeout=1800)
        rows = [json.loads(l) for l in r.stdout.splitlines() if l.startswith("{")]
        valid = [x for x in rows if x["valid"]]
        if valid:
            b = max(valid, key=lambda x: x["gflops"])
            best[shape] = {"kernel": b["kernel"], "gflops": b["gflops"], "v2_default_gflops": next((x["gflops"] for x in rows if x["kernel"] == "v2_default"), None)}
    return best

def sweep(a):
    build = a.build.resolve()
    tool = executable(build, "biocompute_apex_v3_gemm")
    shader = (a.shader or next(p for p in (build / "shaders" / "apex_v3_gemm.comp", build.parent / "shaders" / "apex_v3_gemm.comp",
                                           pathlib.Path(__file__).resolve().parent.parent / "shaders" / "apex_v3_gemm.comp") if p.is_file())).resolve()
    glslc = find_glslc(a.glslc)
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    spvdir = out / "variants"
    spvdir.mkdir()
    ident = device_identity(build, a.device)
    shapes = QUICK if a.shapes == "quick" else SINCLAIR
    stage1 = QUICK if a.shapes == "quick" else STAGE1
    subgroups = [int(x) for x in a.subgroups.split(",")]
    variants = space(int(ident.get("max_shared_bytes", 32768)), int(ident.get("max_workgroup_invocations", 256)))
    if a.max_variants:
        variants = variants[:a.max_variants]
    log = (out / "candidates.jsonl").open("w", encoding="utf-8")
    results = {}  # (variant name, shape) -> row
    def evaluate(v, subgroup, shape):
        key = (name(v, subgroup), shape)
        if key not in results:
            spv = compile_variant(glslc, shader, v, spvdir)
            row = {"variant": name(v, subgroup), **v, "subgroup": subgroup, "m": shape[0], "n": shape[1], "k": shape[2], "flags": shape[3],
                   **measure(tool, build, a.device, spv, v, subgroup, shape, a.repeats)}
            results[key] = row
            log.write(json.dumps(row) + "\n")
            log.flush()
        return results[key]
    start = time.time()
    # Stage 1: every variant and subgroup size on representative shapes.
    scored = []
    for v, subgroup in itertools.product(variants, subgroups):
        rows = [evaluate(v, subgroup, s) for s in stage1]
        if any(r.get("supported") is False for r in rows):
            continue
        if not all(r.get("valid") for r in rows):
            continue
        scored.append((sum(r["gflops"] for r in rows), v, subgroup))
    scored.sort(key=lambda x: -x[0])
    finalists = [(v, g) for _, v, g in scored[:a.top]]
    # Previous winners are always re-measured so they can be kept (rollback) on this run.
    previous = {}
    if a.baseline:
        prior = json.loads(a.baseline.read_text(encoding="utf-8"))
        if prior.get("shader_sha256") != sha256(shader):
            print("baseline shader differs: previous winners re-measured but compiled from the current shader", file=sys.stderr)
        for entry in prior.get("winners", []):
            previous[(entry["m"], entry["n"], entry["k"], entry["flags"])] = entry
            v = {k: entry[k] for k in ("bm", "bn", "tm", "tn", "bk", "split")}
            if (v, entry["subgroup"]) not in finalists:
                finalists.append((v, entry["subgroup"]))
    # Stage 2: finalists on every shape.
    reference = builtin(tool, build, a.device, a.repeats, shapes)
    winners, rejected, regressions = [], [], []
    for shape in shapes:
        rows = [evaluate(v, g, shape) for v, g in finalists]
        good = [r for r in rows if r.get("supported") and r.get("valid")]
        rejected += [r["variant"] + " @ %dx%dx%d/%d" % shape for r in rows if r.get("supported") and not r.get("valid")]
        if not good:
            continue
        best = max(good, key=lambda r: r["gflops"])
        entry = {**{k: best[k] for k in ("variant", "bm", "bn", "tm", "tn", "bk", "split", "subgroup", "m", "n", "k", "flags", "gflops", "median_ms", "timing")},
                 "builtin_best": reference.get(shape), "kept_previous": False}
        ref = reference.get(shape)
        entry["speedup_vs_builtin"] = best["gflops"] / ref["gflops"] if ref and ref["gflops"] else None
        old = previous.get(shape)
        if old:
            again = next((r for r in good if r["variant"] == old["variant"]), None)
            if again and again is best:
                entry["kept_previous"] = True
            if old.get("gflops") and best["gflops"] < old["gflops"] * (1 - a.regression):
                regressions.append({"shape": list(shape), "previous_gflops": old["gflops"], "now_gflops": best["gflops"], "variant": best["variant"]})
        # A variant only becomes a winner if it beats every built-in kernel; otherwise built-in stays.
        entry["promote"] = bool(entry["speedup_vs_builtin"] and entry["speedup_vs_builtin"] >= 1 + a.min_gain)
        winners.append(entry)
    log.close()
    report = {"schema": "biocompute-apex-adaptive-1", "device": ident, "shader": str(shader), "shader_sha256": sha256(shader),
              "glslc": glslc, "repeats": a.repeats, "shapes": a.shapes, "subgroups": subgroups, "variants_considered": len(variants) * len(subgroups),
              "stage1_valid": len(scored), "finalists": [name(v, g) for v, g in finalists], "winners": winners,
              "rejected_invalid": sorted(set(rejected)), "regressions": regressions, "baseline": str(a.baseline) if a.baseline else None,
              "elapsed_seconds": time.time() - start,
              "note": "GPU-timestamp kernel timings on this device only. promote=true means the variant beat every built-in kernel by at least min_gain on that shape. Adopting a variant in the runtime is a reviewed source change."}
    (out / "winners.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"winners": len(winners), "promotable": sum(w["promote"] for w in winners), "rejected_invalid": len(report["rejected_invalid"]),
                      "regressions": len(regressions), "report": str(out / "winners.json")}, indent=2))
    return 1 if regressions and a.fail_on_regression else 0

def plan(a):
    build = a.build.resolve()
    apex = executable(build, "biocompute_apex_v2")
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    # Synthetic-batch mode (no corpus, no checkpoint) so Catalyst can repeat each argv freely.
    # Numerical equivalence of V3 and V2.2 is established by tests/test_apex_v3.py and
    # compare_v095.py --v3-experiment; Catalyst measures throughput only.
    common = {"fast_path": 1, "v22": 1, "deep_v22": 1, "graph_replay": 1, "accumulation": 1, "pooled": 1}
    arms = {"baseline": common, "candidate": {**common, "apex_v3": 1, "whole_step": 1}}
    config = {"samples": a.samples, "warmups": 1, "timeout_seconds": 3600, "telemetry": False,
              "metric": {"name": "end_to_end_tokens_per_second", "unit": "tokens/s", "direction": "higher", "work_key": "training_tokens"}}
    for arm, options in arms.items():
        opts = out / f"{arm}-options.txt"
        opts.write_text("".join(f"{k}={v}\n" for k, v in options.items()), encoding="utf-8")
        config[arm] = {"argv": [str(apex), *a.model.split(","), str(a.steps), str(build), str(a.device), "0.1", "0.0003",
                                "--options", str(opts)], "cwd": str(out)}
    (out / "apex-v3-training.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    written = ["apex-v3-training.json"]
    if a.winners:
        report = json.loads(a.winners.read_text(encoding="utf-8"))
        tool = executable(build, "biocompute_apex_v3_gemm")
        pick = max((w for w in report["winners"] if w["promote"]), key=lambda w: w["speedup_vs_builtin"], default=None)
        if pick:
            spv = a.winners.resolve().parent / "variants" / (pick["variant"].rsplit("_w", 1)[0] + ".spv")
            shape = [str(pick[k]) for k in ("m", "n", "k", "flags")]
            gemm = {"samples": a.samples, "warmups": 1, "timeout_seconds": 600, "telemetry": False,
                    "metric": {"name": "gflops", "unit": "GFLOP/s", "direction": "higher", "work_key": "flops"},
                    "baseline": {"argv": [str(tool), "variant", str(build), str(a.device), str(build / "apex_v3_gemm_128x128.spv"), "128", "128", "1", "0", "20", *shape]},
                    "candidate": {"argv": [str(tool), "variant", str(build), str(a.device), str(spv), str(pick["bm"]), str(pick["bn"]), str(pick["split"]), str(pick["subgroup"]), "20", *shape]}}
            (out / "apex-v3-gemm-winner.json").write_text(json.dumps(gemm, indent=2), encoding="utf-8")
            written.append("apex-v3-gemm-winner.json")
    print(json.dumps({"written": [str(out / w) for w in written],
                      "run": "python <Catalyst>/catalyst.py --app-benchmark " + str(out / "apex-v3-training.json") + " --report result.json"}, indent=2))
    return 0

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sweep", help="Correctness-gated Apex V3 GEMM variant search")
    s.add_argument("--build", type=pathlib.Path, required=True, help="Folder with executables and .spv files")
    s.add_argument("--device", type=int, default=0)
    s.add_argument("--out", type=pathlib.Path, required=True)
    s.add_argument("--shader", type=pathlib.Path, help="apex_v3_gemm.comp (default: package or source tree)")
    s.add_argument("--glslc", help="glslc path (default: VULKAN_SDK or PATH)")
    s.add_argument("--shapes", choices=("sinclair", "quick"), default="sinclair")
    s.add_argument("--subgroups", default="0", help="Comma list: 0 = driver default, 32 = wave32, 64 = wave64")
    s.add_argument("--repeats", type=int, default=10)
    s.add_argument("--top", type=int, default=8, help="Finalists carried from stage 1 to all shapes")
    s.add_argument("--max-variants", type=int, default=0)
    s.add_argument("--min-gain", type=float, default=0.03, help="Required speedup over the best built-in kernel to promote")
    s.add_argument("--regression", type=float, default=0.03, help="Relative drop against baseline winners flagged as a regression")
    s.add_argument("--baseline", type=pathlib.Path, help="Previous winners.json to re-measure and keep if still best")
    s.add_argument("--fail-on-regression", action="store_true")
    q = sub.add_parser("plan", help="Write Catalyst benchmark configurations")
    q.add_argument("--build", type=pathlib.Path, required=True)
    q.add_argument("--device", type=int, default=0)
    q.add_argument("--steps", type=int, default=50)
    q.add_argument("--model", default="8,128,640,10,10,8000", help="batch,context,width,heads,layers,vocab (default Sinclair)")
    q.add_argument("--samples", type=int, default=5)
    q.add_argument("--winners", type=pathlib.Path, help="winners.json from sweep, to add a GEMM comparison")
    q.add_argument("--out", type=pathlib.Path, required=True)
    a = p.parse_args()
    if a.command == "sweep":
        if a.repeats < 1 or a.top < 1 or not 0 <= a.min_gain < 1 or not 0 < a.regression < 1:
            p.error("Invalid repeats, top, min-gain or regression")
        return sweep(a)
    if len(a.model.split(",")) != 6 or not all(x.isdigit() for x in a.model.split(",")):
        p.error("--model needs six integers")
    if not 1 <= a.steps <= 100000 or not 3 <= a.samples <= 31:
        p.error("Steps 1..100000 and samples 3..31 (Catalyst limit)")
    return plan(a)

if __name__ == "__main__":
    raise SystemExit(main())
