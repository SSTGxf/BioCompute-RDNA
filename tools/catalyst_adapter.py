"""Apex Adaptive V2: optional Catalyst-driven hardware tuning for BioCompute Apex V3/V3.1.

Nothing here changes GPU clocks, power or drivers, and Catalyst is optional.

  sweep           Correctness-gated search over GEMM kernel variants on this GPU:
                  FP32 (apex_v3_gemm.comp: tile, register blocking, LDS depth, split-K,
                  double-buffered LDS) and FP16 (apex_v31_gemm_f16.comp: tile, register
                  blocking, LDS depth, FP32 or chunked FP16 accumulation), each at the driver
                  default, wave32 or wave64. Every candidate is validated against the reference
                  kernel on every shape before timing; timings are GPU timestamps after a warmup,
                  repeated, with outliers beyond 3 MAD rejected. Built-in V2/V2.2/V3/V3.1
                  kernels are measured on the same shapes, and a variant is only promoted if it
                  beats the best built-in kernel of its precision by --min-gain (V3.1 never
                  displaces a faster V2.2 kernel). With --baseline, previous winners are
                  re-measured and kept if nothing beats them (rollback); drops are flagged.
  export-profile  Writes a runtime kernel profile (kernel_profile=...) from promoted winners,
                  bound to the exact device/driver identity. The runtime revalidates each
                  entry once on first use and falls back to its built-in choice on mismatch.
  plan            Writes Catalyst app-benchmark configs (V2.2 control vs V3.1 arm) on
                  measured end-to-end tokens/s, plus a GEMM winner comparison.

Every sweep result is added to a persistent kernel database (kernel-db.json beside the sweep
folder, or --db) keyed by device identity, shader hash, shape, layout flags, precision,
subgroup size and workgroup configuration.

    python tools/catalyst_adapter.py sweep --build package --out sweep-1 --precisions fp32,fp16 --subgroups 0,32,64
    python tools/catalyst_adapter.py sweep --build package --out sweep-2 --baseline sweep-1/winners.json
    python tools/catalyst_adapter.py export-profile --winners sweep-2/winners.json --out profile
    (then train with apex_v31=1 kernel_profile=profile/kernel-profile.txt)
"""
import argparse
import hashlib
import itertools
import json
import os
import pathlib
import re
import shutil
import statistics
import subprocess
import time

SINCLAIR = [(1024, 640, 640, 2), (1024, 1920, 640, 2), (1024, 2560, 640, 6), (1024, 640, 2560, 6), (1024, 8000, 640, 2),
            (640, 2560, 1024, 1), (2560, 640, 1024, 1), (640, 640, 1024, 1), (1920, 640, 1024, 1), (8000, 640, 1024, 1),
            (1024, 2560, 640, 0), (1024, 640, 2560, 0), (1024, 640, 640, 0), (1024, 640, 1920, 0), (1024, 640, 8000, 0)]
STAGE1 = [(1024, 640, 640, 2), (1024, 2560, 640, 6), (1024, 640, 8000, 0), (640, 2560, 1024, 1)]
QUICK = [(68, 76, 84, 0), (36, 260, 520, 6)]
SHADERS = {"fp32": "apex_v3_gemm.comp", "fp16": "apex_v31_gemm_f16.comp"}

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
    here = pathlib.Path(__file__).resolve().parent  # hardware-test package bundles glslc next to the tools
    for path in (here / "glslc.exe", here / "glslc"):
        if path.is_file():
            return str(path)
    found = shutil.which("glslc")
    if not found:
        raise FileNotFoundError("glslc not found: install the Vulkan SDK or pass --glslc")
    return found

def find_shader(build, precision):
    name = SHADERS[precision]
    for p in (build / "shaders" / name, build.parent / "shaders" / name, pathlib.Path(__file__).resolve().parent.parent / "shaders" / name):
        if p.is_file():
            return p.resolve()
    raise FileNotFoundError(name)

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
        nm = re.match(r"device=(.+?) vendor=", rest)
        if nm:
            ident["name"] = nm.group(1)
        for key in ("vendor", "device_id", "driver", "device_uuid", "driver_uuid", "max_shared_bytes", "max_workgroup_invocations", "subgroup_min", "subgroup_max", "subgroup_required_compute"):
            v = re.search(r"\b" + key + r"=(\S+)", rest)
            if v:
                ident[key] = v.group(1)
    return ident

def space(precision, max_shared, max_invocations, dbufs, flushes):
    """Every variant each shader's contract allows on this device."""
    out = []
    for bm, bn, tm, tn, bk in itertools.product((32, 64, 128), (32, 64, 128), (4, 8), (4, 8), (8, 16, 32)):
        if tm > bm or tn > bn or tm * tn > 64:
            continue
        threads = (bm // tm) * (bn // tn)
        if not 64 <= threads <= min(256, max_invocations):
            continue
        if precision == "fp32":
            for split, dbuf in itertools.product((1, 2, 4), dbufs):
                if bk * (bm + bn) * 4 * (2 if dbuf else 1) <= max_shared:
                    out.append({"precision": "fp32", "bm": bm, "bn": bn, "tm": tm, "tn": tn, "bk": bk, "split": split, "dbuf": dbuf})
        else:
            for flush in flushes:
                if (flush and bk % flush) or bk * (bm + bn) * 2 > max_shared:
                    continue
                out.append({"precision": "fp16", "bm": bm, "bn": bn, "tm": tm, "tn": tn, "bk": bk, "split": 1, "flush": flush})
    return out

def stem(v):
    base = f"{v['precision']}_{v['bm']}x{v['bn']}_t{v['tm']}x{v['tn']}_k{v['bk']}"
    return base + (f"_s{v['split']}_d{v['dbuf']}" if v["precision"] == "fp32" else f"_f{v['flush']}")

def name(v, subgroup):
    return f"{stem(v)}_w{subgroup}"

def compile_variant(glslc, shaders, v, folder):
    spv = folder / (stem(v) + ".spv")
    if not spv.exists():
        keys = ("bm", "bn", "tm", "tn", "bk", "split", "dbuf") if v["precision"] == "fp32" else ("bm", "bn", "tm", "tn", "bk", "flush")
        defines = [f"-D{k.upper()}={v[k]}" for k in keys]
        r = subprocess.run([glslc, "--target-env=vulkan1.1", "-O", *defines, str(shaders[v["precision"]]), "-o", str(spv)], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError("glslc failed for " + stem(v) + ": " + r.stderr[-400:])
    return spv

def robust(samples):
    """Median and relative MAD after rejecting samples beyond 3 scaled MAD of the median."""
    if not samples:
        return None, None, 0
    med = statistics.median(samples)
    mad = statistics.median([abs(x - med) for x in samples]) or 1e-12
    kept = [x for x in samples if abs(x - med) <= 3 * 1.4826 * mad] or samples
    med = statistics.median(kept)
    rel = statistics.median([abs(x - med) for x in kept]) / med if med else None
    return med, rel, len(samples) - len(kept)

def measure(tool, build, device, spv, v, subgroup, shape, repeats):
    m, n, k, flags = shape
    if k < v["split"]:
        return {"supported": False, "reason": "k below split"}
    cmd = [str(tool), "variant", str(build), str(device), str(spv), str(v["bm"]), str(v["bn"]), str(v["split"]), str(subgroup), str(repeats), str(m), str(n), str(k), str(flags)]
    if v["precision"] == "fp16":
        cmd.append("fp16")
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    rows = [json.loads(l) for l in r.stdout.splitlines() if l.startswith("{")]
    if r.returncode == 77 or (rows and rows[-1].get("supported") is False):
        return {"supported": False, "reason": (rows[-1].get("reason") if rows else "unsupported")}
    if not rows:
        return {"supported": True, "valid": False, "reason": "no result; exit %d: %s" % (r.returncode, (r.stdout + r.stderr)[-300:])}
    row = rows[-1]
    row.pop("tuning_identity", None)
    med, rel, rejected = robust(row.get("samples_ms", []))
    if med:
        row["median_ms"], row["relative_mad"], row["outliers_rejected"] = med, rel, rejected
        row["gflops"] = 2.0 * m * n * k / (med * 1e6)
    return row

def builtin(tool, build, device, repeats, shapes):
    """Best built-in kernel per (shape, precision family) and the device's tuning identity."""
    best, identity = {}, None
    for shape in shapes:
        r = subprocess.run([str(tool), "bench", str(build), str(device), str(repeats), *map(str, shape)], capture_output=True, text=True, timeout=1800)
        m = re.search(r"tuning_identity=(\S+)", r.stdout)
        identity = identity or (m.group(1) if m else None)
        rows = [json.loads(l) for l in r.stdout.splitlines() if l.startswith("{")]
        for family in ("fp32", "fp16"):
            valid = [x for x in rows if x["valid"] and x.get("precision", "fp32").startswith(family)]
            if valid:
                b = max(valid, key=lambda x: x["gflops"])
                best[(shape, family)] = {"kernel": b["kernel"], "precision": b.get("precision", "fp32"), "gflops": b["gflops"]}
    return best, identity

def load_db(path):
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"schema": "biocompute-kernel-db-1", "records": {}}

def db_key(identity, shader_sha, v, subgroup, shape):
    m, n, k, flags = shape
    return "|".join([identity or "unknown", shader_sha[:16], f"{m}x{n}x{k}", f"flags{flags}", v["precision"], f"w{subgroup}", stem(v)])

def sweep(a):
    build = a.build.resolve()
    tool = executable(build, "biocompute_apex_v3_gemm")
    precisions = [p for p in a.precisions.split(",") if p]
    shaders = {p: find_shader(build, p) for p in precisions}
    glslc = find_glslc(a.glslc)
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    spvdir = out / "variants"
    spvdir.mkdir()
    ident = device_identity(build, a.device)
    shapes = QUICK if a.shapes == "quick" else SINCLAIR
    stage1 = QUICK if a.shapes == "quick" else STAGE1
    subgroups = [int(x) for x in a.subgroups.split(",")]
    variants = []
    for p in precisions:
        found = space(p, int(ident.get("max_shared_bytes", 32768)), int(ident.get("max_workgroup_invocations", 256)),
                      [int(x) for x in a.dbuf.split(",")], [int(x) for x in a.flush.split(",")])
        variants += found[:a.max_variants] if a.max_variants else found
    reference, tuning_identity = builtin(tool, build, a.device, a.repeats, shapes)
    db_path = (a.db or out.parent / "kernel-db.json").resolve()
    db = load_db(db_path)
    shader_sha = {p: sha256(shaders[p]) for p in precisions}
    log = (out / "candidates.jsonl").open("w", encoding="utf-8")
    results = {}
    def evaluate(v, subgroup, shape):
        key = (name(v, subgroup), shape)
        if key not in results:
            spv = compile_variant(glslc, shaders, v, spvdir)
            row = {"variant": name(v, subgroup), **v, "subgroup": subgroup, "m": shape[0], "n": shape[1], "k": shape[2], "flags": shape[3],
                   **measure(tool, build, a.device, spv, v, subgroup, shape, a.repeats)}
            results[key] = row
            log.write(json.dumps(row) + "\n")
            log.flush()
            db["records"][db_key(tuning_identity, shader_sha[v["precision"]], v, subgroup, shape)] = {
                "device": ident.get("name"), "device_uuid": ident.get("device_uuid"), "driver": ident.get("driver"),
                "variant": row["variant"], "supported": row.get("supported"), "valid": row.get("valid"),
                "median_ms": row.get("median_ms"), "relative_mad": row.get("relative_mad"), "gflops": row.get("gflops"),
                "rel_rms_error": row.get("rel_rms_error"), "timing": row.get("timing"), "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        return results[key]
    start = time.time()
    scored = []
    for v, subgroup in itertools.product(variants, subgroups):
        rows = [evaluate(v, subgroup, s) for s in stage1]
        if any(r.get("supported") is False for r in rows) or not all(r.get("valid") for r in rows):
            continue
        scored.append((sum(r["gflops"] for r in rows), v, subgroup))
    finalists = []
    for p in precisions:  # top N per precision so one precision never crowds out the other
        finalists += [(v, g) for _, v, g in sorted((x for x in scored if x[1]["precision"] == p), key=lambda x: -x[0])[:a.top]]
    previous = {}
    if a.baseline:
        prior = json.loads(a.baseline.read_text(encoding="utf-8"))
        for entry in prior.get("winners", []):
            previous[(entry["m"], entry["n"], entry["k"], entry["flags"], entry["precision"])] = entry
            v = {k: entry[k] for k in ("precision", "bm", "bn", "tm", "tn", "bk", "split")}
            v.update({"dbuf": entry.get("dbuf") or 0} if v["precision"] == "fp32" else {"flush": entry.get("flush") or 0})
            if v["precision"] in precisions and (v, entry["subgroup"]) not in finalists:
                finalists.append((v, entry["subgroup"]))
    winners, rejected, regressions = [], [], []
    for shape, p in itertools.product(shapes, precisions):
        rows = [evaluate(v, g, shape) for v, g in finalists if v["precision"] == p]
        good = [r for r in rows if r.get("supported") and r.get("valid")]
        rejected += [r["variant"] + " @ %dx%dx%d/%d" % shape for r in rows if r.get("supported") and not r.get("valid")]
        if not good:
            continue
        best = max(good, key=lambda r: r["gflops"])
        ref = reference.get((shape, p))
        entry = {**{k: best.get(k) for k in ("variant", "precision", "bm", "bn", "tm", "tn", "bk", "split", "dbuf", "flush", "subgroup", "m", "n", "k", "flags", "gflops", "median_ms", "relative_mad", "outliers_rejected", "rel_rms_error", "timing")},
                 "builtin_best": ref, "kept_previous": False}
        entry["speedup_vs_builtin"] = best["gflops"] / ref["gflops"] if ref and ref["gflops"] else None
        old = previous.get(shape + (p,))
        if old:
            again = next((r for r in good if r["variant"] == old["variant"]), None)
            entry["kept_previous"] = again is best
            if old.get("gflops") and best["gflops"] < old["gflops"] * (1 - a.regression):
                regressions.append({"shape": list(shape), "precision": p, "previous_gflops": old["gflops"], "now_gflops": best["gflops"], "variant": best["variant"]})
        stable = entry["relative_mad"] is None or entry["relative_mad"] <= a.max_mad
        entry["promote"] = bool(entry["speedup_vs_builtin"] and entry["speedup_vs_builtin"] >= 1 + a.min_gain and stable)
        winners.append(entry)
    log.close()
    db_path.write_text(json.dumps(db, indent=1), encoding="utf-8")
    report = {"schema": "biocompute-apex-adaptive-2", "device": ident, "tuning_identity": tuning_identity,
              "shaders": {p: str(shaders[p]) for p in precisions}, "shader_sha256": shader_sha, "glslc": glslc,
              "repeats": a.repeats, "shapes": a.shapes, "precisions": precisions, "subgroups": subgroups,
              "variants_considered": len(variants) * len(subgroups), "stage1_valid": len(scored),
              "finalists": [name(v, g) for v, g in finalists], "winners": winners,
              "rejected_invalid": sorted(set(rejected)), "regressions": regressions, "baseline": str(a.baseline) if a.baseline else None,
              "kernel_db": str(db_path), "elapsed_seconds": time.time() - start,
              "note": "GPU-timestamp kernel timings on this device only (one warmup, outliers beyond 3 MAD rejected). promote=true: beat every built-in kernel of the same precision by min_gain with relative MAD <= max_mad."}
    (out / "winners.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"winners": len(winners), "promotable": sum(w["promote"] for w in winners), "rejected_invalid": len(report["rejected_invalid"]),
                      "regressions": len(regressions), "report": str(out / "winners.json"), "kernel_db": str(db_path)}, indent=2))
    return 1 if regressions and a.fail_on_regression else 0

def export_profile(a):
    report = json.loads(a.winners.read_text(encoding="utf-8"))
    if not report.get("tuning_identity"):
        raise SystemExit("winners.json has no tuning_identity (re-run sweep with this version)")
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    src = a.winners.resolve().parent / "variants"
    lines = ["apex-kernel-profile-1", "identity " + report["tuning_identity"],
             "# precision m n k flags bm bn split subgroup spv   (tools/catalyst_adapter.py export-profile)"]
    count = 0
    for w in report["winners"]:
        if not w.get("promote") and not a.include_unpromoted:
            continue
        v = {k: w.get(k) for k in ("precision", "bm", "bn", "tm", "tn", "bk", "split", "dbuf", "flush")}
        spv = stem(v) + ".spv"
        shutil.copy2(src / spv, out / spv)
        lines.append(f"{w['precision']} {w['m']} {w['n']} {w['k']} {w['flags']} {w['bm']} {w['bn']} {w['split']} {w['subgroup']} {spv}")
        count += 1
    (out / "kernel-profile.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"profile": str(out / "kernel-profile.txt"), "entries": count,
                      "use": "kernel_profile=" + str(out / "kernel-profile.txt") + " with apex_v31=1"}, indent=2))
    return 0

def plan(a):
    build = a.build.resolve()
    apex = executable(build, "biocompute_apex_v2")
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    # Synthetic-batch mode (no corpus, no checkpoint) so Catalyst can repeat each argv freely.
    # Numerical equivalence is established by the test suite and compare_v095.py.
    common = {"fast_path": 1, "v22": 1, "deep_v22": 1, "graph_replay": 1, "accumulation": 1, "pooled": 1}
    candidate = {**common, "apex_v31": 1, "whole_step": 1}
    if a.profile:
        candidate["kernel_profile"] = str(a.profile.resolve())
    arms = {"baseline": common, "candidate": candidate}
    config = {"samples": a.samples, "warmups": 1, "timeout_seconds": 3600, "telemetry": False,
              "metric": {"name": "end_to_end_tokens_per_second", "unit": "tokens/s", "direction": "higher", "work_key": "training_tokens"}}
    for arm, options in arms.items():
        opts = out / f"{arm}-options.txt"
        opts.write_text("".join(f"{k}={v}\n" for k, v in options.items()), encoding="utf-8")
        config[arm] = {"argv": [str(apex), *a.model.split(","), str(a.steps), str(build), str(a.device), "0.1", "0.0003",
                                "--options", str(opts)], "cwd": str(out)}
    (out / "apex-v31-training.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    written = ["apex-v31-training.json"]
    if a.winners:
        report = json.loads(a.winners.read_text(encoding="utf-8"))
        tool = executable(build, "biocompute_apex_v3_gemm")
        pick = max((w for w in report["winners"] if w["promote"]), key=lambda w: w["speedup_vs_builtin"], default=None)
        if pick:
            v = {k: pick.get(k) for k in ("precision", "bm", "bn", "tm", "tn", "bk", "split", "dbuf", "flush")}
            spv = a.winners.resolve().parent / "variants" / (stem(v) + ".spv")
            shape = [str(pick[k]) for k in ("m", "n", "k", "flags")]
            fp16 = ["fp16"] if pick["precision"] == "fp16" else []
            base_spv = build / ("apex_v31_f16_128x128_acc32.spv" if fp16 else "apex_v3_gemm_128x128.spv")
            gemm = {"samples": a.samples, "warmups": 1, "timeout_seconds": 600, "telemetry": False,
                    "metric": {"name": "gflops", "unit": "GFLOP/s", "direction": "higher", "work_key": "flops"},
                    "baseline": {"argv": [str(tool), "variant", str(build), str(a.device), str(base_spv), "128", "128", "1", "0", "20", *shape, *fp16]},
                    "candidate": {"argv": [str(tool), "variant", str(build), str(a.device), str(spv), str(pick["bm"]), str(pick["bn"]), str(pick["split"]), str(pick["subgroup"]), "20", *shape, *fp16]}}
            (out / "apex-gemm-winner.json").write_text(json.dumps(gemm, indent=2), encoding="utf-8")
            written.append("apex-gemm-winner.json")
    print(json.dumps({"written": [str(out / w) for w in written],
                      "run": "python <Catalyst>/catalyst.py --app-benchmark " + str(out / "apex-v31-training.json") + " --report result.json"}, indent=2))
    return 0

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sweep", help="Correctness-gated GEMM variant search")
    s.add_argument("--build", type=pathlib.Path, required=True, help="Folder with executables and .spv files")
    s.add_argument("--device", type=int, default=0)
    s.add_argument("--out", type=pathlib.Path, required=True)
    s.add_argument("--glslc", help="glslc path (default: VULKAN_SDK or PATH)")
    s.add_argument("--shapes", choices=("sinclair", "quick"), default="sinclair")
    s.add_argument("--precisions", default="fp32,fp16")
    s.add_argument("--subgroups", default="0", help="Comma list: 0 = driver default, 32 = wave32, 64 = wave64")
    s.add_argument("--dbuf", default="0,2", help="FP32 LDS double-buffer modes to try (0, 1, 2)")
    s.add_argument("--flush", default="0,16", help="FP16 accumulation: 0 = FP32, N = FP16 folded every N steps")
    s.add_argument("--repeats", type=int, default=10)
    s.add_argument("--top", type=int, default=6, help="Finalists per precision carried to all shapes")
    s.add_argument("--max-variants", type=int, default=0, help="Limit per precision (testing)")
    s.add_argument("--min-gain", type=float, default=0.03)
    s.add_argument("--max-mad", type=float, default=0.05, help="Maximum relative MAD for promotion")
    s.add_argument("--regression", type=float, default=0.03)
    s.add_argument("--baseline", type=pathlib.Path)
    s.add_argument("--db", type=pathlib.Path, help="Persistent kernel database (default: kernel-db.json beside --out)")
    s.add_argument("--fail-on-regression", action="store_true")
    e = sub.add_parser("export-profile", help="Runtime kernel profile from promoted winners")
    e.add_argument("--winners", type=pathlib.Path, required=True)
    e.add_argument("--out", type=pathlib.Path, required=True)
    e.add_argument("--include-unpromoted", action="store_true", help="Testing only: export every winner")
    q = sub.add_parser("plan", help="Write Catalyst benchmark configurations")
    q.add_argument("--build", type=pathlib.Path, required=True)
    q.add_argument("--device", type=int, default=0)
    q.add_argument("--steps", type=int, default=50)
    q.add_argument("--model", default="8,128,640,10,10,8000", help="batch,context,width,heads,layers,vocab (default Sinclair)")
    q.add_argument("--samples", type=int, default=5)
    q.add_argument("--profile", type=pathlib.Path, help="kernel-profile.txt for the candidate arm")
    q.add_argument("--winners", type=pathlib.Path)
    q.add_argument("--out", type=pathlib.Path, required=True)
    a = p.parse_args()
    if a.command == "sweep":
        if a.repeats < 2 or a.top < 1 or not 0 <= a.min_gain < 1 or not 0 < a.regression < 1 or not set(a.precisions.split(",")) <= {"fp32", "fp16"}:
            p.error("Invalid repeats (>=2), top, min-gain, regression or precisions")
        return sweep(a)
    if a.command == "export-profile":
        return export_profile(a)
    if len(a.model.split(",")) != 6 or not all(x.isdigit() for x in a.model.split(",")):
        p.error("--model needs six integers")
    if not 1 <= a.steps <= 100000 or not 3 <= a.samples <= 31:
        p.error("Steps 1..100000 and samples 3..31 (Catalyst limit)")
    return plan(a)

if __name__ == "__main__":
    raise SystemExit(main())
