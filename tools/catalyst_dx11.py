"""Catalyst-compatible automated kernel optimisation for the BioCompute DX11 (and portable Vulkan) backend.

Every candidate runs in its own `biocompute_backend candidate` process, so a compiler failure,
TDR or driver crash rejects one candidate instead of ending the sweep. Gates, in order:

  1. compiles for this device (configuration limits, HLSL cs_5_0 compile)
  2. correct: CPU-reference validation inside the candidate process (NaN-poisoned output)
  3. stable: relative MAD of GPU time <= --max-rel-mad, process exits cleanly
  4. faster: beats the best built-in kernel (F1-F8) on the same shape by --min-gain
  5. reproducible: the top candidates and the baseline are re-measured in fresh processes,
     interleaved; the winner must still beat the baseline and stay within --max-drift

Winners go to a tab-separated kernel cache shared with the native runtime (F9 selection) and
`biocompute_backend tune`, keyed by backend, vendor, device, driver version, kernel source
version, shape and epilogue. Nothing here changes clocks, voltages or drivers.

    python tools/catalyst_dx11.py sweep --exe package/biocompute_backend.exe --backend dx11 --adapter vendor:10de \
        --shapes 1024x1024x1024,1024x2560x640 --level standard --out tune-1
    python tools/catalyst_dx11.py plan --exe package/biocompute_backend.exe --backend dx11 --adapter vendor:10de \
        --cache tune-1/kernel-cache.tsv --shape 1024x1024x1024 --out catalyst-plan
    (then: python catalyst.py --app-benchmark catalyst-plan/app.json --report report.json)
"""
import argparse
import csv
import json
import os
import pathlib
import statistics
import subprocess
import sys
import time

CACHE_HEADER = ("# biocompute-kernel-cache v1\tbackend\tvendor\tdevice\tdriver\tkernel_version\tm\tn\tk\tact\tconfig\tgflops"
                "\tmax_rel_err\trel_mad\tsamples\ttimestamp\tsource")
CACHE_FIELDS = ["backend", "vendor", "device", "driver", "kernel_version", "m", "n", "k", "act", "config", "gflops",
                "max_rel_err", "rel_mad", "samples", "timestamp", "source"]


def device_args(a):
    args = ["--backend", a.backend, "--adapter", a.adapter, "--budget-mib", str(a.budget_mib)]
    if a.allow_software:
        args.append("--allow-software")
    if a.require_hardware:
        args.append("--require-hardware")
    if a.spirv_dir:
        args += ["--spirv-dir", a.spirv_dir]
    if a.cache_dir:
        args += ["--cache-dir", a.cache_dir]
    return args


def bcjson(stdout):
    """Last BCJSON document in a biocompute_backend stdout."""
    doc = None
    for line in stdout.splitlines():
        if line.startswith("BCJSON "):
            try:
                doc = json.loads(line[7:])
            except ValueError:
                pass
    return doc


def run_tool(cmd, timeout):
    started = time.monotonic()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, "timeout after %ds" % timeout, time.monotonic() - started
    doc = bcjson(p.stdout)
    if doc is None:
        return None, "no result (exit %s): %s" % (p.returncode, (p.stderr or p.stdout)[-400:].strip()), time.monotonic() - started
    return doc, "" if p.returncode in (0, 1) else "exit %s" % p.returncode, time.monotonic() - started


def space(a):
    p = subprocess.run([a.exe, "space", "--level", a.level] + device_args(a), capture_output=True, text=True, timeout=300)
    if p.returncode != 0:
        raise SystemExit("space failed: " + p.stderr)
    return json.loads(p.stdout)["configs"]


def measure(a, config, shape, repeats):
    cmd = [a.exe, "candidate", "--kernel", config, "--shapes", shape, "--warmup", str(a.warmup), "--repeats", str(repeats),
           "--max-case-seconds", str(a.max_case_seconds)] + device_args(a)
    if a.act != "none":
        cmd += ["--act", a.act]
    if a.bias:
        cmd.append("--bias")
    doc, err, wall = run_tool(cmd, a.timeout)
    out = {"config": config, "shape": shape, "process_seconds": round(wall, 3)}
    if doc is None:
        out.update(status="crash", verdict="rejected: " + err)
        return out, None
    r = doc["results"][0]
    med, mad = r.get("gpu_ms_median"), r.get("gpu_ms_mad")
    out.update(status=r["status"], gflops=r.get("gflops"), gpu_ms_median=med, max_rel_err=r.get("max_rel_err"),
               rel_mad=(mad / med) if med and mad is not None else None, note=r.get("note", ""), repeats=r.get("repeats"))
    return out, doc


def identity(doc):
    ad = doc["adapter"]
    return {"backend": ad["backend"], "vendor": ad["vendor_id"].replace("0x", ""), "device": ad["device_id"].replace("0x", ""),
            "driver": ad["driver_version"] or "unavailable", "kernel_version": doc["kernel_version"],
            "validation_class": doc["validation_class"], "adapter": ad["name"]}


def load_cache(path):
    rows = {}
    if path and os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip() or line.startswith("#"):
                    continue
                cells = line.rstrip("\r\n").split("\t")
                if len(cells) >= 16:
                    e = dict(zip(CACHE_FIELDS, cells))
                    rows[cache_key(e)] = e
    return rows


def cache_key(e):
    return "|".join(str(e[f]) for f in ("backend", "vendor", "device", "driver", "kernel_version", "m", "n", "k", "act"))


def save_cache(path, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(CACHE_HEADER + "\n")
        for e in rows.values():
            f.write("\t".join(str(e[k]) for k in CACHE_FIELDS) + "\n")
    os.replace(tmp, path)


def sweep(a):
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cache_path = a.cache or str(out / "kernel-cache.tsv")
    cache = load_cache(cache_path)
    configs = space(a)
    if a.max_candidates:
        builtin = [c for c in configs if c["id"].startswith("F")]
        configs = builtin + [c for c in configs if not c["id"].startswith("F")][:a.max_candidates]
    report = {"tool": "catalyst_dx11", "level": a.level, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "gates": {"min_gain": a.min_gain, "max_rel_mad": a.max_rel_mad, "max_drift": a.max_drift, "confirm_top": a.confirm_top},
              "shapes": []}
    rows = []
    ident = None
    for shape in a.shapes.split(","):
        results = []
        for i, c in enumerate(configs):
            r, doc = measure(a, c["config"], shape, a.repeats)
            r["id"] = c["id"]
            if doc and ident is None:
                ident = identity(doc)
                report["identity"] = ident
            if r["status"] != "ok":
                r.setdefault("verdict", "rejected: " + r["status"] + (" " + r.get("note", "") if r.get("note") else ""))
            elif r["rel_mad"] is None or r["rel_mad"] > a.max_rel_mad:
                r["verdict"] = "rejected: unstable timing"
            else:
                r["verdict"] = "valid"
            results.append(r)
            rows.append(r)
            print("%-16s %3d/%d %-46s %-9s %9s GFLOP/s  %s" % (shape, i + 1, len(configs), c["config"], r["status"],
                  "%.2f" % r["gflops"] if r.get("gflops") else "-", r["verdict"]), flush=True)
        valid = [r for r in results if r["verdict"] == "valid"]
        builtins = [r for r in valid if r["id"].startswith("F")]
        entry = {"shape": shape, "candidates": len(results), "valid": len(valid)}
        if not builtins:
            entry["error"] = "no built-in kernel passed; nothing can be promoted"
            report["shapes"].append(entry)
            continue
        baseline = max(builtins, key=lambda r: r["gflops"])
        ranked = sorted(valid, key=lambda r: r["gflops"], reverse=True)[:a.confirm_top]
        if baseline not in ranked:
            ranked.append(baseline)
        # Confirmation: fresh processes, interleaved, so drift affects both sides equally.
        confirm = {r["config"]: [] for r in ranked}
        for _ in range(a.confirm_rounds):
            for r in ranked:
                c, _ = measure(a, r["config"], shape, a.repeats)
                if c["status"] == "ok" and c.get("gflops"):
                    confirm[r["config"]].append(c["gflops"])
        def conf(r):
            v = confirm[r["config"]]
            return statistics.median(v) if len(v) == a.confirm_rounds else None
        base_c = conf(baseline)
        winner, verdict = baseline, "baseline kept (no candidate confirmed faster)"
        for r in ranked:
            c = conf(r)
            if c is None or base_c is None:
                r["confirmation"] = "failed to reproduce"
                continue
            drift = abs(c - r["gflops"]) / r["gflops"]
            r["confirmed_gflops"], r["drift"] = c, drift
            if drift > a.max_drift:
                r["confirmation"] = "rejected: drift %.1f%%" % (100 * drift)
            elif r is not baseline and c >= base_c * (1 + a.min_gain) and c > (conf(winner) or 0):
                winner, verdict = r, "promoted: %.1f%% over %s" % (100 * (c / base_c - 1), baseline["id"])
                r["confirmation"] = "confirmed"
            else:
                r["confirmation"] = "confirmed, not faster than baseline by min-gain" if r is not baseline else "baseline"
        entry.update(baseline=baseline["id"], baseline_config=baseline["config"], baseline_gflops=base_c,
                     winner=winner["config"], winner_id=winner["id"], winner_gflops=conf(winner), verdict=verdict,
                     confirmation=[{k: r.get(k) for k in ("config", "gflops", "confirmed_gflops", "drift", "confirmation")} for r in ranked])
        report["shapes"].append(entry)
        if ident and conf(winner):
            m, n, k = shape.split("x")
            e = {"backend": ident["backend"], "vendor": ident["vendor"], "device": ident["device"], "driver": ident["driver"],
                 "kernel_version": ident["kernel_version"], "m": m, "n": n, "k": k, "act": a.act, "config": winner["config"],
                 "gflops": "%.4f" % conf(winner), "max_rel_err": "%.3g" % (winner.get("max_rel_err") or 0),
                 "rel_mad": "%.4f" % (winner.get("rel_mad") or 0), "samples": a.repeats * (1 + a.confirm_rounds),
                 "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "source": "catalyst"}
            cache[cache_key(e)] = e
        print("%s: %s -> %s" % (shape, verdict, winner["config"]), flush=True)
    if ident and ident["validation_class"] != "physical-hardware":
        report["warning"] = "results come from a %s adapter and are not hardware evidence" % ident["validation_class"]
    save_cache(cache_path, cache)
    report["cache"] = cache_path
    report["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (out / "sweep.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out / "winners.json").write_text(json.dumps([{k: s.get(k) for k in ("shape", "winner", "winner_id", "winner_gflops", "baseline", "baseline_gflops", "verdict")}
                                                  for s in report["shapes"]], indent=2), encoding="utf-8")
    with open(out / "candidates.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["shape", "id", "config", "status", "verdict", "gflops", "gpu_ms_median", "rel_mad", "max_rel_err",
                                          "repeats", "process_seconds", "note"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print("cache: %s\nreport: %s" % (cache_path, out / "sweep.json"))
    return 0 if all("winner" in s for s in report["shapes"]) else 1


def plan(a):
    """Catalyst --app-benchmark configuration: fixed F7 control vs F9 with the tuning cache."""
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    exe = str(pathlib.Path(a.exe).resolve())
    common = ["candidate", "--shapes", a.shape, "--warmup", "2", "--repeats", "20"] + device_args(a)
    baseline = [exe] + common + ["--kernel", "F7"]
    cache = load_cache(a.cache)
    m, n, k = a.shape.split("x")
    hits = [e for e in cache.values() if (e["m"], e["n"], e["k"], e["act"], e["backend"]) == (m, n, k, a.act, a.backend)]
    if len({(e["vendor"], e["device"], e["driver"]) for e in hits}) > 1:
        raise SystemExit("cache has entries for several devices/drivers at %s; pass a per-device cache" % a.shape)
    if not hits:
        raise SystemExit("no cache entry for %s in %s" % (a.shape, a.cache))
    candidate = [exe] + common + ["--kernel", hits[0]["config"]]
    app = {"baseline": {"argv": baseline}, "candidate": {"argv": candidate}, "samples": 9, "warmups": 2, "timeout_seconds": 600, "telemetry": False}
    (out / "app.json").write_text(json.dumps(app, indent=2), encoding="utf-8")
    print("wrote %s (run with Catalyst: python catalyst.py --app-benchmark %s --report report.json)" % (out / "app.json", out / "app.json"))
    print("Note: Catalyst times whole processes (startup, validation, transfers); use sweep.json for kernel GPU time.")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("sweep", "plan"):
        q = sub.add_parser(name)
        q.add_argument("--exe", required=True, help="biocompute_backend executable")
        q.add_argument("--backend", default="dx11")
        q.add_argument("--adapter", default="auto")
        q.add_argument("--allow-software", action="store_true")
        q.add_argument("--require-hardware", action="store_true")
        q.add_argument("--budget-mib", type=int, default=1024)
        q.add_argument("--spirv-dir")
        q.add_argument("--cache-dir")
        q.add_argument("--out", required=True)
        q.add_argument("--act", default="none", choices=("none", "relu", "gelu"))
        q.add_argument("--bias", action="store_true")
    s = sub.choices["sweep"]
    s.add_argument("--shapes", default="1024x1024x1024,1024x640x640,1024x2560x640,2048x2048x2048")
    s.add_argument("--level", default="quick", choices=("quick", "standard", "exhaustive"))
    s.add_argument("--repeats", type=int, default=7)
    s.add_argument("--warmup", type=int, default=2)
    s.add_argument("--max-case-seconds", type=float, default=8)
    s.add_argument("--timeout", type=int, default=300)
    s.add_argument("--min-gain", type=float, default=0.03)
    s.add_argument("--max-rel-mad", type=float, default=0.05)
    s.add_argument("--max-drift", type=float, default=0.10)
    s.add_argument("--confirm-top", type=int, default=3)
    s.add_argument("--confirm-rounds", type=int, default=2)
    s.add_argument("--max-candidates", type=int, default=0, help="limit generated (non built-in) candidates")
    s.add_argument("--cache", help="kernel cache TSV to update (default OUT/kernel-cache.tsv)")
    q = sub.choices["plan"]
    q.add_argument("--cache", required=True)
    q.add_argument("--shape", required=True)
    a = p.parse_args(argv)
    return sweep(a) if a.cmd == "sweep" else plan(a)


if __name__ == "__main__":
    sys.exit(main())
