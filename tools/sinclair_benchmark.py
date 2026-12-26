"""Full Sinclair benchmark: matched V2.2 / V3 / V3.1 arms on the real 54,419,200-parameter model.

Every arm uses the same architecture (B8 T128 D640, 10 layers, 10 heads, vocab 8000), the
same deterministic initial weights (runtime seed), dataset, batch, context, learning-rate
schedule, optimizer, validation workload and checkpoint cadence. Only the Apex switches differ.

Data:
  --synthetic           Deterministic pseudo-random token corpus generated here (LCG, fixed
                        seed). Measures throughput and numerical agreement only: the loss on
                        random tokens says nothing about model quality.
  --train/--val         A real tokenized corpus (.u32) for meaningful training comparison.

Arms (skipped arms are recorded with the reason):
  v22_deep          fast_path v22 deep_v22 graph_replay async_checkpoint   (control)
  v3_gemm           + apex_v3
  v3_full           + apex_v3 whole_step
  v31_performance   + apex_v31 whole_step autotune (fresh tuning cache, cost included)
  v31_adaptive      + apex_v31 whole_step kernel_profile (needs --profile)
  v31_mixed         apex_v31 mixed f16_accumulate dynamic_scale (no graph replay)
  v31_matrix        apex_v31 mixed matrix_auto (cooperative matrix only if measured faster)

Gates (all reported in summary.json): every arm passes; untuned FP32 arms' checkpoints are
bit-identical to the control (V3 keeps the FP32 summation order); tuned/profiled FP32 arms
(which may pick split-K kernels) stay within --tuned-weight-delta and 1e-3 validation loss; mixed arms stay within
--validation-delta of the control's validation loss without FP32 fallback; checkpoint
recovery (resume from the midpoint checkpoint reproduces the uninterrupted control
and V3.1 performance runs bit-for-bit). Runs longer than 100 steps require
--require-passed pointing at a passed 100-step summary.json.

This tool never changes clocks, power or drivers.

    python tools/sinclair_benchmark.py --build package --synthetic --steps 100 --out sinclair-100
    python tools/sinclair_benchmark.py --build package --train train.u32 --val val.u32 --steps 1000 --require-passed sinclair-100/summary.json --out sinclair-1000
"""
import argparse
import array
import json
import os
import pathlib
import subprocess
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from apex_profile_report import training_section  # noqa: E402

MODEL = ["8", "128", "640", "10", "10", "8000"]
BASE = {"fast_path": 1, "v22": 1, "deep_v22": 1, "accumulation": 1, "decay": 0.01, "clip": 1, "pooled": 1}
ARMS = {
    "v22_deep": {"graph_replay": 1, "async_checkpoint": 1},
    "v3_gemm": {"graph_replay": 1, "async_checkpoint": 1, "apex_v3": 1},
    "v3_full": {"graph_replay": 1, "async_checkpoint": 1, "apex_v3": 1, "whole_step": 1},
    "v31_performance": {"graph_replay": 1, "async_checkpoint": 1, "apex_v31": 1, "whole_step": 1, "autotune": 1},
    "v31_adaptive": {"graph_replay": 1, "async_checkpoint": 1, "apex_v31": 1, "whole_step": 1},
    "v31_mixed": {"async_checkpoint": 1, "apex_v31": 1, "mixed": 1, "f16_accumulate": 1, "dynamic_scale": 1},
    "v31_matrix": {"async_checkpoint": 1, "apex_v31": 1, "mixed": 1, "matrix_auto": 1},
}
FP32_ARMS = {"v22_deep", "v3_gemm", "v3_full", "v31_performance", "v31_adaptive"}
# Tuned/profiled arms may select split-K kernels, which sum K in a different (deterministic)
# order: held to a tight tolerance instead of bit-identity.
TUNED_ARMS = {"v31_performance", "v31_adaptive"}

def executable(build, name):
    for folder in (build, build / "Release", build.parent):
        for c in (name + ".exe", name):
            if (folder / c).is_file():
                return (folder / c).resolve()
    raise FileNotFoundError(name)

def synthetic_corpus(path, count, seed, vocab=8000):
    """Deterministic on every platform: 32-bit LCG (Numerical Recipes), tokens mod vocab."""
    data, x = array.array("I"), seed & 0xffffffff
    for _ in range(count):
        x = (1664525 * x + 1013904223) & 0xffffffff
        data.append((x >> 8) % vocab)
    if sys.byteorder != "little":
        data.byteswap()
    path.write_bytes(data.tobytes())

def compare_checkpoints(a, b, chunk=1 << 22):
    """Streaming comparison of two native checkpoints: header equality, differing values, max |diff|."""
    with open(a, "rb") as fa, open(b, "rb") as fb:
        ha, hb = fa.read(56), fb.read(56)
        if ha != hb:
            return {"comparable": False, "reason": "header differs"}
        differing, worst, total = 0, 0.0, 0
        while True:
            x, y = fa.read(chunk), fb.read(chunk)
            if len(x) != len(y):
                return {"comparable": False, "reason": "length differs"}
            if not x:
                break
            if x == y:
                total += len(x) // 4
                continue
            u, v = array.array("f", x), array.array("f", y)
            for p, q in zip(u, v):
                if p != q:
                    differing += 1
                    d = abs(p - q)
                    worst = d if d > worst or d != d else worst
            total += len(u)
    return {"comparable": True, "values": total, "differing_values": differing, "bit_identical": differing == 0, "max_abs_diff": worst}

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--build", type=pathlib.Path, required=True)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--train", type=pathlib.Path)
    p.add_argument("--val", type=pathlib.Path)
    p.add_argument("--profile", type=pathlib.Path, help="kernel-profile.txt for v31_adaptive")
    p.add_argument("--arms", default=",".join(ARMS))
    p.add_argument("--lr", default="0.0003")
    p.add_argument("--dropout", default="0.1")
    p.add_argument("--validation-delta", type=float, default=0.05)
    p.add_argument("--tuned-weight-delta", type=float, default=1e-4, help="Max |weight difference| allowed for tuned FP32 arms")
    p.add_argument("--no-recovery", action="store_true", help="Skip the checkpoint-recovery check")
    p.add_argument("--require-passed", type=pathlib.Path, help="Passed summary.json from a shorter run (required above 100 steps)")
    p.add_argument("--stock-attested", action="store_true", help="Operator attests factory clocks and power (recorded, not verified)")
    p.add_argument("--model", default=",".join(MODEL), help="batch,context,width,heads,layers,vocab (default: Sinclair; smaller only for smoke tests)")
    p.add_argument("--out", type=pathlib.Path, required=True)
    a = p.parse_args()
    model = a.model.split(",")
    if len(model) != 6 or not all(x.isdigit() for x in model):
        p.error("--model needs six integers")
    if a.synthetic == bool(a.train or a.val) or (not a.synthetic and not (a.train and a.val)):
        p.error("Choose --synthetic or both --train and --val")
    if not 2 <= a.steps <= 100000:
        p.error("--steps must be 2..100000")
    if a.steps > 100:
        if not a.require_passed or not a.require_passed.is_file():
            p.error("Runs longer than 100 steps need --require-passed <passed 100-step summary.json>")
        prior = json.loads(a.require_passed.read_text(encoding="utf-8"))
        if not prior.get("gates", {}).get("all_passed"):
            p.error("The --require-passed run did not pass all gates; fix that before an endurance run")
    arms = [x for x in a.arms.split(",") if x]
    unknown = set(arms) - set(ARMS)
    if unknown or "v22_deep" not in arms:
        p.error("Unknown arms %s; v22_deep (control) is required" % sorted(unknown))
    build = a.build.resolve()
    exe = executable(build, "biocompute_apex_v2")
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    if a.synthetic:
        train, val = out / "synthetic-train.u32", out / "synthetic-val.u32"
        vocab = int(model[5])
        synthetic_corpus(train, 1 << 20, 20261226, vocab)
        synthetic_corpus(val, 1 << 16, 7, vocab)
    else:
        train, val = a.train.resolve(), a.val.resolve()
    interval = max(1, a.steps // 2)
    schedule = {"warmup": min(10, a.steps // 2), "schedule": a.steps, "min_lr": 0.00003, "interval": interval}
    summary = {"schema": "biocompute-sinclair-benchmark-1", "data": "synthetic (throughput and agreement only)" if a.synthetic else "real corpus",
               "train": str(train), "val": str(val), "steps": a.steps, "model": dict(zip(("batch", "context", "width", "heads", "layers", "vocab"), map(int, model))), "sinclair_architecture": model == MODEL,
               "lr": a.lr, "dropout": a.dropout, "schedule": schedule, "stock_attested": a.stock_attested,
               "stock_note": "operator attestation only; nothing here reads or changes clocks or power", "device": a.device,
               "arms": {}, "comparisons": {}, "recovery": {}, "gates": {}}
    path = out / "summary.json"
    def save():
        path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    def run(label, options, steps=a.steps, resume=None, cache_from=None):
        opts = out / f"{label}.opts"
        merged = {**BASE, **schedule, **options}
        if merged.get("autotune"):
            # A resumed run reuses the original run's tuning cache so it selects the same kernels.
            merged["cache_file"] = str(out / f"{cache_from or label}-tuning-cache.bin")
        opts.write_text("".join(f"{k}={v}\n" for k, v in merged.items()), encoding="utf-8")
        ckpt = out / f"{label}.bin"
        cmd = [str(exe), *model, str(steps), str(build), str(a.device), a.dropout, a.lr, "--corpus", str(train), str(val), str(ckpt)]
        if resume:
            cmd.append(str(resume))
        start = time.perf_counter()
        with open(out / f"{label}.log", "w", encoding="utf-8") as log:
            r = subprocess.run(cmd + ["--options", str(opts)], stdout=log, stderr=subprocess.STDOUT)
        wall = time.perf_counter() - start
        section = training_section((out / f"{label}.log").read_text(encoding="utf-8", errors="replace"))
        section.update(return_code=r.returncode, process_wall_seconds=wall, options=merged, checkpoint=str(ckpt) if ckpt.exists() else None)
        return section
    for arm in arms:
        if arm == "v31_adaptive" and not a.profile:
            summary["arms"][arm] = {"status": "skipped", "reason": "no --profile (run catalyst_adapter.py sweep + export-profile first)"}
            save()
            continue
        options = dict(ARMS[arm])
        if arm == "v31_adaptive":
            options["kernel_profile"] = str(a.profile.resolve())
        print(f"== {arm}", flush=True)
        summary["arms"][arm] = run(arm, options)
        s = summary["arms"][arm]
        print(f"   {s['status']} e2e={s['throughput']['end_to_end_tokens_per_second']} val={s['loss']['validation']}", flush=True)
        save()
    control = summary["arms"]["v22_deep"]
    for arm, s in summary["arms"].items():
        if arm == "v22_deep" or s.get("status") != "passed" or control.get("status") != "passed":
            continue
        cmp = compare_checkpoints(control["checkpoint"], s["checkpoint"])
        ct, st = control["throughput"], s["throughput"]
        ratio = lambda k: (st[k] / ct[k]) if st.get(k) and ct.get(k) else None
        summary["comparisons"][arm] = {"checkpoint": cmp,
            "validation_delta": (s["loss"]["validation"] - control["loss"]["validation"]) if s["loss"]["validation"] is not None and control["loss"]["validation"] is not None else None,
            "training_only_speedup": ratio("training_only_tokens_per_second"), "end_to_end_speedup": ratio("end_to_end_tokens_per_second"),
            "host_submissions": s["synchronization"]["host_submissions"], "control_host_submissions": control["synchronization"]["host_submissions"]}
        save()
    if not a.no_recovery and control.get("status") == "passed":
        for arm in ("v22_deep", "v31_performance"):
            if summary["arms"].get(arm, {}).get("status") != "passed":
                continue
            mid = out / f"{arm}.bin.step{interval}"
            if not mid.exists():
                summary["recovery"][arm] = {"status": "skipped", "reason": "no midpoint checkpoint"}
                continue
            options = dict(ARMS[arm])
            res = run(arm + "_resumed", options, resume=mid, cache_from=arm)
            cmp = compare_checkpoints(summary["arms"][arm]["checkpoint"], res["checkpoint"]) if res["status"] == "passed" else None
            summary["recovery"][arm] = {"status": res["status"], "resumed_from_step": interval, "checkpoint_integrity": res.get("checkpoint_integrity"),
                                         "matches_uninterrupted": bool(cmp and cmp.get("bit_identical")), "comparison": cmp}
            save()
    ran = {k: v for k, v in summary["arms"].items() if v.get("status") != "skipped"}
    gates = {"all_arms_passed": all(v.get("status") == "passed" for v in ran.values()),
             "fp32_bit_identical": all(summary["comparisons"].get(k, {}).get("checkpoint", {}).get("bit_identical") for k in ran if k in FP32_ARMS - TUNED_ARMS and k != "v22_deep"),
             "fp32_tuned_close": all((summary["comparisons"].get(k, {}).get("checkpoint", {}).get("max_abs_diff", 1) <= a.tuned_weight_delta)
                                     and summary["comparisons"].get(k, {}).get("validation_delta") is not None and abs(summary["comparisons"][k]["validation_delta"]) <= 1e-3 for k in ran if k in TUNED_ARMS),
             "mixed_within_delta": all(c.get("validation_delta") is not None and abs(c["validation_delta"]) <= a.validation_delta and not summary["arms"][k].get("precision_fallback")
                                       for k, c in summary["comparisons"].items() if k not in FP32_ARMS),
             "recovery": all(r.get("matches_uninterrupted") for r in summary["recovery"].values() if r.get("status") != "skipped") if summary["recovery"] else None}
    gates["all_passed"] = all(v is not False for v in gates.values()) and gates["all_arms_passed"]
    summary["gates"] = gates
    summary["note"] = ("Synthetic tokens: throughput and numerical agreement only, not model quality. " if a.synthetic else "") + \
                      "Time to equivalent validation loss needs intermediate validation, which the runtime does not perform; equal-step validation loss and wall time are reported instead."
    save()
    # Human-readable table.
    lines = [f"# Sinclair benchmark, {a.steps} steps ({summary['data']})", "",
             "| Arm | Status | Precision | Train tok/s | E2E tok/s | s/step | Val loss | vs control (E2E) | Checkpoint vs control | VRAM MiB |", "|---|---|---|---|---|---|---|---|---|---|"]
    for arm, s in summary["arms"].items():
        if s.get("status") == "skipped":
            lines.append(f"| {arm} | skipped: {s['reason']} | | | | | | | | |")
            continue
        c = summary["comparisons"].get(arm, {})
        ck = c.get("checkpoint", {})
        ckt = "control" if arm == "v22_deep" else ("bit-identical" if ck.get("bit_identical") else f"max diff {ck.get('max_abs_diff', 'n/a'):.3g}" if ck.get("comparable") else "n/a")
        v = s["memory"]["vram_process_usage_peak_bytes"]
        f = lambda x, d=1: "n/a" if x is None else f"{x:,.{d}f}"
        lines.append(f"| {arm} | {s['status']} | {s['precision']} | {f(s['throughput']['training_only_tokens_per_second'])} | {f(s['throughput']['end_to_end_tokens_per_second'])} | "
                     f"{f(s['throughput']['seconds_per_step'], 4)} | {f(s['loss']['validation'], 5)} | {f(c.get('end_to_end_speedup'), 3)} | {ckt} | {f(v / 2**20, 0) if isinstance(v, int) else 'n/a'} |")
    lines += ["", "Gates: " + ", ".join(f"{k}={v}" for k, v in gates.items()), "", summary["note"]]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    # Checkpoints are large (about 650 MB each); keep only what recovery needs on request.
    for f in out.glob("*.bin*"):
        if f.suffix not in (".txt",) and not f.name.endswith(".fnv1a64") and not f.name.endswith("tuning-cache.bin") and not f.name.endswith(".winners"):
            if os.environ.get("BIOCOMPUTE_KEEP_CHECKPOINTS") != "1":
                f.unlink()
    return 0 if gates["all_passed"] else 2

if __name__ == "__main__":
    raise SystemExit(main())
