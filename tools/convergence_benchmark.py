#!/usr/bin/env python3
"""RDNA1 batch screening. Dry plan by default, explicit --execute for GPU work.

Runs serially, never changes clocks/drivers, and never promotes a kernel or
claims endurance. Uses a live driver budget guard plus a conservative absolute
allocation ceiling. Synthetic token validation is a numerical smoke only.
"""
import argparse
import hashlib
import json
import math
import re
import statistics
import struct
import subprocess
import tempfile
from pathlib import Path

MODES = {"fp32": 1, "mixed32": 2, "packed16": 3}
BATCHES = (8, 12, 16, 24, 32)

def batch_plan(batches, context=128):
    if not 1 <= context <= 128:
        raise ValueError("context must be 1..128")
    if not batches or any(type(b) is not int or not 1 <= b <= 32 or b*context > 4096 for b in batches):
        raise ValueError("batch must be 1..32 and batch*context <= 4096")
    return sorted(set(batches))

def fields(log):
    return dict(re.findall(r"(?:^|\s)(\w+)=([^\s]+)", log))

def parse_run(log, mode, batch, steps):
    v = fields(log)
    def num(key):
        x = float(v[key])
        if not math.isfinite(x):
            raise ValueError("nonfinite " + key)
        return x
    if not log.rstrip().endswith("PASS") or v.get("v4_effective_precision") != mode:
        raise ValueError("missing PASS or wrong effective precision")
    if v.get("phoenix_arch_active") != "n10" or not re.search(r"device=.*RX 5700 XT.* vendor=4098\b", log):
        raise ValueError("wrong physical adapter")
    if int(v["step"]) != steps or num("training_tokens") != batch*128*steps:
        raise ValueError("incomplete or mismatched workload")
    if any(num(k) != 0 for k in ("loss_scale_retries", "precision_fallbacks", "overflow_skips")):
        raise ValueError("precision fallback, retry or skipped step")
    if mode != "fp32" and num("phoenix_v5_calls") <= 0:
        raise ValueError("missing half kernel calls")
    cap = num("convergence_allocation_cap_bytes")
    allocated = num("allocated_bytes_including_staging")
    peak = num("vram_process_usage_peak_bytes")
    budget = num("convergence_vram_budget_bytes")
    if not 0 < allocated <= cap or not 0 < peak <= budget or cap <= 0:
        raise ValueError("memory guard or driver usage check failed")
    train, e2e, loss = (num(k) for k in ("v4_train_tps", "end_to_end_tokens_per_second", "validation_loss"))
    if min(train, e2e) <= 0 or loss < 0 or num("final_loss") < 0:
        raise ValueError("invalid run metrics")
    return dict(batch=batch, train_tps=train, e2e_tps=e2e, validation_loss=loss,
                allocated_bytes=allocated, driver_usage_peak_bytes=peak, budget_bytes=budget,
                allocation_cap_bytes=cap, checkpoint_s=num("profile_checkpoint_s"),
                status="screen_pass")

def select_batch(rows, batches, repeats, tolerance=0.02):
    """Require all repetitions and baseline; maximize median end-to-end TPS."""
    if repeats < 1 or tolerance < 0:
        raise ValueError("invalid selection gate")
    grouped = {b: [r for r in rows if r["batch"] == b and r["status"] == "screen_pass"] for b in batches}
    base = grouped.get(8, [])
    if len(base) != repeats:
        return None
    limit = max(r["validation_loss"] for r in base) + tolerance
    eligible = []
    for b, runs in grouped.items():
        if len(runs) == repeats and all(r["validation_loss"] <= limit for r in runs):
            eligible.append((statistics.median(r["e2e_tps"] for r in runs), -b))
    return -max(eligible)[1] if eligible else None

def binary(build, name):
    for folder in (build, build/"Release"):
        for suffix in (".exe", ""):
            p = folder/(name+suffix)
            if p.is_file():
                return p.resolve()
    raise FileNotFoundError(name)

def corpus(path, count, seed):
    # Identical LCG used by Sinclair benchmark tooling.
    x = seed
    with path.open("wb") as f:
        for _ in range(count):
            x = (1664525*x+1013904223)&0xffffffff
            f.write(struct.pack("<I", (x>>8)%8000))

def run(args, batches, out, report):
    exe = binary(args.build, "biocompute_apex_v2")
    info = subprocess.run([str(binary(args.build, "biocompute_info"))], capture_output=True, text=True, timeout=60, check=True).stdout
    (out/"inventory.log").write_text(info, encoding="utf-8")
    if not re.search(rf"^adapter_index={args.device} device=.*RX 5700 XT.* vendor=4098\b", info, re.M):
        raise ValueError("selected adapter is not RX 5700 XT")
    report["binary_sha256"] = hashlib.sha256(exe.read_bytes()).hexdigest()
    shader_hash = hashlib.sha256()
    for p in sorted(args.build.glob("*.spv")):
        shader_hash.update(p.name.encode())
        shader_hash.update(p.read_bytes())
    report["shader_sha256"] = shader_hash.hexdigest()
    with tempfile.TemporaryDirectory(prefix="convergence-", dir=out) as tmp:
        work = Path(tmp)
        corpus(work/"train.u32", 1<<20, 20261226)
        corpus(work/"val.u32", 1<<16, 7)
        for b in batches:
            for rep in range(args.repeats):
                label = f"b{b}-r{rep+1}"
                opt = out/(label+".opts")
                opt.write_text(f"apex_v42={MODES[args.precision]}\nvram_guard=1\nbudget_mib={args.budget_mib}\nwarmup={min(10,args.steps//2)}\nschedule={args.steps}\nmin_lr=0.00003\ninterval={max(1,args.steps//2)}\n", encoding="utf-8")
                ck = work/(label+".bin")
                cmd = [str(exe), str(b), "128", "640", "10", "10", "8000", str(args.steps),
                       str(args.build), str(args.device), "0.1", "0.0003", "--corpus",
                       str(work/"train.u32"), str(work/"val.u32"), str(ck), "--options", str(opt)]
                logpath = out/(label+".log")
                with logpath.open("w", encoding="utf-8") as log:
                    p = subprocess.run(cmd, cwd=work, stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout)
                log = logpath.read_text(encoding="utf-8", errors="replace")
                if p.returncode:
                    # Abort on device loss, telemetry failure or any unexpected failure; only a
                    # deliberate allocation-ceiling rejection is a safe batch-screen rejection.
                    if "Configured allocation budget exceeded" in log:
                        report["rows"].append(dict(batch=b, repeat=rep+1, status="budget_rejected"))
                        break
                    raise RuntimeError(f"{label} failed: exit {p.returncode}; see {logpath.name}")
                row = parse_run(log, args.precision, b, args.steps)
                if not ck.is_file() or not Path(str(ck)+".fnv1a64").is_file():
                    raise ValueError("missing checkpoint or integrity sidecar")
                row["repeat"] = rep+1
                report["rows"].append(row)
                for file in work.glob(label+".bin*"):
                    file.unlink()
            if b == 8 and len([r for r in report["rows"] if r["batch"] == 8 and r["status"] == "screen_pass"]) != args.repeats:
                raise ValueError("baseline batch 8 failed; stopping")
    report["selected_batch"] = select_batch(report["rows"], batches, args.repeats)
    if report["selected_batch"] is None:
        raise ValueError("no eligible candidate")

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build", type=Path, default=Path("build"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--precision", choices=MODES, default="fp32")
    p.add_argument("--batches", nargs="+", type=int, default=BATCHES)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--budget-mib", type=int, default=6144)
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--execute", action="store_true")
    args = p.parse_args(argv)
    batches = batch_plan(args.batches)
    if 8 not in batches or not 1 <= args.steps <= 1000 or not 1 <= args.repeats <= 5 or not 1 <= args.budget_mib <= 7168 or args.device < 0 or args.timeout < 1:
        p.error("require batch 8, steps 1..1000, repeats 1..5, budget 1..7168 MiB, valid device and timeout")
    args.build = args.build.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    report = dict(classification="physical_pending", mode="screen_only", precision=args.precision,
                  batches=batches, steps=args.steps, repeats=args.repeats, budget_mib=args.budget_mib,
                  rows=[], selected_batch=None, status="plan", validation="synthetic; fixed steps, unequal token counts",
                  notes="No thermal control, no release qualification; use external telemetry/thermal guard.")
    try:
        if args.execute:
            report["status"] = "running"
            run(args, batches, out, report)
            report["status"] = "screen_complete"
    except (Exception, KeyboardInterrupt) as e:
        report["status"] = "aborted"
        report["error"] = str(e)
        return 1
    finally:
        (out/"report.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
