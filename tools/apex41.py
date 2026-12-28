"""Apex 4.1 hardware qualification. Python 3.9+, standard library only."""
import argparse
import concurrent.futures
import hashlib
import json
import math
from pathlib import Path
from sinclair_benchmark import synthetic_corpus
import re
import subprocess
import tempfile
import time
import zipfile


def adapters(log):
    return {int(i): name for i, name in re.findall(
        r"^adapter_index=(\d+) device=(.*?) vendor=4098 ", log, re.M)}


def select(cards, index, model):
    if index is not None:
        if index not in cards:
            raise ValueError("AMD adapter missing: " + str(index))
        return index
    hits = [i for i, name in cards.items() if model in name]
    if len(hits) != 1:
        raise ValueError(f"Need one {model} or explicit index. Found {cards}")
    return hits[0]


def metrics(log, mode, steps, name):
    values = dict(re.findall(r"(?:^|\s)(\w+)=([^\s]+)", log))
    if not log.rstrip().endswith("PASS") or "precision_fallback=" in log:
        raise ValueError("Incomplete run or precision fallback")
    if f"device={name} vendor=4098 " not in log or "apex_version=4.1.0-alpha1" not in log:
        raise ValueError("Wrong adapter or binary")
    if "RX 6950 XT" in name and values.get("v41_target") != "n21":
        raise ValueError("N21 path inactive")
    if int(values["step"]) != steps or values["v4_effective_precision"] != mode:
        raise ValueError("Wrong steps or precision")
    if mode == "fp32":
        if int(values["fused_steps"]) != steps:
            raise ValueError("Missing fused steps")
    else:
        precision = "fp16_acc16" if mode == "packed16" else "fp16_acc32"
        if int(values["v31_fp16_calls"]) <= 0 or f"precision={precision} " not in log:
            raise ValueError("No matching half dispatch")
    keys = ("training_tokens final_loss validation_loss v4_active_tps v4_train_tps "
            "end_to_end_tokens_per_second loss_scale_retries profile_sync_submissions "
            "graph_replays v31_fp16_calls async_snapshots profile_checkpoint_s")
    row = {k: float(values[k]) for k in keys.split()}
    if not all(map(math.isfinite, row.values())) or row["end_to_end_tokens_per_second"] <= 0:
        raise ValueError("Invalid metrics")
    return row


def run(args):
    build = args.build.resolve()
    ext = ".exe" if (build / "biocompute_info.exe").exists() else ""
    def binary(name):
        path = build / (name + ext)
        return path if path.exists() else build / "Release" / (name + ext)

    info = subprocess.check_output([binary("biocompute_info")], text=True)
    cards = adapters(info)
    print(cards, flush=True)
    primary = select(cards, args.primary, "RX 6950 XT")
    secondary = select(cards, args.secondary, "RX 6700 XT") if args.dual else None
    if primary == secondary:
        raise ValueError("Paired test requires two distinct adapters")
    out = Path(tempfile.mkdtemp(prefix="apex41-", dir=".")).resolve()
    print(out, flush=True)
    (out / "inventory.txt").write_text(info)
    exe = binary("biocompute_apex_v2")
    report = dict(steps=args.steps, model=args.model, cards=cards, primary=primary,
                  secondary=secondary, synthetic=True, runs={}, paired={},
                  binary_sha256=hashlib.sha256(exe.read_bytes()).hexdigest())

    def job(index, mode, label, model, seed):
        d = out / label
        d.mkdir()
        width, heads, layers = (640, 10, 10) if model == 54 else (1024, 16, 11)
        budget = 14336 if "RX 6950 XT" in cards[index] else 6144
        opt = d / "options.txt"
        preset = ("fp32", "mixed32", "packed16").index(mode) + 1
        opt.write_text(f"apex_v4={preset}\nbudget_mib={budget}\nwarmup={min(10,args.steps//2)}\nschedule={args.steps}\n"
                       f"min_lr=0.00003\ninterval={max(1,args.steps//2)}\naccumulation=1\n")
        log = d / "train.log"
        with tempfile.TemporaryDirectory(dir=d) as work:
            tmp = Path(work)
            synthetic_corpus(tmp/"train", 1 << 20, seed)
            synthetic_corpus(tmp/"val", 1 << 16, 7)
            cmd = [exe, 8, 128, width, heads, layers, 8000, args.steps, build, index,
                   "0.1", "0.0003", "--corpus", tmp/"train", tmp/"val", tmp/"checkpoint",
                   "--options", opt]
            start = time.monotonic()
            with log.open("w") as stream:
                subprocess.run(list(map(str, cmd)), cwd=tmp, stdout=stream,
                               stderr=subprocess.STDOUT, check=True, timeout=3600)
            elapsed = time.monotonic() - start
            row = metrics(log.read_text(), mode, args.steps, cards[index])
            if not (tmp/"checkpoint").is_file() or not (tmp/"checkpoint.fnv1a64").is_file():
                raise ValueError("Missing checkpoint or sidecar")
            row.update(adapter=index, model=model, mode=mode, seed=seed, process_s=elapsed)
            print(label, row["end_to_end_tokens_per_second"], flush=True)
            return row

    runs = report["runs"]
    try:
        for mode in (["fp32"] if args.fp32_only else ["fp32", "mixed32", "packed16"]):
            row = job(primary, mode, mode, args.model, 20261226)
            runs[mode] = row
            delta = max(abs(row[k]-runs["fp32"][k]) for k in ("validation_loss", "final_loss"))
            row["max_loss_delta"] = delta
            row["within_tolerance"] = delta <= 0.05 and row["loss_scale_retries"] == 0
        if args.dual:
            runs["secondary_solo"] = job(secondary, "fp32", "secondary_solo", 54, 73)
            with concurrent.futures.ThreadPoolExecutor(2) as pool:
                t = time.monotonic()
                a = pool.submit(job, primary, "fp32", "primary_pair", args.model, 20261226)
                b = pool.submit(job, secondary, "fp32", "secondary_pair", 54, 73)
                runs["primary_pair"], runs["secondary_pair"] = a.result(), b.result()
                wall = time.monotonic()-t
            report["paired"] = dict(wall_s=wall, primary_tps_ratio=
                runs["primary_pair"]["end_to_end_tokens_per_second"]/runs["fp32"]["end_to_end_tokens_per_second"])
            for pair, solo in (("primary_pair","fp32"), ("secondary_pair","secondary_solo")):
                if any(abs(runs[pair][k]-runs[solo][k]) > 0.0001 for k in ("final_loss","validation_loss")):
                    raise ValueError("Paired loss drift: "+pair)
        if not all(row.get("within_tolerance", True) for row in runs.values()):
            raise ValueError("Half precision outside smoke-test tolerance")
        report["passed"] = True
    finally:
        report.setdefault("passed", False)
        (out/"summary.json").write_text(json.dumps(report, indent=2))
        with zipfile.ZipFile(str(out)+".zip", "w", zipfile.ZIP_DEFLATED) as archive:
            for f in out.rglob("*"):
                if f.name in {"train.log", "options.txt", "summary.json", "inventory.txt"}:
                    archive.write(f, f.relative_to(out))
        print("Evidence:", str(out)+".zip")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=Path("build41"))
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--model", type=int, choices=[54,147], default=54)
    parser.add_argument("--primary", type=int)
    parser.add_argument("--secondary", type=int)
    parser.add_argument("--dual", action="store_true")
    parser.add_argument("--fp32-only", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.steps <= 10000:
        parser.error("steps must be 1..10000")
    run(args)
