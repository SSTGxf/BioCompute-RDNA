"""Apex Tech V4.2 "Project Phoenix" hardware test runner. Python 3.9+, standard library only.

Runs the native trainer, the Phoenix hardware probe and (optionally) the regression suite on
physical adapters and writes a timestamped evidence ZIP. Every number in the evidence comes
from a process that ran on the named adapter; nothing is estimated except MFU, which the
trainer labels as nominal-datasheet based.

  Test-Apex42.cmd --quick
  Test-Apex42.cmd --model 54 --steps 100
  Test-Apex42.cmd --model 147 --steps 100
  Test-Apex42.cmd --dual --steps 100
  Test-Apex42.cmd --tune standard
  Test-Apex42.cmd --full
  Test-Apex42.cmd --regression

Training data is a deterministic synthetic corpus generated in a temporary folder and deleted
afterwards. Checkpoints are deleted after their integrity has been recorded. Logs are scrubbed
of the user's home directory and the working directory before they are archived.
"""
import argparse
import concurrent.futures
import csv
import datetime
import hashlib
import json
import math
import os
import platform
import re
import shutil
import statistics
import math
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sinclair_benchmark import synthetic_corpus  # noqa: E402

VERSION = "4.2.0-phoenix"
PRECISIONS = {"fp32": 1, "mixed32": 2, "packed16": 3}
MODELS = {54: (640, 10, 10), 147: (1024, 16, 11), 350: (1024, 16, 27)}
TINY = (32, 4, 5)  # width, heads, layers; vocab 64, batch 2, context 4 (software Vulkan smoke)
# V4.1 RX 5700 XT baselines supplied with the V4.2 scope (collaborator-reported, Sinclair,
# batch 8, context 128, 100 synthetic steps). Shown beside new results, never mixed into them.
BASELINE_N10 = {
    (54, "fp32"): {"active": 12829, "train": 12107, "e2e": 9308, "sync": 212},
    (54, "mixed32"): {"active": 13020, "train": 12299, "e2e": 9449, "sync": 1837},
    (54, "packed16"): {"active": 4908, "train": 4802, "e2e": 4247, "sync": 1837},
    (147, "fp32"): {"active": 4310, "train": 3384, "e2e": 2726, "checkpoint_s": 13.25},
    (147, "mixed32"): {"active": 5021, "train": 3588, "e2e": 2806, "checkpoint_s": 15.75},
    (147, "packed16"): {"active": 1805, "train": 1566, "e2e": 1399, "checkpoint_s": 15.53},
}
TARGETS = {("n10", 54): (18000, 22000), ("n22", 54): (22000, 28000), ("n21", 54): (38000, 50000),
           ("n10", 147): (7000, 9000), ("n22", 147): (8500, 11000), ("n21", 147): (15000, 20000)}
METRIC_KEYS = ("training_tokens final_loss validation_loss v4_active_tps v4_train_tps end_to_end_tokens_per_second "
               "profile_sync_submissions graph_replays fused_steps profile_checkpoint_s loss_scale overflow_skips "
               "precision_fallbacks phoenix_v5_calls phoenix_select_submissions sync_submissions_excluding_selection "
               "checkpoint_v3_blocking_s checkpoint_v3_transfer_s checkpoint_v3_serialize_s checkpoint_v3_checksum_s "
               "checkpoint_v31_copy_s checkpoint_v31_hash_s checkpoint_v31_sync_s checkpoint_v31_validate_s grouped_inputs attention_replay_saved_bytes zero_transfer_bytes fabric_host_state_bytes trinity_transfer_bytes gemm_v6 checkpoint_v3_snapshot_s checkpoint_v3_bytes phoenix_measured phoenix_rejected phoenix_cache_hits").split()


def scrub(text, extra=()):
    for p in sorted({str(Path.home()), os.getcwd(), *map(str, extra)}, key=len, reverse=True):
        if p and len(p) > 3:
            text = text.replace(p, "<path>")
    return text


def adapters(info):
    cards = {}
    for i, name, vendor, dev in re.findall(r"^adapter_index=(\d+) device=(.*?) vendor=(\d+) device_id=(\d+)", info, re.M):
        cards[int(i)] = {"name": name, "vendor": int(vendor), "device_id": int(dev)}
    for i, rest in re.findall(r"^adapter_index=(\d+) (phoenix_arch=.*)$", info, re.M):
        if int(i) in cards:
            cards[int(i)].update(dict(re.findall(r'(\w+)=("[^"]*"|\S+)', rest)))
    return cards


def nominal(card):
    try:
        return float(card.get("phoenix_nominal_fp32_tflops", 0))
    except ValueError:
        return 0.0


def choose(cards, primary, secondary, dual, allow_any):
    amd = [i for i, c in cards.items() if c["vendor"] == 4098]
    pool = list(cards) if allow_any else amd
    if primary is not None and primary not in cards:
        raise ValueError(f"Adapter {primary} not present: {cards}")
    if secondary is not None and secondary not in cards:
        raise ValueError(f"Adapter {secondary} not present: {cards}")
    if primary is None:
        if not pool:
            raise ValueError("No AMD Vulkan adapter found (use --allow-any-adapter for a software smoke test)")
        # Hardware-aware: the fastest adapter by nominal FP32 peak takes the primary workload.
        primary = max(pool, key=lambda i: (nominal(cards[i]), -i))
    if dual and secondary is None:
        rest = [i for i in pool if i != primary]
        if not rest:
            raise ValueError("--dual needs two adapters")
        secondary = max(rest, key=lambda i: (nominal(cards[i]), -i))
    if dual and primary == secondary:
        raise ValueError("Paired test requires two distinct adapters")
    return primary, (secondary if dual else None)


def compare_variants(base, trial):
    if len(base) != len(trial) or not base:
        raise ValueError("Paired samples required")
    gain = statistics.median(b["end_to_end_tokens_per_second"] / a["end_to_end_tokens_per_second"]
                             for a, b in zip(base, trial))
    delta = max(abs(a[k]-b[k]) for a, b in zip(base, trial) for k in ("validation_loss","final_loss"))
    valid = delta <= .05 and all(r.get("overflow_skips",0)==0 and r.get("precision_fallbacks",0)==0
                                 for r in base + trial)
    return {"median_paired_speedup": gain, "max_loss_delta": delta, "valid": valid,
            "recommended": "v6" if valid and gain >= 1.03 and len(base)>=3 else "v5"}


def file_digest(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_metrics(log):
    values = dict(re.findall(r"(?:^|\s)(\w+)=([^\s]+)", log))
    row = {}
    for k in METRIC_KEYS:
        if k in values:
            try:
                row[k] = float(values[k])
            except ValueError:
                pass
    for k in ("v4_effective_precision", "phoenix_arch_active", "phoenix_arch_detected", "v42_mfu_6n_pct_vs_fp32_peak",
              "v42_mfu_6n_pct_vs_active_precision_peak", "v42_mfu_attention_pct_vs_fp32_peak", "vram_process_usage_peak_bytes"):
        if k in values:
            row[k] = values[k]
    kernels = [dict(zip(("shape", "flags", "precision", "kernel", "source"), m))
               for m in re.findall(r"runtime_kernel=(\S+) flags=(\d+) precision=(\S+) kernel=(\S+) source=(\S+)", log)]
    return row, kernels


def check_run(log, mode, steps, card_name, allow_fallback=False, version=VERSION):
    if not log.rstrip().endswith("PASS"):
        raise ValueError("Run did not finish (no PASS)")
    if f"apex_version={version}" not in log:
        raise ValueError("Wrong binary (apex_version)")
    if card_name and f"device={card_name} vendor=" not in log:
        raise ValueError("Wrong adapter")
    if "precision_fallback=" in log and not allow_fallback:
        raise ValueError("Precision fallback occurred (reported, not silent): " + re.search(r"precision_fallback=.*", log).group(0))
    values = dict(re.findall(r"(?:^|\s)(\w+)=([^\s]+)", log))
    if int(values.get("step", -1)) != steps:
        raise ValueError("Wrong step count")
    if values.get("v4_effective_precision") != mode:
        raise ValueError(f"Effective precision {values.get('v4_effective_precision')} != {mode}")
    if mode != "fp32":
        want = "fp16_acc16" if mode == "packed16" else "fp16_acc32"
        if f"precision={want} " not in log or float(values.get("phoenix_v5_calls", 0)) <= 0:
            raise ValueError("No matching Phoenix V5 half dispatch")


class Runner:
    def __init__(self, args):
        self.args = args
        self.supernova = getattr(args, "supernova", False)
        self.version = "4.3.0-supernova" if self.supernova else VERSION
        tag = "supernova" if self.supernova else "apex42"
        self.build = args.build.resolve()
        self.ext = ".exe" if (self.build / "biocompute_apex_v2.exe").exists() or (self.build / "Release" / "biocompute_apex_v2.exe").exists() else ""
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        self.out = (args.out or Path(f"{tag}-evidence-{stamp}")).resolve()
        self.out.mkdir(parents=True, exist_ok=False)
        self.report = {"apex_version": self.version, "started": stamp, "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
                       "evidence_source": "software_or_tiny" if args.tiny else "physical_adapter_runs", "runs": [], "comparisons": [],
                       "probes": {}, "dual": {}, "tuning": {}, "regression": {}, "checkpoint_integrity": [], "failures": []}
        self.kernels = []
        self.lock = threading.Lock()

    def binary(self, name):
        p = self.build / (name + self.ext)
        return p if p.exists() else self.build / "Release" / (name + self.ext)

    def write(self, name, text):
        (self.out / name).write_text(scrub(text, [self.build]))

    # ---- inventory and identity ----------------------------------------------------------
    def inventory(self):
        info = subprocess.run([str(self.binary("biocompute_info"))], capture_output=True, text=True, timeout=120).stdout
        self.write("inventory.txt", info)
        self.cards = adapters(info)
        if not self.cards:
            raise ValueError("biocompute_info listed no adapters")
        self.primary, self.secondary = choose(self.cards, self.args.primary, self.args.secondary, self.args.dual or self.args.full_dual, self.args.allow_any_adapter or self.args.tiny)
        self.report["adapters"] = self.cards
        self.report["primary"], self.report["secondary"] = self.primary, self.secondary
        root = Path(__file__).resolve().parents[1]
        commit, dirty = "unknown", None
        try:
            commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=30).stdout.strip() or "unknown"
            dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root, capture_output=True, text=True, timeout=30).stdout.strip())
        except (OSError, subprocess.SubprocessError):
            pass
        if commit == "unknown" and (self.build / "SOURCE_COMMIT.txt").exists():
            commit = (self.build / "SOURCE_COMMIT.txt").read_text().strip()
        binaries = {}
        for name in ("biocompute_apex_v2", "biocompute_info", "biocompute_phoenix_probe"):
            p = self.binary(name)
            if p.exists():
                binaries[name] = hashlib.sha256(p.read_bytes()).hexdigest()
        spv = hashlib.sha256()
        for p in sorted(self.build.glob("p5_*.spv")) + (sorted(self.build.glob("v6/p5_*.spv")) if self.supernova else []) + sorted(self.build.glob("phoenix_step.spv")):
            spv.update(p.name.encode()); spv.update(p.read_bytes())
        self.report["build"] = {"commit": commit, "uncommitted_changes": dirty, "binary_sha256": binaries, "phoenix_spirv_sha256": spv.hexdigest(),
                                "python": platform.python_version(), "os": platform.platform(terse=True)}
        if (self.build / "BUILD_INFO.txt").exists():
            self.report["build"]["build_info"] = (self.build / "BUILD_INFO.txt").read_text()

    # ---- one training job ----------------------------------------------------------------
    def job(self, label, index, mode, model, steps, seed=20261226, extra="", resume_from=None, keep_checkpoint=False, allow_fallback=False, interval=None, accumulation=1):
        d = self.out / "runs" / label
        d.mkdir(parents=True)
        if self.args.tiny:
            width, heads, layers = TINY
            dims = ["2", "4", str(width), str(heads), str(layers), "64"]
        else:
            width, heads, layers = MODELS[model]
            dims = ["1" if model == 350 else "8", "128", str(width), str(heads), str(layers), "8000"]
        interval = interval if interval is not None else max(1, steps // 2)
        if self.supernova and mode != "fp32" and self.args.v6:
            extra += "gemm_v6=1\n"
        if self.supernova and (self.args.attention_replay or model == 350):
            extra += "attention_replay=1\n"
        if model == 350:
            extra += f"zero_adam=1\nzero_threads={self.args.zero_threads}\n"
        version_key = "apex_v43" if self.supernova else "apex_v42"
        options = (f"{version_key}={PRECISIONS[mode]}\nwarmup={min(10, steps // 2)}\nschedule={steps}\nmin_lr=0.00003\n"
                   f"interval={interval}\naccumulation={accumulation}\n{extra}")
        (d / "options.txt").write_text(options)
        work = Path(tempfile.mkdtemp(prefix="apex42-", dir=str(self.out)))
        try:
            vocab = 64 if self.args.tiny else 8000
            synthetic_corpus(work / "train", 4096 if self.args.tiny else 1 << 20, seed, vocab)
            synthetic_corpus(work / "val", 1024 if self.args.tiny else 1 << 16, 7, vocab)
            cmd = [str(self.binary("biocompute_apex_v2")), *dims, str(steps), str(self.build), str(index), "0.1", "0.0003",
                   "--corpus", str(work / "train"), str(work / "val"), str(work / "checkpoint")]
            if resume_from:
                cmd.append(str(resume_from))
            cmd += ["--options", str(d / "options.txt")]
            start = time.monotonic()
            p = subprocess.run(cmd, cwd=work, capture_output=True, text=True, timeout=max(1800, steps * 30))
            elapsed = time.monotonic() - start
            log = p.stdout + p.stderr
            self.write(f"runs/{label}/train.log", log)
            if p.returncode:
                raise ValueError(f"{label}: exit code {p.returncode}: " + scrub(log[-400:]))
            check_run(log, mode, steps, self.cards[index]["name"] if not self.args.tiny else None, allow_fallback, self.version)
            row, kernels = parse_metrics(log)
            if self.supernova:
                for key in ("final_loss", "validation_loss", "end_to_end_tokens_per_second"):
                    if not math.isfinite(row.get(key, float("nan"))):
                        raise ValueError(f"{label}: missing or nonfinite {key}")
                if row["end_to_end_tokens_per_second"] <= 0:
                    raise ValueError(f"{label}: invalid throughput")
                if "zero_adam=1" in options and row.get("zero_transfer_bytes", 0) <= 0:
                    raise ValueError("No Zero transfers observed")
                if "trinity_peer=" in options and row.get("trinity_transfer_bytes", 0) <= 0:
                    raise ValueError("No cooperative transfers observed")
                if "gemm_v6=1" in options and row.get("gemm_v6") != 1:
                    raise ValueError("Padded kernel mode missing")
                if "attention_replay=1" in options and row.get("attention_replay_saved_bytes", 0) <= 0:
                    raise ValueError("No attention buffers shared")
            for k in kernels:
                k.update(label=label)
            with self.lock:
                self.kernels += kernels
            ck = work / "checkpoint"
            side = Path(str(ck) + ".fnv1a64")
            integrity = {"label": label, "checkpoint_present": ck.is_file(), "sidecar_present": side.is_file(),
                         "bytes": ck.stat().st_size if ck.is_file() else 0,
                         "sha256": file_digest(ck) if ck.is_file() else None,
                         "resume_verified": "checkpoint_integrity=verified" in log if resume_from else None}
            if self.supernova:
                subprocess.run([str(self.binary("zero_test")), "--verify", str(ck)], check=True, timeout=300)
                integrity["fnv_verified"] = True
                if resume_from and not integrity["resume_verified"]:
                    raise ValueError("Resume checksum not verified")
            if not integrity["checkpoint_present"] or not integrity["sidecar_present"]:
                raise ValueError(f"{label}: missing checkpoint or integrity sidecar")
            with self.lock:
                self.report["checkpoint_integrity"].append(integrity)
            row.update(label=label, adapter=index, adapter_name=self.cards[index]["name"], arch=self.cards[index].get("phoenix_arch", "unknown"),
                       model="tiny" if self.args.tiny else model, mode=mode, steps=steps, seed=seed, process_s=elapsed)
            kept = None
            if keep_checkpoint:
                kept = {}
                for p in work.glob("checkpoint*"):
                    if p.name.startswith("checkpoint") and not p.name.endswith(".partial"):
                        target = self.out / "_keep" / label / p.name
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(p), target)
                        kept[p.name] = target
            print(f"{label}: active {row.get('v4_active_tps', 0):.0f} tok/s, e2e {row.get('end_to_end_tokens_per_second', 0):.0f} tok/s, "
                  f"sync {row.get('profile_sync_submissions', 0):.0f}, val {row.get('validation_loss', float('nan')):.5f}", flush=True)
            with self.lock:
                self.report["runs"].append(row)
            return row, kept
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def compare_v6(self, steps, repeats):
        # Alternate order to reduce bias from thermal drift and driver cache warming.
        for mode in ("mixed32", "packed16"):
            series = {False: [], True: []}
            try:
                for i in range(repeats):
                    for padded in ((False, True) if i % 2 == 0 else (True, False)):
                        self.args.v6 = padded
                        label = f"{mode}_v{6 if padded else 5}_r{i+1}"
                        row, _ = self.job(label, self.primary, mode, self.args.model, steps)
                        series[padded].append(row)
            finally:
                self.args.v6 = False
            self.report["tuning"][mode] = compare_variants(series[False], series[True])
            if not self.report["tuning"][mode]["valid"]:
                self.report["failures"].append(f"{mode}: numerical or overflow gate failed")

    def equivalence(self, steps, trinity):
        """Compare full weight and optimizer tensors, including deterministic resume."""
        base = dict(index=self.primary, mode="fp32", model=self.args.model, steps=steps,
                    keep_checkpoint=True, accumulation=2 if trinity else 1)
        extra = (f"trinity_peer={self.secondary}\n" if trinity else
                 f"zero_adam=1\nzero_threads={self.args.zero_threads}\n")
        label = "trinity" if trinity else "zero"
        _, ref = self.job("serial_reference", **base)
        _, actual = self.job(label, extra=extra, **base)
        check = subprocess.run([str(self.binary("zero_test")), "--compare", str(ref["checkpoint"]),
                                str(actual["checkpoint"])], capture_output=True, text=True, timeout=600)
        self.write("equivalence.txt", check.stdout + check.stderr)
        if check.returncode:
            raise ValueError("Full checkpoint comparison failed. See equivalence.txt")
        half = actual[f"checkpoint.step{steps // 2}"]
        _, resumed = self.job(label+"_resumed", extra=extra, resume_from=half, **base)
        with actual["checkpoint"].open("rb") as a, resumed["checkpoint"].open("rb") as b:
            while True:
                block = a.read(1 << 20)
                if block != b.read(1 << 20):
                    raise ValueError("Resume differs from uninterrupted training")
                if not block:
                    break
        self.report["regression"] = {"mode": label, "equivalence": check.stdout.strip(),
                                     "resume_byte_identical": True}

    # ---- suites --------------------------------------------------------------------------
    def precision_suite(self, model, steps, repeats, tag):
        rows = {}
        for mode in (["fp32"] if self.args.fp32_only else list(PRECISIONS)):
            rows[mode] = [self.job(f"{tag}_{mode}_r{r + 1}", self.primary, mode, model, steps)[0] for r in range(repeats)]
        for mode in rows:
            if mode == "fp32":
                continue
            a, b = rows["fp32"][0], rows[mode][0]
            delta = max(abs(a[k] - b[k]) for k in ("validation_loss", "final_loss"))
            self.report["comparisons"].append({"suite": tag, "mode": mode, "reference": "fp32", "max_loss_delta": delta,
                                               "tolerance": 0.05, "within_tolerance": delta <= 0.05,
                                               "overflow_skips": b.get("overflow_skips", 0)})
        return rows

    def probe(self, index, label):
        model = "tiny" if self.args.tiny else str(self.args.model)
        cmd = [str(self.binary("biocompute_phoenix_probe")), str(self.build), str(index), "--model", model, "--reps", "2" if self.args.tiny else "10",
               "--mib", "8" if self.args.tiny else "256"]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        self.write(f"probe_{label}.log", p.stdout + p.stderr)
        if p.returncode:
            raise ValueError(f"probe {label} failed: " + scrub((p.stdout + p.stderr)[-300:]))
        values = dict(re.findall(r"(probe_\w+)=([^\s]+)", p.stdout))
        gemms = [json.loads(x) for x in re.findall(r"^probe_gemm (\{.*\})$", p.stdout, re.M)]
        best = {}
        for g in gemms:
            if g["status"] != "ok":
                continue
            key = (g["role"], g["precision"])
            if key not in best or g["tflops"] > best[key]["tflops"]:
                best[key] = g
        self.report["probes"][label] = {"adapter": index, "values": values, "gemm_results": len(gemms),
                                        "rejected": sum(g["status"] != "ok" for g in gemms),
                                        "best_by_role_and_precision": {f"{r}|{pr}": g for (r, pr), g in best.items()}}
        with open(self.out / f"probe_{label}_gemm.csv", "w", newline="") as f:
            if gemms:
                w = csv.DictWriter(f, fieldnames=list(gemms[0].keys()))
                w.writeheader()
                w.writerows(gemms)

    def dual(self, steps):
        model = 54 if self.args.tiny else self.args.model
        solo_p = self.job("dual_primary_solo", self.primary, "fp32", model, steps)[0]
        solo_s = self.job("dual_secondary_solo", self.secondary, "fp32", 54, steps, seed=73)[0]
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            t = time.monotonic()
            a = pool.submit(self.job, "dual_primary_pair", self.primary, "fp32", model, steps)
            b = pool.submit(self.job, "dual_secondary_pair", self.secondary, "fp32", 54, steps, 73)
            pair_p, pair_s = a.result()[0], b.result()[0]
            wall = time.monotonic() - t
        drift = {name: max(abs(x[k] - y[k]) for k in ("final_loss", "validation_loss")) for name, x, y in
                 (("primary", pair_p, solo_p), ("secondary", pair_s, solo_s))}
        self.report["dual"] = {
            "kind": "independent jobs on separate adapters (separate processes, data, memory budgets and checkpoints); NOT synchronized data-parallel training and NOT pooled memory",
            "primary": self.primary, "secondary": self.secondary, "wall_s": wall,
            "primary_interference_ratio": pair_p["end_to_end_tokens_per_second"] / solo_p["end_to_end_tokens_per_second"],
            "secondary_interference_ratio": pair_s["end_to_end_tokens_per_second"] / solo_s["end_to_end_tokens_per_second"],
            "per_device_e2e_tps": {"primary": pair_p["end_to_end_tokens_per_second"], "secondary": pair_s["end_to_end_tokens_per_second"]},
            "sum_of_independent_e2e_tps": pair_p["end_to_end_tokens_per_second"] + pair_s["end_to_end_tokens_per_second"],
            "paired_loss_drift": drift, "drift_tolerance": 1e-4}
        if any(v > 1e-4 for v in drift.values()):
            raise ValueError(f"Paired loss drift {drift}")
        for idx, label in ((self.primary, "primary"), (self.secondary, "secondary")):
            self.probe(idx, label)

    def tune(self, mode_name, steps):
        level = {"quick": 1, "standard": 2, "exhaustive": 3}[mode_name]
        model = self.args.model
        cache = self.out / "_keep" / "phoenix-tuning"
        cache.parent.mkdir(parents=True, exist_ok=True)
        result = {}
        for mode in ("mixed32", "packed16"):
            base = self.job(f"tune_{mode}_profile_default", self.primary, mode, model, steps, extra="phoenix_select=0\n")[0]
            tuned = self.job(f"tune_{mode}_{mode_name}", self.primary, mode, model, steps, extra=f"phoenix_select={level}\ncache_file={cache}\n")[0]
            again = self.job(f"tune_{mode}_{mode_name}_cached", self.primary, mode, model, steps, extra=f"phoenix_select={level}\ncache_file={cache}\n")[0]
            result[mode] = {"profile_default_active_tps": base["v4_active_tps"], "tuned_active_tps": tuned["v4_active_tps"],
                            "cached_active_tps": again["v4_active_tps"], "cache_hits": again.get("phoenix_cache_hits", 0),
                            "speedup_vs_default": tuned["v4_active_tps"] / base["v4_active_tps"],
                            "loss_delta_vs_default": max(abs(tuned[k] - base[k]) for k in ("final_loss", "validation_loss")),
                            "rejected_candidates": tuned.get("phoenix_rejected", 0)}
            if again.get("phoenix_cache_hits", 0) <= 0:
                raise ValueError(f"tuning cache for {mode} was not reused")
        profile = Path(str(cache) + ".phoenix")
        if profile.exists():
            self.write("phoenix_tuning_profile.txt", profile.read_text())
        self.report["tuning"] = {"mode": mode_name, "steps": steps, "model": model, "results": result}

    def regression(self, steps):
        reg = {}
        ctest = shutil.which("ctest")
        cache = self.build / "CTestTestfile.cmake"
        if ctest and cache.exists():
            p = subprocess.run([ctest, "--test-dir", str(self.build), "-C", "Release", "--output-on-failure"], capture_output=True, text=True, timeout=7200)
            self.write("ctest.log", p.stdout + p.stderr)
            m = re.search(r"(\d+)% tests passed, (\d+) tests failed out of (\d+)", p.stdout)
            reg["ctest"] = {"returncode": p.returncode, "summary": m.group(0) if m else "unparsed"}
            if p.returncode:
                self.report["failures"].append("ctest: " + reg["ctest"]["summary"])
        else:
            reg["ctest"] = {"skipped": "no CTest build tree (prebuilt package); run from a source build for the full suite"}
        model = 54
        # V4.1 reference vs V4.2 FP32 on the same adapter: same arithmetic, checkpoint V3 vs V4.1 writer.
        a, ka = self.job("reg_v42_fp32", self.primary, "fp32", model, steps, keep_checkpoint=True)
        # Packed resume determinism: run, then resume from the halfway checkpoint.
        cache = self.out / "_keep" / "reg-cache"
        b, kb = self.job("reg_v42_packed", self.primary, "packed16", model, steps, extra=f"cache_file={cache}\n", keep_checkpoint=True)
        half = next((p for n, p in kb.items() if n.startswith("checkpoint.step")), None)
        if half:
            c, kc = self.job("reg_v42_packed_resumed", self.primary, "packed16", model, steps, extra=f"cache_file={cache}\n", resume_from=half, keep_checkpoint=True)
            same = kb["checkpoint"].read_bytes() == kc["checkpoint"].read_bytes()
            reg["packed_resume_bit_identical"] = same
            reg["packed_resume_integrity_verified"] = self.report["checkpoint_integrity"][-1]["resume_verified"]
            if not same:
                self.report["failures"].append("packed resume not bit-identical")
        self.report["regression"] = reg
        self.probe(self.primary, "primary")

    # ---- evidence ------------------------------------------------------------------------
    def finish(self, passed):
        self.report["passed"] = passed and not self.report["failures"]
        self.report["finished"] = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        (self.out / "summary.json").write_text(json.dumps(self.report, indent=2, default=str))
        if self.report["runs"]:
            keys = sorted({k for r in self.report["runs"] for k in r})
            with open(self.out / "results.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
                w.writerows(self.report["runs"])
        if self.kernels:
            with open(self.out / "kernels.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["label", "shape", "flags", "precision", "kernel", "source"])
                w.writeheader()
                w.writerows(self.kernels)
        (self.out / "summary.md").write_text(self.markdown())
        shutil.rmtree(self.out / "_keep", ignore_errors=True)
        archive = Path(str(self.out) + ".zip")
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(self.out.rglob("*")):
                if f.is_file():
                    z.write(f, f.relative_to(self.out))
        print("Evidence:", archive)
        return archive

    def markdown(self):
        r = self.report
        lines = [f"# Apex Tech {self.version} hardware test", "",
                 f"Result: **{'PASS' if r.get('passed') else 'FAIL'}** · evidence source: `{r['evidence_source']}` · commit `{r.get('build', {}).get('commit', 'unknown')}`"
                 + (" (uncommitted changes)" if r.get("build", {}).get("uncommitted_changes") else ""), ""]
        if r.get("adapters"):
            lines += ["| Adapter | Name | Phoenix arch | PCI | Driver |", "|---|---|---|---|---|"]
            for i, c in r["adapters"].items():
                lines.append(f"| {i}{' (primary)' if i == r.get('primary') else ' (secondary)' if i == r.get('secondary') else ''} | {c['name']} | {c.get('phoenix_arch', '?')} | {c.get('pci_location', '?')} | {c.get('driver_info', '?')} |")
            lines.append("")
        groups = {}
        for row in r["runs"]:
            key = re.sub(r"_r\d+$", "", row["label"])
            groups.setdefault(key, []).append(row)
        if groups:
            lines += ["## Training runs (median of repeats; min-max in brackets)", "",
                      "| Run | Adapter | Mode | Model | Steps | n | Active tok/s | Training tok/s | End-to-end tok/s | Sync submissions | Val loss | Overflow skips | Checkpoint blocking s |",
                      "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
            for key, rows in groups.items():
                def med(k):
                    xs = [x[k] for x in rows if isinstance(x.get(k), float)]
                    if not xs:
                        return "n/a"
                    m = statistics.median(xs)
                    return f"{m:,.0f}" + (f" [{min(xs):,.0f}-{max(xs):,.0f}]" if len(xs) > 1 else "")
                x = rows[0]
                lines.append(f"| {key} | {x['adapter']} | {x['mode']} | {x['model']} | {x['steps']} | {len(rows)} | {med('v4_active_tps')} | {med('v4_train_tps')} | "
                             f"{med('end_to_end_tokens_per_second')} | {med('profile_sync_submissions')} | {x.get('validation_loss', float('nan')):.5f} | "
                             f"{x.get('overflow_skips', 0):.0f} | {x.get('checkpoint_v3_blocking_s', float('nan')):.3f} |")
            lines.append("")
            arch = r["adapters"][r["primary"]].get("phoenix_arch") if r.get("adapters") else None
            if arch == "n10" and not self.args.tiny:
                lines += ["V4.1 RX 5700 XT baselines (collaborator-reported, for comparison only):", "",
                          "| Model | Mode | Active | Training | End-to-end | Sync |", "|---|---|---:|---:|---:|---:|"]
                for (m, mode), b in BASELINE_N10.items():
                    lines.append(f"| {m}M | {mode} | {b['active']:,} | {b['train']:,} | {b['e2e']:,} | {b.get('sync', 'n/a')} |")
                lines.append("")
            if arch:
                for (a, m), (t, s) in TARGETS.items():
                    if a == arch:
                        lines.append(f"Engineering target for {m}M active throughput on {arch}: {t:,} (stretch {s:,}) tok/s.")
                lines.append("")
        if r["comparisons"]:
            lines += ["## Numerical comparisons vs FP32", "", "| Suite | Mode | Max loss delta | Tolerance | Within | Overflow skips |", "|---|---|---:|---:|---|---:|"]
            for c in r["comparisons"]:
                lines.append(f"| {c['suite']} | {c['mode']} | {c['max_loss_delta']:.5f} | {c['tolerance']} | {c['within_tolerance']} | {c['overflow_skips']:.0f} |")
            lines.append("")
        if r["probes"]:
            lines += ["## Hardware probe (physical measurements on the named adapter)", ""]
            for label, p in r["probes"].items():
                v = p["values"]
                lines.append(f"- {label} (adapter {p['adapter']}): H2D {float(v.get('probe_h2d_GBps', 'nan')):.2f} GB/s, D2H {float(v.get('probe_d2h_GBps', 'nan')):.2f} GB/s "
                             f"(wall time incl. submission), VRAM copy {float(v.get('probe_vram_copy_read_write_GBps', 'nan')):.1f} GB/s read+write; "
                             f"{p['gemm_results']} GEMM results, {p['rejected']} rejected.")
                for k, g in sorted(p["best_by_role_and_precision"].items()):
                    lines.append(f"  - {k}: {g['kernel']} {g['tflops']:.2f} TFLOPS")
            lines.append("")
        if r["dual"]:
            d = r["dual"]
            lines += ["## Dual adapter (independent jobs)", "", d["kind"], "",
                      f"Interference ratio (paired / solo end-to-end): primary {d['primary_interference_ratio']:.3f}, secondary {d['secondary_interference_ratio']:.3f}. "
                      f"Sum of independent throughputs: {d['sum_of_independent_e2e_tps']:,.0f} tok/s.", ""]
        if r["tuning"]:
            lines += ["## Catalyst/Phoenix tuning", "", "```", json.dumps(r["tuning"], indent=1), "```", ""]
        if r["regression"]:
            lines += ["## Regression", "", "```", json.dumps(r["regression"], indent=1, default=str), "```", ""]
        if r["failures"]:
            lines += ["## Failures", ""] + [f"- {f}" for f in r["failures"]] + [""]
        lines += ["Throughput is measured on the listed adapter. MFU figures in results.csv use nominal datasheet peaks and are estimates.",
                  "Synthetic tokens establish throughput and numerical stability only, not model quality."]
        return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", type=Path, default=Path("build42"))
    ap.add_argument("--out", type=Path)
    ap.add_argument("--quick", action="store_true", help="54M, 10 steps, all precisions, one repeat")
    ap.add_argument("--model", type=int, choices=[54, 147, 350], default=54)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--repeats", type=int)
    ap.add_argument("--dual", action="store_true")
    ap.add_argument("--tune", choices=["quick", "standard", "exhaustive"])
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--regression", action="store_true")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--fp32-only", action="store_true")
    ap.add_argument("--primary", type=int)
    ap.add_argument("--secondary", type=int)
    ap.add_argument("--allow-any-adapter", action="store_true", help="allow non-AMD adapters (software smoke tests)")
    ap.add_argument("--tiny", action="store_true", help="tiny model for software Vulkan smoke tests; not hardware evidence")
    ap.add_argument("--attention-replay", action="store_true", help="Share attention probabilities and recompute during backward")
    ap.add_argument("--supernova", action="store_true")
    ap.add_argument("--v6", action="store_true", help="Padded LDS trial on half precision")
    ap.add_argument("--zero-threads", type=int, default=4)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--compare-v6", action="store_true", help="Matched V5/V6 trials with numerical checks")
    group.add_argument("--zero", action="store_true", help="CPU AdamW equivalence and resume")
    group.add_argument("--trinity", action="store_true", help="Synchronous two-device FP32 equivalence and resume")
    args = ap.parse_args(argv)
    if args.compare_v6 and (not args.supernova or any((args.dual,args.quick,args.full,args.tune,args.probe,
                            args.fp32_only,args.regression,args.v6,args.model==350))):
        ap.error("Use --compare-v6 in a separate Supernova half precision run")
    if args.repeats is not None and args.repeats<1:
        ap.error("Positive repeats required")
    if args.model==350:
        if not args.supernova or any((args.zero,args.trinity,args.v6,args.tiny,args.quick,args.dual,args.full,args.probe,args.regression,args.tune)):
            ap.error("350M is a separate Supernova FP32 capacity test")
        args.fp32_only = True
        args.steps = args.steps or 2
        args.repeats = args.repeats or 1
    if (args.zero or args.trinity or args.v6 or args.attention_replay) and not args.supernova:
        ap.error("Use Test-Supernova.cmd for Supernova features")
    if args.v6 and args.fp32_only:
        ap.error("V6 requires mixed or packed precision")
    if not 1 <= args.zero_threads <= 64:
        ap.error("--zero-threads must be 1..64")
    if args.zero or args.trinity:
        if any((args.dual,args.tune,args.quick,args.full,args.regression,args.probe,args.v6,args.repeats)):
            ap.error("Run equivalence separately from throughput suites")
        if args.steps is None:
            args.steps = 4
        if args.steps < 2:
            ap.error("Equivalence requires two steps or more")
    args.full_dual = args.trinity
    if args.steps is not None and not 1 <= args.steps <= 10000:
        ap.error("steps must be 1..10000")
    runner = Runner(args)
    passed = False
    try:
        runner.inventory()
        if args.full:
            args.full_dual = runner.secondary is not None or len([c for c in runner.cards.values() if c["vendor"] == 4098]) > 1
            if args.full_dual and runner.secondary is None:
                runner.primary, runner.secondary = choose(runner.cards, args.primary, args.secondary, True, args.allow_any_adapter or args.tiny)
        steps = args.steps or (10 if args.quick else 100)
        repeats = args.repeats or (1 if args.quick or args.tiny else 3)
        did = False
        if args.compare_v6:
            runner.compare_v6(steps, repeats)
            did = True
        if args.zero or args.trinity:
            runner.equivalence(steps, args.trinity)
            did = True
        if args.quick or args.full:
            runner.precision_suite(54, args.steps or 10, 1, "quick")
            did = True
        if args.full:
            for m in (54, 147):
                runner.precision_suite(m, args.steps or 100, repeats, f"m{m}")
            runner.tune(args.tune or "standard", args.steps or 100)
            runner.regression(min(args.steps or 20, 20))
            if args.full_dual:
                runner.dual(args.steps or 100)
        else:
            if args.dual:
                runner.dual(steps)
                did = True
            if args.tune:
                runner.tune(args.tune, steps)
                did = True
            if args.regression:
                runner.regression(min(steps, 20))
                did = True
            if args.probe:
                runner.probe(runner.primary, "primary")
                did = True
            if not did:
                runner.precision_suite(args.model, steps, repeats, f"m{args.model}")
        bad = [c for c in runner.report["comparisons"] if not c["within_tolerance"]]
        if bad:
            runner.report["failures"].append(f"half precision outside smoke tolerance: {bad}")
        passed = True
    except Exception as ex:  # recorded in the evidence, then re-raised
        runner.report["failures"].append(scrub(f"{type(ex).__name__}: {ex}"))
        raise
    finally:
        archive = runner.finish(passed)
    if not runner.report["passed"]:
        print("FAILED:", runner.report["failures"])
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
