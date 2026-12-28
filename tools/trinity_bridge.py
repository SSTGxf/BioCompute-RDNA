"""BioCompute <-> Trinity Network bridge (distributed DX11/Vulkan benchmark workers).

Trinity's security model is preserved: this tool opens no port, stores no credentials and sends
no command text to workers. It talks to the Trinity host only through Trinity's own CLI
(`python -m trinity ... --config control.json`, operator token stays in that file), and a worker
can only run BioCompute job profiles its owner approved locally with fixed absolute arguments.

  profiles   (on the worker, e.g. the i7-4790 / GTX 570) write the Trinity profile fragment with
             absolute paths into this package; merge it into the worker config and restart it
  install-task  (on the worker) print the scheduled-task command that starts the Trinity worker at
             boot without an RDP session (review it, then run it yourself)
  discover   (on the host) list nodes, which BioCompute profiles each advertises, and, with
             --probe, run biocompute_capabilities on each to report backends, GPUs and memory
  run        (on the host) queue a profile on a node, report progress, cancel on Ctrl+C, retry
             failed or lost jobs, and synchronise the result into the local benchmark history
  history    list synchronised results

Independent workloads only (one benchmark per worker); no synchronised training across Ethernet.
"""
import argparse
import json
import os
import pathlib
import subprocess
import sys
import time

PROFILE_PREFIX = "biocompute_"
# GTX 570 SC per the project scope: 480 cores x 2 FLOP x 1594 MHz shader clock = 1530.24 GFLOP/s
# Fixed argument sets. Shapes are split so each job fits Trinity's 3600 s profile limit.
SUITE_A = "128x128x128,256x256x256,512x512x512,768x768x768,1024x1024x1024,1536x1536x1536,2048x2048x2048,1000x1000x1000,1023x1025x1027,1024x640x640,1024x1920x640,1024x2560x640,1024x640x2560"
SUITE_B = "3072x3072x3072,4096x4096x4096,2048x512x1024,512x2048x1024,4096x256x1024,256x4096x1024,1024x1024x4096,4096x1024x256,2047x2049x2051,3000x2000x1000,127x4093x509,4095x129x3071"


def profile_fragment(package, adapter, peak, peak_source, cache):
    exe = str((pathlib.Path(package) / ("biocompute_backend.exe" if os.name == "nt" else "biocompute_backend")).resolve())
    hw = ["--backend", "dx11", "--adapter", adapter, "--require-hardware", "--summary-only", "--out", "."]
    peak_args = ["--peak-gflops", str(peak), "--peak-source", peak_source] if peak else []
    tc = ["--tuning-cache", str(pathlib.Path(cache).resolve())]
    profiles = {
        "biocompute_capabilities": {"argv": [exe, "list", "--json"], "timeout": 120},
        "biocompute_dx11_validate": {"argv": [exe, "validate"] + hw, "timeout": 900},
        "biocompute_dx11_memtest": {"argv": [exe, "memtest"] + hw, "timeout": 300},
        "biocompute_dx11_quick": {"argv": [exe, "bench", "--suite", "quick", "--max-case-seconds", "8"] + hw + peak_args + tc, "timeout": 3600},
        "biocompute_dx11_suite_a": {"argv": [exe, "bench", "--suite", "fermi", "--shapes", SUITE_A, "--max-case-seconds", "8"] + hw + peak_args + tc, "timeout": 3600},
        "biocompute_dx11_suite_b": {"argv": [exe, "bench", "--suite", "fermi", "--shapes", SUITE_B, "--max-case-seconds", "8"] + hw + peak_args + tc, "timeout": 3600},
        "biocompute_dx11_tune": {"argv": [exe, "tune", "--level", "quick", "--repeats", "7"] + hw + tc, "timeout": 3600},
        "biocompute_dx11_stress30": {"argv": [exe, "stress", "--minutes", "30", "--kernel", "auto", "--shapes", "2048x2048x2048"] + hw + tc, "timeout": 2400},
    }
    return {"profiles": profiles}


def cmd_profiles(a):
    frag = profile_fragment(a.package, a.adapter, a.peak_gflops, a.peak_source, a.tuning_cache)
    text = json.dumps(frag, indent=2)
    if a.out:
        pathlib.Path(a.out).write_text(text + "\n", encoding="utf-8")
        print("wrote", a.out)
    else:
        print(text)
    print("\nMerge the \"profiles\" object into this worker's private Trinity config, review every argv, then restart the worker.\n"
          "The executable path is absolute and the arguments are fixed; the host can only choose which profile to run.", file=sys.stderr)
    return 0


def cmd_install_task(a):
    trinity = pathlib.Path(a.trinity_dir).resolve()
    cfg = pathlib.Path(a.worker_config).resolve()
    py = a.python or sys.executable
    action = '"%s" -m trinity worker --config "%s"' % (py, cfg)
    print("Review, then run in an elevated PowerShell on the worker (runs at boot, no RDP session needed):\n")
    print("$a = New-ScheduledTaskAction -Execute '%s' -Argument '-m trinity worker --config \"%s\"' -WorkingDirectory '%s'" % (py, cfg, trinity))
    print("$t = New-ScheduledTaskTrigger -AtStartup")
    print("$s = New-ScheduledTaskSettingsSet -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1) -ExecutionTimeLimit (New-TimeSpan -Days 3650)")
    print("Register-ScheduledTask -TaskName 'Trinity BioCompute Worker' -Action $a -Trigger $t -Settings $s -User '%s' -Password (Read-Host 'Password')" % a.user)
    print("\nUse a standard (non-administrator) account. 'Run whether user is logged on or not' keeps the worker independent of RDP;"
          " Direct3D 11 compute works without a desktop session on current NVIDIA drivers, but confirm with biocompute_dx11_validate"
          " after a reboot with nobody signed in.")
    print("\nEquivalent foreground command:", action)
    return 0


def trinity(a, *args, timeout=60):
    cmd = [a.python or sys.executable, "-m", "trinity"] + list(args[:1]) + ["--config", a.config] + list(args[1:])
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=a.trinity_dir or None)
    if p.returncode != 0:
        raise RuntimeError("trinity %s failed: %s" % (args[0], (p.stderr or p.stdout).strip()))
    return json.loads(p.stdout)


def bcjson(text):
    doc = None
    for line in (text or "").splitlines():
        if line.startswith("BCJSON "):
            try:
                doc = json.loads(line[7:])
            except ValueError:
                pass
    if doc is None:
        try:
            doc = json.loads(text)
        except (TypeError, ValueError):
            pass
    return doc


def cmd_discover(a):
    nodes = trinity(a, "nodes")
    out = []
    for n in nodes:
        profiles = [p for p in n.get("profiles", []) if p.startswith(PROFILE_PREFIX)]
        inv = n.get("inventory") or {}
        row = {"node": n["id"], "online": n.get("online"), "biocompute_profiles": profiles, "inventory_gpus": inv.get("gpus") or inv.get("gpu")}
        if a.probe and n.get("online") and "biocompute_capabilities" in profiles:
            res = run_job(a, n["id"], "biocompute_capabilities", retries=0, quiet=True)
            doc = bcjson((res.get("result") or {}).get("stdout"))
            if doc:
                row["adapters"] = [{k: ad.get(k) for k in ("backend", "index", "name", "vendor_id", "device_id", "driver_version",
                                                           "dedicated_vram_bytes", "software")} for ad in doc.get("adapters", [])]
                row["auto_ranking"] = doc.get("auto_ranking")
        out.append(row)
    print(json.dumps(out, indent=2))
    return 0


def run_job(a, node, profile, retries, quiet=False):
    attempt = 0
    while True:
        attempt += 1
        job = trinity(a, "submit", node, profile)
        jid = job.get("id")
        if not quiet:
            print("queued %s on %s as %s (attempt %d)" % (profile, node, jid, attempt), flush=True)
        started, last = time.monotonic(), None
        try:
            while True:
                r = trinity(a, "result", jid)
                state = r.get("state")
                if state != last and not quiet:
                    print("  %s after %.0f s" % (state, time.monotonic() - started), flush=True)
                last = state
                if state in ("succeeded", "failed", "cancelled", "lost"):
                    break
                if not quiet and state == "running" and int(time.monotonic() - started) % 60 < a.poll:
                    print("  running %.0f min" % ((time.monotonic() - started) / 60), flush=True)
                time.sleep(a.poll)
        except KeyboardInterrupt:
            print("cancelling", jid, flush=True)
            trinity(a, "cancel", jid)
            raise
        if state == "succeeded" or state == "cancelled" or attempt > retries:
            r["attempts"] = attempt
            return r
        print("  %s; retrying (%d of %d)" % (state, attempt, retries), flush=True)


def history_dir(a):
    d = pathlib.Path(a.history or os.path.join(os.environ.get("LOCALAPPDATA", str(pathlib.Path.home())), "BioCompute", "trinity-results"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def cmd_run(a):
    r = run_job(a, a.node, a.profile, a.retries)
    result = r.get("result") or {}
    doc = bcjson(result.get("stdout"))
    record = {"node": a.node, "profile": a.profile, "job": r.get("id"), "state": r.get("state"), "attempts": r.get("attempts"),
              "synced_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "exit_code": result.get("exit_code"),
              "truncated": result.get("truncated"), "duration_seconds": result.get("duration_seconds"), "biocompute": doc,
              "stderr_tail": (result.get("stderr") or "")[-2000:]}
    path = history_dir(a) / ("%s-%s-%s.json" % (time.strftime("%Y%m%d-%H%M%S"), a.node, a.profile))
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    with open(history_dir(a) / "history.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({k: record[k] for k in ("node", "profile", "job", "state", "synced_at")} | {"file": path.name}) + "\n")
    print("state=%s result=%s" % (record["state"], path))
    if doc and doc.get("validation_class") and doc["validation_class"] != "physical-hardware":
        print("warning: worker result is %s, not physical hardware evidence" % doc["validation_class"])
    return 0 if record["state"] == "succeeded" else 1


def cmd_history(a):
    f = history_dir(a) / "history.jsonl"
    if f.is_file():
        print(f.read_text(encoding="utf-8"), end="")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("profiles")
    q.add_argument("--package", required=True, help="folder containing biocompute_backend(.exe)")
    q.add_argument("--adapter", default="vendor:10de", help="fixed adapter selector for the worker GPU")
    q.add_argument("--peak-gflops", type=float, default=0)
    q.add_argument("--peak-source", default="user-specified")
    q.add_argument("--tuning-cache", default="kernel-cache.tsv", help="persistent cache file on the worker")
    q.add_argument("--out")
    q = sub.add_parser("install-task")
    q.add_argument("--trinity-dir", required=True)
    q.add_argument("--worker-config", required=True)
    q.add_argument("--user", default=os.environ.get("USERNAME", "worker"))
    q.add_argument("--python")
    for name in ("discover", "run", "history"):
        q = sub.add_parser(name)
        q.add_argument("--config", required=name != "history", help="Trinity operator control.json (host only)")
        q.add_argument("--trinity-dir", help="Trinity source folder if not installed as a package")
        q.add_argument("--python")
        q.add_argument("--history")
        q.add_argument("--poll", type=int, default=5)
    sub.choices["discover"].add_argument("--probe", action="store_true", help="run biocompute_capabilities on each online node")
    sub.choices["run"].add_argument("node")
    sub.choices["run"].add_argument("profile")
    sub.choices["run"].add_argument("--retries", type=int, default=1)
    a = p.parse_args(argv)
    try:
        return {"profiles": cmd_profiles, "install-task": cmd_install_task, "discover": cmd_discover, "run": cmd_run, "history": cmd_history}[a.cmd](a)
    except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as exc:
        print("trinity_bridge: %s" % exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
