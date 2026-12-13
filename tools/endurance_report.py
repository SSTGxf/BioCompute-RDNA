"""Capture sustained GEMM and optional Windows LibreHardwareMonitor WMI data.

No driver installation, clock changes, or fabricated telemetry. Start LHM
manually with its GPU monitoring and WMI provider active.
"""
import argparse
import datetime
import json
import math
import pathlib
import platform
import statistics
import subprocess
import sys
import threading
import time

from benchmark_rdna import locate, sha256, TOKEN

# Exact sensor type/name pairs; preserve actual identifiers and power scope.
SENSORS = {
    "edge_c": ("Temperature", ("GPU Core",)),
    "hotspot_c": ("Temperature", ("GPU Hot Spot", "GPU Hotspot")),
    "core_mhz": ("Clock", ("GPU Core",)),
    "memory_mhz": ("Clock", ("GPU Memory",)),
    "load_pct": ("Load", ("GPU Core",)),
    "power_w": ("Power", ("GPU Board", "GPU Total Board", "GPU Total Board Power",
                          "GPU PPT", "GPU Package", "GPU Core")),
}
REQUIRED = ("edge_c", "core_mhz", "memory_mhz", "load_pct", "power_w")

def now_ms():
    return time.time_ns() // 1_000_000

def connect():
    import win32com.client
    return win32com.client.GetObject(r"winmgmts:\\.\root\LibreHardwareMonitor")

def inventory(wmi):
    return [{"id":str(x.Identifier),"name":str(x.Name),"type":str(x.HardwareType)}
            for x in wmi.ExecQuery("SELECT * FROM Hardware")
            if str(x.HardwareType).lower().startswith("gpu")]

def pick_sensors(rows):
    result = {}
    for key,(kind,names) in SENSORS.items():
        for name in names:
            matches=[x for x in rows if x["type"]==kind and x["name"]==name]
            if len(matches)==1:
                result[key]=matches[0]
                break
            if len(matches)>1:
                break  # ambiguity is not resolved by guessing
    return result

def finite_value(value):
    try:
        v=float(value)
        return v if math.isfinite(v) else None
    except (TypeError,ValueError):
        return None

def sample_worker(stop, ready, samples, errors, hardware_id, expected_name):
    try:
        import pythoncom
        pythoncom.CoInitialize()
        try:
            wmi=connect()
            matches=[x for x in inventory(wmi) if x["id"]==hardware_id]
            if len(matches)!=1 or expected_name.casefold() not in matches[0]["name"].casefold():
                raise RuntimeError("Selected sensor GPU not found or name mismatch")
            ready.set()
            deadline=time.monotonic()
            while not stop.is_set():
                start=now_ms()
                rows=[{"id":str(x.Identifier),"name":str(x.Name),
                       "type":str(x.SensorType),"value":finite_value(x.Value)}
                      for x in wmi.ExecQuery("SELECT * FROM Sensor")
                      if str(x.Parent)==hardware_id]
                end=now_ms()
                samples.append({"utc_ms":(start+end)//2,"query_ms":end-start,
                                "sensors":pick_sensors(rows),"raw":rows})
                deadline+=0.5
                if deadline<time.monotonic():deadline=time.monotonic()
                stop.wait(max(0,deadline-time.monotonic()))
        finally:
            pythoncom.CoUninitialize()
    except Exception as e:
        errors.append(str(e))
    finally:
        ready.set()

def summarize_windows(windows,samples,expected_start,expected_end):
    """Match only readings actually observed in a throughput window."""
    result=[]
    for window in windows:
        w=dict(window)
        a,b=w["window_start_ms"],w["window_end_ms"]
        matched=[s for s in samples if a<=s["utc_ms"]<b and s["query_ms"]<=1000]
        stats={}
        for key in SENSORS:
            records=[s["sensors"][key] for s in matched
                     if key in s["sensors"] and s["sensors"][key]["value"] is not None]
            identities={(x["id"],x["name"]) for x in records}
            if records and len(identities)==1:
                vals=[x["value"] for x in records]
                stats[key]={"median":statistics.median(vals),"min":min(vals),"max":max(vals),
                            "count":len(vals),"id":records[0]["id"],"name":records[0]["name"]}
        w["telemetry"]=stats
        w["telemetry_samples"]=len(matched)
        power=stats.get("power_w",{}).get("median",0)
        w["wall_GFLOPS_per_sensor_watt"]=w["wall_GFLOPS"]/power if power>0 else None
        result.append(w)
    inside=sorted(s["utc_ms"] for s in samples
                  if expected_start<=s["utc_ms"]<=expected_end and s["query_ms"]<=1000)
    gaps=[b-a for a,b in zip([expected_start]+inside,inside+[expected_end])]
    covered=sum(all(k in w["telemetry"] for k in REQUIRED) for w in result)
    coverage=covered/len(result) if result else 0
    power_ids={w["telemetry"]["power_w"]["id"] for w in result if "power_w" in w["telemetry"]}
    complete=bool(inside and max(gaps)<=1000 and coverage>=.90 and len(power_ids)==1)
    return result,{"required_window_coverage":coverage,"max_sample_gap_ms":max(gaps),
                   "sample_count":len(inside),"complete":complete,
                   "hotspot_windows":sum("hotspot_c" in w["telemetry"] for w in result),
                   "note":"Power scope is the named sensor, not necessarily total board power. Query cadence is not proof of sensor refresh cadence."}

def parse_output(stdout):
    windows=[];summary=None;start=None
    for line in stdout.splitlines():
        row=dict(TOKEN.findall(line))
        if "measurement_start_ms" in row:start=int(row["measurement_start_ms"])
        if "window_start_ms" in row:
            windows.append({k:int(v) if k.endswith("_ms") or k=="dispatches" else float(v)
                            for k,v in row.items()})
        if "measurement_end_ms" in row:
            summary={k:int(v) if k.endswith("_ms") or k=="total_dispatches" else float(v)
                     for k,v in row.items()}
    if start is None or summary is None or not windows:
        raise ValueError("Missing endurance evidence")
    if any(w["window_end_ms"]<=w["window_start_ms"] for w in windows):
        raise ValueError("Invalid UTC interval")
    if sum(w["dispatches"] for w in windows)!=summary["total_dispatches"]:
        raise ValueError("Dispatch count mismatch")
    if any(not math.isfinite(v) for w in windows+[summary] for v in w.values()):
        raise ValueError("Nonfinite metric")
    return start,windows,summary

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--list-gpus",action="store_true")
    p.add_argument("--build",type=pathlib.Path,default=pathlib.Path("build"))
    p.add_argument("--device",type=int,default=0)
    p.add_argument("--sensor-gpu",help="Exact LHM hardware identifier; operator must match Vulkan adapter")
    p.add_argument("--expected-name",default="RX 5700 XT")
    p.add_argument("--profile",choices=("stock","overclock","other"),default="other")
    p.add_argument("--notes",default="")
    p.add_argument("--seconds",type=int,default=60)
    p.add_argument("--warmup",type=int,default=20)
    p.add_argument("--batch",type=int,default=16)
    p.add_argument("--variant",type=int,default=2)
    p.add_argument("--shape",nargs=3,type=int,default=(1024,1024,1024))
    p.add_argument("--precision",choices=("fp32","packed","native","both"),default="both")
    p.add_argument("--out",type=pathlib.Path)
    p.add_argument("--no-telemetry",action="store_true",help="Explicit engineering-only run")
    a=p.parse_args()
    if a.list_gpus:
        print(json.dumps(inventory(connect()),indent=2));return 0
    if (not a.out or a.out.exists() or not 1<=a.seconds<=300 or not 0<=a.warmup<=120
            or not 1<=a.batch<=16 or not 0<=a.variant<=42 or not 0<=a.device<=1024
            or any(not 1<=x<=1024 for x in a.shape)
            or not (a.no_telemetry or a.sensor_gpu)):
        p.error("Invalid arguments; new output and explicit sensor GPU (or --no-telemetry) required")
    build=a.build.resolve();exe=locate(build,"biocompute_endurance")
    root=pathlib.Path(__file__).resolve().parents[1]
    try:commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=root,text=True).strip()
    except (OSError,subprocess.CalledProcessError):commit=None
    report={"version":"0.9.1","utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "platform":platform.platform(),"commit":commit,"profile_attested":a.profile,
            "notes_attested":a.notes,"device_index":a.device,"sensor_gpu_attested":a.sensor_gpu,
            "binary_sha256":sha256(exe),"shader_sha256":{x.name:sha256(x) for x in sorted(build.glob("*.spv"))},
            "runs":[]}
    for mode in (("fp32","native") if a.precision=="both" else (a.precision,)):
        samples=[];errors=[];stop=threading.Event();ready=threading.Event()
        thread=None
        if not a.no_telemetry:
            thread=threading.Thread(target=sample_worker,args=(stop,ready,samples,errors,a.sensor_gpu,a.expected_name),daemon=True)
            thread.start()
            if not ready.wait(15):errors.append("WMI startup timed out")
        cmd=[str(exe),mode,*map(str,a.shape),str(build),str(a.device),str(a.variant),
             str(a.seconds),str(a.warmup),str(a.batch)]
        stdout=stderr="";rc=None
        try:
            proc=subprocess.run(cmd,capture_output=True,text=True,errors="replace",timeout=a.seconds+a.warmup+300)
            stdout,stderr,rc=proc.stdout,proc.stderr,proc.returncode
        except subprocess.TimeoutExpired as exc:
            stdout=(exc.stdout or b"").decode(errors="replace") if isinstance(exc.stdout,bytes) else (exc.stdout or "")
            stderr="Benchmark timed out"
        finally:
            stop.set()
            if thread:
                thread.join(3)
                if thread.is_alive():errors.append("WMI sampler did not stop promptly")
        # Freeze samples after sampler stop; do not silently use another adapter.
        samples=list(samples);errors=list(errors)
        entry={"precision":mode,"command":cmd,"returncode":rc,"stdout":stdout,"stderr":stderr,
               "samples":samples,"telemetry_errors":errors,"status":"failed"}
        try:
            if rc!=0 or "PASS" not in stdout.splitlines():raise ValueError("Benchmark failed or skipped")
            start,windows,summary=parse_output(stdout)
            joined,coverage=summarize_windows(windows,samples,start,summary["measurement_end_ms"])
            # The operator binds LHM identity to the selected Vulkan adapter; name check is an extra guard.
            device_lines=[x for x in stdout.splitlines() if x.startswith("device=")]
            identity_ok=any(a.expected_name.casefold() in x.casefold() for x in device_lines)
            rates=[w["wall_GFLOPS"] for w in joined]
            split=max(1,len(rates)//3)
            first=statistics.median(rates[:split]);last=statistics.median(rates[-split:])
            entry.update(summary=summary,windows=joined,coverage=coverage,
                         wall_throughput_change_pct=100*(last/first-1),
                         sustained_drop_flag=last<.9*first,
                         status="telemetry_complete" if (coverage["complete"] and identity_ok and not errors
                             and a.seconds>=60 and summary["measured_seconds"]>=a.seconds and "gpu_GFLOPS" in summary)
                         else "engineering_only")
        except ValueError as exc:entry["error"]=str(exc)
        report["runs"].append(entry)
        print(mode,entry["status"],flush=True)
    report["status"]="telemetry_complete" if all(r["status"]=="telemetry_complete" for r in report["runs"]) else (
        "engineering_only" if all(r["status"]!="failed" for r in report["runs"]) else "failed")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("x",encoding="utf-8") as f:json.dump(report,f,indent=2,allow_nan=False)
    print("Report:",a.out,report["status"])
    return 0 if report["status"]=="telemetry_complete" or (a.no_telemetry and report["status"]=="engineering_only") else 1

if __name__=="__main__":sys.exit(main())
