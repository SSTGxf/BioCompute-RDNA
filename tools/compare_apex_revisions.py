"""Physical A/B test. No driver changes, overclocking or telemetry installation."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import statistics
import subprocess
import threading
import time

from endurance_report import sample_worker, REQUIRED

REVISIONS = {
    "A": "7a19f4b35f71a59c8337d49eb298c06c3fcff587",
    "B": "17c6036cf57e7fcfdc0817392fe6b3a4fc6756d0",
}
SHADERS = ("apex_d16_y8_s0_p2.spv", "apex_ping_d16_y16_s0_p2.spv")
TOKEN = re.compile(r"([A-Za-z][A-Za-z0-9_]*)=([^\s]+)")

def capture(args, log, timeout):
    p = subprocess.run(list(map(str,args)), capture_output=True, text=True,
                       errors="replace", timeout=timeout)
    log.write_text(p.stdout+"\n"+p.stderr, encoding="utf-8")
    if p.returncode:
        raise RuntimeError(f"Command failed ({p.returncode}); see {log}")
    return p.stdout

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="New directory for isolated builds and evidence")
    p.add_argument("--device", type=int, required=True)
    p.add_argument("--sensor-gpu", help="Exact existing LibreHardwareMonitor hardware identifier")
    p.add_argument("--expected-name", default="RX 5700 XT")
    p.add_argument("--no-telemetry", action="store_true", help="Explicitly accept missing sensors; not full physical validation")
    p.add_argument("--generator", default="Visual Studio 17 2022")
    p.add_argument("--notes", required=True, help="Driver/clock/overclock conditions; unknown if not verified")
    a = p.parse_args()
    if bool(a.sensor_gpu)==a.no_telemetry or a.device<0 or a.out.exists():
        p.error("Choose one telemetry mode, a valid device and a new output directory")
    out=a.out.resolve();out.mkdir(parents=True)
    repo=Path(__file__).resolve().parents[1]
    report={"revisions":REVISIONS,"notes":a.notes,"telemetry_requested":not a.no_telemetry,
            "shape":[1024]*3,"batch":16,"repeats":20,"seed":42,"builds":{},"runs":[],"status":"incomplete"}
    def save():
        (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    save()
    builds={}
    try:
        capture(["cmake","--version"],out/"cmake-version.txt",30)
        capture(["glslc","--version"],out/"glslc-version.txt",30)
        for label,revision in REVISIONS.items():
            src=out/label;build=src/"build"
            capture(["git","-C",repo,"worktree","add","--detach",src,revision],out/f"{label}-checkout.txt",120)
            actual=capture(["git","-C",src,"rev-parse","HEAD"],out/f"{label}-revision.txt",30).strip()
            if actual!=revision:raise RuntimeError("Revision mismatch")
            capture(["cmake","-S",src,"-B",build,"-G",a.generator,"-A","x64"],out/f"{label}-configure.txt",300)
            capture(["cmake","--build",build,"--config","Release","--target","biocompute_apex"],out/f"{label}-build.txt",1200)
            exe=build/"Release"/"biocompute_apex.exe"
            builds[label]=(exe,build)
            report["builds"][label]={"exe_sha256":sha(exe),"shader_sha256":{x:sha(build/x) for x in SHADERS},
                "cmake_cache_sha256":sha(build/"CMakeCache.txt")}
            save()
        report["shader_bytes_match"]={x:report["builds"]["A"]["shader_sha256"][x]==report["builds"]["B"]["shader_sha256"][x] for x in SHADERS}
        identity=None
        # Same config across revisions in ABBA order; reverse order for config 8.
        for config,order in [(28,"ABBA"),(8,"BAAB")]:
            for i,label in enumerate(order):
                exe,build=builds[label];name=f"config{config}-{i+1}-{label}"
                stop=threading.Event();ready=threading.Event();samples=[];errors=[];worker=None
                if a.sensor_gpu:
                    worker=threading.Thread(target=sample_worker,args=(stop,ready,samples,errors,a.sensor_gpu,a.expected_name),daemon=True)
                    worker.start()
                    if not ready.wait(15) or errors:
                        stop.set()
                        raise RuntimeError(f"Telemetry unavailable: {errors}. No installation attempted.")
                start=time.time_ns()//1000000
                try:
                    stdout=capture([exe,"native",1024,1024,1024,build,a.device,config,20,16,"plain",42],out/f"{name}.log",300)
                finally:
                    end=time.time_ns()//1000000
                    stop.set()
                    if worker:worker.join(10)
                    (out/f"{name}-sensors.json").write_text(json.dumps({"samples":samples,"errors":errors},indent=2),encoding="utf-8")
                records=[dict(TOKEN.findall(line)) for line in stdout.splitlines()]
                fields={k:v for row in records for k,v in row.items()}
                keys=("device_uuid","driver_uuid","vendor","device_id","driver","timing_source")
                current={k:fields[k] for k in keys}
                if identity is None:identity=current
                if current!=identity:raise RuntimeError("Device, driver or timing scope changed")
                if not any(a.expected_name.casefold() in line.casefold() and line.startswith("device=") for line in stdout.splitlines()):
                    raise RuntimeError("Unexpected GPU")
                rows=[row for row in records if row.get("apex_config")==str(config)]
                if len(rows)!=1 or fields.get("selected_apex_config")!=str(config) or "PASS" not in stdout.splitlines():
                    raise RuntimeError("Benchmark did not pass requested candidate")
                window=[s for s in samples if start<=s["utc_ms"]<=end]
                sensor_summary={}
                for key in REQUIRED+("hotspot_c",):
                    readings=[s["sensors"][key] for s in window if key in s["sensors"] and s["sensors"][key]["value"] is not None]
                    if readings:
                        vals=[x["value"] for x in readings]
                        sensor_summary[key]={"name":readings[0]["name"],"min":min(vals),"median":statistics.median(vals),"max":max(vals),"count":len(vals)}
                    else:sensor_summary[key]=None
                report["runs"].append({"revision":label,"config":config,"identity":current,
                    "gflops":float(rows[0]["effective_GFLOPS"]),"median_ms":float(rows[0]["median_ms"]),
                    "p10_ms":float(rows[0]["p10_ms"]),"p90_ms":float(rows[0]["p90_ms"]),
                    "sensors":sensor_summary,"sensor_errors":errors,"log":name+".log"})
                save()
                print(name,rows[0]["effective_GFLOPS"],flush=True)
        report["comparison"]={}
        for config in (28,8):
            means={label:statistics.mean(r["gflops"] for r in report["runs"] if r["config"]==config and r["revision"]==label) for label in REVISIONS}
            report["comparison"][str(config)]={"mean_gflops":means,"B_over_A":means["B"]/means["A"]}
        report["telemetry_complete"]=all(not r["sensor_errors"] and all(r["sensors"][k] is not None for k in REQUIRED) for r in report["runs"])
        report["status"]="pass"
    finally:
        save()
    print(json.dumps(report["comparison"],indent=2))
    print("Evidence:",out/"report.json")

if __name__=="__main__":
    main()
