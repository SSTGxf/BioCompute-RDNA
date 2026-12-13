"""Apex discovery, confirmation and cache reuse. No production dispatch changes."""
import argparse
import hashlib
import json
import pathlib
import subprocess
import sys
import math
from benchmark_rdna import locate,run,sha256

def extract(r):
    if r["status"]!="pass":raise ValueError("Candidate benchmark failed")
    identity={}
    for row in r["records"]:
        for key in ("gpu_profile","device_uuid","driver_uuid","vendor","driver","device_id","subgroup_size","negotiated_api","queue_family"):
            if key in row:identity[key]=row[key]
    if len(identity)!=9:raise ValueError("Incomplete identity")
    header=next(x for x in r["records"] if "apex_shape" in x)
    times={int(x["apex_config"]):float(x["median_ms"]) for x in r["records"] if "apex_config" in x}
    if not times or any(not math.isfinite(v) or v<=0 for v in times.values()):raise ValueError("Invalid timing")
    return identity,header,times

def choose(a,b):
    if a[0]!=b[0] or any(a[1][k]!=b[1][k] for k in ("apex_shape","precision","epilogue","batch","timing_source","baseline_variant")) or a[2].keys()!=b[2].keys():
        raise ValueError("Incompatible discovery/confirmation")
    x,y=a[2],b[2]
    if -1 not in x:raise ValueError("Missing v0.9.2 control")
    winner=min(x,key=x.get)
    if winner==-1 or x[-1]/x[winner]<1.03 or y[-1]/y[winner]<1.03:winner=-1
    return winner,[x[-1]/x[winner],y[-1]/y[winner]]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build",type=pathlib.Path,default=pathlib.Path("build"))
    p.add_argument("--device",type=int,default=0)
    p.add_argument("--out",type=pathlib.Path,required=True)
    p.add_argument("--repeats",type=int,default=10)
    p.add_argument("--batch",type=int,default=4)
    p.add_argument("--quick",action="store_true")
    p.add_argument("--reuse",type=pathlib.Path)
    p.add_argument("--notes",required=True)
    a=p.parse_args()
    if a.out.exists() or not 3<=a.repeats<=100 or not 1<=a.batch<=16 or not 0<=a.device<=1024:p.error("Invalid arguments")
    build=a.build.resolve();exe=locate(build,"biocompute_apex")
    hashes={"binary":sha256(exe),"shaders":{x.name:sha256(x) for x in sorted(build.glob("*.spv"))}}
    try:commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=pathlib.Path(__file__).resolve().parents[1],text=True).strip()
    except (OSError,subprocess.CalledProcessError):commit=None
    report={"version":"0.9.3.1","commit":commit,"hashes":hashes,"notes":a.notes,"entries":[],"runs":[]}
    def execute(shape,mode,choice,seed,batch,ep="plain"):
        r=run([exe,mode,*shape,build,a.device,choice,a.repeats,batch,ep,seed],600)
        report["runs"].append(r);return r
    failure=False
    if a.reuse:
        old=json.loads(a.reuse.read_text(encoding="utf-8"))
        if old.get("version")!="0.9.3.1" or old.get("status")!="pass" or old.get("hashes")!=hashes:
            p.error("Cache version, status or binary/shader hashes mismatch")
        for entry in old["entries"]:
            try:
                key=entry["key"]
                if entry["key_sha256"]!=hashlib.sha256(json.dumps(key,sort_keys=True).encode()).hexdigest():raise ValueError("Cache key mismatch")
                shape=key["shape"];mode=key["precision"];batch=key["batch"];ep=key["epilogue"]
                base=extract(execute(shape,mode,"baseline",987,batch,ep))
                if base[0]!=key["identity"] or base[1]["timing_source"]!=key["timing_source"] or int(base[1]["baseline_variant"])!=key["baseline_variant"]:
                    raise ValueError("Cache device, driver or timing scope mismatch")
                winner=entry["winner"]
                if not isinstance(winner,int) or not -1<=winner<36:raise ValueError("Invalid cache candidate")
                checked=base if winner==-1 else extract(execute(shape,mode,winner,987,batch,ep))
                if checked[0]!=base[0] or checked[1]["timing_source"]!=base[1]["timing_source"]:raise ValueError("Device or timing changed")
                gain=base[2][-1]/checked[2][winner]
                report["entries"].append({**entry,"rechecked_gain":gain,"runtime_recommendation":winner if gain>=1.03 else -1})
            except (ValueError,KeyError,StopIteration) as exc:failure=True;print(exc,file=sys.stderr)
    else:
        shapes=((35,40,24),) if a.quick else ((1024,1024,1024),(32,640,640),(128,640,640),(128,1024,640),(257,513,127))
        for shape in shapes:
            for mode in ("fp32","packed","native"):
                try:
                    r1=execute(shape,mode,"auto",42,a.batch);r2=execute(shape,mode,"auto",73,a.batch)
                    if mode=="native" and r1["status"]==r2["status"]=="skip":continue
                    x,y=extract(r1),extract(r2)
                    winner,gains=choose(x,y)
                    key={"identity":x[0],"shape":shape,"precision":mode,"batch":a.batch,"epilogue":"plain","timing_source":x[1]["timing_source"],"baseline_variant":int(x[1]["baseline_variant"])}
                    report["entries"].append({"key":key,"key_sha256":hashlib.sha256(json.dumps(key,sort_keys=True).encode()).hexdigest(),"winner":winner,"gains":gains,"discovery_ms":x[2],"confirmation_ms":y[2]})
                    print(shape,mode,"winner",winner,"gains",gains,flush=True)
                except (ValueError,KeyError,StopIteration) as exc:failure=True;print(exc,file=sys.stderr)
    report["status"]="pass" if report["entries"] and not failure else "incomplete"
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("x",encoding="utf-8") as f:json.dump(report,f,indent=2,allow_nan=False)
    return 0 if report["status"]=="pass" else 1
if __name__=="__main__":sys.exit(main())
