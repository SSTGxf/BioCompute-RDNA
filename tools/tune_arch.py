"""Produce a portable tuning database; does not change training dispatch."""
import argparse
import hashlib
import json
import pathlib
import statistics
import sys
from benchmark_rdna import locate,run,sha256

def extract(result):
    if result["status"]!="pass":return None
    rows=result["records"]
    identity={}
    for row in rows:
        if "gpu_profile" in row:identity.update(row)
        if "vendor" in row:
            identity.update({k:row[k] for k in ("vendor","driver")})
        if "device_id" in row:
            identity.update({k:row[k] for k in ("device_id","subgroup_size")})
    required=("gpu_profile","device_uuid","driver_uuid","vendor","driver","device_id","subgroup_size","negotiated_api","queue_family")
    if any(k not in identity for k in required):raise ValueError("Incomplete identity")
    header=next(x for x in rows if "timing_source" in x and "shape" in x)
    timings={int(x["candidate"]):float(x["median_ms"]) for x in rows if "candidate" in x}
    if 0 not in timings or any(not 0<v<float("inf") for v in timings.values()):
        raise ValueError("Invalid candidate timings")
    return {k:identity[k] for k in required},header["timing_source"],timings

def recommend(discovery,confirmation):
    if discovery[0]!=confirmation[0] or discovery[1]!=confirmation[1]:
        raise ValueError("Device or timing scope changed")
    a,b=discovery[2],confirmation[2]
    if a.keys()!=b.keys():raise ValueError("Candidate set changed")
    # Select on first session only, require >=3% gain in each session.
    winner=min(a,key=a.get)
    if winner==0 or a[0]/a[winner]<1.03 or b[0]/b[winner]<1.03:winner=0
    return winner,[a[0]/a[winner],b[0]/b[winner]]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build",type=pathlib.Path,default=pathlib.Path("build"))
    p.add_argument("--device",type=int,default=0)
    p.add_argument("--out",type=pathlib.Path,required=True)
    p.add_argument("--repeats",type=int,default=15)
    p.add_argument("--quick",action="store_true")
    p.add_argument("--notes",required=True)
    a=p.parse_args()
    if a.out.exists() or not 3<=a.repeats<=100 or not 0<=a.device<=1024:p.error("Invalid arguments")
    build=a.build.resolve();exe=locate(build,"biocompute_tune")
    hashes={"binary":sha256(exe),"shaders":{x.name:sha256(x) for x in sorted(build.glob("*.spv"))}}
    report={"version":"0.9.2","hashes":hashes,"notes_attested":a.notes,"entries":[],"runs":[]}
    shapes=((33,68,32),) if a.quick else ((1024,1024,1024),(32,640,640),(128,640,640),(257,513,127))
    failure=False
    for shape in shapes:
        for precision in ("fp32","packed","native"):
            for subgroup in ((0,) if a.quick else (0,32,64)):
                cmd=[exe,precision,*shape,build,a.device,"auto",a.repeats,"plain",1,subgroup]
                runs=[run(cmd,600),run(cmd,600)]
                report["runs"].extend(runs)
                if all(r["status"]=="skip" for r in runs) and (subgroup or precision=="native"):continue
                try:
                    x,y=map(extract,runs)
                    if x is None or y is None:raise ValueError("Incomplete benchmark")
                    variant,speedups=recommend(x,y)
                    key={"identity":x[0],"shape":shape,"precision":precision,"subgroup":subgroup,
                         "epilogue":"plain","batch":1,"timing_source":x[1],"hashes":hashes}
                    digest=hashlib.sha256(json.dumps(key,sort_keys=True).encode()).hexdigest()
                    report["entries"].append({"key":key,"key_sha256":digest,"recommended_variant":variant,
                                              "speedups_vs_baseline":speedups,
                                              "discovery_ms":x[2],"confirmation_ms":y[2]})
                except (ValueError,StopIteration,KeyError) as exc:
                    failure=True;print("Invalid evidence:",exc,file=sys.stderr)
    report["status"]="incomplete" if failure or not report["entries"] else "pass"
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("x",encoding="utf-8") as f:json.dump(report,f,indent=2,allow_nan=False)
    print("Report:",a.out,report["status"],"entries:",len(report["entries"]))
    return 0 if report["status"]=="pass" else 1

if __name__=="__main__":sys.exit(main())
