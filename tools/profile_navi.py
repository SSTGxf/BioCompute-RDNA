"""Run a correctness-gated Navi performance sweep without modifying clocks."""
import argparse
import datetime
import json
import pathlib
import platform
import subprocess
import sys

from benchmark_rdna import locate, run, sha256

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build",type=pathlib.Path,default=pathlib.Path("build"))
    p.add_argument("--device",type=int,default=0)
    p.add_argument("--out",type=pathlib.Path,required=True)
    p.add_argument("--profile",choices=("stock","overclock","other"),required=True)
    p.add_argument("--notes",required=True,help="Actual driver, clocks, power, temperatures or unknown")
    p.add_argument("--repeats",type=int,default=10)
    p.add_argument("--timeout",type=int,default=600)
    p.add_argument("--quick",action="store_true")
    a=p.parse_args()
    if a.out.exists() or not 3<=a.repeats<=100 or not 0<=a.device<=1024 or a.timeout<1:
        p.error("Invalid arguments or existing report")
    build=a.build.resolve()
    stream,tune=[locate(build,n) for n in ("biocompute_stream","biocompute_tune")]
    try:
        root=pathlib.Path(__file__).resolve().parents[1]
        commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=root,text=True).strip()
        dirty=bool(subprocess.check_output(["git","status","--porcelain","--untracked-files=no"],cwd=root,text=True).strip())
    except (OSError,subprocess.CalledProcessError):
        commit=dirty=None
    report={"version":"0.9.0","utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "platform":platform.platform(),"commit":commit,"tracked_source_dirty":dirty,
            "profile_attested":a.profile,"notes_attested":a.notes,"device_index":a.device,
            "binary_sha256":{x.name:sha256(x) for x in (stream,tune)},
            "shader_sha256":{x.name:sha256(x) for x in sorted(build.glob("*.spv"))},"runs":[]}
    def execute(kind,cmd,**fields):
        r=run(cmd,a.timeout)
        r.update(kind=kind,**fields)
        report["runs"].append(r)
        print(kind,fields,r["status"],flush=True)
    for mib in ((1,) if a.quick else (16,64,128)):
        for mode in ("transfer","scalar","vector"):
            for passes in ((2,) if a.quick else (1,8)):
                for groups in ((256,) if a.quick or mode=="transfer" else (256,1024,4096)):
                    execute("stream",[stream,mode,mib,build,a.device,a.repeats,passes,groups],
                            mode=mode,mib=mib,passes=passes,requested_groups=groups)
    for shape in (((33,65,31),) if a.quick else ((1024,1024,1024),(32,768,768),(128,768,768))):
        for prec in ("fp32","packed","native"):
            for batch in ((2,) if a.quick else (1,8)):
                for subgroup in ((0,) if a.quick else (0,32,64)):
                    execute("gemm",[tune,prec,*shape,build,a.device,"auto",a.repeats,"plain",batch,subgroup],
                            shape=shape,precision=prec,batch=batch,requested_subgroup=subgroup)
    def valid(r):
        return r["status"]=="pass" or (r["status"]=="skip" and r["kind"]=="gemm"
            and (r["precision"]=="native" or r["requested_subgroup"]!=0))
    report["status"]="pass" if all(map(valid,report["runs"])) else "incomplete_or_failed"
    report["skip_count"]=sum(r["status"]=="skip" for r in report["runs"])
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("x",encoding="utf-8") as f:json.dump(report,f,indent=2,allow_nan=False)
    print("Report:",a.out,report["status"],"skips:",report["skip_count"])
    return 0 if report["status"]=="pass" else 1

if __name__=="__main__":sys.exit(main())
