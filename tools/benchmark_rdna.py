"""Run validated Vulkan candidates; retain raw evidence, never alter GPU clocks."""
import argparse
import datetime
import hashlib
import json
import os
import pathlib
import platform
import re
import subprocess
import sys

SHAPES = ((256,256,256),(512,512,512),(1024,1024,1024),
          (32,768,768),(128,768,768),(257,513,127),(512,1024,128))
TOKEN = re.compile(r"([A-Za-z][A-Za-z0-9_]*)=([^\s]+)")

def sha256(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()

def locate(build,name):
    ext=".exe" if os.name=="nt" else ""
    for folder in (build/"Release",build):
        p=folder/(name+ext)
        if p.is_file():return p.resolve()
    raise FileNotFoundError(name)

def run(command,timeout):
    try:
        p=subprocess.run(list(map(str,command)),capture_output=True,text=True,
                         errors="replace",timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        def as_text(v):return v.decode(errors="replace") if isinstance(v,bytes) else (v or "")
        return {"command":list(map(str,command)),"status":"timeout",
                "stdout":as_text(exc.stdout),"stderr":as_text(exc.stderr)}
    lines=p.stdout.splitlines()
    status="pass" if p.returncode==0 and "PASS" in lines else (
        "skip" if p.returncode==77 and any(x.startswith("SKIP:") for x in lines) else "fail")
    records=[dict(TOKEN.findall(x)) for x in lines if TOKEN.search(x)]
    return {"command":list(map(str,command)),"status":status,"returncode":p.returncode,
            "records":records,"stdout":p.stdout,"stderr":p.stderr}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build",type=pathlib.Path,default=pathlib.Path("build"))
    p.add_argument("--device",type=int,default=0)
    p.add_argument("--profile",choices=("stock","overclock","other"),required=True)
    p.add_argument("--notes",required=True,help="Record driver, sustained clock, power and thermal conditions or unknown")
    p.add_argument("--out",type=pathlib.Path,required=True)
    p.add_argument("--quick",action="store_true")
    p.add_argument("--repeats",type=int,default=15)
    p.add_argument("--timeout",type=int,default=600)
    a=p.parse_args()
    if a.out.exists():p.error("Output already exists")
    if not 3<=a.repeats<=100 or not 0<=a.device<=1024 or a.timeout<=0:p.error("Invalid limits")
    build=a.build.resolve()
    tune,copy=[locate(build,n) for n in ("biocompute_tune","biocompute_bandwidth")]
    binaries={str(x.name):sha256(x) for x in (tune,copy)}
    shaders={x.name:sha256(x) for x in sorted(build.glob("*.spv"))}
    try:commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=pathlib.Path(__file__).resolve().parents[1],text=True).strip()
    except (OSError,subprocess.CalledProcessError):commit=None
    report={"version":"0.8.0","utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "platform":platform.platform(),"commit":commit,"profile_attested":a.profile,
            "notes_attested":a.notes,"device_index":a.device,"repeats":a.repeats,
            "binary_sha256":binaries,"shader_sha256":shaders,"runs":[]}
    shapes=((33,65,31),) if a.quick else SHAPES
    for shape in shapes:
        for precision in ("fp32","packed","native"):
            entry=run([tune,precision,*shape,build,a.device,"auto",a.repeats],a.timeout)
            entry.update(kind="gemm",shape=shape,precision=precision)
            report["runs"].append(entry)
            print(precision,shape,entry["status"],flush=True)
    for size in ((1,) if a.quick else (1,4,16,64,128)):
        entry=run([copy,size,build,a.device,a.repeats],a.timeout)
        entry.update(kind="copy",mib=size)
        report["runs"].append(entry)
        print("copy",size,entry["status"],flush=True)
    report["status"]="pass" if all(x["status"]=="pass" or
        (x["status"]=="skip" and x.get("precision")=="native") for x in report["runs"]) else "incomplete_or_failed"
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("x",encoding="utf-8") as f:json.dump(report,f,indent=2,allow_nan=False)
    print("Report:",a.out,report["status"])
    return 0 if report["status"]=="pass" else 1

if __name__=="__main__":sys.exit(main())
