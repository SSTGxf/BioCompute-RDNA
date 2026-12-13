"""Bounded randomized Apex validation; each dispatch compared to CPU reference."""
import argparse
import json
import pathlib
import random
import sys
from benchmark_rdna import locate,run,sha256

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build",type=pathlib.Path,default=pathlib.Path("build"))
    p.add_argument("--device",type=int,default=0)
    p.add_argument("--cases",type=int,default=120)
    p.add_argument("--seed",type=int,default=93)
    p.add_argument("--out",type=pathlib.Path,required=True)
    a=p.parse_args()
    if a.out.exists() or not 1<=a.cases<=500 or not 0<=a.device<=1024:p.error("Invalid arguments")
    build=a.build.resolve();exe=locate(build,"biocompute_apex")
    rng=random.Random(a.seed)
    rows=[]
    for i in range(a.cases):
        mode=("fp32","packed","native","native-rounded")[i%4]
        align=4 if mode=="fp32" else 8
        m=rng.randint(1,97)
        if i%5==0:
            n=rng.randint(1,97)|1;k=rng.randint(1,97)|1;choice="auto"
        else:
            n=rng.randint(1,12)*align;k=rng.randint(1,12)*align;choice=(i//4)%36
        ep=("plain","bias","relu")[i%3]
        r=run([exe,mode,m,n,k,build,a.device,choice,3,1,ep,rng.randrange(2**32)],120)
        r.update(case=i,shape=[m,n,k],precision=mode,config=choice,epilogue=ep)
        rows.append(r)
        print(i,mode,[m,n,k],choice,r["status"],flush=True)
    passed=sum(x["status"]=="pass" for x in rows)
    skipped=sum(x["status"]=="skip" and x["precision"].startswith("native") for x in rows)
    report={"version":"0.9.3.1","seed":a.seed,"binary_sha256":sha256(exe),
            "shader_sha256":{x.name:sha256(x) for x in sorted(build.glob("*.spv"))},
            "passed":passed,"skipped":skipped,"failed":len(rows)-passed-skipped,"runs":rows}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("x",encoding="utf-8") as f:json.dump(report,f,indent=2)
    return 0 if passed and not report["failed"] else 1
if __name__=="__main__":sys.exit(main())
