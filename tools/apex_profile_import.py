"""Import profiler exports and AMD ISA text without assuming a vendor CSV schema.
Explicit mappings are operator-attested; absent counters stay absent.
"""
import argparse
import csv
import json
import math
import pathlib
import re
import sys
from benchmark_rdna import sha256

FIELDS=("vgpr","sgpr","lds_bytes","scratch_bytes","occupancy_pct","wave_count","duration_ns","stall_pct")
OPCODE=re.compile(r"\b(?:v_|s_|ds_|flat_|global_|buffer_)[a-z0-9_]+\b",re.I)

def parse_csv(path,mapping):
    if not mapping or any(k not in FIELDS for k in mapping):raise ValueError("Unknown or empty metric mapping")
    with path.open(encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f)
        if not reader.fieldnames or any(v not in reader.fieldnames for v in mapping.values()):
            raise ValueError("Mapped column absent")
        out=[]
        for line,row in enumerate(reader,2):
            metrics={}
            for metric,column in mapping.items():
                value=row[column]
                if value is None or not value.strip():continue
                x=float(value.strip())
                if not math.isfinite(x) or x<0 or (metric.endswith("_pct") and x>100):
                    raise ValueError(f"Invalid {metric} at line {line}")
                metrics[metric]=x
            out.append({"line":line,"metrics":metrics,"raw":row})
    if not out:raise ValueError("Empty profiler export")
    return out

def parse_isa(path):
    counts={}
    for line in path.read_text(encoding="utf-8",errors="replace").splitlines():
        # Ignore comment-only lines; take first opcode token before inline comment.
        line=line.split("//",1)[0].split(";",1)[0]
        match=OPCODE.search(line)
        if match:
            op=match.group().lower();counts[op]=counts.get(op,0)+1
    return {"static_opcode_counts":counts,
            "packed_half_opcodes":sum(n for op,n in counts.items() if op.startswith("v_pk_") and "f16" in op),
            "matrix_opcodes":sum(n for op,n in counts.items() if "wmma" in op or "mfma" in op),
            "vector_128bit_candidates":sum(n for op,n in counts.items() if "dwordx4" in op or "b128" in op),
            "lds_opcodes":sum(n for op,n in counts.items() if op.startswith("ds_")),
            "note":"Static textual heuristic, not instruction execution counts or proof of occupancy."}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shader",type=pathlib.Path,required=True)
    p.add_argument("--gpu",required=True)
    p.add_argument("--driver",required=True)
    p.add_argument("--tool-version",required=True)
    p.add_argument("--csv",type=pathlib.Path)
    p.add_argument("--map",type=pathlib.Path,help="JSON metric -> exact CSV column; normalize units before import")
    p.add_argument("--isa",type=pathlib.Path)
    p.add_argument("--out",type=pathlib.Path,required=True)
    a=p.parse_args()
    if a.out.exists() or not (a.csv or a.isa) or bool(a.csv)!=bool(a.map):p.error("Provide evidence and explicit mapping for CSV")
    report={"version":"0.9.3.1","gpu_attested":a.gpu,"driver_attested":a.driver,
            "tool_version_attested":a.tool_version,"shader_sha256":sha256(a.shader),
            "shader":a.shader.name,"metrics":{}}
    if a.csv:
        mapping=json.loads(a.map.read_text(encoding="utf-8"))
        report["csv_sha256"]=sha256(a.csv);report["mapping"]=mapping
        report["metrics"]["rows"]=parse_csv(a.csv,mapping)
    if a.isa:
        report["isa_sha256"]=sha256(a.isa);report["metrics"]["isa"]=parse_isa(a.isa)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("x",encoding="utf-8") as f:json.dump(report,f,indent=2,allow_nan=False)
    return 0
if __name__=="__main__":sys.exit(main())
