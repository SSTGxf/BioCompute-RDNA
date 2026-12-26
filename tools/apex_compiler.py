"""Apex Compiler V1: hardware-aware GEMM + epilogue compiler for BioCompute (foundation).

Pipeline (each stage is real and covered by tests/test_apex_compiler.py):

  1. IR        A small tensor-operation graph: Tensor(name, shape, layout, dtype) and ops
               gemm(a, b, trans_a, trans_b), bias(x, b), gelu(x), relu(x), add(x, residual).
               Load from JSON (--graph) or use the built-in Sinclair MLP/attention examples.
  2. Analysis  Shape inference and checking, row/column layout and vec4 alignment against the
               Apex kernel contract, producer/consumer dependency tracking, topological order.
  3. Fusion    A GEMM absorbs a following chain of elementwise ops (bias, GELU, ReLU,
               residual add) when every intermediate has exactly one consumer and is not a
               graph output. Ineligible chains are reported with the reason (for example the
               pre-activation needed by backward). Only mathematically identical epilogues
               are fused; dropout and reductions are never fused here.
  4. Specialize Precision (fp32, fp16 with FP32 accumulation, fp16 with chunked FP16
               accumulation) and tile choice: the fastest validated record for this exact
               device, shape, layout and precision in the Catalyst kernel database
               (--db kernel-db.json from catalyst_adapter.py) when present, otherwise the
               runtime's occupancy heuristic.
  5. Codegen   GLSL from the Apex V3 (FP32) or V3.1 (FP16) GEMM templates with a generated
               apexEpilogue() injected at the template's hook.
  6. Compile   glslc to SPIR-V, cached by SHA-256 of the generated source and glslc identity.
  7. Validate  Every kernel runs through biocompute_apex_v3_gemm epilogue against an
               independent double-precision reference. Invalid or unsupported kernels fall
               back to the existing unfused runtime kernels in the emitted plan.

The runtime does not yet load compiled fused kernels into training (see docs/BIOCOMPUTE-V0971.md);
this tool produces validated kernels, timings and a fusion plan.

    python tools/apex_compiler.py --build build --example sinclair-mlp --out compiled
    python tools/apex_compiler.py --build build --graph my-graph.json --precision fp16_acc16 --db kernel-db.json --out compiled
"""
import argparse
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
from dataclasses import dataclass, field

ELEMENTWISE = {"bias", "gelu", "relu", "add"}

@dataclass
class Tensor:
    name: str
    shape: tuple
    layout: str = "row"      # row = row-major as stored; "col" = stored transposed
    dtype: str = "fp32"

@dataclass
class Op:
    kind: str
    inputs: list
    output: str
    attrs: dict = field(default_factory=dict)

@dataclass
class Graph:
    tensors: dict
    ops: list
    outputs: set

    @staticmethod
    def from_json(data):
        tensors = {t["name"]: Tensor(t["name"], tuple(t["shape"]), t.get("layout", "row"), t.get("dtype", "fp32")) for t in data["tensors"]}
        ops = [Op(o["kind"], list(o["inputs"]), o["output"], o.get("attrs", {})) for o in data["ops"]]
        return Graph(tensors, ops, set(data.get("outputs", [])))

    def to_json(self):
        return {"tensors": [{"name": t.name, "shape": list(t.shape), "layout": t.layout, "dtype": t.dtype} for t in self.tensors.values()],
                "ops": [{"kind": o.kind, "inputs": o.inputs, "output": o.output, "attrs": o.attrs} for o in self.ops],
                "outputs": sorted(self.outputs)}

def example(name):
    """Sinclair block fragments (B8 T128 D640): rows R=1024."""
    R, D, H = 1024, 640, 2560
    if name == "sinclair-mlp":
        # Training needs the pre-activation Z for the GELU derivative, so Z is an output and
        # bias+GELU cannot both fuse into the first GEMM; the second GEMM fuses bias+residual.
        return Graph.from_json({"tensors": [
            {"name": "x", "shape": [R, D]}, {"name": "w1", "shape": [H, D], "layout": "col"}, {"name": "b1", "shape": [H]},
            {"name": "y1", "shape": [R, H]}, {"name": "z", "shape": [R, H]}, {"name": "h", "shape": [R, H]},
            {"name": "w2", "shape": [D, H], "layout": "col"}, {"name": "b2", "shape": [D]}, {"name": "y2", "shape": [R, D]},
            {"name": "f", "shape": [R, D]}, {"name": "residual", "shape": [R, D]}, {"name": "out", "shape": [R, D]}],
            "ops": [{"kind": "gemm", "inputs": ["x", "w1"], "output": "y1"}, {"kind": "bias", "inputs": ["y1", "b1"], "output": "z"},
                    {"kind": "gelu", "inputs": ["z"], "output": "h"}, {"kind": "gemm", "inputs": ["h", "w2"], "output": "y2"},
                    {"kind": "bias", "inputs": ["y2", "b2"], "output": "f"}, {"kind": "add", "inputs": ["f", "residual"], "output": "out"}],
            "outputs": ["z", "h", "out"]})
    if name == "inference-mlp":
        # Inference: no backward, so bias+GELU fuse into the first GEMM.
        g = example("sinclair-mlp")
        g.outputs = {"out"}
        return g
    raise SystemExit("Unknown example " + name)

# ---------------------------------------------------------------- analysis

class CompileError(Exception):
    pass

def analyze(g):
    producers, consumers = {}, {name: [] for name in g.tensors}
    for i, op in enumerate(g.ops):
        if op.output in producers:
            raise CompileError(f"{op.output} produced twice")
        producers[op.output] = i
        for x in op.inputs:
            if x not in g.tensors:
                raise CompileError(f"unknown tensor {x}")
            consumers[x].append(i)
    # Topological order (the IR is SSA; reject cycles).
    order, state = [], {}
    def visit(i):
        if state.get(i) == 1:
            raise CompileError("cycle in graph")
        if state.get(i) == 2:
            return
        state[i] = 1
        for x in g.ops[i].inputs:
            if x in producers:
                visit(producers[x])
        state[i] = 2
        order.append(i)
    for i in range(len(g.ops)):
        visit(i)
    # Shape inference and checking.
    for i in order:
        op = g.ops[i]
        t = [g.tensors[x] for x in op.inputs]
        out = g.tensors[op.output]
        if op.kind == "gemm":
            a, b = t
            m, ka = (a.shape[1], a.shape[0]) if a.layout == "col" else a.shape
            kb, n = (b.shape[1], b.shape[0]) if b.layout == "col" else b.shape
            if ka != kb or tuple(out.shape) != (m, n):
                raise CompileError(f"gemm {op.output}: {a.shape}/{a.layout} x {b.shape}/{b.layout} -> {out.shape}")
            op.attrs.update(m=m, n=n, k=ka, flags=(1 if a.layout == "col" else 0) | (2 if b.layout == "col" else 0))
        elif op.kind == "bias":
            if len(t[1].shape) != 1 or t[1].shape[0] != t[0].shape[-1] or t[0].shape != out.shape:
                raise CompileError(f"bias {op.output}: shape mismatch")
        elif op.kind in ("gelu", "relu"):
            if t[0].shape != out.shape:
                raise CompileError(f"{op.kind} {op.output}: shape mismatch")
        elif op.kind == "add":
            if t[0].shape != t[1].shape or t[0].shape != out.shape:
                raise CompileError(f"add {op.output}: shape mismatch")
        else:
            raise CompileError("unsupported op " + op.kind)
    return producers, consumers, order

def aligned(m, n, k, flags):
    return n % 4 == 0 and (m % 4 == 0 if flags & 1 else k % 4 == 0) and (k % 4 == 0 if flags & 2 else True)

def fuse(g, producers, consumers, order):
    """Greedy GEMM-epilogue fusion with recorded decisions."""
    kernels, decisions, taken = [], [], set()
    for i in order:
        op = g.ops[i]
        if op.kind != "gemm" or i in taken:
            continue
        taken.add(i)
        chain, current, residual = [], op.output, None
        while True:
            users = consumers[current]
            if current in g.outputs:
                if chain or True:
                    decisions.append({"after": current, "fused": False, "reason": "intermediate is a graph output (needed later, e.g. by backward)"} if users else None)
                break
            if len(users) != 1:
                if users:
                    decisions.append({"after": current, "fused": False, "reason": f"{len(users)} consumers"})
                break
            nxt = g.ops[users[0]]
            if nxt.kind not in ELEMENTWISE or nxt.inputs[0] != current:
                decisions.append({"after": current, "fused": False, "reason": f"next op {nxt.kind} is not a fusable elementwise epilogue"})
                break
            if nxt.kind == "add":
                if residual is not None:
                    decisions.append({"after": current, "fused": False, "reason": "only one residual input per kernel"})
                    break
                residual = nxt.inputs[1]
            if nxt.kind == "bias" and any(c[0] == "bias" for c in chain):
                decisions.append({"after": current, "fused": False, "reason": "only one bias per kernel"})
                break
            chain.append((nxt.kind if nxt.kind != "add" else "residual", nxt.inputs[1] if len(nxt.inputs) > 1 else None))
            taken.add(users[0])
            decisions.append({"after": current, "fused": True, "op": nxt.kind})
            current = nxt.output
        decisions = [d for d in decisions if d]
        a = op.attrs
        kernels.append({"gemm": op.output, "inputs": op.inputs, "output": current, "m": a["m"], "n": a["n"], "k": a["k"], "flags": a["flags"],
                        "epilogue": [c[0] for c in chain], "bias": next((c[1] for c in chain if c[0] == "bias"), None), "residual": residual,
                        "aligned": aligned(a["m"], a["n"], a["k"], a["flags"])})
    leftovers = [g.ops[i].kind + ":" + g.ops[i].output for i in order if i not in taken]
    return kernels, decisions, leftovers

# ---------------------------------------------------------------- specialization and codegen

TEMPLATES = {"fp32": "apex_v3_gemm.comp", "fp16_acc32": "apex_v31_gemm_f16.comp", "fp16_acc16": "apex_v31_gemm_f16.comp"}

def heuristic_tile(m, n):
    tiles = lambda bm, bn: ((m + bm - 1) // bm) * ((n + bn - 1) // bn)
    if tiles(128, 128) >= 40:
        return {"bm": 128, "bn": 128, "tm": 8, "tn": 8, "bk": 16}
    if tiles(128, 64) >= 40:
        return {"bm": 128, "bn": 64, "tm": 8, "tn": 4, "bk": 16}
    return {"bm": 64, "bn": 64, "tm": 4, "tn": 4, "bk": 16}

def db_tile(db, m, n, k, flags, precision):
    """Fastest valid, unsplit Catalyst record for this shape/layout/precision, if any."""
    if not db:
        return None, None
    family = "fp32" if precision == "fp32" else "fp16"
    want_flush = None if precision == "fp32" else (0 if precision == "fp16_acc32" else 16)
    best = None
    for key, rec in db.get("records", {}).items():
        parts = key.split("|")
        if len(parts) < 7 or parts[2] != f"{m}x{n}x{k}" or parts[3] != f"flags{flags}" or parts[4] != family or parts[5] != "w0":
            continue
        if not rec.get("valid") or not rec.get("gflops"):
            continue
        stem = parts[6]
        fields = {x[0]: x[1:] for x in stem.split("_")[2:] if x and x[0] in "tksdf"}
        try:
            bm, bn = map(int, stem.split("_")[1].split("x"))
            tm, tn = map(int, fields["t"].split("x"))
            bk = int(fields["k"])
            split = int(fields.get("s", 1))
            flush = int(fields.get("f", 0))
            dbuf = int(fields.get("d", 0))
        except (KeyError, ValueError):
            continue
        if split != 1 or dbuf != 0 or (want_flush is not None and flush != want_flush):
            continue
        if best is None or rec["gflops"] > best[1]["gflops"]:
            best = ({"bm": bm, "bn": bn, "tm": tm, "tn": tn, "bk": bk}, rec)
    return best if best else (None, None)

def epilogue_source(ops, precision):
    vec_d = precision != "fp32"  # the FP16 template declares d as vec4[]
    def load4(index):
        return f"d[({index})/4u]" if vec_d else f"vec4(d[{index}],d[{index}+1u],d[{index}+2u],d[{index}+3u])"
    lines = ["#define APEX_EPILOGUE 1",
             "float apexErf(float x){float z=abs(x),t=1.0/(1.0+0.3275911*z);"
             "float v=1.0-(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-0.284496736)*t+0.254829592)*t*exp(-z*z);return x<0.0?-v:v;}",
             "vec4 apexEpilogue(vec4 v,uint row,uint col){"]
    for op in ops:
        if op == "bias":
            lines.append("  v+=" + load4("col") + ";")
        elif op == "gelu":
            lines.append("  for(uint i=0u;i<4u;++i)v[i]=0.5*v[i]*(1.0+apexErf(v[i]*0.7071067812));")
        elif op == "relu":
            lines.append("  v=max(v,vec4(0));")
        elif op == "residual":
            lines.append("  v+=" + load4("p.n+row*p.n+col") + ";")
    lines.append("  return v;}")
    return "\n".join(lines) + "\n"

def generate(template_text, ops, precision):
    anchor = "layout(push_constant)"
    at = template_text.index(anchor)
    end = template_text.index("\n", at) + 1
    return template_text[:end] + epilogue_source(ops, precision) + template_text[end:]

def defines(tile, precision):
    d = {"BM": tile["bm"], "BN": tile["bn"], "TM": tile["tm"], "TN": tile["tn"], "BK": tile["bk"]}
    if precision == "fp32":
        d.update(SPLIT=1, DBUF=0)
    else:
        d["FLUSH"] = 0 if precision == "fp16_acc32" else 16
    return d

def compile_kernel(glslc, source, defs, cache):
    ident = subprocess.run([glslc, "--version"], capture_output=True, text=True).stdout.splitlines()[:1]
    key = hashlib.sha256((source + json.dumps(defs, sort_keys=True) + "".join(ident)).encode()).hexdigest()[:24]
    spv = cache / f"apex_compiled_{key}.spv"
    hit = spv.exists()
    if not hit:
        src = cache / f"apex_compiled_{key}.comp"
        src.write_text(source, encoding="utf-8")
        r = subprocess.run([glslc, "--target-env=vulkan1.1", "-O", *[f"-D{k}={v}" for k, v in defs.items()], str(src), "-o", str(spv)], capture_output=True, text=True)
        if r.returncode:
            raise CompileError("glslc: " + r.stderr[-500:])
    return spv, key, hit

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--build", type=pathlib.Path, required=True, help="Folder with biocompute_apex_v3_gemm and SPIR-V")
    p.add_argument("--graph", type=pathlib.Path, help="Graph JSON (see --dump-example)")
    p.add_argument("--example", choices=("sinclair-mlp", "inference-mlp"))
    p.add_argument("--dump-example", action="store_true", help="Print the example graph JSON and exit")
    p.add_argument("--precision", choices=tuple(TEMPLATES), default="fp32")
    p.add_argument("--db", type=pathlib.Path, help="Catalyst kernel-db.json for tile selection")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--glslc")
    p.add_argument("--shapes-scale", type=int, default=1, help="Divide every dimension by this (fast validation on software Vulkan)")
    p.add_argument("--out", type=pathlib.Path, required=True)
    a = p.parse_args()
    if a.dump_example:
        print(json.dumps(example(a.example or "sinclair-mlp").to_json(), indent=2))
        return 0
    if bool(a.graph) == bool(a.example):
        p.error("Give exactly one of --graph or --example")
    g = Graph.from_json(json.loads(a.graph.read_text(encoding="utf-8"))) if a.graph else example(a.example)
    if a.shapes_scale > 1:
        for t in g.tensors.values():
            t.shape = tuple(max(4, x // a.shapes_scale) for x in t.shape)
    here = pathlib.Path(__file__).resolve().parent
    bundled = next((str(here / n) for n in ("glslc.exe", "glslc") if (here / n).is_file()), None)
    glslc = a.glslc or bundled or shutil.which("glslc") or (os.path.join(os.environ["VULKAN_SDK"], "Bin", "glslc.exe") if os.environ.get("VULKAN_SDK") else None)
    if not glslc:
        raise SystemExit("glslc not found")
    build = a.build.resolve()
    tool = next((build / n for n in ("biocompute_apex_v3_gemm.exe", "biocompute_apex_v3_gemm", "Release/biocompute_apex_v3_gemm.exe") if (build / n).exists()), None)
    if not tool:
        raise SystemExit("biocompute_apex_v3_gemm not found in --build")
    shaders = next(d for d in (build / "shaders", build.parent / "shaders", pathlib.Path(__file__).resolve().parent.parent / "shaders") if (d / TEMPLATES[a.precision]).is_file())
    out = a.out.resolve()
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    db = json.loads(a.db.read_text(encoding="utf-8")) if a.db else None
    producers, consumers, order = analyze(g)
    kernels, decisions, leftovers = fuse(g, producers, consumers, order)
    template = (shaders / TEMPLATES[a.precision]).read_text(encoding="utf-8")
    results = []
    for kern in kernels:
        entry = dict(kern, precision=a.precision)
        if not kern["aligned"]:
            entry.update(status="fallback", reason="shape violates the vec4 alignment contract; runtime V2 kernels apply")
            results.append(entry)
            continue
        tile, rec = db_tile(db, kern["m"], kern["n"], kern["k"], kern["flags"], a.precision)
        entry["tile_source"] = "catalyst_db" if tile else "heuristic"
        tile = tile or heuristic_tile(kern["m"], kern["n"])
        entry["tile"] = tile
        try:
            spv, key, hit = compile_kernel(glslc, generate(template, kern["epilogue"], a.precision), defines(tile, a.precision), cache)
        except CompileError as ex:
            entry.update(status="fallback", reason=str(ex))
            results.append(entry)
            continue
        entry.update(spv=str(spv), cache_key=key, cache_hit=hit)
        cmd = [str(tool), "epilogue", str(build), str(a.device), str(spv), str(tile["bm"]), str(tile["bn"]),
               {"fp32": "fp32", "fp16_acc32": "fp16", "fp16_acc16": "fp16_acc16"}[a.precision], ",".join(kern["epilogue"]) or "none", str(a.repeats),
               str(kern["m"]), str(kern["n"]), str(kern["k"]), str(kern["flags"])]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        rows = [json.loads(l) for l in r.stdout.splitlines() if l.startswith("{")]
        v = rows[-1] if rows else {"supported": False, "reason": (r.stdout + r.stderr)[-300:]}
        entry["validation"] = v
        entry["status"] = "compiled" if v.get("valid") else "fallback"
        if entry["status"] == "fallback":
            entry["reason"] = "failed independent validation" if v.get("supported") else "device rejected pipeline"
        results.append(entry)
    report = {"schema": "biocompute-apex-compiler-1", "graph": g.to_json(), "precision": a.precision,
              "fusion_decisions": decisions, "unfused_ops": leftovers, "kernels": results,
              "summary": {"kernels": len(results), "compiled": sum(r["status"] == "compiled" for r in results),
                          "fallback": sum(r["status"] == "fallback" for r in results),
                          "fused_epilogue_ops": sum(len(r["epilogue"]) for r in results if r["status"] == "compiled")}}
    (out / "compile-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    print("Report:", out / "compile-report.json")
    return 0 if report["summary"]["fallback"] == 0 else 2

if __name__ == "__main__":
    raise SystemExit(main())
