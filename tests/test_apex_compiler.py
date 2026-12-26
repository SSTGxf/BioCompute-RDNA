"""Apex Compiler V1 checks: analysis errors, fusion decisions, codegen + independent
validation at every precision, compile cache, Catalyst DB tile selection, alignment fallback."""
import json
import pathlib
import subprocess
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "tools"))
import apex_compiler as ac  # noqa: E402

def run(build, out, *args):
    p = subprocess.run([sys.executable, str(pathlib.Path(ac.__file__)), "--build", str(build), "--out", str(out), "--repeats", "1", *args],
                       capture_output=True, text=True, timeout=900)
    print(p.stdout[-800:], p.stderr[-800:], flush=True)
    return p.returncode, json.loads((out / "compile-report.json").read_text())

def main():
    build = pathlib.Path(sys.argv[1]).resolve()
    # Analysis rejects inconsistent graphs.
    bad = ac.example("sinclair-mlp"); bad.tensors["w1"].shape = (2560, 641)
    try:
        ac.analyze(bad); raise AssertionError("shape mismatch not detected")
    except ac.CompileError:
        pass
    cyc = ac.Graph.from_json({"tensors": [{"name": "a", "shape": [4, 4]}, {"name": "b", "shape": [4, 4]}],
                              "ops": [{"kind": "relu", "inputs": ["b"], "output": "a"}, {"kind": "relu", "inputs": ["a"], "output": "b"}]})
    try:
        ac.analyze(cyc); raise AssertionError("cycle not detected")
    except ac.CompileError:
        pass
    # Fusion respects outputs needed by backward.
    g = ac.example("sinclair-mlp"); k, d, left = ac.fuse(g, *ac.analyze(g))
    assert [x["epilogue"] for x in k] == [["bias"], ["bias", "residual"]], k
    assert any(not x["fused"] and "graph output" in x["reason"] for x in d) and left == ["gelu:h"], (d, left)
    g = ac.example("inference-mlp"); k, _, left = ac.fuse(g, *ac.analyze(g))
    assert [x["epilogue"] for x in k] == [["bias", "gelu"], ["bias", "residual"]] and not left
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        for precision in ("fp32", "fp16_acc32", "fp16_acc16"):
            rc, rep = run(build, root / precision, "--example", "inference-mlp", "--precision", precision, "--shapes-scale", "16")
            assert rc == 0 and rep["summary"]["compiled"] == 2 and rep["summary"]["fused_epilogue_ops"] == 4, rep["summary"]
            assert all(x["validation"]["valid"] and x["tile_source"] == "heuristic" for x in rep["kernels"])
        # Second compile of the same graph hits the SPIR-V cache.
        rc, rep = run(build, root / "fp32", "--example", "inference-mlp", "--precision", "fp32", "--shapes-scale", "16")
        assert rc == 0 and all(x["cache_hit"] for x in rep["kernels"])
        # Catalyst kernel database drives tile choice when it has a valid record for the shape.
        db = {"schema": "biocompute-kernel-db-1", "records": {
            "id|abc|64x160x40|flags2|fp32|w0|fp32_32x32_t4x4_k8_s1_d0": {"valid": True, "gflops": 99.0},
            "id|abc|64x160x40|flags2|fp32|w0|fp32_64x64_t4x4_k16_s1_d0": {"valid": True, "gflops": 50.0},
            "id|abc|64x160x40|flags2|fp32|w0|fp32_64x64_t4x4_k16_s4_d0": {"valid": True, "gflops": 500.0}}}
        (root / "db.json").write_text(json.dumps(db))
        rc, rep = run(build, root / "db", "--example", "inference-mlp", "--shapes-scale", "16", "--db", str(root / "db.json"))
        first = rep["kernels"][0]
        assert rc == 0 and first["tile_source"] == "catalyst_db" and first["tile"]["bm"] == 32 and first["tile"]["bk"] == 8, first
        # Misaligned shapes fall back to the runtime's existing kernels.
        odd = ac.example("inference-mlp").to_json()
        for t in odd["tensors"]:  # small graph with width 42: violates the vec4 contract
            t["shape"] = [42 if x == 640 else x // 16 for x in t["shape"]]
        (root / "odd.json").write_text(json.dumps(odd))
        rc, rep = run(build, root / "odd", "--graph", str(root / "odd.json"))
        assert rc == 2 and rep["summary"]["fallback"] >= 1 and any("alignment" in x.get("reason", "") for x in rep["kernels"])
    print("Apex Compiler V1 PASS")

if __name__ == "__main__":
    main()
