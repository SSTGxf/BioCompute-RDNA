"""Apex Tech V3.1 end-to-end checks (software or hardware Vulkan).

- FP32 V3.1 (barrier elision, whole-step, graph replay) is bit-identical to the V2.2 deep path.
- V3.1 packed-FP16 training (FP32 and chunked FP16 accumulation, dynamic loss scaling) stays
  within the FP32 validation tolerance, resumes, and matches the older mixed path closely.
- matrix_auto disables itself when cooperative matrices are unsupported, slower or wrong.
- kernel_profile entries are validated on first use; wrong kernels and foreign profiles are
  rejected without changing results.
- Checkpoint integrity sidecars are written, verified on resume, and detect corruption.
- Invalid option combinations are rejected.
"""
import math
import pathlib
import re
import struct
import subprocess
import sys
import tempfile

def field(log, name):
    m = re.search(r"\b" + name + r"=([^\s]+)", log)
    assert m, name
    return m.group(1)

def num(log, name):
    return float(field(log, name))

def close(a, b, atol=2e-5, rtol=2e-4):
    x, y = a.read_bytes(), b.read_bytes()
    assert x[:56] == y[:56] and len(x) == len(y), (a, b)
    for (u,), (v,) in zip(struct.iter_unpack("<f", x[56:]), struct.iter_unpack("<f", y[56:])):
        assert math.isfinite(u) and math.isfinite(v) and abs(u - v) <= atol + rtol * abs(v), (u, v)

BASE = "fast_path=1\ninterval=1\nclip=0.01\nv22=1\ndeep_v22=1\n"

def main():
    exe, shaders = map(lambda p: pathlib.Path(p).resolve(), sys.argv[1:3])
    tool = next(p for p in (exe.parent / "biocompute_apex_v3_gemm.exe", exe.parent / "biocompute_apex_v3_gemm") if p.exists())
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        train, val = root / "train.u32", root / "val.u32"
        train.write_bytes(struct.pack("<128I", *(i % 64 for i in range(128))))
        val.write_bytes(struct.pack("<64I", *((i * 7) % 64 for i in range(64))))
        def run(name, extra="", steps=3, resume=None, expect_fail=False):
            out = root / (name + ".bin"); opt = root / (name + ".txt")
            opt.write_text(BASE + extra)
            cmd = [str(exe), "2", "4", "32", "4", "5", "64", str(steps), str(shaders), "0", ".1", ".001", "--corpus", str(train), str(val), str(out)]
            if resume:
                cmd.append(str(resume))
            p = subprocess.run(cmd + ["--options", str(opt)], capture_output=True, text=True, timeout=300)
            if expect_fail:
                assert p.returncode != 0 and "PASS" not in p.stdout, (name, p.stdout[-1500:])
                return out, p.stdout + p.stderr
            print(name, p.stdout[-1200:], p.stderr, flush=True)
            assert p.returncode == 0 and "PASS" in p.stdout, name
            return out, p.stdout

        deep, deep_log = run("deep")
        fp32_val = num(deep_log, "validation_loss")

        # FP32 V3.1: barrier elision must not change a single bit.
        for name, extra in (("p31", "apex_v31=1\n"), ("p31_full", "apex_v31=1\nwhole_step=1\ngraph_replay=1\nasync_checkpoint=1\n")):
            out, log = run(name, extra)
            assert out.read_bytes() == deep.read_bytes(), name
            assert num(log, "barriers_elided") > 0 and num(log, "apex_v3_calls") > 0
        assert "runtime_kernel=" in log and "precision=fp32" in log
        assert field(log, "vram_process_usage_peak_bytes") == "unavailable" or num(log, "vram_process_usage_peak_bytes") > 0

        # Packed FP16 with FP32 accumulation vs the older mixed path (same input rounding).
        old, old_log = run("mixed_old", "mixed=1\n")
        h32, h32_log = run("v31_acc32", "apex_v31=1\nmixed=1\n")
        assert num(h32_log, "apex_v31_fp16") == 1 and num(h32_log, "v31_fp16_calls") > 0
        assert "precision=fp16_acc32" in h32_log
        close(old, h32, atol=1e-4, rtol=1e-3)
        assert abs(num(h32_log, "validation_loss") - fp32_val) < .05

        # Packed FP16 accumulation (v_pk_fma_f16 on RDNA) with dynamic loss scaling.
        scale = "apex_v31=1\nmixed=1\nf16_accumulate=1\ndynamic_scale=1\nasync_checkpoint=1\n"
        h16, h16_log = run("v31_acc16", scale)
        assert "precision=fp16_acc16" in h16_log and "precision_fallback" not in h16_log
        assert abs(num(h16_log, "validation_loss") - fp32_val) < .05
        assert struct.unpack_from("<I", h16.read_bytes(), 4)[0] == 2
        resumed, res_log = run("v31_acc16_resumed", scale, resume=root / "v31_acc16.bin.step1")
        close(h16, resumed, atol=0, rtol=0)
        assert "checkpoint_integrity=verified" in res_log

        # Cooperative matrix auto-probe: never breaks training; when disabled, results equal V3.1 FP16.
        auto, auto_log = run("matrix_auto", "apex_v31=1\nmixed=1\nmatrix_auto=1\n")
        if field(auto_log, "matrix_auto") == "disabled":
            assert auto.read_bytes() == h32.read_bytes()
        else:
            assert abs(num(auto_log, "validation_loss") - fp32_val) < .05

        # Kernel profiles: a correct entry is used, a wrong kernel and a foreign device are rejected.
        bench = subprocess.run([str(tool), "bench", str(shaders), "0", "1", "4", "4", "4", "0"], capture_output=True, text=True, timeout=120).stdout
        identity = re.search(r"tuning_identity=(\S+)", bench).group(1)
        def profile(name, ident, entries):
            path = root / (name + ".txt")
            path.write_text("apex-kernel-profile-1\nidentity " + ident + "\n" + "\n".join(entries) + "\n")
            return path
        good = profile("good", identity, [f"fp32 8 32 32 2 64 64 1 0 {shaders / 'apex_v3_gemm_64x64.spv'}"])
        out, log = run("profile_good", f"apex_v31=1\nkernel_profile={good}\n")
        assert "kernel_profile_accepted=8x32x32" in log and num(log, "profile_kernel_calls") > 0
        assert out.read_bytes() == deep.read_bytes()
        bad = profile("bad", identity, [f"fp32 8 128 32 6 64 64 1 0 {shaders / 'apex_v3_gemm_64x64_s4.spv'}"])
        out, log = run("profile_bad", f"apex_v31=1\nwhole_step=1\ngraph_replay=1\nkernel_profile={bad}\n")
        assert "kernel_profile_rejected=8x128x32" in log and num(log, "profile_kernel_calls") == 0
        assert out.read_bytes() == deep.read_bytes()
        foreign = profile("foreign", "0:0:0:0:0", [f"fp32 8 32 32 2 64 64 1 0 {shaders / 'apex_v3_gemm_64x64.spv'}"])
        out, log = run("profile_foreign", f"apex_v31=1\nkernel_profile={foreign}\n")
        assert "kernel_profile_rejected=identity_mismatch" in log and out.read_bytes() == deep.read_bytes()
        half = profile("half", identity, [f"fp16 8 32 32 2 64 64 1 0 {shaders / 'apex_v31_f16_64x64_acc32.spv'}"])
        out, log = run("profile_half", f"apex_v31=1\nmixed=1\nkernel_profile={half}\n")
        assert "kernel_profile_accepted=8x32x32" in log and "precision=fp16" in log
        assert out.read_bytes() == h32.read_bytes()

        # Checkpoint integrity sidecar detects corruption on resume.
        step1 = root / "p31_full.bin.step1"
        assert pathlib.Path(str(step1) + ".fnv1a64").is_file()
        corrupt = root / "corrupt.bin"
        raw = bytearray(step1.read_bytes()); raw[100] ^= 1; corrupt.write_bytes(raw)
        pathlib.Path(str(corrupt) + ".fnv1a64").write_text(pathlib.Path(str(step1) + ".fnv1a64").read_text())
        _, log = run("corrupt_resume", "apex_v31=1\n", resume=corrupt, expect_fail=True)
        assert "integrity check failed" in log, log[-400:]

        # Invalid combinations are rejected before any GPU work.
        for name, extra in (("bad_acc", "apex_v31=1\nf16_accumulate=1\n"), ("bad_matrix", "apex_v31=1\nmatrix_auto=1\n"),
                            ("bad_profile", "kernel_profile=x.txt\n"), ("bad_nodeep", "apex_v31=1\ndeep_v22=0\n"),
                            ("bad_mixed_graph", "apex_v31=1\nmixed=1\ngraph_replay=1\n")):
            _, log = run(name, extra.replace("deep_v22=0\n", ""), expect_fail=True) if name != "bad_nodeep" else (None, None)
            if name == "bad_nodeep":
                opt = root / "nodeep.txt"; opt.write_text("fast_path=1\nv22=1\napex_v31=1\n")
                p = subprocess.run([str(exe), "2", "4", "32", "4", "5", "64", "1", str(shaders), "0", ".1", ".001", "--corpus", str(train), str(val), str(root / "nodeep.bin"), "--options", str(opt)], capture_output=True, text=True)
                log = p.stdout + p.stderr
                assert p.returncode != 0
            assert "Invalid options" in log, (name, log[-400:])
    print("Apex V3.1 end-to-end PASS")

if __name__ == "__main__":
    main()
