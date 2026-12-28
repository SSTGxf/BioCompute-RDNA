"""Apex Tech V4.2 "Project Phoenix" end-to-end checks (software or hardware Vulkan).

Covers, on whatever adapter index 0 is (Mesa lavapipe in CI):
- V4.2 FP32 (apex_v42=1) is bit-identical to the V4.1 reference (apex_v4=1), including every
  checkpoint written by Checkpoint Engine V3 (device snapshot and host stream, multi-chunk).
- Checkpoint V3: stale .partial recovery, retention, integrity sidecars, corruption detection.
- Mixed (apex_v42=2) and packed (apex_v42=3) FP16 with GEMM V5 selection and Graph V2:
  FP32-tolerance validation loss, one graph replay per step, steady-state submissions,
  bit-identical resume after GPU-resident loss scaling, overflow skip/backoff/growth.
- Phoenix selection cache persistence, invalidation and forced kernels.
- Architecture override logging and invalid-option rejection.
These are functional checks. Software Vulkan timings are not GPU performance evidence.
"""
import math
import pathlib
import re
import struct
import subprocess
import sys
import tempfile


def field(log, name):
    m = re.search(r"(?:^|\s)" + name + r"=([^\s]+)", log)
    assert m, (name, log[-800:])
    return m.group(1)


def num(log, name):
    return float(field(log, name))


def main():
    exe, shaders = map(lambda p: pathlib.Path(p).resolve(), sys.argv[1:3])
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        small_train, small_val = root / "train.u32", root / "val.u32"
        small_train.write_bytes(struct.pack("<128I", *(i % 64 for i in range(128))))
        small_val.write_bytes(struct.pack("<64I", *((i * 7) % 64 for i in range(64))))
        big_train, big_val = root / "train1k.u32", root / "val1k.u32"
        big_train.write_bytes(struct.pack("<512I", *((i * 37) % 1024 for i in range(512))))
        big_val.write_bytes(struct.pack("<128I", *((i * 11) % 1024 for i in range(128))))

        def run(name, options, steps=6, model=("2", "4", "32", "4", "5", "64"), data=(small_train, small_val),
                resume=None, expect_fail=False, prepare=None):
            out = root / (name + ".bin")
            opt = root / (name + ".txt")
            opt.write_text(options)
            if prepare:
                prepare(out)
            cmd = [str(exe), *model, str(steps), str(shaders), "0", ".1", ".001", "--corpus", str(data[0]), str(data[1]), str(out)]
            if resume:
                cmd.append(str(resume))
            p = subprocess.run(cmd + ["--options", str(opt)], capture_output=True, text=True, timeout=600)
            log = p.stdout + p.stderr
            if expect_fail:
                assert p.returncode != 0 and "PASS" not in p.stdout, (name, log[-1500:])
                return out, log
            print(name, "rc", p.returncode, log[-600:].replace("\n", " | ")[:600], flush=True)
            assert p.returncode == 0 and "PASS" in p.stdout, (name, log[-2500:])
            return out, log

        big = ("2", "4", "64", "4", "5", "1024")
        bigdata = (big_train, big_val)
        # ---- FP32: V4.2 equals the V4.1 reference, Checkpoint V3 equals V4.1 checkpoints ----
        ref, ref_log = run("v41_fp32", "apex_v4=1\ninterval=2\nclip=0.01\n", model=big, data=bigdata)
        assert "apex_version=4.1.0-alpha1" in ref_log
        dev, dev_log = run("v42_fp32_device", "apex_v42=1\ninterval=2\nclip=0.01\ncheckpoint_chunk_mib=1\n", model=big, data=bigdata)
        host, host_log = run("v42_fp32_host", "apex_v42=1\ninterval=2\nclip=0.01\ncheckpoint_chunk_mib=1\ncheckpoint_snapshot=host\n", model=big, data=bigdata)
        assert "apex_version=4.2.0-phoenix" in dev_log and "phoenix_arch_active=" in dev_log
        assert "mode=device_snapshot" in dev_log and "mode=host_stream" in host_log
        assert num(dev_log, "checkpoint_v3_chunks") >= 4, "multi-chunk stream expected"
        for suffix in ("", ".step2", ".step4"):
            a, b, c = (pathlib.Path(str(x) + suffix) for x in (ref, dev, host))
            assert a.read_bytes() == b.read_bytes() == c.read_bytes(), suffix
            assert pathlib.Path(str(a) + ".fnv1a64").read_text() == pathlib.Path(str(b) + ".fnv1a64").read_text() == pathlib.Path(str(c) + ".fnv1a64").read_text()
        fp32_val = num(dev_log, "validation_loss")
        assert num(dev_log, "profile_sync_submissions") <= num(ref_log, "profile_sync_submissions") + 2

        # ---- Checkpoint V3 recovery and retention ----
        def stale(out):
            pathlib.Path(str(out) + ".step2.partial").write_bytes(b"torn")
        kept, kept_log = run("retain", "apex_v42=1\ninterval=1\nclip=0.01\ncheckpoint_keep=2\n", steps=5, prepare=stale)
        assert "checkpoint_v3_stale_partial_removed=" in kept_log
        steps_left = sorted(p.name for p in root.glob("retain.bin.step*") if not p.name.endswith(".fnv1a64"))
        assert steps_left == ["retain.bin.step3", "retain.bin.step4"], steps_left
        assert not list(root.glob("retain.bin*.partial"))
        corrupt = root / "corrupt.bin"
        raw = bytearray((root / "retain.bin.step4").read_bytes())
        raw[200] ^= 1
        corrupt.write_bytes(raw)
        pathlib.Path(str(corrupt) + ".fnv1a64").write_text(pathlib.Path(str(root / "retain.bin.step4") + ".fnv1a64").read_text())
        _, log = run("corrupt_resume", "apex_v42=1\ninterval=1\nclip=0.01\n", steps=5, resume=corrupt, expect_fail=True)
        assert "integrity check failed" in log

        # ---- Half precision: GEMM V5 selection + Graph V2 ----
        small_fp32, small_fp32_log = run("v42_fp32_small", "apex_v42=1\ninterval=2\nclip=0.01\n", steps=30)
        small_val_fp32 = num(small_fp32_log, "validation_loss")
        for mode, precision in ((2, "fp16_acc32"), (3, "fp16_acc16")):
            out, log = run(f"v42_mode{mode}", f"apex_v42={mode}\ninterval=10\nclip=0.01\n", steps=30)
            assert f"precision={precision} " in log and "precision_fallback=" not in log
            assert num(log, "phoenix_v5_calls") > 0 and num(log, "fused_steps") == 29
            assert num(log, "graph_replays") >= 27 and num(log, "overflow_skips") == 0
            assert abs(num(log, "validation_loss") - small_val_fp32) < 0.05
            assert "phoenix_select=" in log and "source=measured" in log
            short, short_log = run(f"v42_mode{mode}_short", f"apex_v42={mode}\ninterval=10\nclip=0.01\n", steps=10)
            per_step = (num(log, "sync_submissions_excluding_selection") - num(short_log, "sync_submissions_excluding_selection")) / 20
            assert per_step <= 1.25, ("steady-state synchronous submissions per step", per_step)
            assert num(log, "profile_sync_submissions") < 250

        # Resume after GPU-resident loss scaling is bit-identical (cached kernel choices).
        cache = root / "phoenix-cache"
        opts = f"apex_v42=3\ninterval=2\nclip=0.01\ncache_file={cache}\n"
        whole, whole_log = run("resume_whole", opts)
        assert "phoenix_cache=empty" in whole_log
        resumed, resumed_log = run("resume_part", opts, resume=root / "resume_whole.bin.step2")
        assert "phoenix_cache=loaded" in resumed_log and num(resumed_log, "phoenix_cache_hits") > 0
        assert "checkpoint_integrity=verified" in resumed_log
        assert whole.read_bytes() == resumed.read_bytes()
        # A foreign cache identity is invalidated, not trusted.
        cache_file = pathlib.Path(str(cache) + ".phoenix")
        lines = cache_file.read_text().splitlines()
        cache_file.write_text("\n".join(["phoenix-select-1|foreign"] + lines[1:]) + "\n")
        _, stale_log = run("cache_stale", opts)
        assert "phoenix_cache=stale_invalidated" in stale_log

        # Overflow: GPU skips the update, halves the scale, and grows it again.
        _, ov_log = run("overflow", "apex_v42=3\ninterval=4\nclip=0.01\nloss_scale_init=1048576\nloss_scale_max=16777216\nloss_scale_interval=1\n", steps=12)
        assert num(ov_log, "overflow_skips") > 0 and "status=gradient_overflow" in ov_log and "loss_scale_grow=" in ov_log
        assert "precision_fallback=" not in ov_log
        assert math.isfinite(num(ov_log, "validation_loss"))

        # Selection budget: once exhausted, remaining shapes use the validated profile default.
        _, budget_log = run("budget", "apex_v42=2\ninterval=2\nclip=0.01\nphoenix_select=2\nphoenix_select_budget_ms=1\n")
        assert "phoenix_select_budget_exhausted=" in budget_log and "source=default_budget" in budget_log and "source=measured" in budget_log

        # Forced kernel (validated) and precision mismatch rejection.
        _, forced_log = run("forced", "apex_v42=3\ninterval=2\nclip=0.01\nphoenix_kernel=p5_32x32_t64_k16_f16\n")
        assert "source=forced" in forced_log and "kernel=p5_32x32_t64_k16_f16_fold16" in forced_log
        _, log = run("forced_bad", "apex_v42=2\nphoenix_kernel=p5_32x32_t64_k16_f16\n", expect_fail=True)
        assert "phoenix_kernel must name" in log

        # Architecture override is logged; it changes policy only.
        _, arch_log = run("arch_n10", "apex_v42=3\ninterval=2\nclip=0.01\nphoenix_arch=n10\nphoenix_select=0\n")
        assert field(arch_log, "phoenix_arch_active") == "n10" and "phoenix_detection=user_override" in arch_log
        assert "kernel=p5_64x32_t128_k16_f16" in arch_log and "source=default" in arch_log
        _, log = run("arch_bad", "apex_v42=1\nphoenix_arch=n99\n", expect_fail=True)
        assert "Unknown phoenix_arch" in log

        # Invalid combinations are rejected before training.
        for name, extra, message in (
                ("bad_select", "fast_path=1\nphoenix_select=2\n", "require apex_v42"),
                ("bad_tune", "apex_v42=3\nautotune=1\n", "V4.2 requires dedicated"),
                ("bad_both", "apex_v42=1\napex_v4=1\n", "V4.2 requires dedicated"),
                ("bad_snapshot", "apex_v42=1\ncheckpoint_snapshot=disk\n", "checkpoint_snapshot"),
                ("bad_scale", "apex_v42=3\nloss_scale_init=3\n", "loss_scale_init"),
                ("bad_scale_fp32", "apex_v42=1\nloss_scale_init=64\n", "loss_scale_init")):
            _, log = run(name, extra, expect_fail=True)
            assert message in log, (name, log[-500:])
    print("Apex V4.2 end-to-end PASS")


if __name__ == "__main__":
    main()
