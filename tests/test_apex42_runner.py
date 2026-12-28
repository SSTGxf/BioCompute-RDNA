"""Apex V4.2 hardware runner checks with a simulated trainer (no GPU)."""
import json
import os
import re
import sys
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import apex42  # noqa: E402

INFO = """adapter_index=0 device=AMD Radeon RX 6700 XT vendor=4098 device_id=29663 driver=1 api_version=1
adapter_index=0 phoenix_arch=n22 phoenix_detection=pci_device_id phoenix_gfx=gfx1031 phoenix_cus=40 phoenix_nominal_fp32_tflops=13.21 phoenix_nominal_fp16_tflops=26.43 phoenix_nominal_memory_gbs=384 phoenix_infinity_cache_mib=96 pci_location=0000:0b:00.0 driver_id=1 driver_name="AMD proprietary driver" driver_info="24.12.1"
adapter_index=1 device=AMD Radeon RX 6950 XT vendor=4098 device_id=29605 driver=1 api_version=1
adapter_index=1 phoenix_arch=n21 phoenix_detection=pci_device_id phoenix_gfx=gfx1030 phoenix_cus=80 phoenix_nominal_fp32_tflops=23.65 phoenix_nominal_fp16_tflops=47.31 phoenix_nominal_memory_gbs=576 phoenix_infinity_cache_mib=128 pci_location=0000:03:00.0 driver_id=1 driver_name="AMD proprietary driver" driver_info="24.12.1"
adapter_index=2 device=Other vendor=4318 device_id=1 driver=2 api_version=1
"""


def fake_log(index, mode, steps, kernel_precision):
    name = apex42.adapters(INFO)[index]["name"]
    k = "" if mode == "fp32" else f"runtime_kernel=1024x640x640 flags=2 precision={kernel_precision} kernel=p5_64x64_t128_k16_f16_fold16 source=measured\n"
    return (f"apex_version=4.2.0-phoenix apex_v42={apex42.PRECISIONS[mode]}\ndevice={name} vendor=4098 driver=1\n{k}"
            f"step={steps} loss=8\nvalidation_loss=9 final_loss=8 training_tokens=2048 end_to_end_tokens_per_second=100\n"
            f"v4_active_tps=120 v4_train_tps=110 v4_effective_precision={mode}\nprofile_sync_submissions=20 graph_replays=9 fused_steps=10 "
            f"phoenix_v5_calls={0 if mode == 'fp32' else 50} overflow_skips=0 precision_fallbacks=0 checkpoint_v3_blocking_s=0.1 phoenix_cache_hits=3\nPASS\n")


class Runner(unittest.TestCase):
    def test_adapter_parsing_and_hardware_aware_choice(self):
        cards = apex42.adapters(INFO)
        self.assertEqual(cards[1]["phoenix_arch"], "n21")
        self.assertEqual(cards[0]["pci_location"], "0000:0b:00.0")
        self.assertEqual(apex42.choose(cards, None, None, True, False), (1, 0))  # fastest first
        self.assertEqual(apex42.choose(cards, 0, None, False, False), (0, None))
        with self.assertRaises(ValueError):
            apex42.choose(cards, 1, 1, True, False)
        with self.assertRaises(ValueError):
            apex42.choose({2: cards[2]}, None, None, False, False)

    def test_run_checks(self):
        log = fake_log(1, "packed16", 10, "fp16_acc16")
        apex42.check_run(log, "packed16", 10, "AMD Radeon RX 6950 XT")
        with self.assertRaises(ValueError):
            apex42.check_run(log.replace("PASS", ""), "packed16", 10, None)
        with self.assertRaises(ValueError):
            apex42.check_run("precision_fallback=fp32 reason=x\n" + log, "packed16", 10, None)
        with self.assertRaises(ValueError):
            apex42.check_run(fake_log(1, "packed16", 10, "fp16_acc32"), "packed16", 10, None)
        with self.assertRaises(ValueError):
            apex42.check_run(log, "packed16", 10, "AMD Radeon RX 6700 XT")

    def test_scrub(self):
        home = str(Path.home())
        self.assertNotIn(home, apex42.scrub(f"open {home}/secret/corpus.u32"))

    def test_dual_quick_and_evidence(self):
        barrier = threading.Barrier(2, timeout=10)

        def simulate(cmd, cwd=None, capture_output=None, text=None, timeout=None, **kw):
            if cmd[0] == "git":
                return type("P", (), {"stdout": "0123abcd\n" if "rev-parse" in cmd else "", "stderr": "", "returncode": 0})()
            if cmd[0].endswith("biocompute_info"):
                return type("P", (), {"stdout": INFO, "stderr": "", "returncode": 0})()
            if "biocompute_phoenix_probe" in cmd[0]:
                out = ('probe_h2d_GBps=3.1 probe_d2h_GBps=2.9 probe_vram_copy_read_write_GBps=900\n'
                       'probe_gemm {"family":"phoenix_v5","kernel":"p5_64x64_t128_k16_f16","precision":"fp16_acc16","fold":16,"role":"qkv_proj_fwd","m":1024,"n":640,"k":640,"flags":2,"median_ms":0.1,"tflops":13.4,"rel_rms":0.0006,"status":"ok","experimental":false}\nPASS\n')
                return type("P", (), {"stdout": out, "stderr": "", "returncode": 0})()
            if len(cmd) < 15 or "biocompute_apex_v2" not in str(cmd[0]):
                return type("P", (), {"stdout": "", "stderr": "", "returncode": 0})()
            index, steps = int(cmd[9]), int(cmd[7])
            opts = Path(cmd[-1]).read_text()
            mode = {v: k for k, v in apex42.PRECISIONS.items()}[int(re.search(r"apex_v42=(\d)", opts).group(1))]
            if Path(cmd[-1]).parent.name.endswith("_pair"):
                barrier.wait()
            work = Path(cmd[14]).parent
            (work / "checkpoint").write_bytes(b"x" * 64)
            (work / "checkpoint.fnv1a64").write_text("0\n")
            return type("P", (), {"stdout": fake_log(index, mode, steps, "fp16_acc16" if mode == "packed16" else "fp16_acc32"), "stderr": "", "returncode": 0})()

        with tempfile.TemporaryDirectory() as d:
            old = Path.cwd()
            try:
                os.chdir(d)
                Path("biocompute_apex_v2").touch()
                Path("biocompute_info").touch()
                Path("biocompute_phoenix_probe").touch()
                with patch.object(apex42.subprocess, "run", side_effect=simulate):
                    self.assertEqual(apex42.main(["--build", ".", "--dual", "--steps", "10", "--out", "dual"]), 0)
                    self.assertEqual(apex42.main(["--build", ".", "--quick", "--out", "quick"]), 0)
                report = json.loads(Path("dual/summary.json").read_text())
                self.assertTrue(report["passed"])
                self.assertIn("NOT synchronized", report["dual"]["kind"])
                self.assertEqual(report["dual"]["primary"], 1)
                self.assertEqual(report["dual"]["primary_interference_ratio"], 1)
                self.assertIn("primary", report["probes"])
                quick = json.loads(Path("quick/summary.json").read_text())
                self.assertEqual({r["mode"] for r in quick["runs"]}, {"fp32", "mixed32", "packed16"})
                self.assertTrue(all(c["within_tolerance"] for c in quick["comparisons"]))
                with zipfile.ZipFile("quick.zip") as z:
                    names = set(z.namelist())
                for f in ("summary.json", "summary.md", "results.csv", "kernels.csv", "inventory.txt", "runs/quick_packed16_r1/train.log"):
                    self.assertIn(f, names)
                self.assertFalse(any("checkpoint" in n and not n.endswith(".log") for n in names))
                self.assertIn("Engineering target", Path("quick/summary.md").read_text())
            finally:
                os.chdir(old)


if __name__ == "__main__":
    unittest.main()
