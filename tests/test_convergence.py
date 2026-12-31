"""Offline batch-planning and evidence gate regression tests."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("convergence", ROOT/"tools/convergence_benchmark.py")
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)

class Tests(unittest.TestCase):
    def test_batch_limits(self):
        self.assertEqual(c.batch_plan([32, 8, 8]), [8, 32])
        for bad in ([0], [33], [], [True]):
            with self.assertRaises(ValueError):
                c.batch_plan(bad)
    def test_selection_requires_complete_repeats_and_validation(self):
        def row(b, t, loss=9.0):
            return dict(batch=b, e2e_tps=t, validation_loss=loss, status="screen_pass")
        rows = [row(8, 100), row(8, 110), row(16, 130), row(16, 140),
                row(24, 160), row(32, 200, 9.1), row(32, 200, 9.1)]
        self.assertEqual(c.select_batch(rows, [8,16,24,32], 2), 16)
        self.assertIsNone(c.select_batch(rows[1:], [8,16,24,32], 2))
    def test_parse_guard(self):
        log = """device=AMD Radeon RX 5700 XT vendor=4098
phoenix_arch_active=n10 step=20 training_tokens=20480
v4_effective_precision=fp32 loss_scale_retries=0 precision_fallbacks=0 overflow_skips=0
convergence_allocation_cap_bytes=7000 allocated_bytes_including_staging=6000
vram_process_usage_peak_bytes=6000 convergence_vram_budget_bytes=8000
v4_train_tps=100 end_to_end_tokens_per_second=90 validation_loss=9 final_loss=9 profile_checkpoint_s=1
PASS"""
        self.assertEqual(c.parse_run(log,"fp32",8,20)["e2e_tps"],90)
        for bad in (log.replace("peak_bytes=6000","peak_bytes=unavailable"),log.replace("staging=6000","staging=8000"),log.replace("overflow_skips=0","overflow_skips=1"),log.replace("step=20","step=19"),log.replace("PASS","FAIL")):
            with self.assertRaises((ValueError, KeyError)):
                c.parse_run(bad,"fp32",8,20)
    def test_dry_plan_no_gpu(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/"plan"
            self.assertEqual(c.main(["--out",str(out),"--build",str(Path(d)/"absent")]),0)
            r=json.loads((out/"report.json").read_text())
            self.assertEqual(r["status"],"plan")
            self.assertIsNone(r["selected_batch"])

if __name__ == "__main__":
    unittest.main()
