import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
import json

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import apex41

INFO = """adapter_index=0 device=AMD Radeon RX 6700 XT vendor=4098 driver=1
adapter_index=1 device=AMD Radeon RX 6950 XT vendor=4098 driver=1
adapter_index=2 device=Other vendor=1000 driver=2"""


class HardwareRunner(unittest.TestCase):
    def test_selection(self):
        cards = apex41.adapters(INFO)
        self.assertEqual(apex41.select(cards, None, "RX 6950 XT"), 1)
        self.assertEqual(apex41.select(cards, None, "RX 6700 XT"), 0)
        with self.assertRaises(ValueError):
            apex41.select(cards, 2, "")
        with self.assertRaises(ValueError):
            apex41.select({**cards,3:cards[1]}, None, "6950")

    def test_fallback(self):
        with self.assertRaises(ValueError):
            apex41.metrics("precision_fallback=fp32\nPASS", "packed16", 1, "AMD")

    def test_pair(self):
        barrier = threading.Barrier(2, timeout=5)
        def simulate(cmd, cwd, stdout, **kw):
            index = int(cmd[9])
            if cwd.parent.name.endswith("_pair"):
                barrier.wait()
            (cwd/"checkpoint").touch()
            (cwd/"checkpoint.fnv1a64").touch()
            stdout.write("device="+apex41.adapters(INFO)[index]+" vendor=4098 "
                         "apex_version=4.1.0-alpha1 v41_target=n21 step=2 "
                         "v4_effective_precision=fp32 fused_steps=2 training_tokens=2048 "
                         "final_loss=8 validation_loss=9 v4_active_tps=120 v4_train_tps=110 "
                         "end_to_end_tokens_per_second=100 loss_scale_retries=0 "
                         "profile_sync_submissions=20 graph_replays=1 v31_fp16_calls=0 "
                         "async_snapshots=1 profile_checkpoint_s=1\nPASS")
        with tempfile.TemporaryDirectory() as d:
            old = Path.cwd()
            try:
                os.chdir(d)
                Path("biocompute_apex_v2").touch()
                args = apex41.argparse.Namespace(build=Path("."), primary=None, secondary=None,
                    dual=True, model=54, steps=2, fp32_only=True)
                with patch.object(apex41.subprocess,"check_output",return_value=INFO), patch.object(apex41.subprocess,"run",side_effect=simulate):
                    apex41.run(args)
                    args.secondary=1
                    with self.assertRaises(ValueError):
                        apex41.run(args)
                report=json.loads(next(Path(".").glob("*/summary.json")).read_text())
                self.assertTrue(report["passed"])
                self.assertEqual(report["paired"]["primary_tps_ratio"],1)
                self.assertEqual(report["runs"]["secondary_pair"]["adapter"],0)
            finally:
                os.chdir(old)


if __name__ == "__main__":
    unittest.main()
