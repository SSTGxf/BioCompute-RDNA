#!/usr/bin/env python3
"""Offline unit tests for tools/catalyst_profile.py. No GPU required.

Run: python3 -m unittest tests.test_catalyst_profile  (from repo root)
 or: python3 tests/test_catalyst_profile.py
"""
import copy, importlib.util, json, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location(
    "catalyst_profile", ROOT / "tools" / "catalyst_profile.py")
cp = importlib.util.module_from_spec(spec); spec.loader.exec_module(cp)
PROFILE = json.loads((ROOT / "profiles" / "candidate57-rdna1.json").read_text())

class ProfileSchema(unittest.TestCase):
    def test_candidate57_profile_is_valid(self):
        self.assertEqual(cp.validate_profile(PROFILE), [])
    def test_candidate57_numbers(self):
        self.assertEqual(PROFILE["result"]["tokens_per_sec"], 12848.7)
        self.assertEqual(PROFILE["result"]["mfu_percent"], 44.324)
        self.assertEqual(PROFILE["baseline"]["best_mfu_percent"], 43.31)
    def test_improvement_vs_baseline_best(self):
        self.assertAlmostEqual(cp.improvement_percent(12848, 12554), 2.34, places=2)
    def test_missing_field_rejected(self):
        p = copy.deepcopy(PROFILE); del p["gates"]
        self.assertTrue(cp.validate_profile(p))
    def test_physical_claim_needs_confirmation(self):
        p = copy.deepcopy(PROFILE); p["gates"]["confirmation_runs"] = 0
        self.assertTrue(any("confirmation" in e for e in cp.validate_profile(p)))
    def test_width_must_divide_by_heads(self):
        p = copy.deepcopy(PROFILE); p["workload"]["heads"] = 7
        self.assertTrue(cp.validate_profile(p))
    def test_mfu_over_100_rejected(self):
        p = copy.deepcopy(PROFILE); p["result"]["mfu_percent"] = 101
        self.assertTrue(cp.validate_profile(p))
    def test_candidate57_is_fp32_and_endurance_pending(self):
        self.assertEqual(PROFILE["candidate"]["precision"], "fp32")
        self.assertEqual(PROFILE["candidate"]["kernel"]["name"], "fp32_64x128_t8x4_k32_s4_d0_w32")
        self.assertFalse(PROFILE["gates"]["release_ready"])
        self.assertEqual(PROFILE["gates"]["endurance"]["completed_steps"], 838)
    def test_mfu_arithmetic(self):
        # 12,848 tok/s at an implied convention reproduces 44.32% only with
        # matching flops/token and peak; check the formula, not the hardware.
        self.assertAlmostEqual(cp.mfu_percent(1000, 2e9, 1e13), 20.0)
    def test_packed_fp16_headroom(self):
        h = cp.packed_fp16_headroom(43.31, 44.32)
        self.assertEqual(h["delta_points"], 1.01)
        self.assertAlmostEqual(h["relative_percent"], 2.33, places=2)

if __name__ == "__main__":
    unittest.main(verbosity=2)

