#!/usr/bin/env python3
"""Offline synthetic tests for tools/genesis_registry.py. No GPU."""
import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
from genesis_registry import (BASELINE_WORKLOAD, KernelRecord, KernelRegistry,
    estimate_transformer, plan_arena, validate_catalyst_proposal)

class GenesisRegistryTest(unittest.TestCase):
    def test_baseline_signature_matches_phase1_and_cpp(self):
        self.assertEqual(BASELINE_WORKLOAD.signature(),
            "wl1:fead19967197b7aaeb37d3ebbb251cf0b2470287051748d5f1714839a195d1b3")
    def test_candidate57_historical_never_selectable_or_promotable(self):
        reg = KernelRegistry(); c = reg.get("candidate57")
        self.assertEqual((c.tok_per_s, c.mfu_percent, c.endurance_steps), (12997.1, 44.836, 838))
        self.assertFalse(c.selectable())
        with self.assertRaises(ValueError): reg.select_for_execution("candidate57")
        promoted = KernelRecord(id="candidate57", classification="qualified",
                                correctness_passed=True, endurance_steps=1000)
        with self.assertRaises(ValueError): reg.upsert(promoted)
    def test_qualified_new_id_selectable_candidate_rejected(self):
        reg = KernelRegistry()
        reg.upsert(KernelRecord(id="candidate58", classification="qualified",
                                correctness_passed=True, endurance_steps=1000))
        self.assertEqual(reg.select_for_execution("candidate58").id, "candidate58")
        reg.register_candidate(KernelRecord(id="profile:1x2x3:fp16", precision="fp16"))
        reg.mark_validated("profile:1x2x3:fp16", False)
        self.assertEqual(reg.get("profile:1x2x3:fp16").classification, "rejected")
    def test_arena_and_estimate(self):
        plan = plan_arena([{"name":"a","size_bytes":1000,"first_use":0,"last_use":0},
                           {"name":"b","size_bytes":1000,"first_use":1,"last_use":1}], 4096)
        self.assertTrue(plan["fits"]); self.assertLess(plan["peak_bytes"], 2048)
        est = estimate_transformer(BASELINE_WORKLOAD)
        self.assertEqual(est["params"], 54438400)
        self.assertEqual(est["total_bytes"], 1803110400)
    def test_catalyst_proposal_gates(self):
        ok = {"schema_version":1,"candidate_id":"c1",
              "workload_signature":BASELINE_WORKLOAD.signature(),"knobs":{"tile_m":64}}
        self.assertTrue(validate_catalyst_proposal(ok)["ok"])
        bad = dict(ok, candidate_id="candidate57", knobs={"clock_mhz":2100})
        self.assertFalse(validate_catalyst_proposal(bad)["ok"])

if __name__ == "__main__":
    unittest.main(verbosity=2)
