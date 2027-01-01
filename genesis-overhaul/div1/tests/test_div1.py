import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from biocompute_apex_v5 import *
from biocompute_apex_v5.kernel_qualification import QualificationRecord
from biollm_cortex import *
from biollm_cortex.model_registry import ModelEntry

class TestApex(unittest.TestCase):
    def test_signature_deterministic_and_sensitive(self):
        a=BASELINE_WORKLOAD.signature(); self.assertEqual(a,Workload(8,128,640,10,10,8000).signature())
        self.assertNotEqual(a,Workload(8,128,640,10,10,8001).signature())
        self.assertEqual(BASELINE_WORKLOAD.tokens_per_step,1024)
    def test_candidate57_historical_only(self):
        ok,reasons=CANDIDATE57.gate(); self.assertFalse(ok)
        self.assertIn("historical_only_not_deployed",reasons)
        self.assertTrue(any("838/1000" in r for r in reasons))
        self.assertEqual((CANDIDATE57.tok_per_s,CANDIDATE57.mfu_percent),(12997.1,44.836))
        db=QualificationDB(); db.upsert(CANDIDATE57)
        self.assertEqual(db.qualified(CANDIDATE57.workload_signature),[])
        with self.assertRaises(ValueError):
            db.upsert(QualificationRecord("candidate57",CANDIDATE57.workload_signature,12997.1,44.836,1000,1000,True,"qualified"))
    def test_qualified_path(self):
        db=QualificationDB(); sig=BASELINE_WORKLOAD.signature()
        db.upsert(QualificationRecord("k1",sig,12523.16,43.20,1000,1000,True,"qualified"))
        self.assertEqual(db.qualified(sig),["k1"])
    def test_arena_reuse_and_budget(self):
        p=ArenaPlanner(4096).plan([Allocation("a",1000,0,1),Allocation("b",1000,2,3),Allocation("c",1000,0,3)])
        off={x.name:x.offset for x in p["placements"]}
        self.assertEqual(off["a"],off["b"])  # lifetime reuse
        self.assertNotEqual(off["a"],off["c"]); self.assertTrue(p["fits"])
        self.assertFalse(ArenaPlanner(1024).plan([Allocation("a",4096,0,1)])["fits"])
    def test_checkpoint_manifest(self):
        m=build_manifest(100,BASELINE_WORKLOAD.signature(),{"w.bin":b"abc","o.bin":b"de"})
        self.assertTrue(validate_manifest(m)["ok"])
        m["shards"][0]["sha256"]="0"*64; m["total_bytes"]=999
        self.assertFalse(validate_manifest(m)["ok"])
        bad=build_manifest(1,"x",{"../evil":b"x"}); self.assertFalse(validate_manifest(bad)["ok"])
    def test_catalyst_adapter(self):
        sig=BASELINE_WORKLOAD.signature()
        self.assertTrue(validate_proposal({"schema_version":1,"candidate_id":"c1","workload_signature":sig,"knobs":{"tile_m":64}})["ok"])
        self.assertFalse(validate_proposal({"schema_version":1,"candidate_id":"c1","workload_signature":sig,"knobs":{"voltage_mv":1144}})["ok"])
        self.assertFalse(validate_proposal({"schema_version":1,"candidate_id":"c1","workload_signature":sig,"knobs":{"tile_m":64},"auto_merge":True})["ok"])
        r=validate_result({"candidate_id":"c1","workload_signature":sig,"tok_per_s":13000,"mfu_percent":44,
                           "correctness_passed":False,"endurance_steps":10,"claimed_improvement":True},12523.16)
        self.assertFalse(r["ok"]); self.assertFalse(r["improved"])

class TestCortex(unittest.TestCase):
    def test_registry_winner_gate(self):
        r=seed_registry(); self.assertEqual(r.get("Sinclair","v0.3").context_tokens,128)
        with self.assertRaises(ValueError): r.declare_winner("Sinclair","v0.3",["v0.1","v0.2","v0.3","v0.4"])
        for v,s in [("v0.1",.4),("v0.2",.42),("v0.4",.44)]:
            r.register(ModelEntry("Sinclair",v,128,balanced_score=s,heuristic_baseline=.35))
        r.get("Sinclair","v0.3").balanced_score=.45; r.get("Sinclair","v0.3").heuristic_baseline=.35
        self.assertEqual(r.declare_winner("Sinclair","v0.3",["v0.1","v0.2","v0.3","v0.4"]).status,"winner")
    def test_hygiene(self):
        recs=[{"text":"hello world this is a test document","source":"s","license":"cc0","split":"train"},
              {"text":"Hello  world this is a test document","source":"s","license":"cc0","split":"test"},
              {"text":"unique other content here now please","source":"s","license":"openstax","split":"train"},
              {"text":"another distinct passage for training data","source":"s","license":"cc-by","split":"train"}]
        rep=hygiene_report(recs); self.assertEqual(rep["kept_count"],2); self.assertEqual(rep["rejected_count"],2)
    def test_tokenizer_state_gate(self):
        t=ProteinTokenizer(); ids=t.encode("ACDE"); self.assertEqual(t.decode(ids),"ACDE")
        self.assertEqual(t.encode("acde"),ids)
        with self.assertRaises(ValueError): t.encode("ACD1",strict=True)
        self.assertEqual(StateConfig().config_hash(),StateConfig().config_hash())
        with self.assertRaises(ExtractionGateError): assert_no_extraction_or_training("train")
        with self.assertRaises(ExtractionGateError): assert_no_extraction_or_training("clinical")
    def test_replay(self):
        log=ReplayLog({"a":1},seed=7); log.append("step",{"loss":1.0}); log.append("step",{"loss":0.9})
        self.assertTrue(log.verify()); log.events[0]["payload"]["loss"]=9; self.assertFalse(log.verify())
        self.assertEqual(deterministic_sample(7,3,range(20)),deterministic_sample(7,3,range(20)))

if __name__=="__main__": unittest.main()
