import copy
import json
from pathlib import Path
import struct
import tempfile
import unittest
from check_release import check, template, sha256, EXES, STAGES

class GateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.m = template()
    def file(self, name, data):
        p=self.root/name; p.write_bytes(data)
        return {'path':name,'sha256':sha256(p)}
    def fixture(self):
        # Deliberately fake test-only evidence; never a real release.
        pe=bytearray(128); pe[:2]=b'MZ'; struct.pack_into('<I',pe,60,64); pe[64:68]=b'PE\0\0'; struct.pack_into('<H',pe,68,0x8664); struct.pack_into('<H',pe,88,0x20b)
        m=self.m; m['local_source_preserved']=True; m['reviewer_approved']=True
        m['source_snapshot']=self.file('source.zip',b'test fixture')
        for n in EXES: m['executables'][n]=self.file(n,pe)
        for k in STAGES: m['stages'][k]={'passed':True,'evidence':self.file(k+'.log',b'test fixture')}
        for n,r in m['stock_runs'].items():
            r.update(stock_attested=True,matched_control=True,same_corpus_schedule_seed_checkpoint_interval=True,thermal_review_passed=True,resume_passed=True,unexpected_fallback=False,validation_loss_delta=.01,training_seconds=int(n)*.09,end_to_end_seconds=int(n)*.1,candidate_log=self.file(n+'-candidate.log',b'test fixture'),control_log=self.file(n+'-control.log',b'test fixture'))
        return m
    def test_empty_blocked(self): self.assertTrue(check(self.root,self.m))
    def test_fixture_passes_structural_checks(self): self.assertEqual(check(self.root,self.fixture()),[])
    def test_slow_run_blocked(self):
        m=self.fixture(); m['stock_runs']['1000']['end_to_end_seconds']=120
        self.assertTrue(any('10,000' in x for x in check(self.root,m)))
    def test_corrupted_binary_blocked(self):
        m=self.fixture(); (self.root/EXES[0]).write_bytes(b'bad')
        self.assertTrue(any('SHA-256 mismatch' in x for x in check(self.root,m)))
    def test_rdna4_blocked(self):
        m=self.fixture(); m['stock_runs']['100']['rdna4']=True
        self.assertTrue(any('GPU profile' in x for x in check(self.root,m)))
    def test_loss_regression_blocked(self):
        m=self.fixture(); m['stock_runs']['100']['validation_loss_delta']=.2
        self.assertTrue(any('loss parity' in x for x in check(self.root,m)))
    def test_optimization_incomplete_blocked(self):
        m=self.fixture(); m['stages'][STAGES[2]]['passed']=False
        self.assertTrue(any(STAGES[2] in x for x in check(self.root,m)))
    def test_nonfinite_timing_blocked(self):
        m=self.fixture(); m['stock_runs']['1000']['end_to_end_seconds']=float('nan')
        self.assertTrue(any('invalid timing' in x for x in check(self.root,m)))
    def test_no_approval_blocked(self):
        m=self.fixture(); m['reviewer_approved']=False
        self.assertTrue(any('human review' in x for x in check(self.root,m)))

if __name__=='__main__': unittest.main()
