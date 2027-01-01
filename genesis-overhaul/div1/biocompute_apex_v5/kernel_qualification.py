"""Kernel qualification DB. Historical records never auto-promote to deployed."""
from __future__ import annotations
import json, sqlite3
from dataclasses import dataclass
from pathlib import Path

@dataclass
class QualificationRecord:
    candidate_id:str; workload_signature:str; tok_per_s:float; mfu_percent:float
    endurance_steps:int; endurance_required:int=1000; correctness_passed:bool=False
    classification:str="candidate"  # candidate|historical|qualified|rejected
    notes:str=""
    def validate(self):
        if self.tok_per_s<0 or not (0<=self.mfu_percent<=100): raise ValueError("bad metrics")
        if self.endurance_steps<0 or self.endurance_required<=0: raise ValueError("bad endurance")
        if self.classification not in ("candidate","historical","qualified","rejected"): raise ValueError("bad classification")
        return self
    @property
    def endurance_complete(self): return self.endurance_steps>=self.endurance_required
    def gate(self, min_tok_per_s=10000.0):
        """Return (passed, reasons). Historical/incomplete can never pass."""
        r=[]
        if self.classification=="historical": r.append("historical_only_not_deployed")
        if not self.correctness_passed: r.append("correctness_not_passed")
        if not self.endurance_complete: r.append(f"endurance_incomplete_{self.endurance_steps}/{self.endurance_required}")
        if self.tok_per_s<min_tok_per_s: r.append("below_tok_per_s_gate")
        return (not r, r)

# Candidate57: historical only, endurance incomplete. Do NOT claim deployed/qualified.
CANDIDATE57 = QualificationRecord(
    candidate_id="candidate57", workload_signature="historical:unspecified",
    tok_per_s=12997.1, mfu_percent=44.836, endurance_steps=838, endurance_required=1000,
    correctness_passed=False, classification="historical",
    notes="Historical only; 838/1000 endurance incomplete; not deployed.")

class QualificationDB:
    def __init__(self, path=":memory:"):
        self.conn=sqlite3.connect(path)
        self.conn.execute("""CREATE TABLE IF NOT EXISTS qualifications(
          candidate_id TEXT, workload_signature TEXT, tok_per_s REAL, mfu_percent REAL,
          endurance_steps INT, endurance_required INT, correctness_passed INT,
          classification TEXT, notes TEXT, PRIMARY KEY(candidate_id,workload_signature))""")
    def upsert(self, rec:QualificationRecord):
        rec.validate()
        # Guard: historical record cannot be silently reclassified qualified in same DB write
        cur=self.conn.execute("SELECT classification FROM qualifications WHERE candidate_id=? AND workload_signature=?",
                              (rec.candidate_id,rec.workload_signature)).fetchone()
        if cur and cur[0]=="historical" and rec.classification=="qualified":
            raise ValueError("historical record cannot be promoted without new qualification run/id")
        self.conn.execute("INSERT OR REPLACE INTO qualifications VALUES (?,?,?,?,?,?,?,?,?)",
            (rec.candidate_id,rec.workload_signature,rec.tok_per_s,rec.mfu_percent,rec.endurance_steps,
             rec.endurance_required,int(rec.correctness_passed),rec.classification,rec.notes))
        self.conn.commit(); return rec
    def get(self,candidate_id,workload_signature=None):
        q="SELECT * FROM qualifications WHERE candidate_id=?"; a=[candidate_id]
        if workload_signature: q+=" AND workload_signature=?"; a.append(workload_signature)
        row=self.conn.execute(q,a).fetchone()
        if not row: return None
        return QualificationRecord(row[0],row[1],row[2],row[3],row[4],row[5],bool(row[6]),row[7],row[8])
    def qualified(self, workload_signature):
        rows=self.conn.execute("SELECT candidate_id FROM qualifications WHERE workload_signature=? AND classification='qualified' AND correctness_passed=1 AND endurance_steps>=endurance_required",(workload_signature,)).fetchall()
        return [r[0] for r in rows]
    def export_json(self,path):
        rows=self.conn.execute("SELECT * FROM qualifications ORDER BY candidate_id").fetchall()
        data=[QualificationRecord(r[0],r[1],r[2],r[3],r[4],r[5],bool(r[6]),r[7],r[8]).__dict__ for r in rows]
        Path(path).write_text(json.dumps(data,indent=2,sort_keys=True)); return data
