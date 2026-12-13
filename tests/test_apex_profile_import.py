import pathlib
import tempfile
import sys
import unittest
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/"tools"))
from apex_profile_import import parse_csv,parse_isa

class ImportTests(unittest.TestCase):
    def test_csv_and_missing(self):
        with tempfile.TemporaryDirectory() as d:
            p=pathlib.Path(d)/"stats.csv"
            p.write_text("Registers,Occupancy\n32,75\n48,\n")
            rows=parse_csv(p,{"vgpr":"Registers","occupancy_pct":"Occupancy"})
            self.assertEqual(rows[0]["metrics"]["vgpr"],32)
            self.assertNotIn("occupancy_pct",rows[1]["metrics"])
            with self.assertRaises(ValueError):parse_csv(p,{"vgpr":"Absent"})
            p.write_text("Occupancy\n101\n")
            with self.assertRaises(ValueError):parse_csv(p,{"occupancy_pct":"Occupancy"})
    def test_isa(self):
        with tempfile.TemporaryDirectory() as d:
            p=pathlib.Path(d)/"isa.txt"
            p.write_text("v_pk_fma_f16 v0,v1,v2,v3\n; v_pk_fma_f16\nglobal_load_dwordx4 v[0:3],v4,off\nds_read_b32 v0,v1\nv_wmma_f32_16x16x16_f16 v0,v1,v2\n")
            x=parse_isa(p)
            self.assertEqual(x["packed_half_opcodes"],1)
            self.assertEqual(x["vector_128bit_candidates"],1)
            self.assertEqual(x["matrix_opcodes"],1)
            self.assertEqual(x["lds_opcodes"],1)
if __name__=="__main__":unittest.main()
