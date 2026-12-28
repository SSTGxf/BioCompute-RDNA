"""Phoenix tooling checks (no GPU): kernel tables, pruning and the RGA ISA parser."""
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import phoenix_kernels as k  # noqa: E402
import phoenix_rga as rga  # noqa: E402


class Tables(unittest.TestCase):
    def test_generated_files_current(self):
        self.assertEqual((ROOT / "shaders" / "phoenix_v5_variants.txt").read_text().split(), k.cmake_lines())
        inc = (ROOT / "src" / "phoenix_v5_table.inc").read_text().splitlines()[1]
        self.assertEqual(inc, k.cpp_table())

    def test_names_unique_and_slots(self):
        names = [v["name"] for v in k.V5_HALF]
        self.assertEqual(len(names), len(set(names)))
        self.assertLessEqual(len(names), 28)

    def test_built_set_is_pruned_except_experimental(self):
        for v in k.V5_HALF:
            why = k.prune(v["bm"], v["bn"], v["tm"], v["tn"], v["bk"], v["fold"])
            self.assertEqual(why is not None, v["experimental"], (v["name"], why))

    def test_fold_sweep_present(self):
        folds = {v["fold"] for v in k.V5_HALF if (v["bm"], v["bn"], v["threads"], v["bk"]) == (64, 64, 128, 16)}
        self.assertEqual(folds, {0, 4, 8, 16, 32, 64})

    def test_pruning_rules(self):
        self.assertIsNotNone(k.prune(128, 128, 4, 4, 16, 0))   # 1024 invocations
        self.assertIsNotNone(k.prune(64, 64, 8, 4, 16, 12))    # fold does not divide BK
        self.assertIn("prefetch", k.prune(128, 64, 8, 8, 64, 0))  # register prefetch
        self.assertIsNone(k.prune(64, 64, 8, 4, 16, 16))
        viable, rejected = k.search_space()
        self.assertEqual(len(viable) + len(rejected), len(k.TILES) * len(k.THREAD_TILES) ** 2 * len(k.K_TILES) * len(k.FOLDS))
        self.assertTrue(all(r["reason"] for r in rejected))

    def test_cmake_reads_variant_file(self):
        cmake = (ROOT / "CMakeLists.txt").read_text()
        self.assertIn("phoenix_v5_variants.txt", cmake)
        self.assertIn("phoenix_gemm_f16.comp", cmake)


ISA = """
\ts_mov_b32 s0, 0
_L1:
\tds_read2_b64 v[0:3], v10 offset1:16
\tv_pk_fma_f16 v20, v0, v2, v20 op_sel_hi:[0,1,1]
\tv_pk_fma_f16 v21, v1, v3, v21
\tv_mov_b32_e32 v5, v6
\tv_fmac_f32_e32 v30, v1, v2
\ts_barrier
\ts_cbranch_scc0 _L1
\ts_endpgm
"""


class Parser(unittest.TestCase):
    def test_loop_classification(self):
        lines = rga.instructions(ISA)
        loop = rga.classify(rga.hot_loop(lines))
        self.assertEqual((loop["v_pk_fma_f16"], loop["fp32_fma"], loop["v_mov"], loop["lds_read"], loop["barriers"]), (2, 1, 1, 1, 1))
        self.assertEqual(loop["lane_fma"], 5)
        self.assertEqual(loop["valu"], 4)
        tile = rga.tile_loop(lines, 5)
        self.assertEqual(tile["lane_fma"], 5)
        scaled = rga.tile_loop(lines, 20)
        self.assertEqual(scaled["estimate"], "scaled_upper_bound_density")
        self.assertEqual(scaled["lane_fma"], 20)

    def test_occupancy(self):
        occ = rga.occupancy(95, 4096, 128)
        self.assertEqual(occ["vgpr_waves_per_simd"], 10)
        self.assertGreater(occ["waves_per_simd"], 0)


if __name__ == "__main__":
    unittest.main()
