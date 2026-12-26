"""Headless tests for BioCompute Studio's non-UI logic.

PYTHONPATH=platform/python:tools/studio BIOCOMPUTE_LIBRARY=<lib> python -m unittest tools/studio/test_studio_core.py
"""
import json
import tempfile
import unittest
from pathlib import Path

import studio_core as core


class ParsingTests(unittest.TestCase):
    def test_step_eval_checkpoint_lines(self):
        r = core.parse_line("step=25 loss=2.07524 lr=0.0003 grad_norm=0.84 step_ms=12.5 tokens_per_second=8192")
        self.assertEqual(r["type"], "step")
        self.assertEqual(r["step"], 25)
        self.assertAlmostEqual(r["loss"], 2.07524)
        self.assertAlmostEqual(r["tokens_per_second"], 8192)
        r = core.parse_line("step=30 loss=nan lr=1e-05 grad_norm=nan step_ms=1 tokens_per_second=0")
        self.assertNotEqual(r["loss"], r["loss"])  # NaN preserved, never replaced
        r = core.parse_line("eval step=100 val_loss=3.25")
        self.assertEqual((r["type"], r["step"], r["val_loss"]), ("eval", 100, 3.25))
        r = core.parse_line("checkpoint step=15 path=/tmp/run.bcpt.step15")
        self.assertEqual((r["type"], r["step"], r["path"]), ("checkpoint", 15, "/tmp/run.bcpt.step15"))
        r = core.parse_line('device=gpu:0 name="AMD Radeon RX 5700 XT" parameters=54419200 train_tokens=1000')
        self.assertEqual((r["device"], r["name"], r["parameters"]), ("gpu:0", "AMD Radeon RX 5700 XT", 54419200))
        r = core.parse_line('finished_step=30 wall_seconds=4.5 device_stats={"allocations":3,"ops":{}}')
        self.assertEqual((r["step"], r["device_stats"]["allocations"]), (30, 3))
        self.assertEqual(core.parse_line("resumed_step=15"), {"type": "resumed", "step": 15})
        self.assertIsNone(core.parse_line("random text"))
        self.assertIsNone(core.parse_line("step=3 lr=1"))  # no loss: not a metric line

    def test_generation_lines(self):
        self.assertEqual(core.parse_line("token 42"), {"type": "token", "id": 42})
        r = core.parse_line('result {"ids":[1,2],"generated":1,"seconds":0.5,"tokens_per_second":2,"device":"cpu:0"}')
        self.assertEqual((r["type"], r["generated"]), ("result", 1))
        self.assertIsNone(core.parse_line("token x"))

    def test_bench_and_metrics(self):
        out = 'noise\n{"device":"cpu:0","gflops":12.5,"size":256,"seconds_per_matmul":0.002}\n'
        self.assertEqual(core.parse_bench_output(out)["gflops"], 12.5)
        with self.assertRaises(ValueError):
            core.parse_bench_output("nothing")
        recs = [{"type": "start"}, {"type": "step", "step": 1, "loss": float("nan")},
                {"type": "step", "step": 2, "loss": 2.0}, {"type": "eval", "step": 2, "val_loss": 2.5},
                {"type": "finished"}]
        m = core.latest_metrics(recs)
        self.assertEqual((m["step"]["step"], m["eval"]["val_loss"], m["state"]), (2, 2.5, "finished"))
        self.assertEqual(core.fmt(None), "—")
        self.assertEqual(core.fmt(float("nan")), "—")


class CommandTests(unittest.TestCase):
    def test_train_command(self):
        o = core.TrainOptions(config="m.json", train="t.u32", val="v.u32", out="run.bcpt", device="gpu:0", steps=10,
                              metrics="run.jsonl", stop_file="run.stop", resume="run.bcpt.step5", loss_scaling=True,
                              checkpoint_every=5)
        cmd = core.train_command("biocompute_lm", o)
        self.assertEqual(cmd[:2], ["biocompute_lm", "train"])
        for flag, val in [("--config", "m.json"), ("--val", "v.u32"), ("--device", "gpu:0"), ("--steps", "10"),
                          ("--metrics", "run.jsonl"), ("--stop-file", "run.stop"), ("--resume", "run.bcpt.step5"),
                          ("--checkpoint-every", "5"), ("--lr", "0.0003")]:
            self.assertEqual(cmd[cmd.index(flag) + 1], val)
        self.assertIn("--loss-scaling", cmd)
        bare = core.train_command("x", core.TrainOptions(config="c", train="t", out="o"))
        self.assertNotIn("--val", bare)
        self.assertNotIn("--resume", bare)

    def test_other_commands(self):
        g = core.generate_command("x", "m.bcpt", [1, 2, 3], "cpu", 8, 0.7, 10, 0.9, greedy=True, int8=True)
        self.assertEqual(g[g.index("--prompt-ids") + 1], "1,2,3")
        self.assertIn("--greedy", g)
        self.assertIn("--int8", g)
        with self.assertRaises(ValueError):
            core.generate_command("x", "m", [])
        self.assertEqual(core.bench_command("x", "gpu:0", 256, 3)[1:], ["bench", "--device", "gpu:0", "--size", "256",
                                                                       "--repeats", "3"])
        self.assertEqual(core.export_command("x", "a", "b")[1], "export")
        self.assertEqual(core.apex_export_command("x", "m", "w")[1], "apex-export")
        self.assertEqual(core.apex_import_command("x", "w", "c", "o")[1:], ["apex-import", "--weights", "w", "--config",
                                                                          "c", "--out", "o"])


class ModelMathTests(unittest.TestCase):
    def test_sinclair_parameter_count(self):
        self.assertEqual(core.parameter_count(8000, 128, 10, 10, 640), 54419200)
        self.assertEqual(core.parameter_count(8000, 128, 10, 10, 640, tie_weights=False), 54419200 + 8000 * 640)

    def test_validation(self):
        good = dict(vocab_size=8000, block_size=128, n_layer=10, n_head=10, n_embd=640, dropout=0.1)
        self.assertEqual(core.validate_config(good), [])
        self.assertTrue(core.validate_config(dict(good, n_head=7)))
        self.assertTrue(core.validate_config(dict(good, dropout=1.0)))
        self.assertTrue(core.validate_config(dict(good, n_layer=0)))


class PersistenceTests(unittest.TestCase):
    def test_settings_round_trip(self):
        d = Path(tempfile.mkdtemp())
        self.assertEqual(core.StudioSettings.load(d).device, "cpu")  # missing file -> defaults
        s = core.StudioSettings(cli="/x/biocompute_lm", library="/x/lib.so", biollm_root="/b", work_dir="/w",
                                device="gpu:0")
        s.save(d)
        r = core.StudioSettings.load(d)
        self.assertEqual((r.cli, r.library, r.biollm_root, r.work_dir, r.device),
                         ("/x/biocompute_lm", "/x/lib.so", "/b", "/w", "gpu:0"))
        (d / "studio_settings.json").write_text("{broken")
        self.assertEqual(core.StudioSettings.load(d).cli, "")

    def test_bench_history(self):
        d = Path(tempfile.mkdtemp())
        self.assertEqual(core.read_bench_history(d), [])
        core.append_bench({"device": "cpu:0", "gflops": 1.5}, d)
        core.append_bench({"device": "gpu:0", "gflops": 9.0}, d)
        h = core.read_bench_history(d)
        self.assertEqual([r["gflops"] for r in h], [1.5, 9.0])
        self.assertTrue(all("timestamp" in r for r in h))


class CheckpointTests(unittest.TestCase):
    def test_scan_and_verify(self):
        try:
            import biocompute as bc
        except Exception as exc:  # pragma: no cover
            self.skipTest(f"native library unavailable: {exc}")
        d = Path(tempfile.mkdtemp())
        bc.manual_seed(1)
        lm = bc.nn.TransformerLM(vocab_size=20, block_size=8, n_layer=1, n_head=2, n_embd=8, dropout=0.0)
        bc.biollm.save_model(str(d / "model.bcpt"), lm)
        tensors = {"model." + n: p for n, p in lm.named_parameters()}
        bc.checkpoint.save(str(d / "run.bcpt.step5"), tensors,
                           {"kind": "training_state", "step": 5, "model_config": lm.config})
        (d / "garbage.bcpt").write_text("not a checkpoint")
        rows = {Path(r["path"]).name: r for r in core.scan_checkpoints(str(d))}
        self.assertEqual(rows["model.bcpt"]["kind"], "model")
        self.assertEqual(rows["model.bcpt"]["parameters"], lm.num_parameters())
        self.assertEqual(rows["model.bcpt"]["parameters"],
                         core.parameter_count(20, 8, 1, 2, 8))
        self.assertEqual(rows["run.bcpt.step5"]["step"], 5)
        self.assertEqual(rows["run.bcpt.step5"]["parameters"], lm.num_parameters())
        self.assertIn("error", rows["garbage.bcpt"])
        self.assertEqual(core.verify_checkpoint(str(d / "model.bcpt")), len(list(lm.named_parameters())))
        per = core.periodic_checkpoints(str(d / "run.bcpt"))
        self.assertEqual([r["step"] for r in per], [5])
        raw = bytearray((d / "model.bcpt").read_bytes())
        raw[-3] ^= 0xFF
        (d / "bad.bcpt").write_bytes(bytes(raw))
        with self.assertRaises(Exception):
            core.verify_checkpoint(str(d / "bad.bcpt"))


if __name__ == "__main__":
    unittest.main()
