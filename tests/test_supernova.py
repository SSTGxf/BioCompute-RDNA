"""Exercise classic UI command construction and Supernova job routing without a GPU."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, Mock
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
import apex42


class SupernovaTests(unittest.TestCase):
    def test_comparison(self):
        base=dict(end_to_end_tokens_per_second=100, validation_loss=3, final_loss=3)
        fast=dict(base,end_to_end_tokens_per_second=110)
        for candidate, repeats, expected in ((fast,3,"v6"),(fast,1,"v5"),
                (dict(fast,overflow_skips=1),3,"v5"),(dict(fast,final_loss=4),3,"v5"),(base,3,"v5")):
            result=apex42.compare_variants([base]*repeats,[candidate]*repeats)
            self.assertEqual(result["recommended"],expected)

    def test_modes(self):
        def fake_inventory(self):
            self.primary, self.secondary = 0, 1

        with tempfile.TemporaryDirectory() as tmp, patch.object(apex42.Runner,"inventory",fake_inventory):
            for option in ("zero","trinity"):
                out = Path(tmp)/option
                with patch.object(apex42.Runner,"equivalence") as call:
                    apex42.main(["--supernova","--"+option,"--out",str(out)])
                    call.assert_called_once_with(4,option=="trinity")
                self.assertIn("4.3.0-supernova",(out/"summary.json").read_text())

    def test_conflicts(self):
        for args in (["--zero"],["--supernova","--trinity","--dual"],
                     ["--supernova","--v6","--fp32-only"],["--model","350"]):
            with self.assertRaises(SystemExit):
                apex42.main(args)

    def test_classic(self):
        try:
            from control_center import App, Settings
        except ModuleNotFoundError as exc:
            if exc.name=="tkinter":
                self.skipTest("Tk not installed")
            raise
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/("biocompute_apex_v2.exe" if os.name=="nt" else "biocompute_apex_v2")).touch()
            (root/"train").touch()
            (root/"val").touch()
            app=Mock()
            app.cfg.return_value=Settings(build=tmp)
            app.modes=("classic","fp32","mixed","packed")
            app.mode.get.return_value="fp32"
            app.threads.get.return_value="4"
            app.replay.get.return_value=False
            app.padded.get.return_value=False
            app.offload.get.return_value=True
            app.paths={k:Mock() for k in ("train","val","output","resume","initial")}
            for k,v in app.paths.items():
                v.get.return_value=str(root/k) if k not in ("resume","initial") else ""
            App.training_command(app,root)
            lines=(root/"options.txt").read_text().splitlines()
            self.assertIn("apex_v43=1",lines)
            self.assertIn("zero_adam=1",lines)
            self.assertEqual(len(lines),len({l.split("=")[0] for l in lines}))
            app.padded.get.return_value=True
            with self.assertRaises(ValueError):
                App.training_command(app,root)


if __name__=="__main__":
    unittest.main()
