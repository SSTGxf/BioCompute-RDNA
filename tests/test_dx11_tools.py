"""Integration tests for the DX11-era Python tools (Catalyst tuner, Trinity bridge).

usage: test_dx11_tools.py <biocompute_backend executable>
Runs everything on the CPU reference backend, so it needs no GPU. If TRINITY_SRC points at a
Trinity Network checkout, a real loopback Trinity host and worker are started and the bridge
discovers the worker, runs locally approved BioCompute profiles and synchronises the results.
"""
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

TOOLS = pathlib.Path(__file__).resolve().parent.parent / "tools"
sys.path.insert(0, str(TOOLS))
import catalyst_dx11  # noqa: E402
import trinity_bridge  # noqa: E402

EXE = None


def bcjson(stdout):
    return catalyst_dx11.bcjson(stdout)


class CatalystTests(unittest.TestCase):
    def test_sweep_writes_cache_and_f9_uses_it(self):
        with tempfile.TemporaryDirectory() as d:
            rc = catalyst_dx11.main(["sweep", "--exe", EXE, "--backend", "cpu", "--out", d, "--shapes", "48x64x40", "--level", "quick",
                                     "--max-candidates", "2", "--repeats", "3", "--warmup", "0", "--max-rel-mad", "10", "--confirm-top", "2",
                                     "--confirm-rounds", "1"])
            self.assertEqual(rc, 0)
            report = json.loads((pathlib.Path(d) / "sweep.json").read_text())
            shape = report["shapes"][0]
            self.assertIn("winner", shape)
            self.assertEqual(report["identity"]["validation_class"], "cpu-reference")
            self.assertIn("warning", report)  # never presented as hardware evidence
            cache = (pathlib.Path(d) / "kernel-cache.tsv").read_text().splitlines()
            self.assertTrue(cache[0].startswith("# biocompute-kernel-cache v1"))
            self.assertEqual(len(cache), 2)
            p = subprocess.run([EXE, "bench", "--backend", "cpu", "--shapes", "48x64x40", "--kernels", "F2", "--warmup", "0", "--repeats", "2",
                                "--tuning-cache", str(pathlib.Path(d) / "kernel-cache.tsv"), "--summary-only", "--no-fused-compare"],
                               capture_output=True, text=True, timeout=300)
            doc = bcjson(p.stdout)
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertIn("tuning cache", doc["winners"][0]["f9_reason"])
            self.assertEqual(doc["winners"][0]["f9_config"], shape["winner"])

    def test_candidate_crash_is_rejected_not_fatal(self):
        class A:
            exe, backend, adapter, allow_software, require_hardware, spirv_dir, cache_dir = EXE, "cpu", "auto", False, False, None, None
            budget_mib, warmup, max_case_seconds, timeout, act, bias = 1024, 0, 1, 60, "none", False
        r, doc = catalyst_dx11.measure(A, "rb_BM128_BN128_BK32_TM8_TN8_V1_U1_D1_P1", "32x32x32", 2)
        self.assertNotEqual(r["status"], "ok")  # invalid config for cs_5_0 limits: rejected, sweep continues

    def test_cache_format_matches_native(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "c.tsv")
            subprocess.run([EXE, "tune", "--backend", "cpu", "--level", "quick", "--shapes", "40x40x40", "--repeats", "2", "--warmup", "0",
                            "--max-rel-mad", "10", "--tuning-cache", path, "--summary-only"], capture_output=True, text=True, timeout=600, check=True)
            rows = catalyst_dx11.load_cache(path)
            self.assertEqual(len(rows), 1)
            e = next(iter(rows.values()))
            self.assertEqual((e["backend"], e["m"], e["source"]), ("cpu", "40", "native-tune"))
            catalyst_dx11.save_cache(path, rows)  # Python rewrite must stay readable by the runtime
            p = subprocess.run([EXE, "bench", "--backend", "cpu", "--shapes", "40x40x40", "--kernels", "F1", "--warmup", "0", "--repeats", "2",
                                "--tuning-cache", path, "--summary-only", "--no-fused-compare"], capture_output=True, text=True, timeout=300)
            self.assertIn("tuning cache", bcjson(p.stdout)["winners"][0]["f9_reason"])


class TrinityProfileTests(unittest.TestCase):
    def test_profiles_respect_trinity_rules(self):
        frag = trinity_bridge.profile_fragment(os.path.dirname(EXE), "vendor:10de", 1530.4, "GTX 570 SC", "cache.tsv")
        ids = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
        for name, prof in frag["profiles"].items():
            self.assertTrue(ids.fullmatch(name), name)
            self.assertTrue(os.path.isabs(prof["argv"][0]))
            self.assertNotIn(pathlib.Path(prof["argv"][0]).suffix.lower(), (".bat", ".cmd"))
            self.assertTrue(1 <= prof["timeout"] <= 3600)
            self.assertTrue(all(isinstance(x, str) for x in prof["argv"]))
            if name != "biocompute_capabilities":
                self.assertIn("--require-hardware", prof["argv"])  # worker results are hardware or nothing
                self.assertIn("--summary-only", prof["argv"])      # fits Trinity's bounded stdout


@unittest.skipUnless(os.environ.get("TRINITY_SRC"), "TRINITY_SRC not set")
class TrinityLiveTests(unittest.TestCase):
    """Real Trinity host + worker on loopback, BioCompute profiles approved in the worker config."""

    @classmethod
    def setUpClass(cls):
        cls.src = os.environ["TRINITY_SRC"]
        cls.tmp = tempfile.mkdtemp()
        cfg = os.path.join(cls.tmp, "cfg")
        subprocess.run([sys.executable, "-m", "trinity", "init", cfg, "--loopback"], cwd=cls.src, check=True, capture_output=True)
        worker = os.path.join(cfg, "worker-worker.json")
        conf = json.load(open(worker))
        frag = trinity_bridge.profile_fragment(os.path.dirname(EXE), "auto", 0, "", os.path.join(cls.tmp, "cache.tsv"))["profiles"]
        # No GPU in CI: the same fixed argv, but on the CPU reference backend.
        for name in ("biocompute_capabilities", "biocompute_dx11_validate", "biocompute_dx11_memtest"):
            argv = [("cpu" if x == "dx11" else x) for x in frag[name]["argv"] if x != "--require-hardware"]
            conf["profiles"][name] = {"argv": argv, "timeout": frag[name]["timeout"]}
        json.dump(conf, open(worker, "w"), indent=2)
        cls.cfg = cfg
        cls.procs = [subprocess.Popen([sys.executable, "-m", "trinity", "host", "--config", os.path.join(cfg, "host.json")], cwd=cls.src,
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)]
        time.sleep(2)
        cls.procs.append(subprocess.Popen([sys.executable, "-m", "trinity", "worker", "--config", worker], cwd=cls.src,
                                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        cls.args = ["--config", os.path.join(cfg, "control.json"), "--trinity-dir", cls.src, "--history", os.path.join(cls.tmp, "hist"), "--poll", "1"]
        deadline = time.time() + 60
        while time.time() < deadline:
            p = subprocess.run([sys.executable, "-m", "trinity", "nodes", "--config", os.path.join(cfg, "control.json")], cwd=cls.src,
                               capture_output=True, text=True)
            if p.returncode == 0 and any(n["id"] == "worker" and n["online"] and "biocompute_dx11_validate" in n["profiles"] for n in json.loads(p.stdout)):
                return
            time.sleep(1)
        raise RuntimeError("Trinity worker did not come online")

    @classmethod
    def tearDownClass(cls):
        for p in cls.procs:
            p.terminate()
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def bridge(self, *args):
        return subprocess.run([sys.executable, str(TOOLS / "trinity_bridge.py")] + list(args[:1]) + self.args + list(args[1:]),
                              capture_output=True, text=True, timeout=600)

    def test_discover_with_probe(self):
        p = self.bridge("discover", "--probe")
        self.assertEqual(p.returncode, 0, p.stderr)
        nodes = {n["node"]: n for n in json.loads(p.stdout)}
        self.assertIn("biocompute_dx11_validate", nodes["worker"]["biocompute_profiles"])
        self.assertTrue(any(a["backend"] == "cpu" for a in nodes["worker"]["adapters"]))
        self.assertEqual(nodes["host"]["biocompute_profiles"], [])  # nothing approved there

    def test_run_syncs_result(self):
        p = self.bridge("run", "worker", "biocompute_dx11_validate")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        hist = pathlib.Path(self.tmp) / "hist"
        files = [f for f in hist.glob("*-worker-biocompute_dx11_validate.json")]
        self.assertTrue(files)
        rec = json.loads(files[-1].read_text())
        self.assertEqual(rec["state"], "succeeded")
        self.assertEqual(rec["biocompute"]["failures"], 0)
        self.assertEqual(rec["biocompute"]["validation_class"], "cpu-reference")
        self.assertFalse(rec["truncated"])
        self.assertIn("history.jsonl", os.listdir(hist))

    def test_unapproved_profile_refused(self):
        # biocompute_dx11_stress30 exists in the generated fragment but was not approved on this worker.
        p = self.bridge("run", "worker", "biocompute_dx11_stress30", "--retries", "0")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("not approved", p.stderr + p.stdout)


if __name__ == "__main__":
    EXE = os.path.abspath(sys.argv.pop(1))
    unittest.main(verbosity=2)
