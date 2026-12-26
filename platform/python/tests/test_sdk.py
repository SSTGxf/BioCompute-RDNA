"""Python SDK tests. numpy is the independent reference implementation.

Run: PYTHONPATH=platform/python BIOCOMPUTE_LIBRARY=<lib> python -m unittest discover -s platform/python/tests
Set BIOCOMPUTE_TEST_DEVICE=gpu:0 to run device tests on Vulkan (default: gpu:0 if present, else cpu).
"""
import math
import os
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

import biocompute as bc

DEV = os.environ.get("BIOCOMPUTE_TEST_DEVICE") or ("gpu:0" if bc.is_gpu_available() else "cpu")
TOL = 1e-5 if DEV.startswith("cpu") else 5e-5
BIOLLM = Path(os.environ.get("BIOLLM_ROOT", Path(__file__).resolve().parents[4] / "sstgxf" / "biollm"))


def close(a, b, atol=TOL, rtol=TOL):
    a = a.numpy() if isinstance(a, bc.Tensor) else np.asarray(a)
    np.testing.assert_allclose(a, b, atol=atol, rtol=rtol)


class TensorTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_creation_and_interop(self):
        a = self.rng.standard_normal((3, 4)).astype(np.float32)
        t = bc.from_numpy(a, device=DEV)
        self.assertEqual(t.shape, (3, 4))
        self.assertEqual(t.dtype, bc.float32)
        self.assertEqual(t.device, str(bc.device(DEV)))
        close(t, a, 0, 0)
        self.assertEqual(bc.tensor([[1, 2], [3, 4]]).dtype, "int32")
        self.assertEqual(bc.tensor([1.5, 2]).tolist(), [1.5, 2.0])
        self.assertEqual(bc.zeros((2, 2), device=DEV).tolist(), [[0.0, 0.0], [0.0, 0.0]])
        self.assertEqual(bc.full((2,), 3.0, dtype="float64").tolist(), [3.0, 3.0])
        self.assertEqual(bc.arange(4).tolist(), [0, 1, 2, 3])
        h = t.half()
        self.assertEqual(h.dtype, bc.float16)
        close(h.float(), a.astype(np.float16).astype(np.float32), 0, 0)
        self.assertEqual(float(bc.tensor([2.5])), 2.5)

    def test_elementwise_broadcast_and_views(self):
        a = self.rng.uniform(0.5, 2, (4, 1, 5)).astype(np.float32)
        b = self.rng.uniform(0.5, 2, (3, 5)).astype(np.float32)
        ta, tb = bc.from_numpy(a, device=DEV), bc.from_numpy(b, device=DEV)
        close(ta + tb, a + b)
        close(ta - tb, a - b)
        close(ta * tb, a * b)
        close(ta / tb, a / b)
        close(2.0 - ta, 2.0 - a)
        close(1.0 / ta, 1.0 / a)
        close(ta ** 2, a ** 2)
        close(bc.functional.gelu(ta), 0.5 * a * (1 + np.vectorize(math.erf)(a / math.sqrt(2))))
        close(bc.functional.silu(ta - 1), (a - 1) / (1 + np.exp(-(a - 1))))
        t = ta.permute(2, 0, 1)
        close(t, a.transpose(2, 0, 1), 0, 0)
        close(t[1:4:2, ..., 0], a.transpose(2, 0, 1)[1:4:2, ..., 0], 0, 0)
        close(ta.reshape(-1, 5).t(), a.reshape(-1, 5).T, 0, 0)
        close(ta.expand(4, 3, 5), np.broadcast_to(a, (4, 3, 5)), 0, 0)
        z = bc.zeros((3, 4), device=DEV)
        z[1] = 5.0
        z[:, 2:4] = bc.tensor([7.0, 8.0], device=DEV)
        ref = np.zeros((3, 4), np.float32)
        ref[1] = 5
        ref[:, 2:4] = [7, 8]
        close(z, ref, 0, 0)

    def test_matmul_reductions_softmax(self):
        a = self.rng.standard_normal((2, 7, 33)).astype(np.float32)
        b = self.rng.standard_normal((33, 5)).astype(np.float32)
        ta, tb = bc.from_numpy(a, device=DEV), bc.from_numpy(b, device=DEV)
        close(ta @ tb, a @ b, 1e-4, 1e-4)
        close(bc.matmul(ta, bc.from_numpy(b.T.copy(), device=DEV).t()), a @ b, 1e-4, 1e-4)
        close(ta.sum(), a.sum(), 1e-3, 1e-5)
        close(ta.sum((0, 2), keepdim=True), a.sum((0, 2), keepdims=True), 1e-4, 1e-5)
        close(ta.mean(1), a.mean(1), 1e-5, 1e-5)
        close(ta.max(-1), a.max(-1), 0, 0)
        self.assertEqual(ta.argmax(-1).tolist(), a.argmax(-1).tolist())
        e = np.exp(a - a.max(-1, keepdims=True))
        close(ta.softmax(-1), e / e.sum(-1, keepdims=True), 1e-6, 1e-4)
        close(ta.log_softmax(1), a - a.max(1, keepdims=True) - np.log(np.exp(a - a.max(1, keepdims=True)).sum(1, keepdims=True)), 1e-5, 1e-5)
        close(bc.cat([ta, ta * 2], 1), np.concatenate([a, a * 2], 1))

    def test_losses_and_norms(self):
        x = self.rng.standard_normal((6, 11)).astype(np.float32)
        t = np.array([3, 0, -100, 10, 5, 1], np.int32)
        tx, tt = bc.from_numpy(x, device=DEV), bc.from_numpy(t, device=DEV)
        lse = np.log(np.exp(x - x.max(1, keepdims=True)).sum(1)) + x.max(1)
        valid = t != -100
        ref = (lse[valid] - x[valid, t[valid]]).mean()
        close(bc.cross_entropy(tx, tt), ref, 1e-5, 1e-5)
        mu, var = x.mean(1, keepdims=True), x.var(1, keepdims=True)
        close(bc.layer_norm(tx), (x - mu) / np.sqrt(var + 1e-5), 1e-5, 1e-4)
        close(bc.rms_norm(tx), x / np.sqrt((x * x).mean(1, keepdims=True) + 1e-6), 1e-5, 1e-4)
        close(bc.mse_loss(tx, tx * 0.5), ((x * 0.5) ** 2).mean(), 1e-6, 1e-5)


class AutogradTests(unittest.TestCase):
    def test_gradcheck_composite(self):
        rng = np.random.default_rng(1)
        a = bc.from_numpy(rng.standard_normal((3, 4)), requires_grad=True)
        w = bc.from_numpy(rng.standard_normal((5, 4)), requires_grad=True)
        err = bc.gradcheck(lambda x, y: bc.softmax(bc.functional.gelu(bc.linear(x, y)), -1), [a, w])
        self.assertLess(err, 1e-6)

    def test_backward_against_numpy(self):
        rng = np.random.default_rng(2)
        x = rng.standard_normal((4, 3)).astype(np.float32)
        w = rng.standard_normal((3, 2)).astype(np.float32)
        tx = bc.from_numpy(x, device=DEV, requires_grad=True)
        tw = bc.from_numpy(w, device=DEV, requires_grad=True)
        loss = ((tx @ tw) ** 2).sum()
        loss.backward()
        y = x @ w
        close(tw.grad, x.T @ (2 * y), 1e-4, 1e-4)
        close(tx.grad, (2 * y) @ w.T, 1e-4, 1e-4)
        with bc.no_grad():
            self.assertFalse((tx * 2).requires_grad)
        d = tx.detach()
        self.assertFalse(d.requires_grad)

    def test_errors_are_clear(self):
        with self.assertRaises(bc.BioComputeError) as ctx:
            bc.randn((2, 3)) @ bc.randn((4, 5))
        self.assertIn("inner dimensions", str(ctx.exception))
        self.assertEqual(ctx.exception.kind, "ShapeMismatch")
        with self.assertRaises(ValueError):
            bc.device("tpu:0")


class NNTrainTests(unittest.TestCase):
    def test_requested_api(self):
        device = bc.device(DEV)
        bc.manual_seed(0)
        model = bc.nn.Sequential(bc.nn.Linear(64, 256), bc.nn.GELU(), bc.nn.Linear(256, 64)).to(device)
        optimizer = bc.optim.AdamW(model.parameters(), lr=0.001)
        x = bc.randn((32, 64), device=device)
        target = bc.randn((32, 64), device=device)
        losses = []
        for _ in range(10):
            optimizer.zero_grad()
            output = model(x)
            loss = bc.nn.mse_loss(output, target)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        self.assertLess(losses[-1], losses[0])
        self.assertTrue(all(p.device == str(device) for p in model.parameters()))

    def test_adamw_matches_numpy(self):
        p0 = np.array([0.5, -1.0, 2.0])
        p = bc.tensor(p0.tolist(), dtype="float64", requires_grad=True)
        opt = bc.optim.AdamW([p], lr=0.01, betas=(0.9, 0.95), weight_decay=0.1)
        m = v = np.zeros(3)
        ref = p0.copy()
        for t, g in enumerate([[0.1, -0.2, 0.3], [0.05, 0.4, -0.1]], start=1):
            p.grad = bc.tensor(g, dtype="float64")
            opt.step()
            g = np.array(g)
            ref *= 1 - 0.01 * 0.1
            m = 0.9 * m + 0.1 * g
            v = 0.95 * v + 0.05 * g * g
            ref -= 0.01 * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.95 ** t)) + 1e-8)
        close(p.detach(), ref, 1e-12, 1e-12)

    def test_trainer_checkpoint_resume_and_metrics(self):
        tmp = Path(tempfile.mkdtemp())
        corpus = bc.data.TokenDataset([(i * 7 + i // 19) % 19 for i in range(3000)], 19)

        def run(until, resume=None, save=None):
            bc.manual_seed(3)
            lm = bc.nn.TransformerLM(vocab_size=19, block_size=8, n_layer=1, n_head=2, n_embd=16, dropout=0.1,
                                     device=DEV)
            opt = bc.optim.AdamW(lm.parameters(), lr=3e-3, betas=(0.9, 0.95))
            cfg = bc.train.TrainConfig(max_steps=until, checkpoint_path=save or "", metrics_path=str(tmp / "m.jsonl"),
                                       log_every=2)
            tr = bc.train.Trainer(lm, opt, bc.optim.WarmupCosine(3e-3, 3e-4, 2, 10), cfg)
            if resume:
                tr.resume(resume)

            def loss_fn(step, micro):
                x, y = corpus.random_batch(4, 8, tr.rng, device=DEV)
                return lm(x, y)[1]
            tr.fit(loss_fn)
            return lm, tr

        straight, tr = run(10)
        self.assertLess(tr.history[-1].loss, tr.history[1].loss)
        run(4, save=str(tmp / "c.bcpt"))
        resumed, _ = run(10, resume=str(tmp / "c.bcpt"))
        for (n, a), (_, b) in zip(straight.named_parameters(), resumed.named_parameters()):
            close(a, b.numpy(), 0, 0) if DEV == "cpu" else close(a, b.numpy(), 1e-5, 1e-4)
        lines = (tmp / "m.jsonl").read_text().splitlines()
        self.assertTrue(any('"type": "step"' in l for l in lines))

    def test_generation_cache_and_model_bundle(self):
        bc.manual_seed(5)
        lm = bc.nn.TransformerLM(vocab_size=30, block_size=20, n_layer=2, n_head=2, n_embd=16, dropout=0.0, device=DEV)
        prompts = [[1, 2, 3], [4, 5, 6], [7]]
        cfg = bc.inference.SamplingConfig(greedy=True, max_new_tokens=6)
        cached = bc.inference.generate(lm, prompts, cfg)
        cfg.use_cache = False
        self.assertEqual(cached, bc.inference.generate(lm, prompts, cfg))
        streamed = []
        bc.inference.generate(lm, [prompts[0]], bc.inference.SamplingConfig(greedy=True, max_new_tokens=6),
                              on_token=lambda s, t: streamed.append(t) or True)
        self.assertEqual(streamed, cached[0][3:])
        path = Path(tempfile.mkdtemp()) / "lm.bcpt"
        bc.biollm.save_model(str(path), lm)
        loaded = bc.biollm.load_model(str(path), device=DEV)
        x = bc.tensor([[1, 2, 3, 4]], dtype="int32", device=DEV)
        with bc.no_grad():
            close(loaded(x), lm(x).numpy(), 0, 0)
        p = bc.inference.sampling_distribution([1.0, 3.0, 2.0], bc.inference.SamplingConfig(top_k=2))
        self.assertEqual(p[0], 0.0)
        self.assertAlmostEqual(sum(p), 1.0)

    def test_int8_and_registry(self):
        bc.manual_seed(1)
        lin = bc.nn.Linear(32, 16)
        x = bc.randn((8, 32))
        with bc.no_grad():
            ref = lin(x).numpy()
            bc.inference.quantize(bc.nn.Sequential(lin), "int8_weight_only")
            q = lin(x).numpy()
        self.assertLess(np.abs(q - ref).max(), 0.05 * np.abs(ref).max())
        with self.assertRaises(NotImplementedError):
            bc.inference.quantize(lin, "int4_weight_only")

        @bc.nn.register_module("Double")
        class Double(bc.nn.Module):
            def forward(self, t):
                return t * 2.0
        m = bc.nn.build([{"type": "Linear", "in_features": 4, "out_features": 3}, {"type": "Double"}])
        self.assertEqual(m(bc.randn((2, 4))).shape, (2, 3))


@unittest.skipUnless((BIOLLM / "model" / "sinclair-v0.1" / "tokenizer.json").exists(), "BioLLM checkout not found")
class BioLLMTests(unittest.TestCase):
    def test_tokenizer_matches_biollm(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("biollm_tokenizer", BIOLLM / "src" / "tokenizer.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        path = BIOLLM / "model" / "sinclair-v0.1" / "tokenizer.json"
        ref = mod.BPETokenizer.load(str(path))
        ours = bc.biollm.SinclairTokenizer.load(str(path))
        text = (BIOLLM / "data" / "corpus.txt").read_text(encoding="utf-8")[:200000]
        self.assertEqual(ours.encode(text), ref.encode(text))
        self.assertEqual(ours.decode(ours.encode(text)), ref.decode(ref.encode(text)))
        self.assertEqual(ours.vocab_size, 8000)

    def test_config_import_and_apex_interchange(self):
        cfg = bc.biollm.load_yaml(str(BIOLLM / "configs" / "sinclair.yaml"))
        mc = bc.biollm.model_config(cfg, 8000)
        self.assertEqual((mc["n_layer"], mc["n_head"], mc["n_embd"], mc["block_size"]), (10, 10, 640, 128))
        tc = bc.biollm.training_config(cfg)
        self.assertEqual((tc["lr"], tc["min_lr"], tc["warmup_steps"]), (3e-4, 3e-5, 50))
        small = dict(mc, n_layer=1, n_embd=32, n_head=4, vocab_size=50, block_size=16)
        bc.manual_seed(2)
        lm = bc.nn.TransformerLM(**small)
        path = Path(tempfile.mkdtemp()) / "apex_initial.bin"
        n = bc.biollm.write_apex_weights(str(path), lm)
        self.assertEqual(n, lm.num_parameters())
        sd = bc.biollm.read_apex_weights(str(path), small)
        for name, p in lm.named_parameters():
            close(sd[name], p.numpy(), 0, 0)


if __name__ == "__main__":
    unittest.main()
