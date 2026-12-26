"""End-to-end test of the native biocompute_lm tool (stdlib only, no PyTorch, no numpy).

train -> interrupt-safe checkpoint -> resume -> export -> generate -> Apex V2 export/import round trip.
Usage: cli_end_to_end.py <biocompute_lm> <device>; exit 77 if the device is unavailable.
"""
import array
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

exe, device = sys.argv[1], sys.argv[2]
tmp = Path(tempfile.mkdtemp(prefix="bc_cli_"))


def run(*args, check=True):
    p = subprocess.run([exe, *args], capture_output=True, text=True)
    if check and p.returncode != 0:
        print(p.stdout, p.stderr)
        raise SystemExit(f"command failed: {args}")
    return p


info = json.loads(run("info").stdout)
if device.startswith("gpu") and not any(d["device"] == device for d in info["devices"]):
    print(f"SKIP: {device} unavailable ({info.get('vulkan_status')})")
    sys.exit(77)

tokens = [(i * 7 + i // 31) % 31 for i in range(6000)]
array.array("I", tokens[:5000]).tofile(open(tmp / "train.u32", "wb"))
array.array("I", tokens[5000:]).tofile(open(tmp / "val.u32", "wb"))
cfg = {"vocab_size": 31, "block_size": 16, "n_layer": 2, "n_head": 2, "n_embd": 32, "dropout": 0.1}
(tmp / "model.json").write_text(json.dumps(cfg))
common = ["--config", str(tmp / "model.json"), "--train", str(tmp / "train.u32"), "--val", str(tmp / "val.u32"),
          "--device", device, "--batch", "4", "--lr", "3e-3", "--min-lr", "3e-4", "--warmup", "4", "--log-every", "5",
          "--eval-every", "10", "--metrics", str(tmp / "m.jsonl")]
out = run("train", *common, "--steps", "20", "--out", str(tmp / "a.bcpt")).stdout
losses = [float(l.split("loss=")[1].split()[0]) for l in out.splitlines() if l.startswith("step=")]
assert len(losses) == 4 and losses[-1] < losses[0], losses
assert "val_loss=" in out

# Straight 30 steps (periodic checkpoint at 15) vs resume from step 15 must give identical losses.
straight = run("train", *common, "--steps", "30", "--checkpoint-every", "15", "--out", str(tmp / "s.bcpt")).stdout
assert (tmp / "s.bcpt.step15").exists()
resumed = run("train", *common, "--steps", "30", "--resume", str(tmp / "s.bcpt.step15"), "--out",
              str(tmp / "r.bcpt")).stdout
last = lambda s: [l for l in s.splitlines() if l.startswith("step=30 ")][0].split()[1]  # noqa: E731
assert last(straight) == last(resumed), (last(straight), last(resumed))

run("export", "--checkpoint", str(tmp / "s.bcpt"), "--out", str(tmp / "model.bcpt"))
g = run("generate", "--model", str(tmp / "model.bcpt"), "--prompt-ids", "1,8,15", "--max-new", "8", "--greedy",
        "--device", device).stdout
result = json.loads([l for l in g.splitlines() if l.startswith("result ")][0][7:])
assert result["generated"] == 8 and result["ids"][:3] == [1, 8, 15]
streamed = [int(l.split()[1]) for l in g.splitlines() if l.startswith("token ")]
assert streamed == result["ids"][3:]
g2 = json.loads([l for l in run("generate", "--model", str(tmp / "s.bcpt"), "--prompt-ids", "1,8,15", "--max-new", "8",
                                "--greedy", "--no-cache", "--device", device).stdout.splitlines()
                 if l.startswith("result ")][0][7:])
assert g2["ids"] == result["ids"], "KV cache changed greedy output"

run("apex-export", "--model", str(tmp / "model.bcpt"), "--out", str(tmp / "apex.bin"))
assert (tmp / "apex.bin").stat().st_size % 4 == 0
run("apex-import", "--weights", str(tmp / "apex.bin"), "--config", str(tmp / "model.json"), "--out",
    str(tmp / "back.bcpt"))
g3 = json.loads([l for l in run("generate", "--model", str(tmp / "back.bcpt"), "--prompt-ids", "1,8,15", "--max-new", "8",
                                "--greedy", "--device", device).stdout.splitlines() if l.startswith("result ")][0][7:])
assert g3["ids"] == result["ids"], "Apex V2 weight round trip changed the model"
bad = run("train", "--config", str(tmp / "model.json"), "--train", str(tmp / "missing.u32"), "--out", "x", check=False)
assert bad.returncode != 0 and "cannot open" in bad.stderr
records = [json.loads(l) for l in (tmp / "m.jsonl").read_text().splitlines()]
assert any(r["type"] == "eval" for r in records)
print(f"PASS cli end-to-end on {device}: losses {losses}")
