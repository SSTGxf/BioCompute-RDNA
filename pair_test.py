"""Steady-state + dual-pair test for Apex 4.1 on RX 6950 XT + RX 6700 XT.

A: 1,000-step packed16 (apex_v4=3) solo on the 6950 XT.
B: 1,000-step simultaneous pair: packed16 on 6950 XT + fp32 on 6700 XT.
Uses the same synthetic corpus seeds and options format as tools/apex41.py.
"""
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent
ROOT = REPO.parent
sys.path.insert(0, str(REPO / "tools"))
from apex41 import synthetic_corpus  # noqa: E402

BUILD = REPO / "build41"
EXE = BUILD / "biocompute_apex_v2.exe"
OUT = ROOT / "repo" / "pair-test-1000"
MODEL = ["8", "128", "640", "10", "10", "8000"]
STEPS = 1000
OUT.mkdir(exist_ok=True)


def opts(label, preset, budget):
    p = OUT / f"{label}.opts"
    p.write_text(f"apex_v4={preset}\nbudget_mib={budget}\nwarmup=10\n"
                 f"schedule={STEPS}\nmin_lr=0.00003\ninterval={STEPS // 2}\n"
                 f"accumulation=1\n")
    return p


def cmd(label, device, preset, budget, train, val, ckpt):
    return [str(EXE), *MODEL, str(STEPS), str(BUILD), str(device), "0.1",
            "0.0003", "--corpus", str(train), str(val), str(ckpt),
            "--options", str(opts(label, preset, budget))]


def parse(label):
    log = (OUT / f"{label}.log").read_text(errors="replace")
    g = lambda k: (re.search(rf"{k}=([\d.]+)", log) or [None, None])[1]
    prec = (re.search(r"v4_effective_precision=(\w+)", log) or [None, "?"])[1]
    e2e, tps = g("end_to_end_tokens_per_second"), g("v4_train_tps")
    print(f"{label}: e2e={e2e} train_tps={tps} precision={prec}", flush=True)
    return float(e2e) if e2e else 0.0


def main():
    with (OUT / "train.u32").open("wb") as f1, (OUT / "val.u32").open("wb") as f2:
        pass  # placeholder; synthetic_corpus writes files directly
    train, val = OUT / "train.u32", OUT / "val.u32"
    t0 = time.monotonic()
    synthetic_corpus(train, 1 << 20, 20261226)
    synthetic_corpus(val, 1 << 16, 7)
    print(f"corpus ready in {time.monotonic() - t0:.1f}s", flush=True)

    # Test A: solo packed16, 1000 steps, 6950 XT
    with open(OUT / "solo_packed16.log", "w") as log:
        subprocess.run(cmd("solo_packed16", 0, 3, 14336, train, val,
                           OUT / "ck_solo.bin"), cwd=str(OUT), stdout=log,
                       stderr=subprocess.STDOUT, check=True, timeout=3600)
    solo = parse("solo_packed16")

    # Test B: simultaneous pair — packed16 dev0 + fp32 dev1
    p0 = subprocess.Popen(cmd("pair_primary", 0, 3, 14336, train, val,
                              OUT / "ck_p0.bin"), cwd=str(OUT),
                          stdout=open(OUT / "pair_primary.log", "w"),
                          stderr=subprocess.STDOUT)
    p1 = subprocess.Popen(cmd("pair_secondary", 1, 1, 6144, train, val,
                              OUT / "ck_p1.bin"), cwd=str(OUT),
                          stdout=open(OUT / "pair_secondary.log", "w"),
                          stderr=subprocess.STDOUT)
    wall0 = time.monotonic()
    p0.wait(timeout=3600)
    p1.wait(timeout=3600)
    print(f"pair wall {time.monotonic() - wall0:.1f}s", flush=True)
    a = parse("pair_primary")
    b = parse("pair_secondary")
    print(f"COMBINED e2e = {a + b:.1f} tok/s", flush=True)


if __name__ == "__main__":
    main()
