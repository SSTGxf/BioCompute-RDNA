"""Phoenix 4.2 steady-state + dual-pair test on RX 6950 XT (N21) + RX 6700 XT (N22).

Same methodology as pair_test.py (Apex 4.1 branch), ported to the 4.2
options format (apex_v42=3 = packed FP16) and extended: the Phoenix
architecture dispatcher auto-selects N22 on the 6700 XT, so both cards
are tested with packed16, plus an fp32 fallback arm for the secondary.

A: 1,000-step packed16 solo on each card.
B: 1,000-step simultaneous pair, packed16 on both cards.
C: 1,000-step simultaneous pair, packed16 primary + fp32 secondary.

Usage: python pair_test42.py [batch]
  batch defaults to 8 (the historical 41k/52k benchmark, output dir
  pair-test42-1000). Larger batches (up to 32) measure batch headroom and
  write to pair-test42-b<N>-1000; validation loss is reported per run and
  must stay at or below the batch-8 figure to count as "kept".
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

BUILD = REPO / "build42"
EXE = BUILD / "biocompute_apex_v2.exe"
BATCH = sys.argv[1] if len(sys.argv) > 1 else "8"
assert BATCH.isdigit() and 1 <= int(BATCH) <= 32, "batch must be 1..32"
OUT = ROOT / "repo" / ("pair-test42-1000" if BATCH == "8" else f"pair-test42-b{BATCH}-1000")
MODEL = [BATCH, "128", "640", "10", "10", "8000"]
STEPS = 1000
OUT.mkdir(exist_ok=True)


def opts(label, preset):
    p = OUT / f"{label}.opts"
    p.write_text(f"apex_v42={preset}\nwarmup=10\nschedule={STEPS}\n"
                 f"min_lr=0.00003\ninterval={STEPS // 2}\naccumulation=1\n")
    return p


def cmd(label, device, preset, train, val, ckpt):
    return [str(EXE), *MODEL, str(STEPS), str(BUILD), str(device), "0.1",
            "0.0003", "--corpus", str(train), str(val), str(ckpt),
            "--options", str(opts(label, preset))]


def launch(label, device, preset, train, val, ckpt):
    return subprocess.Popen(cmd(label, device, preset, train, val, ckpt),
                            cwd=str(OUT), stdout=open(OUT / f"{label}.log", "w"),
                            stderr=subprocess.STDOUT)


def parse(label):
    log = (OUT / f"{label}.log").read_text(errors="replace")
    g = lambda k: (re.search(rf"{k}=([\d.]+)", log) or [None, None])[1]
    prec = (re.search(r"v4_effective_precision=(\w+)", log) or [None, "?"])[1]
    arch = (re.search(r"phoenix_arch=(\w+)", log) or [None, "?"])[1]
    e2e, tps = g("end_to_end_tokens_per_second"), g("v4_train_tps")
    val = g("validation_loss")
    print(f"{label}: arch={arch} precision={prec} e2e={e2e} train_tps={tps} validation_loss={val}", flush=True)
    return float(e2e) if e2e else 0.0


def main():
    train, val = OUT / "train.u32", OUT / "val.u32"
    if not train.exists():
        synthetic_corpus(train, 1 << 20, 20261226)
        synthetic_corpus(val, 1 << 16, 7)

    # A: solo packed16 on each card
    for dev, tag in ((0, "solo_p16_n21"), (1, "solo_p16_n22")):
        p = launch(tag, dev, 3, train, val, OUT / f"ck_{tag}.bin")
        p.wait(timeout=3600)
        parse(tag)

    # B: concurrent pair, packed16 on both
    p0 = launch("pairB_n21", 0, 3, train, val, OUT / "ck_pairB0.bin")
    p1 = launch("pairB_n22", 1, 3, train, val, OUT / "ck_pairB1.bin")
    p0.wait(timeout=3600)
    p1.wait(timeout=3600)
    b = parse("pairB_n21") + parse("pairB_n22")
    print(f"PAIR B (packed16 x2) combined = {b:.1f} tok/s", flush=True)

    # C: concurrent pair, packed16 primary + fp32 secondary
    p0 = launch("pairC_n21", 0, 3, train, val, OUT / "ck_pairC0.bin")
    p1 = launch("pairC_n22", 1, 1, train, val, OUT / "ck_pairC1.bin")
    p0.wait(timeout=3600)
    p1.wait(timeout=3600)
    c = parse("pairC_n21") + parse("pairC_n22")
    print(f"PAIR C (packed16 + fp32) combined = {c:.1f} tok/s", flush=True)
    print(f"BEST COMBINED = {max(b, c):.1f} tok/s", flush=True)


if __name__ == "__main__":
    main()
