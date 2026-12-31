# Catalyst Benchmarking Interface (Genesis 2027)

Standard contract between BioCompute-RDNA and Catalyst, so a campaign result
means the same thing to the optimizer, to CI, and to a human reading the ledger.
Offline only: nothing here launches a GPU run, and nothing here changes clock,
voltage, power, driver, or VBIOS settings.

## Baseline this interface was written against

- `main` at `8f46e7a6babd971159f0e976f88d0afae6e58503`
  ("Refresh README for Phoenix and physical Apex 4.1 RDNA2 validation").
- Project Momentum V2.2 ran Catalyst on BioCompute-RDNA (RX 5700 XT, RDNA1)
  on branch `catalyst/momentum-biocompute-rdna1`. That branch and its adapter
  commit were local to the test PC and are **not on GitHub**; do not assume
  they can be fetched. Campaign evidence must be transcribed into profiles
  like `profiles/candidate57-rdna1.json` to survive.
- Baseline (FP32 Sinclair, batch 8, context 128, width 640, 10 layers,
  10 heads, vocab 8000, 100 steps, locked undervolt profile): mean
  12,523.16 train tok/s, mean MFU 43.20%, best 12,554 tok/s at **43.31% MFU**.
  That is 100 steps, not the 1,000 stock-step v1.0 gate.
- Candidate 57 is **FP32**, per the final Momentum V2.2 report supplied
  2026-12-31: 200-step 12,848.7 tok/s (44.324% MFU), 500-step confirmation
  12,997.1 tok/s (44.836% MFU), median score 12,922.9 tok/s. Endurance
  stopped at 838/1000. The JSON records historical evidence, not a runnable
  SPIR-V profile or a fresh Convergence result.
- Best soak GEMM candidate in that campaign scored 7,340.99 GFLOPS geomean.
  A GEMM score is not a training improvement until a training validation
  confirms it; early training validations ran under baseline. Profiles must
  therefore record training tok/s and MFU, never GEMM GFLOPS alone.

## The contract

1. **Profile in, profile out.** Every candidate Catalyst evaluates is described
   by one JSON profile matching `tools/catalyst_profile.py` (`schema_version 1`):
   hardware, workload shape, candidate precision/kernel, result, gates, and a
   classification. Validate with:
   `python3 tools/catalyst_profile.py profiles/candidate57-rdna1.json`
2. **Classification is mandatory and honest.** One of `implemented`,
   `compiled`, `tested_offline`, `physical_pending`, `physical_confirmed`.
   `physical_confirmed` requires `gates.correctness == "pass"` and at least
   one confirmation run; the validator enforces this.
3. **Unknowns are explicit nulls.** Kernel tile/fold/workgroup knobs that have
   not been transcribed from the campaign ledger stay `null` with a note.
   Invented knobs make a profile unreproducible and are a review blocker.
4. **Gates never inherit.** Ledger history, a prior champion, or a GEMM soak
   score never bypass fresh correctness and confirmation gates. No automatic
   apply or merge of winning patches; no merge to `main` from a campaign or
   genesis branch without those gates and human approval.
5. **One physical run at a time.** Benchmarks on the test PC are serialized.
   Offline work (schema, docs, unit tests) may proceed while a campaign is
   finishing; physical validation waits for an explicit go and a free PC.
6. **Environment is part of the result.** Record GPU, arch, workload shape,
   steps, and any locked clock/voltage/power profile in the profile or its
   source note. A mid-run power change invalidates comparison. Hotspot/core
   temperature and power belong in campaign logs beside each validation.
7. **MFU states its convention.** MFU percent is meaningless without the FLOP
   convention and nominal peak. `mfu_percent()` in the tool takes both as
   explicit inputs for exactly this reason.

## Adding a candidate

Copy `profiles/candidate57-rdna1.json`, change `profile_id`, candidate, and
result, keep the workload identical for comparability (or say plainly why it
changed), run the validator and `tests/test_catalyst_profile.py`, and classify
honestly. If the number came from a screen, a soak, or a single unconfirmed
run, it is `physical_pending`, not `physical_confirmed`.

