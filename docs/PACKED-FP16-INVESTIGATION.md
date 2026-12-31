# Packed FP16 Investigation Notes (Genesis 2027, offline)

Status: investigation notes plus offline arithmetic tests only.
Classification: `tested_offline` for the helper math, `physical_pending` for
every performance claim below. No GPU run was made for this document.

## Why packed FP16 is the open lever on RDNA1

The Momentum campaign's champion family was FP16 and candidate 57 confirmed
12,848 tok/s at 44.32% MFU against a 43.31% FP32 baseline best, only about
+2.3 to +3% training throughput. On paper RDNA1 packed FP16 (VOP3P dot2 /
`f16x2` operations) offers roughly 2x FP32 ALU throughput, so MFU quoted
against the FP32 peak has a theoretical ceiling near 200%. The measured gain
being small says the training step is not purely FP32-ALU bound at this shape
(batch 8, context 128, width 640): memory traffic, backward-pass dominance,
non-GEMM work (norms, softmax, optimizer, loss scaling), and launch/sync
overhead all dilute the GEMM win. That matches the campaign pattern where a
7,341 GFLOPS GEMM soak champion did not immediately become a training gain.

## Questions to answer physically (in order, one run at a time)

1. Per-phase split at candidate57 config: forward GEMM, backward GEMM,
   attention, elementwise, optimizer. Which phase actually shrank versus FP32?
2. Are the large GEMMs (QKV, MLP up/down at width 640) on packed-FP16 kernels
   in both forward and backward, or only forward? A forward-only win caps
   total gain when backward dominates.
3. Accumulation precision and loss-scaling behavior under packed FP16:
   finite checks, skip-and-halve frequency, gradient norm drift versus FP32
   over 100+ steps. Correctness gate before any speed claim.
4. Tile/fold sensitivity around the candidate57 kernel once its exact knobs
   are transcribed from the campaign ledger (currently `null` in the profile
   on purpose). Sweep offline-pruned variants only; confirm winners with
   training validations, not GEMM soak alone.
5. Whether wider batch or context amortizes fixed overhead enough for packed
   FP16 to show more, reported as a separate workload profile, never mixed
   into the baseline shape comparison.

## Safe offline work done here

- `packed_fp16_headroom()` in `tools/catalyst_profile.py` frames delta MFU
  points and relative percent against the FP32-peak ceiling, unit-tested in
  `tests/test_catalyst_profile.py`.
- The profile schema forces precision to be declared (`fp32`, `mixed`,
  `packed_fp16`) so FP16 results can never be silently compared as FP32.

## Not claimed

No new kernel, no new measured number, no claim that 2x is reachable at this
shape. The next physical step needs an explicit go, a free PC, serialized
runs, and temperature/power logging beside each validation.
