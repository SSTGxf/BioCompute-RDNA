# Sinclair benchmark, 100 steps (synthetic (throughput and agreement only))

| Arm | Status | Precision | Train tok/s | E2E tok/s | s/step | Val loss | vs control (E2E) | Checkpoint vs control | VRAM MiB |
|---|---|---|---|---|---|---|---|---|---|
| v22_deep | passed | fp32 | 21,587.3 | 16,620.0 | 0.0474 | 9.06458 | n/a | control | 1,842 |

Gates: all_arms_passed=True, fp32_bit_identical=True, fp32_tuned_close=True, mixed_within_delta=True, recovery=True, all_passed=True

Synthetic tokens: throughput and numerical agreement only, not model quality. Time to equivalent validation loss needs intermediate validation, which the runtime does not perform; equal-step validation loss and wall time are reported instead.
