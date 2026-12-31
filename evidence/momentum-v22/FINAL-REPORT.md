# Momentum V2.2 BioCompute-RDNA Final Report

Compiled 2026-12-31 from existing evidence, no rerun.

## Abnormal ending, proven
Campaign loop ended its search phase at 15:04:32 CST with 118 entries in final segment, 0 failures, remaining 1756s. Controller then started 1000-step endurance champion training at 15:04:33. Endurance log stops at step 838, last write 15:05:41, about 12875 tok/s, loss near 0. Scheduled task result 1, no final.json or FINAL-REPORT.md was written by controller, checkpoint stayed phase running.

Cause not proven from logs. Controller code shows thermal_gate raises ThermalAbort during a run, run_guarded kills child and re-raises, campaign() has no handler around endurance, so any thermal abort, stale telemetry, device loss, or timeout exits Python with code 1 and writes nothing to campaign.log, traceback went to scheduled task stdout and was lost. Prior history has 3 thermal telemetry unavailable or stale rejections, making stale telemetry the leading candidate, not proven. No Windows System event 15:03 to 15:08 explains it. Hotspot over 104 with core outside band, or uncontrolled climb, cannot be ruled out because endurance thermal samples were never persisted. Fix next campaign, wrap endurance, persist traceback and thermal samples, always write final files in finally block.

## Baseline vs champion
Baseline 2026-12-30, five FP32 runs, mean 12523.16 tok/s, sd 21.55, mean MFU 43.20 percent, best 12554.1 tok/s, 43.31 percent MFU, locked 1144 mV.
Champion candidate57 fp32_64x128_t8x4_k32_s4_d0_w32, 200 step 12848.7 tok/s, MFU 44.324 percent, loss 0.00267117, profile calls 163, hotspot 93C, core 56C, 195W. Confirm500 12997.1 tok/s, MFU 44.836 percent, loss 9.70811e-06, hotspot 100C, core 63C, 197W. Median score 12922.9 tok/s. Gain over baseline mean plus 3.19 percent median, plus 2.60 percent at 200 step, plus 3.78 percent confirm500. Over baseline best plus 2.94 percent median.
Endurance partial, step 838 of 1000 at about 12875 tok/s, not a completed endurance pass.

## Leaderboard top training scored
| candidate | score tok/s | train tok/s | MFU percent | loss |
|---|---|---|---|---|
| fp32_64x128_t8x4_k32_s4_d0_w32 | 12922.9 | 12848.7 | 44.324 | 0.00267117 |
| fp32_64x128_t8x4_k32_s4_d0_w64 | 12822.9 | 12822.9 | 44.235 | 0.00267117 |
| fp32_64x128_t8x8_k32_s4_d0_w0 | 12768.0 | 12768.0 | 44.046 | 0.00267117 |
| fp32_128x64_t8x8_k16_s2_d0_w32 | 12715.4 | 12652.5 | 43.647 | 0.00267117 |
| fp32_128x128_t8x8_k16_s1_d0_w64 | 12671.8 | 12671.8 | 43.714 | 0.00267118 |
| fp32_64x64_t8x4_k16_s4_d2_w64 | 12566.3 | 12566.3 | 43.350 | 0.00267117 |
| fp32_32x128_t4x8_k16_s4_d0_w64 | 12503.0 | 12503.0 | 43.132 | 0.00267117 |
| fp32_128x128_t8x8_k8_s4_d2_w0 | 12431.3 | 12431.3 | 42.884 | 0.00267117 |
| fp32_128x32_t4x8_k16_s4_d0_w64 | 12366.3 | 12366.3 | 42.660 | 0.00267117 |
| fp32_64x64_t8x4_k16_s1_d0_w0 | 12352.4 | 12352.4 | 42.612 | 0.00267118 |
Full leaderboard.json and leaderboard.csv preserved.

## Correctness
Qualification gates all passed, RX 5700 XT gfx1010, baseline 5 runs, compile and correctness, invalid candidate rejected rel_rms 1.0, rollback checkpoint, 30 minute soak. Champion GEMM rows passed screening on 15 Sinclair shapes, profile shapes accepted 6 rejected 0 in training, loss matches stock pattern. FP32 proof candidate identical loss to baseline. Packed FP16 not used, MFU against 9.75 TFLOPS FP32 peak, useful FLOPs 336,345,600 per token attention included.

## Rejected
History 1400 entries, 1353 accepted, 47 rejected. Rejections, 43 FP32 candidates killed by phoenix_graph option bug before fix, 1 intentional invalid correctness, 3 thermal telemetry unavailable or stale. Final segment after fix, 118 entries, 0 failures in checkpoint.

## Thermal
Recorded training verdicts max hotspot 102C, champion confirm 100C core 63C 197W, no recorded verdict over 104C. Fan control never verified, fan sensors 0, no fan ramp claimed. Endurance thermal samples missing, see abnormal ending.

## Recommendations next Apex
Adopt champion tile 64x128 t8x4 k32 split4 subgroup32 as FP32 profile candidate, revalidate 1000 step endurance and stock profile before release claim. Neighbourhood search around champion, w64 variant reached 12822.9, 64x128 t8x8 reached 12768. Packed FP16 inner loop is largest lever, double rate peak unused. Fix controller finalization and thermal sample persistence before next campaign. Push local momentum branch commits, main untouched.

## Missing
Completed endurance, rollback verification at final, endurance thermal record, exact abort cause, reproducible release artifact from champion, main merge decision. None claimed.
