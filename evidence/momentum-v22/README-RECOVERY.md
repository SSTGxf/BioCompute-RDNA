# Momentum V2.2 recovery, 2026-12-31

Source: Seth PC SSTGxf, `D:\MomentumBioCompute\campaign`, read only via SSH. No benchmarks run, PC not modified.

## Verified numbers
- Baseline, 5x 100-step FP32 qual runs: 12554.1, 12540.8, 12518.2, 12507.6, 12495.1 tok/s. Mean 12523.16, sd 21.55, mean MFU 43.20 percent, best 43.31 percent. Logs in `baseline/`.
- Champion candidate57 `fp32_64x128_t8x4_k32_s4_d0_w32` (bm64 bn128 tm8 tn4 bk32 split4 dbuf0 subgroup32), history index 1338, 2026-12-31T13:11:49-0600.
  - Train200: 12848.7 tok/s, MFU 44.324 percent, loss 0.00267117, profile_calls 163, hotspot 93C, core 56C, 195W.
  - Confirm500: 12997.1 tok/s, MFU 44.836 percent, loss 9.70811e-06, hotspot 100C, core 63C, 197W.
  - Score 12922.9 is the mean of 12848.7 and 12997.1 (labelled median in final.json).
  - GEMM geomean 2713.34 GFLOPS over 15 Sinclair shapes, all valid, rel_rms 4.7e-07 to 1.67e-06.
- Endurance incomplete: 838/1000 steps, last step 838 loss 0, 12875.1 tok/s, log `champion/endurance/train.log` copied from `D:\MomentumBioCompute\campaign\.run-train-campaign-endurance-champion-1798751073437.log` (no train.log inside the endurance training dir). No PASS line, no final thermal verdict, abort cause not in logs.
- History 1400 entries, 1353 accepted, 47 rejected. Leaderboard 118 entries (final segment). Checkpoint phase running, 118 entries, 0 failures, remaining 1755.8s at 15:04:32 CST, locked 1144 mV.

## Champion artifacts
- Shader: `champion/fp32_64x128_t8x4_k32_s4_d0_w32.spv`, 53180 bytes, SHA256 5b75655f3bcaabcdd3277da140427429d33935d8c865fb3472ed59283d0c503f, matches history spv_sha256 and remote Get-FileHash. Source paths: `D:\MomentumBioCompute\campaign\variants\...spv` and copies in each training dir.
- Profile: `champion/train200/kernel-profile.txt`, identical in confirm500 and endurance, SHA256 67952452865a40889ba06c720579e0d3ceed7cf8df76762776f03bbe327d8c7b. Header `apex-kernel-profile-1`, identity `4098:29471:8388961:4211003:233:172:244:255:87:163:80:89:152:195:228:94:93:209:2:11`, 15 rows all `fp32 <m> <n> <k> <flags> 64 128 4 32 fp32_64x128_t8x4_k32_s4_d0_w32.spv`.
- Training logs show only 6 shapes accepted in training (1024x640x2560 f6, 1024x640x8000 f0, 1024x640x2560 f0, 640x640x1024 f1, 1024x640x640 f0, 1024x640x1920 f0), 8 profile rows skipped, profile_kernel_calls 163. So the gain comes from those 6 shapes, not all 15.
- Options: apex_v42=1, warmup=10, min_lr=0.00003, accumulation=1, schedule 200/500/1000, interval 100/250/500, kernel_profile pointing at the training dir profile. Baseline options same without kernel_profile, schedule 100.
- Command (campaign.log): `biocompute_apex_v2.exe 8 128 640 10 10 8000 <steps> D:\MomentumBioCompute\BioCompute-RDNA\build 0 0.1 0.0003 --options <options.txt>` (batch 8, context 128, width 640, 10 layers, 10 heads, vocab 8000).

## Git on PC
Repo `D:\MomentumBioCompute\BioCompute-RDNA`, branch `catalyst/momentum-biocompute-rdna1` at bb30914200342e010dd68a10dd7149b78ae944fc, clean working tree, no upstream, 7 ahead of main 8f46e7a, main untouched.
- 70132293bf46337b562f6b786fefffab1f612c4e Momentum: wire candidate GEMM into Sinclair training, score by training tok/s (src/apex_v2.cpp, tools/momentum_biocompute.py). Patch in `git/7013229.patch`.
- bb30914 Momentum: fix FP32 candidate training killed by phoenix_graph=0 under apex_v42=1 (tools/momentum_biocompute.py). Patch in `git/bb30914.patch`.

## Recoverable vs missing
Recoverable: final.json, FINAL-REPORT.md, checkpoint, history, leaderboard csv/json, qualification, campaign.log, champion shader binary plus profile plus options plus train200/confirm500/endurance-partial logs, baseline logs, both commit patches.
Missing / not proven: completed 1000-step endurance, endurance thermal samples, exact abort cause (traceback lost to scheduled task stdout), final rollback verification (null in final.json), shader source/generator invocation beyond config in history (regenerate from config via momentum tooling on branch), pushed branch (local only), stock-profile revalidation, release artifact.
Not copied: train/val corpora, other variant .spv files, exe binaries, credentials (none present in copied files).
