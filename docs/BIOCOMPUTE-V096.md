# BioCompute v0.9.6 — Apex Tech V2.2 development candidate

## Reported physical baseline and target
Operator reports v0.9.5 fast-path 100-step training wall time 15.5334 s vs 87.53 s off, displayed 6592 vs 1170 tokens/s, loss 7.00731 vs 7.00732. Separate 1000-step fast path run PASS: 169.702 s, 6034.09 tokens/s, peak displayed 7567.92, validation 6.12064. Forward 37.03 s, backward 90.91 s, optimizer 6.53 s, checkpoint 34.78 s. The 1000-step result used overclocking and a changed power limit; hotspot reached 114 C, so it is not a stock or thermally controlled comparison. Operator also reports approximately 6000 tokens/s at stock, without a complete matched stock log. Prior reported v0.9.4.1 control 1047.83 s and validation 6.24684. No independent reproduction yet.

Target 10000 tokens/s sustained at stock, stretch 15000; not measured. Stop testing if thermal safety is compromised; use factory clocks and power limits, log hotspot, board/chip power source and actual average power. No automatic clock or power adjustment.

## Implemented candidate
- `fast_path=1; v22=1` (separate native option lines): combines Q/K/V backward weight gradients into one wide GEMM and input gradients into one GEMM instead of six separate GEMMs. Preserve separate weight tensors, FP32 optimizer, checkpoint ABI and deterministic dropout. Staging copies and changed summation order require numerical/physical validation.
- Fused parallel layernorm gamma/beta gradient reduction. 32x64 and 64x64 vectorized GEMM candidates available under FP32 autotuning; scalar reference validation and persistent cache gating. No claim these candidates win on Navi 10.
- `async_checkpoint=1` with fast path: capture immutable weights and AdamW state to one bounded host snapshot (max 1 GiB, about 653 MB for Sinclair), then finite scan and write on one CPU worker. GPU readback is still synchronous. Training can overlap disk I/O; drain prior worker before another snapshot and before successful exit, propagate worker failures. V1 checkpoint byte order unchanged. Final validation and writer drain included in runtime. Background disk seconds overlap training and must not be added to phase wall times. No concurrent GPU access from writer.
- RDNA4 specialized matrix path retained, V2.2 backward option disallowed with RDNA4 profile. Async writer independently selectable on either path.
- Tests compare legacy/V2.1/V2.2, resume from asynchronous periodic snapshot, check exact checkpoint layout and use validated autotuning. No physical claim from software CI.

## Scope and remaining limitations
The later sections document implementation of forward/backward graph replay, adaptive scaling state, softmax/dropout fusion, kernel diagnostics and activation reuse. Full optimizer/whole-step graph replay, score-plus-softmax FlashAttention-style fusion and independent DMA/compute overlap remain outside this candidate; they are not implemented. Keep new flags opt-in until validated. Compare at factory settings, same corpus/schedule/batch/precision and checkpoint cadence; check full logs, held-out loss, checkpoint recovery, temperatures, energy per token and 1000/10000 step durability.

## Matched V2.1 vs V2.2 experiment on main
Build main in Release mode. Start with factory settings and a 100-step smoke test, then 1000 steps only if safe. Use the original settings and corpus. Example:

```powershell
python tools/compare_v095.py --settings sinclair-settings.json --train train.u32 --val val.u32 --build build --steps 100 --v22-experiment both --stock-attested --out evidence-v096-100
```

Use `backward`, `checkpoint`, and `both` for separate ablations, with unique output folders. Both arms keep V2.1 fast path enabled and preserve precision, forward QKV setting and optimizer configuration. The stock flag is an operator attestation, not telemetry. The async path now copies mapped readback bytes straight into the host snapshot rather than allocating and copying a temporary vector for each tensor. The final file format and worker finite scan are unchanged.

## Stock-power physical evidence (operator reported)
On the initial V2.2 candidate: 92/92 tests PASS, 100 steps at stock power limit, 13.0951 s training window, 17.3349 s end-to-end, 5907.16 tokens/s end-to-end and loss 7.00731. Backward 8.23 s, forward 4.08 s, optimizer 0.76 s, checkpoint 4.07 s (snapshot 2.82 s, overlapping disk 1.19 s). Factory-clock/power runs are the only release performance standard; overclocked numbers are historical context only. No full matched stock baseline or 1000-step stock V2.2 log yet.

## Deep V2.2 and graph replay
- `deep_v22=1` (requires v22): fuse causal softmax and attention dropout, fuse derivative and dropout mask, skip wholly masked value tiles, parallel bias sums, fuse embedding and tied-head gradient addition. Alias adjacent layer output/input buffers when not recomputing and omit unused scratch. Prefer coherent host-cached staging if available; background snapshots no longer zero-initialize every element before readback.
- `graph_replay=1` requires deep V2.2, FP32, no autotune/recompute/profiling. Record forward and backward command buffers for each of two alternating master-weight identities (maximum four graphs), pin descriptor sets, update a small GPU step/dropout control buffer for each forward call, and replay at subsequent steps. Validation uses the same graphs with dropout probability zero. Optimizer remains separately submitted with host finite checks. No claim of full-step/optimizer graph replay or asynchronous device transfer.
- Candidate switches remain opt-in. Use `--v22-experiment full` in the comparison runner for matched V2.1 versus all new switches, or `deep` / `graph` for separate experiments. Graph and autotuning must be tested separately.

## GEMM V4 and profiler
Deep V2.2 FP32 autotune adds a double-LDS-buffer 32x64 candidate (103, gated by shared memory) and a four-slice split-K candidate (104, at most 16 MiB partials, aligned matrices only). The split reduction applies bias once. Both are compared against scalar output, with independent ragged-tile/all-layout kernel parity tests. Double-buffering is a scheduling opportunity, not measured asynchronous DMA overlap. The winner cache includes shader contents. `profile_kernels=1` reports per-pipeline dispatch counts and serialized GPU timestamp totals, with extra barriers; use only for diagnostics, not a speed claim. Incompatible with graph replay and autotuning.

## Streaming and precision experiment
Deep V2.2 uses a two-slot 16 KiB staging ring for nonblocking token/target and step-control uploads. The same Vulkan queue and barriers preserve ordering; no dedicated asynchronous compute/DMA claim. For asynchronous checkpoints, deep V2.2 attempts one host-visible coherent **cached** mapped staging allocation sized for all weights and AdamW state (about 653 MB for Sinclair, counts against Vulkan allocation budget). Read directly into that immutable buffer and let the writer finite-scan/write it while training resumes. If unavailable or allocation fails, fall back to the bounded CPU snapshot. Drain the writer before reusing the mapped buffer. This avoids an extra CPU copy where supported; GPU readback still synchronizes before training resumes. Metrics: direct_snapshots and small_uploads.

Experimental `dynamic_scale=1` requires V2.2 and mixed precision, not graph replay. CE gradient scaling starts at 128, unscales the norm and fused AdamW coefficient, retries the same batch/seed without updating weights or moments after a nonfinite norm/loss, halves scale to 1, and then falls back to FP32 if needed. After 128 successful mixed steps double scale up to 32768. Adaptive checkpoints use version 2 with a 16-byte trailer (magic, scale bits, consecutive successes, mixed-active flag); FP32/default checkpoint ABI remains version 1. V0.9.6 can restore V1 and V2; V2 training resume requires adaptive precision, inference can read either. Older runtimes cannot read V2. Separate precision evidence is required; do not enable in matched stock FP32 comparison. Automated test covers finite mixed training and trailer/resume; forced hardware overflow and long-horizon scale growth still need physical validation.

## Final stock-only acceptance procedure
1. Pull main and build Release; run all CTests. Save native logs and the exact commit. Use factory GPU clocks and factory power limit; do not score OC runs. Confirm sensor/adapter identity and monitor hotspot throughout; abort unsafe temperatures. No tool changes clocks, power or driver settings.
2. Run the previously tested V2.2 backward + async checkpoint control versus the full FP32 candidate (deep + graph + async) with the same Sinclair corpus, seed, schedule, batch 8, context 128, gradient accumulation and checkpoint interval. Start with 100 steps, then 1000 and 10000 if safe. Use the initial weights or the same seed. Keep mixed precision, RDNA4 and profiling off. Example:

```powershell
python tools/compare_v095.py --settings sinclair-settings.json --train train.u32 --val val.u32 --build build --steps 100 --v22-control initial --v22-experiment full --stock-attested --out evidence-v096-full100
```

3. For GEMM V4 tuning, repeat with `--v22-experiment tuned` (deep and async, graph off; candidate autotune on, control autotune off). Cold tuning is included in the timing; cache reuse can be tested separately. Do not combine graph replay and autotune in this candidate.
4. Acceptance: all tests pass, same model and corpus, no unexpected fallback, validation delta <= 0.05, checkpoints resume, no thermal instability. Primary target 10000 **end-to-end** tokens/s, not peak displayed rate; stretch 15000. On a 1000-step run add `--min-runtime-tps 10000` for an explicit performance gate; failure is reported, not hidden. The stock attestation is operator supplied and is not proof of telemetry. Compare 100-step, 1000-step and 10000-step records separately. No official new throughput until those logs exist.

Native options for the main stock smoke: fast_path=1, v22=1, deep_v22=1, graph_replay=1, async_checkpoint=1, mixed=0, dynamic_scale=0, autotune=0, profile_gpu=0, profile_kernels=0, recompute=0, rdna4=0, matrix=0. Keep other settings exactly as control. If graph incompatibility or a device-specific fault occurs, rerun with graph_replay=0 to isolate it; if direct cached staging is unavailable the runtime automatically falls back to bounded host snapshot.
