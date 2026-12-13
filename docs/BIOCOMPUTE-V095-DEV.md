# BioCompute v0.9.5 development — Apex Tech V2.1 candidate

This development branch preserves the v0.9.4.1 main branch. It is not a released or hardware-validated v0.9.5. Enable the initial optimizations with `fast_path=1` in the native options file (or `Settings.fast_path=True` in Python). The default is the original execution path.

## First implementation
- Group forward/backward work into batches of at most three layers with existing memory barriers; retain separate submissions when autotuning or recomputing activations.
- Hierarchical gradient norm: up to 128 workgroups per tensor, compact disjoint partial offsets, then existing global norm and fail-closed host guard. No changes to AdamW state layout.
- Fuse deterministic dropout and residual addition in two forward sublayers. Retain the same dropout hash and seed.
- Report separate training wall time (including periodic checkpoints), complete elapsed time, processed tokens, end-to-end rate, and coarse CPU wall time per phase. Submission wall time includes GPU completion waits; it is not GPU-only profiling. Initialization excluded; failed precision retries can add unclassified time.
- Regression test compares weights/moments, held-out loss, submission counts, cross-path resume, recomputation and zero/nonzero dropout.

## Physical acceptance
Use the same RX 5700 XT, driver, corpus/tokenizer hashes, batch 8, context 128, seed, precision, checkpoint interval, schedule and 54,419,200-parameter Sinclair architecture. Run both paths (and the preserved v0.9.4.1 control) for at least 100 matched steps and 1,000 sustained steps, using fresh output paths. Record end-to-end rate, phase profile, validation loss, memory and exact settings. Do not claim speedups from software Vulkan or unmatched precision. Completed v0.9.4.1 control: 977.26 tokens/s derived from the operator-reported wall time; see evidence below. Target 2,000; stretch 3,000; neither is a measured result.

## Completed physical control — December 13, 2026

Operator-provided screenshot reports PASS for the 1,000-step real Sinclair v0.4 corpus run on RX 5700 XT, native BioCompute (no PyTorch). This is reported evidence, not an independently reproduced run.

| Metric | Reported result |
|---|---:|
| Parameters | 54,419,200 |
| Batch / context | 8 / 128 |
| Completed optimizer steps | 1,000 |
| Training tokens (assuming accumulation 1) | 1,024,000 |
| Initial training loss | 9.09841 |
| Final held-out validation loss | 6.24684 |
| Reported wall time (seconds) | 1,047.83 |
| Derived throughput | 977.26 tokens/s |
| Initial / final displayed rate | 1,044 / 977 tokens/s |
| Reported allocation | 2.036 GB |
| Final checkpoint (bytes) | 653,030,456 |

Checkpoint recovery was separately reported as passing (5 to 10 steps). The v0.9.4.1 runtime's timer labelled including validation actually precedes held-out validation and final checkpoint; if the supplied time came from that timer rather than an external clock, total end-to-end time is slightly higher. Raw logs, exact settings, corpus hashes and external wall timing remain to be archived. Initial training loss and final validation loss are different measures. No T4 or other GPU performance claims.

The initial v0.9.5 development commit d8259e7 passed [Vulkan software CI](https://github.com/SSTGxf/BioCompute-RDNA/actions/runs/49114787082) and [Windows UI packaging](https://github.com/SSTGxf/BioCompute-RDNA/actions/runs/49114787036). Physical fast-path performance is not yet measured.

## Remaining scope
GPU timestamp profiler; dependency-specific barriers; reusable command graph; fused AdamW; QKV and tiled attention; GEMM shape tuning and persistent validated winners; cached half weights/native FP16 with FP32 master weights and parity; checkpoint I/O; Windows UI/package verification; physical release gate. Keep main unchanged until the candidate is validated.

## Second implementation — v0.9.5 candidate
- Fused clipping and AdamW uses an extended push-constant range, keeping the CPU nonfinite guard and checkpoint ABI intact.
- Cache packed matrix weights across forward/backward and accumulation, invalidating on optimizer updates. FP32 master weights and accumulation remain.
- Tiled causal score and score-gradient GEMM, including partial tiles. Remaining attention value and softmax paths unchanged.
- 64x32 direct-transpose FP32 GEMM candidate joins correctness-gated runtime autotuning; not selected by default.
- Control Center fast-path toggle and candidate version metadata. Additional mixed and tuned parity tests.
- Still open: physical validation, native half arithmetic, persistent winner cache, full graph replay, remaining attention tiling, checkpoint I/O and GPU-specific timestamp profiling. No claim of completion or measured speedup until evidence.

## Third implementation — tuning and measurement
- A device/driver and shader-content keyed winner cache is saved alongside the pipeline cache. Each reused candidate is checked against the scalar FP32 implementation on first use; invalid winners are retuned. Cache is optional and only applies to fast-path FP32 autotuning.
- After the initial training update, known GEMM shapes can use grouped layer submissions even with autotune enabled. Unrecognized shapes fail closed rather than interrupting a grouped command buffer.
- Native option `profile_gpu=1` enables timestamped synchronous submissions when supported (disabled during autotuning); totals include transfer work and are not summed per-kernel measurements. Zero samples indicate unavailable or disabled profiling. Timing overhead means profiling runs are separate from performance acceptance.
- Additional cache-reuse and timestamp regression tests; Windows artifact named v0.9.5 candidate.

## Fourth implementation — transfer path
- One staging submission uploads both token and target batches.
- Checkpoint readback batches consecutive weights and moment tensors into the existing bounded staging buffer. File byte order, finite checks and atomic final rename are unchanged. This is synchronous bounded readback, not background or asynchronous disk I/O.
- Native half arithmetic, QKV fusion, full reusable graph, more attention tiling and fine-grained dependency barriers remain follow-on experimental work. Release status remains candidate until physical comparison and final CI.

## Matched physical comparison runner
Use the same settings JSON as the original run, including the original schedule horizon and checkpoint interval, and the exact encoded corpus. Run on the physical card after final CI. Example (PowerShell, from the candidate repository):

```powershell
python tools/compare_v095.py --settings sinclair-settings.json --train train.u32 --val val.u32 --build build --control-build ../BioCompute-v0941/build --steps 100 --out evidence-100
```

Omit `--control-build` to compare the two paths in the candidate build. Repeat for 1,000 steps with a different output directory. The runner records external process wall time, checkpoint/corpus hashes, actual validation loss, precision fallback and per-phase evidence. It does not overclock hardware or perform unattended tests. Validation tolerance defaults to 0.05 absolute loss and is configurable; review the loss trajectory and actual settings before accepting any claimed speedup.

## Fifth implementation — optional projection and precision experiments
- `fused_qkv=1` (requires fast path) combines three forward projections in one wider GEMM, stages the existing weights in original order, and splits outputs back into Q/K/V. Backward and checkpoint ABI unchanged. Copies may offset any GEMM gain; benchmark independently.
- `native_half=1` (requires mixed precision) uses capability-gated binary16 rounded products accumulated in FP32, keeping FP32 master weights and moments. Unsupported devices retain packed-input FP32 arithmetic and report `native_half_active=0`; nonfinite fallback disables mixed mode. This is experimental and not default. Accuracy and performance must be compared at matched precision; dynamic loss scaling is not implemented.
- Control Center exposes both options and GPU profiling. Default candidate remains conservative, with fast path opt-in and the two experiments off.

## Sixth implementation — tiled attention value and barrier refinements
- Tile P·V, dS·K, Pᵀ·dContext and dSᵀ·Q using shared memory. The existing causal mask and attention gradient definitions remain unchanged; softmax remains the existing stable implementation.
- Narrow selected compute barriers to compute/transfer dependencies; eliminate per-parameter barriers for disjoint gradient-norm partial writes and independent AdamW tensors. Preserve full barriers for staging transfers and command boundaries. GPU validation of the dependency model remains required.
- Full command graph replay, dynamic loss scaling, and background checkpoint I/O remain unimplemented. The candidate is not a production release.

## Candidate scope closure
- Persist descriptor bindings across fenced submissions, with a bounded 4096-set pool and reset at safe recording boundaries. Keep original per-recording allocation on legacy path. Report hits and allocations.
- Full graph replay (dynamic seeds and weight swaps), adaptive loss scaling with checkpoint state, and background checkpoint I/O are deferred research, not shipped features. This is a v0.9.5 release candidate pending final CI and physical RX 5700 XT acceptance. Keep the original baseline intact. The completed control and matched runner above define the acceptance procedure.
