# BioCompute v0.9.5 development — Apex Tech V2.1 candidate

This development branch preserves the v0.9.4.1 main branch. It is not a released or hardware-validated v0.9.5. Enable the initial optimizations with `fast_path=1` in the native options file (or `Settings.fast_path=True` in Python). The default is the original execution path.

## First implementation
- Group forward/backward work into batches of at most three layers with existing memory barriers; retain separate submissions when autotuning or recomputing activations.
- Hierarchical gradient norm: up to 128 workgroups per tensor, compact disjoint partial offsets, then existing global norm and fail-closed host guard. No changes to AdamW state layout.
- Fuse deterministic dropout and residual addition in two forward sublayers. Retain the same dropout hash and seed.
- Report separate training wall time (including periodic checkpoints), complete elapsed time, processed tokens, end-to-end rate, and coarse CPU wall time per phase. Submission wall time includes GPU completion waits; it is not GPU-only profiling. Initialization excluded; failed precision retries can add unclassified time.
- Regression test compares weights/moments, held-out loss, submission counts, cross-path resume, recomputation and zero/nonzero dropout.

## Physical acceptance
Use the same RX 5700 XT, driver, corpus/tokenizer hashes, batch 8, context 128, seed, precision, checkpoint interval, schedule and 54,419,200-parameter Sinclair architecture. Run both paths (and the preserved v0.9.4.1 control) for at least 100 matched steps and 1,000 sustained steps, using fresh output paths. Record end-to-end rate, phase profile, validation loss, memory and exact settings. Do not claim speedups from software Vulkan or unmatched precision. Initial observed control about 976 tokens/s, pending completed-run evidence. Target 2,000; stretch 3,000; neither is a measured result.

## Remaining scope
GPU timestamp profiler; dependency-specific barriers; reusable command graph; fused AdamW; QKV and tiled attention; GEMM shape tuning and persistent validated winners; cached half weights/native FP16 with FP32 master weights and parity; checkpoint I/O; Windows UI/package verification; physical release gate. Keep main unchanged until the candidate is validated.
