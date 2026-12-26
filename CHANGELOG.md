# Changelog

Development milestones. Physical-GPU status is stated explicitly for each entry.

## v0.9.7 — Apex Tech V3 (hardware-test candidate)

Physical RX 5700 XT validation: **not yet run.** Verified on software Vulkan only. See [docs/BIOCOMPUTE-V097.md](docs/BIOCOMPUTE-V097.md).

Added
- Apex V3 register-blocked FP32 GEMM family (`apex_v3_gemm.comp`): vec4 LDS reads, 4x4 to 8x8 thread tiles, register prefetch, seven configurations including split-K. Option `apex_v3=1`.
- Graph replay together with correctness-gated autotuning (V3 only): tune on the first step, then record graphs with the winners.
- Whole-step graph (`whole_step=1`): forward, backward, clipping and AdamW in one submission, with a GPU control block and in-kernel nonfinite guard.
- Engine: optional fifth descriptor binding for a control block; variant pipelines with a required subgroup size (wave32/wave64).
- `biocompute_apex_v3_gemm` (test, Sinclair benchmark, single-variant evaluation).
- Apex Adaptive: `tools/catalyst_adapter.py` (correctness-gated variant sweep with persistent winners, rollback and regression detection; Catalyst app-benchmark configs). Runtime prints a `CATALYST_METRICS` line.
- Apex Profiler: `tools/apex_profile_report.py` JSON report.
- `compare_v095.py --v3-experiment gemm|full|tuned`.
- Control Center Apex V3 tab and new live metrics.
- `tools/run_apex_v3_hardware_tests.ps1` single hardware-test entry point with JSON report; package includes tools, tests, shader source and `SOURCE_COMMIT.txt`.
- Tests: `v3_gemm_kernels`, `apex_v3_end_to_end`; PyTorch parity also covers V3.

Changed
- Graph cache capacity 4 to 8. Engine application version 0.9.7. CLI `VERSION` 0.9.7, `APEX` V3.

Unchanged
- Defaults, V2.2/V2.1/RDNA4 paths, checkpoint formats, experimental mixed precision.

## v0.9.6 — Apex Tech V2.2

Deep attention/gradient fusion, forward/backward graph replay, split-K/ping-pong tuning candidates, cached checkpoint streaming, adaptive precision, kernel diagnostics. Operator-reported stock 100-step: 92/92 tests, 5,907 end-to-end tokens/s. See [docs/BIOCOMPUTE-V096.md](docs/BIOCOMPUTE-V096.md).

Earlier versions: see the version history table in [README.md](README.md).
