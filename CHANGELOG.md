# Changelog

Development milestones. Physical-GPU status is stated explicitly for each entry.

## v0.9.7.1 — Apex Tech V3.1: RDNA acceleration (hardware-test candidate)

Physical RX 5700 XT validation: **not yet run.** Verified on software Vulkan and with AMD's offline gfx1010 compiler (RGA 2.12). See [docs/BIOCOMPUTE-V0971.md](docs/BIOCOMPUTE-V0971.md).

Added
- Apex Precision V2: packed-FP16 GEMM family (`apex_v31_gemm_f16.comp`) with FP32 accumulation (`v_fma_mix_f32`) or chunked FP16 accumulation (`v_pk_fma_f16`); `apex_v31=1 mixed=1`, `f16_accumulate=1`; dynamic loss scaling and FP32 fallback retained.
- Apex Matrix V1: cooperative-matrix GEMM with fragment reuse, wave32/wave64 probe, `matrix_auto=1` measured enable/disable; `biocompute_apex_v3_gemm matrix`.
- Apex Graph V3.1: barrier elision for independent GEMMs (`apex_v31=1`), verified with Vulkan synchronization validation.
- Apex Adaptive V2: FP16 and double-buffered variants, wave32/wave64, outlier rejection, persistent kernel database, export-profile; runtime `kernel_profile=` with device-identity binding and first-use validation.
- Apex Compiler V1 (`tools/apex_compiler.py`): IR, analysis, epilogue fusion, specialization, codegen, cached compilation, independent validation, fallback.
- Apex Guard V1: device-lost/OOM diagnostics, checkpoint integrity sidecars verified on resume, last-step reporting, Control Center thermal stop (only with operator limit and real telemetry).
- Apex Profiler V2: report kind and per-workload status, per-precision throughput with variability, selected kernels, VRAM peak (VK_EXT_memory_budget), source tree state, build info, Markdown summary.
- Full Sinclair benchmark runner (`tools/sinclair_benchmark.py`) with synthetic and real-corpus modes and correctness/recovery gates.
- Single entry point `tools/run_apex_v31_hardware_tests.ps1` producing an evidence ZIP; package bundles glslc, shader sources and BUILD_INFO.
- Control Center: four modes (Standard, Performance, Adaptive, Experimental), selected kernels, fallback status, benchmark history.
- Tests: `apex_v31_end_to_end`, `apex_compiler`; V3.1 kernel validation in `v3_gemm_kernels`.

Fixed
- Profiler marked GEMM-only reports as failed.
- CI packages reported "uncommitted changes" because untracked build outputs were counted.

Unchanged
- Defaults; V2.2, V3 and RDNA4 paths; checkpoint formats.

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
