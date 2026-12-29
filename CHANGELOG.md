# Changelog

Development milestones. Physical-GPU status is stated explicitly for each entry.

## DX11 v0.1 — "Project Fermi" unified backend and native DirectX 11 (hardware-test candidate)

Physical validation on the GTX 570 (or any GPU through Direct3D 11): **not yet run.** Verified
offline (HLSL kernels executed via glslang SPIR-V on lavapipe, CPU reference backend, MinGW
cross-compile, live loopback Trinity, all 819 standard tuning configurations executed) and in
CI (Direct3D 11 on WARP, labelled software; this found and fixed a GELU NaN overflow).
See [docs/DX11-FERMI-V01.md](docs/DX11-FERMI-V01.md).

Added
- Unified `ComputeBackend` interface (`src/backend/`): adapter and capability discovery,
  automatic/manual backend and explicit adapter selection, buffers, async readback, dispatch,
  synchronisation, GPU timing, memory statistics; CPU reference and portable Vulkan
  (run-time loader) implementations.
- Native Direct3D 11 backend: DXGI enumeration, FL 11_0, run-time `cs_5_0` compilation with
  bytecode cache, raw SRV/UAV buffers, dynamic constants, staging pool, timestamp/disjoint
  queries, hazard unbinding, TDR-safe dispatch chunking, device-removal recovery, refusal of
  WARP/Basic Render Driver without `--allow-software`.
- Fermi Kernel Engine V1 (`shaders/dx11/`): F0 reference, F1–F3 tiled, F4–F8 register-blocked
  template (vector loads, unrolling, double buffering, fused bias + ReLU/GELU), F9 per-shape
  selection from the tuning cache or validated built-ins; NaN-poisoned CPU-reference gate.
- Memory engine: budget ceiling (1024 MiB default), pooled reuse, tag tracking, eviction and
  failure recovery, peak reporting, host offload, budget-aware chunked GEMM.
- `biocompute_backend` CLI: list, validate, gemm, bench (quick/standard/fermi suites; JSON,
  CSV, Markdown), tune, candidate, space, compile, stress, memtest.
- `tools/catalyst_dx11.py` (process-isolated, correctness/stability/speed/reproducibility-gated
  search; shared kernel cache; Catalyst app-benchmark plans), `tools/trinity_bridge.py`
  (locally approved worker profiles, discovery, remote runs, cancel, retry, result sync,
  scheduled-task instructions), Control Center **Backends / DX11** page.
- `Test-DX11-Fermi.cmd` launcher and slim **BioCompute-DX11-Fermi-hardware-test-package**
  artifact; Windows CI runs the D3D11 path on WARP, compiles the standard search space with the
  HLSL compiler and smoke-tests the launcher; Linux CI runs the kernels on lavapipe and live
  Trinity tests.
- BioLLM operator interface (`src/backend/ops.hpp`); only GEMM + fused bias/activation is
  implemented, everything else is reported as planned.

Unchanged
- Apex Vulkan runtime, executables, shaders, checkpoints and existing tests
  (`BIOCOMPUTE_APEX_VULKAN`, default ON, wraps them without modification).

## v0.9.8 — Apex Tech V4.2.0 "Project Phoenix" (hardware-test candidate)

Physical validation on RX 5700 XT, RX 6700 XT and RX 6950 XT: **not yet run.** Verified on
software Vulkan (lavapipe) and with AMD's offline compiler (RGA 2.12, gfx1010/gfx1030/gfx1031).
See [docs/APEX42-PHOENIX.md](docs/APEX42-PHOENIX.md).

Added
- Phoenix architecture dispatcher (`src/phoenix_arch.hpp`): PCI-ID based N10/N21/N22/RDNA2/RDNA3/RDNA4/generic profiles, capability gates, policy overrides (`phoenix_arch=`), driver and PCI identity, logged requested/detected/active paths; shown per adapter by `biocompute_info`.
- `apex_v42=1|2|3` (FP32 / mixed / packed FP16), leaving `apex_v4` (V4.1) unchanged as the reference.
- GEMM V5 packed-FP16 family (`shaders/phoenix_gemm_f16.comp`): 23 built variants from a pruned 1,728-candidate space (tiles 32x32-128x256, 64/128/256 invocations, BK 16/32, folds 0/4/8/16/32/64, one experimental 128x256); fold outside the inner K loop.
- Correctness-gated startup selection per GEMM shape (quick/standard/exhaustive, time budgets, numerical rejection, persistent cache with automatic invalidation, revalidation, forced-kernel rollback).
- Graph V2: whole-step replay for mixed and packed FP16 with GPU-resident loss scaling, finite checks, skip-and-halve on overflow and in-graph mapped readback (one synchronous submission per step).
- Checkpoint Engine V3: bounded chunked double-buffered streaming without the 1 GiB limit, VRAM snapshot or blocking host stream, ordered writer thread, compatible FNV-1a sidecars, fsync + atomic publication, stale-partial recovery, retention, separate timers.
- `biocompute_phoenix_probe`: H2D/D2H/VRAM bandwidth and validated timing of every V5/V3 kernel on Sinclair shapes.
- `tools/phoenix_kernels.py` (search space, pruning, generated tables) and `tools/phoenix_rga.py` (offline VGPR/LDS/occupancy/instruction-mix analysis); results in `docs/evidence/phoenix-rga-20261228.*`.
- `Test-Apex42.cmd` / `tools/apex42.py`: `--quick`, `--model 54|147 --steps N`, `--dual`, `--tune`, `--full`, `--regression`, `--probe`; evidence ZIP with JSON, CSV and Markdown.
- MFU reporting with two documented FLOP conventions against nominal peaks.
- Tests: `apex_v42_end_to_end`, `phoenix_arch`, `phoenix_tools`, `apex42_runner`, `phoenix_probe`.

Changed
- Windows package workflow and packaging script include the V4.2 binaries, tools, tests and docs.

Unchanged
- V4.1 (`apex_v4`) behaviour and output (V4.2 FP32 and its checkpoints are bit-identical to V4.1 on software Vulkan), V2.2/V3/V3.1/RDNA4 paths, checkpoint and dataset formats.

Not implemented in this candidate
- Phoenix Attention, GEMM+bias+GELU / residual+LayerNorm / AdamW+packed-refresh fusions, CPU offload, adaptive recomputation, synchronized data-parallel training.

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
