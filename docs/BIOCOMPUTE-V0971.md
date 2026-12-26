# BioCompute v0.9.7.1 — Apex Tech V3.1: RDNA acceleration (hardware-test candidate)

**Status: development candidate. Nothing in V3.1 has run on an RX 5700 XT yet.** Every
measurement below comes from Mesa llvmpipe (software Vulkan on a 2-core CPU) or from AMD's
offline shader compiler (Radeon GPU Analyzer 2.12, target gfx1010). Those establish correctness
and the exact GPU instructions the driver compiler produces; they do not establish GPU speed.
The 7 TFLOPS FP32, FP16 and 10,000-20,000 tokens/s targets are untested until the package below
is run on the card.

## Starting point (reported V3 hardware run, December 26, 2026)

As reported to me (the evidence files were not available here, so these are not independently
reproduced): 11/11 hardware-test steps passed, peak GEMM about 5.65 TFLOPS, best kernels on
average +34.25% over the V2 default and best V3 +7.97% over the best V2/V2.2 kernel, largest gain
+61.97%, native FP16 and a cooperative-matrix FP16 16x16x16 tuple reported, wave32 and wave64
exposed, 32 KB shared memory, full Sinclair throughput unverified, stock clocks not attested.
Profiler V2 computes the same three ratios (`fp32_best_vs_v2_default`,
`fp32_best_v3_vs_best_pre_v3`, max) from any GEMM benchmark log so the next run is directly
comparable.

## What the RX 5700 XT can actually do (instruction-level evidence)

Compiled with RGA 2.12 `-s vk-spv-offline -c gfx1010` (AMD's own Vulkan compiler):

| Source construct | gfx1010 (RX 5700 XT) | gfx1100 (RDNA 3, for contrast) |
|---|---|---|
| FP32 FMA (V3 GEMM) | `v_fmac_f32`, 1 FMA/lane/instr | same |
| f16vec2 FMA, FP16 accumulate | `v_pk_fma_f16`, **2 FMA**/lane/instr | same |
| FP16 inputs, FP32 accumulate | `v_fma_mix_f32`, 1 FMA/lane/instr | same |
| dot(f16vec2) into FP32 | `v_fma_mix_f32` (no `v_dot2` emitted) | — |
| Cooperative matrix 16x16x16 FP16 | **512 `v_fma_mix_f32`** (emulated, 187 VGPRs) | 4 `v_wmma_f32_16x16x16_f16` |

Consequences, built into V3.1:
- Only FP16 **accumulation** can roughly double arithmetic throughput on Navi 10. FP16 inputs
  with FP32 accumulation run at the FP32 rate and gain only from halved memory/LDS traffic.
- Cooperative matrices on Navi 10 are emulated at the FP32 rate with no data reuse beyond what
  the shader does itself; they are not expected to beat the conventional kernels. The runtime
  measures and disables them automatically (Apex Matrix V1 below). The Windows driver uses the
  same compiler family, but its behaviour is confirmed only by the hardware probe.

Register and LDS use (RGA, no spills anywhere):

| Kernel | VGPRs | LDS | Inner loop |
|---|---|---|---|
| V3 FP32 128x128 | 122 | 16 KB | 1,024 `v_fmac_f32` per 16 K, 64 `ds_read_b128` |
| V3.1 FP16 128x128, FP32 acc | 135 | 8 KB | 1,024 `v_fma_mix_f32` per 16 K |
| V3.1 FP16 128x128, FP16 acc | 154 | 8 KB | 128 `v_pk_fma_f16` per 4 K (loop unrolled x4), `ds_read2_b64` |
| V3 FP32 double-buffered LDS (any form) | 164-256 | 16-32 KB | one barrier per tile |

Double-buffered LDS (`DBUF`) roughly doubles register use for every variant tried (122 to
214+), which halves the waves that fit per SIMD; it is therefore a sweep knob for the Catalyst
hardware search, not a built-in kernel.

## Implemented

All V3.1 switches are opt-in; the V2.2 and V3 paths and their defaults are unchanged, and the
FP32 V1 and adaptive V2 checkpoint formats are unchanged.

| Option | Effect |
|---|---|
| `apex_v31=1` | FP32: the V3 kernel family plus **barrier elision** (Q/K projections and weight-gradient GEMMs skip their full barrier; the next barrier orders them). With `mixed=1`: the V3.1 FP16 kernels. |
| `f16_accumulate=1` | V3.1 FP16 kernels accumulate in packed FP16 (`v_pk_fma_f16`), folded into FP32 every 16 K steps. |
| `matrix_auto=1` | Measures cooperative-matrix FP16 against V3.1 FP16 on this model's shapes at startup; used only if correct and at least 3% faster. |
| `kernel_profile=path` | Offline-tuned Catalyst kernels for this exact device and driver; each validated once on first use. |

### Apex Precision V2 (`shaders/apex_v31_gemm_f16.comp`)
- Packed binary16 operands (the engine's existing pack kernel), FP32 output and bias, all four
  transpose layouts. A/B tiles are loaded as 4-half units; layouts whose vectors run along K are
  transposed in 4x4 half blocks in registers so LDS always holds K-major pairs.
- Six built-in kernels: 128x128, 128x64, 64x64, each with FP32 or chunked FP16 accumulation.
- Training uses them in the existing mixed path: FP32 master weights and AdamW moments, cached
  packed weights, dynamic loss scaling (`dynamic_scale=1`) with retry and halving, nonfinite
  detection, automatic FP32 fallback. Unaligned shapes keep the older FP16 kernels.
- Accuracy: FP32-accumulating kernels match an exact reference (inputs on a 1/64 grid) to FP32
  rounding; FP16-accumulating kernels stay at relative RMS error <= 6.6e-4 and below 33% of a
  K-scaled bound on all tested shapes and layouts.

### Apex Matrix V1 (`shaders/apex_v31_matrix.comp`, `biocompute_apex_v3_gemm matrix`, `matrix_auto=1`)
- Each subgroup computes a 32x32 block (2x2 fragments) and reuses every loaded fragment.
- Probes wave32 and wave64 separately, validates against an FP32-accumulated reference, times
  against the best V3 FP32 and V3.1 FP16 kernels per shape, and prints keep/disable verdicts.
  The runtime uses it only on a measured win; unsupported, incorrect or slower means disabled,
  and training continues.

### Apex Adaptive V2 (`tools/catalyst_adapter.py`)
- Sweeps FP32 (tile, register blocking, LDS depth, split-K, double-buffered LDS) and FP16 (tile,
  register blocking, LDS depth, FP32/FP16 accumulation) variants at default, wave32 and wave64.
- Correctness gate on every shape before timing; GPU timestamps after a warmup; outliers beyond
  3 scaled MAD rejected; relative MAD recorded; promotion only if a variant beats the best
  **built-in kernel of the same precision** (V2, V2.2, V3 or V3.1, so a faster V2.2 kernel is
  never displaced) by `--min-gain` with MAD <= `--max-mad`.
- Persistent kernel database (`kernel-db.json`) keyed by device/driver identity, shader hash,
  shape, layout flags, precision, subgroup size and workgroup configuration.
- Rollback: previous winners are re-measured and kept if nothing beats them; regressions beyond
  `--regression` are reported (`--fail-on-regression` makes them errors).
- `export-profile` writes the runtime kernel profile bound to the device identity. The runtime
  rejects a profile from another device/driver, validates each entry once before any graph is
  recorded, and falls back to its built-in choice on any mismatch. No tuning runs during normal
  training.

### Apex Compiler V1 (`tools/apex_compiler.py`)
- IR (tensors with shape/layout/dtype; gemm, bias, GELU, ReLU, residual add), shape inference and
  checking, vec4 alignment analysis, producer/consumer tracking with cycle detection, topological
  order.
- Fusion: a GEMM absorbs a chain of elementwise epilogues when every intermediate has one consumer
  and is not a graph output, with recorded reasons. For Sinclair training the pre-activation is
  needed by backward, so only bias fuses into the first MLP GEMM and bias+residual into the
  second; for inference bias+GELU also fuses.
- Specialization: FP32 or FP16 (either accumulation); tile from the Catalyst kernel database when
  it has a valid record for the exact shape/layout/precision, otherwise the runtime heuristic.
- Codegen into the V3/V3.1 templates (an epilogue hook that compiles to nothing when unused; the
  built-in SPIR-V is byte-identical with the hook present), glslc compilation, SPIR-V cache keyed
  by source and compiler identity, independent double-precision validation of every kernel, and
  fallback to the existing kernels when a kernel is unaligned, rejected or wrong.
- Not yet loaded by the training runtime; it produces validated kernels, timings and a plan.

### Apex Graph V3.1
- Barrier elision (above) with a scratch-hazard guard: kernels sharing a split-K scratch buffer
  are always fenced. Verified with Vulkan synchronization validation: a deliberately broken build
  (V projection unsynchronized) produced 70 `SYNC-HAZARD-READ-AFTER-WRITE` reports; the real
  build produces zero across eager, graph + whole-step, graph + tuning and FP16-accumulate runs.
- Graph replay with adaptive kernel selection: tuned and profile kernels are fixed on the first
  step, before graphs are recorded, so graphs never need invalidation within a run.
- The V3 whole-step graph is unchanged and remains the fallback.

### Apex Guard V1
- Actionable diagnostics for `VK_ERROR_DEVICE_LOST` (GPU hang/TDR) and out-of-memory, the
  allocation budget, and the last completed step (`fatal_error_after_step`).
- Checkpoint integrity: an FNV-1a 64 sidecar (`<checkpoint>.fnv1a64`) for every checkpoint,
  verified on resume; corruption stops the resume. Older checkpoints without a sidecar still load
  (reported as unverified). Checkpoint formats are unchanged.
- Existing protections retained: nonfinite loss/gradient guard before AdamW (in-kernel for
  whole-step), precision fallback, safe stop file.
- Thermal stop in Control Center: only with an operator-set hotspot limit **and** a matched
  LibreHardwareMonitor reading; it requests the normal safe stop. Without telemetry it says so.
  Nothing changes clocks, voltage, fans, power limits, drivers or firmware.

### Apex Memory and Stream
- Driver-reported VRAM usage (`VK_EXT_memory_budget`) sampled after setup, during the first steps
  and at the end; reported as `unavailable` when the extension is missing, never estimated.

### Apex Profiler V2 (`tools/apex_profile_report.py`)
- Explicit report kind and per-workload status, so a GEMM-only run is no longer marked failed.
- FP32, FP16 (FP32-accumulate and FP16-accumulate) and cooperative-matrix throughput reported
  separately, with timing source, median and relative MAD; the V3-run ratios above.
- Training: precision actually used, fallbacks, loss and validation loss, training-only and
  end-to-end tokens/s, seconds per step, host submissions, graph/whole-step/barrier counts,
  selected kernel per GEMM shape and its source (default, tuned, profile, matrix), VRAM peak.
- Source commit and clean/dirty tree from the package; build configuration from `BUILD_INFO.txt`.
  The CI package used to report "uncommitted" because untracked build outputs counted; tree
  state now uses tracked files only and the Windows workflow refuses a dirty package.
- JSON plus a Markdown summary.

### Full Sinclair benchmark (`tools/sinclair_benchmark.py`)
Seven arms on the 54,419,200-parameter model with identical initial weights, data, schedule and
validation: V2.2 deep (control), V3 GEMM, V3 full, V3.1 performance (tuning cost included), V3.1
adaptive (with a profile), V3.1 mixed (FP16 accumulation + dynamic scaling) and V3.1 cooperative
matrix (auto). Gates: every arm passes; FP32 arms bit-identical to the control; mixed arms within
0.05 validation loss without fallback; resume from the midpoint reproduces the uninterrupted run
for the control and V3.1 performance. Deterministic synthetic data (LCG, no dataset needed) is
labelled as throughput/agreement only. Runs above 100 steps require a passed 100-step summary.

### Control Center
New **Apex V3.1** tab with the four modes (Standard = V2.2 fallback; Performance; Adaptive;
Experimental), FP16-accumulation and cooperative-matrix toggles, kernel-profile selection,
Catalyst tuning and matrix probe buttons, live selected-kernel table, fallback status, thermal
stop status and local benchmark history. Overview adds FP16 calls, barriers elided, VRAM peak
and matrix status. Diagnostic export uses Profiler V2.

## Deferred, with reasons
- **Fused precision conversion** (FP32 activations read and converted inside the FP16 GEMM).
  Activations are re-read by every column tile, so in-kernel conversion re-reads 4-byte values
  many times instead of 2-byte values once after a separate pack; it needs hardware timing to
  decide, and the sweep infrastructure can test it next.
- **FP16 activation storage, new arenas, lifetime analysis, recomputation changes.** Sinclair at
  batch 8 allocates about 2 GB of 8 GB; memory is not the limiting resource on this card, and
  these change memory layout broadly. Deferred until a measured need.
- **Runtime use of compiler-generated fused kernels.** The training forward needs both the
  pre-activation and the activation; a dual-output epilogue needs another storage binding. The
  measured contribution of the separate GELU pass is small next to the GEMMs.
- **Dataset prefetching, GPU-resident corpus, checkpoint compression.** Per-step uploads are 8 KB
  (already asynchronous); float checkpoints compress poorly. No measured bottleneck.
- **Persistent kernels.** Vulkan gives no inter-workgroup forward-progress guarantee; they risk
  Windows TDR. Whole-step graph replay is used instead.

## Verified here (software Vulkan and offline compiler only)
- CTest: see CI; locally all suites pass, including the new `apex_v31_end_to_end` and `apex_compiler`.
- Kernel validation: 6 FP16 kernels x 8 layouts x 4 shapes; 96 exact checks for FP32
  accumulation; FP16-accumulate relative RMS <= 6.6e-4.
- Small model: V3.1 FP32 (eager, graph + whole-step) bit-identical to V2.2 deep; FP16 within
  3e-5 validation loss of FP32; profile accepted/rejected/foreign-device cases; corruption caught.
- Full Sinclair (54,419,200 parameters, 2 steps): V3.1 FP32 checkpoint byte-identical to the
  V2.2 control (122 barriers elided); FP16 with FP32 accumulation validation loss 9.10054 and
  FP16 accumulation 9.10070 against FP32 9.10068, no fallback.
- Vulkan validation and synchronization validation: zero messages and zero hazards.
- PowerShell entry point, packaging script, Control Center (headless) exercised end to end.

## Physical test (RX 5700 XT, factory settings)

```powershell
powershell -ExecutionPolicy Bypass -File tools\run_apex_v31_hardware_tests.ps1 -StockAttested
```

Return the `apex-v31-evidence-<time>.zip`. Optional: `-Train train.u32 -Val val.u32` (real
corpus), `-Tune` (Catalyst sweep, adds the Adaptive arm; long), and after a passed 100-step run,
`-SinclairSteps 1000 -RequirePassed <evidence>\sinclair_synthetic\summary.json`.
