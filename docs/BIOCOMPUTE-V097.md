# BioCompute v0.9.7 — Apex Tech V3 hardware-test candidate

**Status: development candidate. No RX 5700 XT measurement of V3 exists yet.** Everything below
was verified on Mesa llvmpipe (software Vulkan on a 2-core CPU). That establishes correctness and
behaviour, not GPU throughput. The 10,000 / 12,000 / 16,000 / 20,000 tokens/s targets are
untested until the physical runs in the last section are done at stock clocks and power.

## Baseline audit (v0.9.6, commit 35a8d29)

- Reproduced on software Vulkan: 93 CTest cases, 91 passed, 2 skipped (`subgroup_32/64`; llvmpipe offers only subgroup 8). This matches the reported 93/93 count once skips are included.
- The operator-reported 8,399 tokens/s and the earlier 5,907 tokens/s stock results are not independently reproduced here (no GPU).
- Two findings drove V3:
  1. **GEMM inner loops were LDS-instruction bound.** Every V2/V2.2 FP32 GEMM read LDS as scalars: per K step, the 64x64 V2.2 kernel issues 4 scalar B reads plus 8 scalar A reads for 32 FMAs (0.375 LDS reads per FMA). GEMMs are about 97% of Sinclair's ~334 GFLOP per step (attention at T=128 is about 3%).
  2. **Graph replay and autotuning were mutually exclusive.** The fastest stock configuration (deep V2.2 + graph replay) therefore never used tuned kernels.

## What V3 adds

All V3 switches are opt-in. Defaults and every V2.2/V2.1/RDNA4 path are unchanged, and the
checkpoint format is unchanged (V1 for FP32).

| Option | Effect | Requires |
|---|---|---|
| `apex_v3=1` | Register-blocked V3 GEMM family for every aligned GEMM; V2 fallback for unaligned shapes | `deep_v22=1`, FP32, non-RDNA4 |
| `autotune=1` with `apex_v3=1` | Correctness-gated tuning over V2, V2.2 and all V3 kernels; now allowed **with** `graph_replay=1` (tunes on step 1, records graphs afterwards) | `cache_file` to persist winners |
| `whole_step=1` | Forward, backward, gradient norm, clip and AdamW recorded as one submission (one graph with `graph_replay=1`); one readback per step | `apex_v3=1`, accumulation 1, no recompute/dynamic scale/profiling |

### Apex V3 GEMM (`shaders/apex_v3_gemm.comp`)
- One templated shader, seven compiled configurations: 64x64, 128x64, 64x128, 128x128, 32x32, and split-K x4 for 64x64 and 128x64. Thread tiles 4x4 to 8x8.
- LDS holds A as `[BK][BM]` and B as `[BK][BN]` in `vec4`, so every inner-loop LDS access is one 16-byte read: the 128x128 kernel issues 4 `vec4` reads per 64 vec4-FMAs (0.0625 reads per FMA, 6x fewer LDS instructions than V2.2 64x64).
- The next K slice is prefetched from global memory into registers during compute.
- All loops are annotated `[[unroll]]`; the SPIR-V for 128x128 contains 256 straight-line vec4 FMAs per K slice and no dynamic register indexing (checked with `spirv-dis`).
- Same per-output FMA order over K as the V2 kernels, so non-split results are bit-identical to V2.2. Split-K sums slices in fixed order (deterministic, not bit-identical).
- Alignment contract: `n % 4 == 0` and the vec4-read leading dimension of each operand a multiple of 4. Misaligned calls are rejected, never computed.

### Whole-step graph (`shaders/apex_v3_optimizer.comp`)
- A device-local control block (binding 4) holds learning rate, decay, step and clip norm, uploaded each step; graphs no longer bake these as push constants.
- The clip kernel reproduces `apex_v2_ops` mode 13 exactly and additionally poisons the coefficient if any per-row loss is nonfinite. The AdamW kernel reproduces mode 23 exactly and leaves weights and moments untouched when the coefficient is not finite and positive. The host then raises the same `NumericError` as before, so a bad step can never corrupt optimizer state.
- Graph cache capacity raised from 4 to 8 (forward x2 parities, backward x2, whole step x2).

### Apex Adaptive — Catalyst integration (`tools/catalyst_adapter.py`)
- `sweep`: correctness-gated search over BM, BN, TM, TN (register blocking), BK (LDS size), split-K and required subgroup size (wave32/wave64 via `VK_EXT_subgroup_size_control`). Every candidate is compiled with glslc, validated against the scalar reference on each shape, and timed with GPU timestamps. Stage 1 runs all variants on four representative Sinclair shapes; the top finalists then run on all 15. Unsupported (device rejects pipeline or wave size) and invalid (wrong output) candidates are rejected. Winners persist in `winners.json` with device and shader SHA-256. With `--baseline`, previous winners are re-measured and kept when nothing beats them (rollback), and drops beyond `--regression` are flagged (`--fail-on-regression` makes that an error). A variant is only marked `promote` if it beats every built-in kernel by `--min-gain`; adopting it in the runtime is a reviewed source change.
- `plan`: writes a Catalyst application-benchmark config comparing the V2.2 full control with V3 on measured end-to-end tokens/s. The runtime now prints one `CATALYST_METRICS {...}` line, which Catalyst's metric protocol reads. Verified end to end with Catalyst's own `catalyst.py --app-benchmark` here.
- Catalyst stays optional: nothing in the runtime depends on it.

### Apex Profiler (`tools/apex_profile_report.py`)
- Converts a runtime log and/or V3 GEMM benchmark output into one JSON report: throughput, phase times, host submissions and wait time per step, graph records/replays, descriptor reuse, memory, transfer counters, per-kernel table with names and GEMM share (from `profile_kernels=1`), and per-shape best kernel vs V2 default.
- Values the runtime does not measure (PCIe bytes, GPU utilization) are written as `null` with a reason.

### Tools, Control Center, package
- `biocompute_apex_v3_gemm test|bench|variant`: kernel validation, Sinclair GEMM benchmark of every kernel family (15 shapes, each result checked against the scalar reference before its time is reported), and single-variant evaluation.
- `compare_v095.py --v3-experiment gemm|full|tuned`: matched V2.2 full control vs V3 candidate. The gate fails if V3 did not actually run (zero V3 GEMM calls, zero fused steps or no graphs).
- Control Center: new **Apex V3** tab (backend selection, whole-step toggle, tuning, stock FP32 preset, kernel validation, Sinclair GEMM benchmark table, diagnostic report export) and live end-to-end tokens/s, host submissions, fused steps and V3 calls on Overview.
- `tools/run_apex_v3_hardware_tests.ps1`: single entry point; see below.

## Not implemented in this candidate (and why)

- **Accelerated mixed precision on Navi 10.** V3 GEMMs are FP32. My understanding from LLVM's AMDGPU target definitions is that gfx1010 (Navi 10) lacks the FP16-input/FP32-accumulate dot instructions that gfx1011/1012 have. If so, packed FP16 FMA doubles arithmetic rate only with FP16 accumulation, and converting to FP32 accumulation removes the gain. A safe design (short FP16-accumulated chunks folded into FP32) needs hardware experiments and an instruction-level check with RGA before it can be trusted for training. The existing experimental `mixed`/`dynamic_scale` path is unchanged.
- **FlashAttention-style fused attention.** At T=128 attention is about 3% of step FLOPs; deferred behind GEMM.
- **Persistent kernels.** Vulkan gives no forward-progress guarantee between workgroups, so a persistent kernel waiting on global flags can hang an RDNA GPU. Whole-step graph replay is the safe alternative used here.
- **Independent DMA/compute overlap, new memory arenas, new streaming.** The V2.2 implementations (async checkpoint writer, staging ring, arena, activation aliasing) are retained unchanged.

## Verified here (software Vulkan only)

- **CTest: 95 cases, 93 passed, 2 skipped** (the same two subgroup cases). New: `v3_gemm_kernels`, `apex_v3_end_to_end`.
- **Kernel parity:** all 7 V3 configurations x 8 layout/bias combinations x 4 ragged shapes (up to K=520) against a double-precision CPU reference; worst error 3.1e-5.
- **End-to-end:** `apex_v3`, `+graph_replay`, `+whole_step`, `+whole_step+graph_replay+async_checkpoint` and `+autotune+graph_replay+whole_step` all produce checkpoints **bit-identical** to the V2.2 deep path on the test model (195,840 values). Resume from a whole-step periodic checkpoint reproduces the uninterrupted run. Tuning cache is written as `apex-v3-1:` and reused.
- **Full Sinclair architecture** (54,419,200 parameters, B8 T128 D640 10x10, V8000), 2 steps: V3 whole-step + graph wrote a 653,030,456-byte checkpoint **byte-identical** to the V2.2 full control (deep + graph + async). Host submissions for the run: 27 to 15.
- **Nonfinite handling:** huge initial weights stop the run with `Nonfinite loss` and no final checkpoint.
- **Vulkan validation layers** (`VK_LAYER_KHRONOS_validation`) on the V3 GEMM test, graph + whole-step, and tuning + whole-step runs: zero messages.
- **PyTorch parity** test now also runs V3 (GEMMs, whole-step GPU AdamW) on both reference shapes; it runs in GitHub CI. Locally, V3 evidence files differ from the default path by at most 3.9e-7 (PyTorch tolerance 2e-4).
- **Hardware-test script** run under PowerShell 7.4 against the build: 16 steps passed, including full CTest and three training experiments.
- **llvmpipe GEMM timing (CPU, not GPU):** summed over the 15 Sinclair GEMM shapes, best V3 kernel per shape is 1.31x faster than the V2 default (2.35x on the K=8000 head-gradient GEMM; slower on two shapes, where tuning keeps the V2/V2.2 kernel). llvmpipe has no real LDS, so this says nothing reliable about the 5700 XT.

## Physical test procedure (RX 5700 XT, factory clocks and power)

Build or download the package, then from its folder:

```powershell
# 1. Kernels, regression and the Sinclair GEMM benchmark (about 5-15 minutes)
powershell -ExecutionPolicy Bypass -File tools\run_apex_v3_hardware_tests.ps1

# 2. Matched training, 100 steps: V2.2 full control vs V3 whole-step, and V3 tuned
powershell -ExecutionPolicy Bypass -File tools\run_apex_v3_hardware_tests.ps1 -SkipRegression -SkipGemmBenchmark `
  -Train train.u32 -Val val.u32 -Settings sinclair-settings.json -Steps 100 -Experiments full,tuned -StockAttested

# 3. Only if 100 steps were safe and correct: 1,000 steps, then 10,000, each with an explicit gate
powershell -ExecutionPolicy Bypass -File tools\run_apex_v3_hardware_tests.ps1 -SkipRegression -SkipGemmBenchmark `
  -Train train.u32 -Val val.u32 -Settings sinclair-settings.json -Steps 1000 -Experiments full,tuned -StockAttested -MinTokensPerSecond 10000

# 4. Optional: device-specific kernel search (needs the Vulkan SDK's glslc)
python tools\catalyst_adapter.py sweep --build . --out sweep-1 --subgroups 0,32,64
```

Use the same `sinclair-settings.json` (batch 8, context 128, accumulation 1) as earlier runs. The
script writes `report.json` plus every log into a new evidence folder. Watch hotspot temperature
yourself and stop if it is unsafe; the script reads no sensors and changes no settings.

Acceptance for v0.9.7: all tests pass; candidate validation loss within 0.05 of control; zero
unexpected fallback (gate checks V3 calls, fused steps and graph records); checkpoint resume; no
thermal instability; end-to-end tokens/s from stock runs only.
