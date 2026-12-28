# Apex Tech V4.2 — Project Phoenix (hardware-test candidate)

**Status: hardware-test candidate. No V4.2 code has run on a physical RX 5700 XT, RX 6700 XT or
RX 6950 XT yet.** Everything below is labelled by where it came from:

| Label | Meaning |
|---|---|
| **software Vulkan** | Mesa lavapipe (CPU) on Linux. Proves function and numerics, never GPU speed. |
| **offline compiler** | AMD Radeon GPU Analyzer 2.12 (`-s vk-spv-offline`) for gfx1010 / gfx1030 / gfx1031. Register, LDS and instruction analysis only. |
| **physical** | A run on the named Radeon card. None exists for V4.2 at the time of writing. |
| **collaborator-reported** | Figures supplied with the V4.2 scope (V4.1 baselines, Navi 21 GEMM findings). |

V4.1 is unchanged and remains selectable (`apex_v4=1|2|3`, `Test-Apex41.cmd`). V4.2 is
`apex_v42=1|2|3` (FP32 / mixed FP16 with FP32 sums / packed FP16 sums).

## Run it

On either Windows machine, from the packaged folder (prebuilt binaries, from the
*BioCompute Windows hardware-test package* GitHub Actions artifact) or from a source checkout
(builds first; needs Visual Studio 2022 C++ tools, CMake 3.24+, Vulkan SDK with glslc):

```bat
Test-Apex42.cmd --quick
Test-Apex42.cmd --model 54 --steps 100
Test-Apex42.cmd --model 147 --steps 100
Test-Apex42.cmd --tune standard
Test-Apex42.cmd --regression
Test-Apex42.cmd --full
```

Collaborator system (RX 6950 XT + RX 6700 XT) additionally:

```bat
Test-Apex42.cmd --dual --steps 100
Test-Apex42.cmd --model 147 --steps 100 --primary <6950 XT index>
```

`--primary/--secondary` take indices from `biocompute_info.exe`. Without them the runner picks
the adapter with the highest nominal FP32 peak as primary (hardware-aware allocation), so the
RX 6950 XT gets the primary workload. `--repeats N` changes the default of three repeats.
`--fp32-only` skips half precision. Each command prints the path of
`apex42-evidence-<time>.zip`; send that back.

## What changed

### 1. Phoenix architecture dispatcher (`src/phoenix_arch.hpp`)

One table turns Vulkan identity into an execution profile:

| Profile | Detection | gfx | Policies |
|---|---|---|---|
| `n10` | PCI 0x7310–0x731F (Navi 10) | gfx1010 | tile goal 40, packed FP16 prefers 64×64-class tiles, budget 7168 MiB |
| `n21` | PCI 0x73A0–0x73BF (Navi 21) | gfx1030 | tile goal 80 (72/60 for 6800 XT/6800), small packed tiles, budget 14336 MiB |
| `n22` | PCI 0x73C0–0x73DF (Navi 22) | gfx1031 | tile goal 40, small packed tiles, budget 11264 MiB |
| `rdna2` | Navi 23/24 | — | small packed tiles |
| `rdna3`, `rdna4` | Navi 3x / Navi 4x | — | existing paths; RDNA 4 keeps its V2.1 profile |
| `generic` | anything else | — | V3.1-equivalent heuristics, budget 85% of local heap |

* The device name is used only when the PCI ID is unknown (e.g. a translation layer).
* Capabilities (shaderFloat16, subgroup-size control, LDS size, workgroup limits, five storage
  bindings, VK_EXT_memory_budget, VK_EXT_pci_bus_info) gate features independently of the
  profile. `phoenix_arch=n10|n21|n22|rdna2|rdna3|rdna4|generic` overrides **policy only** and is
  logged (`phoenix_arch_requested/detected/active`, `phoenix_note=override_differs_from_detected`).
* Nominal datasheet figures (CUs, FP32/FP16 TFLOPS, GB/s, Infinity Cache size) are used only for
  MFU estimates and are printed as `nominal`.
* Driver identity (`VkPhysicalDeviceDriverProperties`) and PCI location are logged and enter the
  tuning cache key. Without FP16 support, V4.2 half modes fall back to FP32 **explicitly**
  (`precision_fallback=fp32 reason=capability_shaderFloat16`).
* V4.1's name check for the RX 6950 XT (`isNavi21XT`) is left in place for the V4.1 reference
  path only, so `apex_v4=…` behaves exactly as before.

### 2. Packed FP16 investigation and GEMM V5

**Finding (offline compiler).** RGA 2.12 on the V3.1 kernels for gfx1010
(`docs/evidence/phoenix-rga-20261228.md`, per K tile, lane-FMAs per VALU instruction; packed FMAs
count twice):

| Kernel | VGPRs | Waves/SIMD | Lane FMAs / VALU |
|---|---:|---:|---:|
| V3.1 128×128 FP32 accumulate (`v_fma_mix_f32`) | 135 | 4 | 0.94 |
| V3.1 128×128 FP16 accumulate (`v_pk_fma_f16`) | 154 | 4 | **≤ 0.99** (upper bound) |
| V3.1 64×64 FP16 accumulate | 67 | 12 | 1.12 |
| V5 128×128 FP16 accumulate, fold 16 | 151 | 4 | 1.37 |
| V5 64×64 / 128 invocations, fold 16 | 95 | 10 | 1.26 |
| V5 64×64 / 128 invocations, BK 32, fold 32 | 105 | 8 | **1.51** |

The V3.1 shader tests `(kk+1)%FLUSH` inside its K loop. The compiler unrolls that loop only four
times, so the FP16→FP32 fold became a predicated select (`v_cndmask_b32`, `v_perm_b32`) executed
every iteration: the 128×128 packed kernel issues about one VALU instruction of overhead per
`v_pk_fma_f16`, cancelling the 2× packed rate and leaving it no denser than FP32 accumulation, with
19 more VGPRs. V4.1's untuned FP16 choice on Navi 10 is exactly this kernel for every Sinclair 54M GEMM
with at least 40 output tiles of 128×128 — all of them except the 640×640 weight gradients, which
get the 128×64 packed kernel. The collaborator's Navi 21 data (128×128 packed ≈ 5.4 TFLOPS,
64×64 packed ≈ 13.8) shows the same tile is the slow one on RDNA 2.

So the Navi 10 packed regression (4,908 vs 13,020 tok/s) is consistent with a tile-selection
problem plus the predicated fold. Offline analysis alone does **not** explain the full 2.65× gap
(no spills, 154 VGPRs fits); clock, memory and driver behaviour need the hardware probe. Both the
cause and the fix are therefore measured on the card: `biocompute_phoenix_probe` times every
kernel on the Sinclair shapes and the trainer's selection measures candidates at startup.

`v_fma_mix_f32` is what GLSL FP16×FP16→FP32 becomes on RDNA 1 and 2; `v_dot2_f32_f16` (RDNA 2)
was not emitted by the compiler for any GLSL form tried, so mixed precision runs at the FP32 FMA
rate and gains only from halved memory/LDS traffic. Only packed FP16 accumulation can raise
arithmetic throughput.

**GEMM V5** (`shaders/phoenix_gemm_f16.comp`): same interface as V3.1, the fold is at compile-time
chunk boundaries (FOLD ≤ BK) or behind a workgroup-uniform scalar branch every FOLD/BK tiles
(FOLD > BK, which costs about 68 `v_mov` per tile — measured, kept as a candidate). Search space
(`tools/phoenix_kernels.py`): tiles 32×32 … 128×256 × thread tiles 4/8/16 × K tiles 8/16/32/64 ×
fold 0/4/8/16/32/64 = 1,728 candidates, pruned to 528 viable (workgroup 64/128/256, ≤ 112
accumulator VGPRs, ≤ 32 KiB LDS, ≤ 32 prefetch VGPRs, divisibility) with every rejection
reason recorded. 23 are built: FP32- and FP16-accumulating forms of each practical tile, the full
fold sweep on 64×64 (4, 8, 16, 32, 64), BK 32 variants and one opt-in experimental 128×256 tile
(206 VGPRs, no spills; only offered with `phoenix_select=3` or `phoenix_experimental=1`).

Fold accuracy on software Vulkan (K = 64, random inputs, relative RMS vs FP32 accumulation):
fold 4 3.9e-4, 8 5.0e-4, 16 6.6e-4, 32 9.0e-4, 64 1.2e-3. Lavapipe's FP16 arithmetic is not
guaranteed to round like the GPU; the probe repeats this on hardware.

### 3. Selection and tuning (Catalyst-style, bounded)

For every half-precision GEMM shape in `apex_v42=2|3`, before the first graph is recorded:

1. Profile default (packed FP16 on RDNA 1/2: `p5_64x64_t256_k16_f16`, the same code generation as
   the V3.1 64×64 kernel the collaborator measured; mixed: V4.1-equivalent tile heuristic).
2. Cached winner if the cache identity matches (`<cache_file>.phoenix`; key = vendor, device,
   driver version and properties, API, pipeline-cache UUID, Phoenix profile, SHA of all V5 SPIR-V,
   precision, selection mode). A mismatch invalidates the whole cache (`phoenix_cache=stale_invalidated`).
   Cached winners are revalidated on live inputs before use.
3. Otherwise candidates are measured: `phoenix_select=1` quick (default + three kernels ranked by
   RGA density), `2` standard (all non-experimental kernels of the precision), `3` exhaustive (plus
   experimental). Each candidate is one submission: a correctness run into a NaN-poisoned output,
   3/5/7 timed repetitions between GPU timestamps, and an in-command copy to mapped memory.
4. Rejection: nonfinite output, or relative RMS error vs the FP32-accumulating 64×64 reference
   above 5e-3 (packed) / 1e-5 (FP32 accumulation). A winner must beat the default by 3%.
5. Budgets: wall-time 60/300/1800 s by mode or `phoenix_select_budget_ms`; after that, remaining
   shapes use the validated default (`source=default_budget`).
6. Rollback: `phoenix_select=0` (validated defaults only), delete the cache, or force one kernel
   with `phoenix_kernel=<name>` (validated; precision mismatch is rejected).

Every choice is logged as `runtime_kernel=… source=measured|cache|default|forced|…` and counted
(`phoenix_measured`, `phoenix_rejected`, `phoenix_cache_hits`). `Test-Apex42.cmd --tune` validates
winners through full-model training against the profile default and checks cache reuse.

### 4. Graph V2 for mixed and packed FP16 (`shaders/phoenix_step.comp`)

After the selection step, each training step is one replay of a recorded command buffer:
forward, backward, unscaled gradient norms, GPU finite check, clip coefficient, loss-scale update
and AdamW. Loss scale, good-step counter, skip counters and status live in a GPU control block.

* Overflow or a nonfinite loss: AdamW copies weights instead of updating (moments untouched), the
  scale halves, `loss_scale_skip=` is logged. Clean steps grow the scale every 128 (configurable)
  steps up to 32768 (configurable). Skip-and-halve matches PyTorch GradScaler; the V3.1 host path
  retried the step instead, and still does on the non-graph path.
* Four consecutive skips at scale 1 → explicit FP32 fallback, graphs discarded.
* The graph copies per-row losses and the control block into a persistent mapped buffer, so the
  host reads results after the replay fence with no extra submission.
* Power-of-two unscaling uses `frexp/ldexp`, so the GPU path is bit-identical to the host path:
  resuming a packed run (host step after resume) reproduces the uninterrupted run exactly.

Measured on software Vulkan, tiny model, 100 steps including selection and validation:
**211 (FP32), 229 (mixed), 229 (packed)** synchronous submissions; steady state about one per
step. V4.1 reported 1,837 for both half modes on the RX 5700 XT.

### 5. Memory

* Default allocation budget per profile (or 85% of the local heap), `budget_mib` overrides.
* Driver budget and usage (VK_EXT_memory_budget) gate the checkpoint VRAM snapshot; refusals are
  logged with the reason.
* Existing pooling, activation aliasing and scratch reuse are unchanged.
* Not implemented in this candidate: new tensor-lifetime planner, CPU offloading, adaptive
  recomputation, fragmentation tracking beyond arena block statistics. RDNA 2 Infinity Cache is
  only used as a policy hint (smaller tiles); no residency is claimed.

### 6. Checkpoint Engine V3 (`src/phoenix_checkpoint.hpp`)

* Bounded streaming: two staging chunks (default 64 MiB, `checkpoint_chunk_mib`) in host memory,
  no 1 GiB limit. Small tensors share a chunk.
* **Device snapshot** (default when VRAM allows; `checkpoint_snapshot=auto|device|host`): one
  submission copies every weight and moment into snapshot buffers (≤ 256 MiB each); training
  continues while the snapshot streams out. **Host stream**: reads live tensors and blocks until
  published. Either way the snapshot is consistent (no torn parameters).
* Ordered writer thread overlaps disk writes with the next GPU readback; FNV-1a 64 and finite
  checks run incrementally on the same byte sequence, so files and `.fnv1a64` sidecars are
  identical to V1/V2 checkpoints (bit-identical to V4.1 output on software Vulkan).
* Publication: flush, `fsync`/`_commit`, atomic rename; sidecar written the same way.
  A stale `.partial` from an interrupted write is removed (`checkpoint_v3_stale_partial_removed=`).
  `checkpoint_keep=N` keeps the newest N periodic checkpoints.
* Software Vulkan, Sinclair 147M (1.76 GB of weights and moments, beyond V4.1's 1 GiB async
  limit, so V4.1 writes it synchronously): V3 streams it in 64 MiB chunks from a 16-buffer VRAM
  snapshot and both checkpoints and sidecars are bit-identical to V4.1's. In that 2-step run the
  periodic stream had no training steps to hide behind, so total blocking was 7.8 s vs 8.3 s for
  V4.1; the sequential FNV-1a digest (~0.6 GB/s on this CPU) dominates. With realistic intervals
  the periodic checkpoint blocks only for the VRAM snapshot copy; the final checkpoint stays
  blocking. Hardware numbers come from the evidence package.
* Timers: `checkpoint_v3_snapshot_s`, `_transfer_s`, `_serialize_s`, `_checksum_s`, `_blocking_s`.
  The final checkpoint is always written blocking. On PCIe Gen 2 x4 the device snapshot keeps the
  slow link off the training critical path; the probe reports the real host↔device bandwidth.

### 7. Kernel fusion

Already fused before V4.2 and retained: cross-entropy + gradient, causal softmax + dropout,
residual + dropout, QKV join/split, clip + AdamW. New in V4.2: gradient unscaling + norm partials,
finite check + clip + loss-scale update, and AdamW with skip semantics (Graph V2). **Not
implemented**: GEMM + bias + GELU epilogue in training (the backward needs the pre-activation,
which needs a second output binding), residual + LayerNorm, AdamW + packed-weight refresh.

### 8. Phoenix Attention

**Not implemented in this candidate.** The existing tiled causal attention (V2.1/V2.2) is used.
An online-softmax kernel with causal tile skipping, LDS tiles and a specialized backward, validated
against the reference path for context 128/256/512, is the next attention task.

### 9. Profiler and hardware probe

* Trainer: active, training-only and end-to-end throughput (unchanged definitions), MFU with two
  documented conventions — `6N` (matches V4.1's 42.96% figure) and `6N + 12·L·T·D` attention — each
  against the nominal peak of the active profile, synchronous submissions including and excluding
  selection, selection time, overflow skips, fallbacks, checkpoint V3 timers, VRAM peak.
* `biocompute_phoenix_probe`: host→device and device→host bandwidth (wall time including
  submission), device-local copy bandwidth (GPU timestamps, read+write bytes), and every V5 and V3
  FP32 kernel on the eight Sinclair GEMM shapes, validated before timing.
* Register allocation and occupancy come from `tools/phoenix_rga.py` (offline) only.
* Per-kernel timestamps (`profile_kernels=1`) remain unavailable inside graph replay.

### 10. Multi-GPU V2

The runner keeps V4.1's independent dual-GPU design: separate processes, devices, data,
budgets and checkpoints. Added: hardware-aware primary selection, solo vs paired interference
ratio for **both** devices, per-device throughput, the sum of independent throughputs (labelled as
such), PCI location and a bandwidth probe per adapter. Synchronized data-parallel training is
**not implemented**; nothing is reported as synchronized training or pooled memory.

## Hardware compatibility

| Card | Profile | Software Vulkan | Offline compiler | Physical V4.2 |
|---|---|---|---|---|
| RX 5700 XT (gfx1010) | n10 | functional tests pass | RGA 2.12: all 23 V5 + V3/V3.1 kernels compile, no spills | **pending** |
| RX 6700 XT (gfx1031) | n22 | functional tests pass | RGA 2.12: as above | **pending** |
| RX 6950 XT (gfx1030) | n21 | functional tests pass | RGA 2.12: as above | **pending** |
| RX 9070 XT | rdna4 | V2.1 path unchanged | — | pending (as before) |
| Other Vulkan 1.1 + FP16 | generic | lavapipe | — | — |

## Build

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Windows: `cmake -S . -B build42 -G "Visual Studio 17 2022" -A x64` then
`cmake --build build42 --config Release`. After editing `tools/phoenix_kernels.py`, run
`python tools/phoenix_kernels.py --write` to regenerate `shaders/phoenix_v5_variants.txt` and
`src/phoenix_v5_table.inc` (a test checks they are current). Offline analysis:
`python tools/phoenix_rga.py --rga <path to rga> --out rga.json --markdown rga.md`.

## Benchmark methodology

* Workload: Sinclair 54M (D 640, 10 heads, 10 layers) or 147M (D 1024, 16 heads, 11 layers),
  vocabulary 8,000, batch 8, context 128, deterministic synthetic corpus, dropout 0.1, LR 3e-4
  with warmup and cosine schedule, checkpoint every `steps/2` plus final.
* Active throughput: tokens over batch + forward + backward + loss + optimizer + fused-step time;
  training-only: tokens over the training loop wall time (includes periodic checkpoints and
  selection); end-to-end: tokens over everything including validation and the final checkpoint.
* Three repeats per configuration by default; the summary reports median and min–max.
* Half-precision runs are compared with the FP32 run of the same suite (loss deltas ≤ 0.05) and
  must finish without fallback.
* Stock clocks are the operator's responsibility; nothing in the package changes them.

## Options (V4.2)

| Option | Default | Meaning |
|---|---|---|
| `apex_v42` | 0 | 1 FP32 replay, 2 mixed, 3 packed (implies fast_path, v22, deep_v22, apex_v31, checkpoint_v3) |
| `phoenix_arch` | auto | policy override |
| `phoenix_select` | 1 | 0 validated default, 1 quick, 2 standard, 3 exhaustive |
| `phoenix_select_budget_ms` | by mode | selection wall-time budget |
| `phoenix_kernel` | — | force one V5 kernel (validated) |
| `phoenix_graph` | 1 | Graph V2 for half modes |
| `phoenix_experimental` | 0 | load experimental V5 kernels |
| `loss_scale_init` / `loss_scale_max` / `loss_scale_interval` | 128 / 32768 / 128 | dynamic scaling |
| `checkpoint_v3` | on with apex_v42 | Checkpoint Engine V3 (also usable with fast_path=1) |
| `checkpoint_snapshot` | auto | auto, device or host |
| `checkpoint_chunk_mib` | 64 | staging chunk size |
| `checkpoint_keep` | 0 | keep newest N periodic checkpoints (0 = all) |
| `cache_file` | — | prefix for pipeline cache, FP32 winners and `.phoenix` selections |

## Known limitations

* No physical validation of any V4.2 path. Performance targets (54M: 18k / 22k / 38k tok/s on
  N10 / N22 / N21; 147M: 7k / 8.5k / 15k) are untested engineering targets.
* The packed-FP16 diagnosis is offline-compiler plus collaborator evidence; the probe and the
  startup measurement settle it on hardware.
* Mixed precision cannot exceed the FP32 FMA rate on RDNA 1/2 with the GLSL toolchain used here.
* Graph V2 needs five storage-buffer bindings (all RDNA cards report them); otherwise half modes run
  without replay, logged as `phoenix_graph=unavailable`.
* Skipped overflow steps still advance the AdamW bias-correction step (checkpoint-compatible; differs
  slightly from PyTorch GradScaler).
* Validation forwards in half modes use the non-replayed path.
* Phoenix Attention, the fusions listed above, CPU offload, adaptive recomputation and synchronized
  data-parallel training are not implemented.
* The Windows package is compiled by GitHub Actions (MSVC); it has not been executed on Windows
  hardware by the developer.

## Release notes

See `CHANGELOG.md` (v0.9.8 / Apex Tech V4.2.0-phoenix).
