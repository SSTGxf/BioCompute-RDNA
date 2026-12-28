# RDNA2 physical validation — Apex Tech 4.1 alpha (2026-12-28)

Physical-GPU validation of the Apex 4.1 alpha (Navi 21 training presets,
commit ea9d756) on consumer RDNA2 hardware, plus the V3.1 kernel-selection
finding that motivated it. All runs: stock clocks, stock power, synthetic
deterministic corpus (throughput/agreement only), full 54,419,200-parameter
Sinclair architecture (B8, T128, D640, 10 layers, 10 heads, vocab 8000).

## Test hardware
| Adapter | GPU | Role |
|---|---|---|
| 0 | AMD Radeon RX 6950 XT (Navi 21, 16 GB) | primary |
| 1 | AMD Radeon RX 6700 XT (Navi 22, 12 GB) | secondary |

Driver-provided Vulkan runtime only; no clocks, voltage, fans or power
limits changed by any tool in this repository.

## Results summary (end-to-end tokens/s, 100 steps unless noted)
| Run | Mode | E2E tok/s | Train tok/s | Notes |
|---|---|---:|---:|---|
| v0.9.7.1 v22_deep control | fp32 | 14,547 | 19,494 | v3.1 branch baseline |
| v0.9.7.1 v3_full | fp32 | 15,855 | 20,831 | best V3.1 arm on v0.9.7.1 |
| v0.9.7.1 v31_mixed | fp16_acc16 | 7,740 | 9,007 | slow: default tile mis-selection (below) |
| Apex 4.1 control v22_deep | fp32 | 16,620 | 21,587 | same-build legacy control |
| Apex 4.1 v4 fp32 | fp32 | 18,063 | 21,940 | N21 profile, fused replay |
| Apex 4.1 v4 mixed32 | fp16_acc32 | 17,510 | 20,979 | 12,505 FP16 calls, no fallback |
| Apex 4.1 v4 packed16 | fp16_acc16 | 19,137 | 23,407 | 64x64 packed tile, dynamic loss scaling |
| Apex 4.1 dual fp32 pair | fp32 x2 | 18,669 + 13,322 | — | zero contention (ratio 1.034) |

### 1,000-step steady state and best-mode pair (pair-test-1000/)
| Run | Mode | E2E tok/s | Train tok/s |
|---|---|---:|---:|
| Solo RX 6950 XT | packed16 | 23,794 | 24,340 |
| Pair RX 6950 XT (concurrent) | packed16 | 24,193 | 24,751 |
| Pair RX 6700 XT (concurrent) | fp32 | 16,868 | 17,264 |
| **Combined pair** | — | **41,062** | — |

Reference points (upstream, older versions): RX 5700 XT ~977 tok/s
(v0.9.4.1 1,000-step) and 5,907 e2e tok/s (v0.9.6 100-step). The combined
RDNA2 pair above is ~7x the latter.

## Kernel-selection finding (why v0.9.7.1 V3.1 arms underperformed)
The V3.1 arms did NOT fall back to V2.2 GEMMs (precision_fallback=False on
every arm; logs show v31_* dispatches). With gpu_profile=generic on RDNA2,
the selection heuristic used source=default tiles: every GEMM ran
v31_f16_128x128, the slowest FP16 tile (5.4 TFLOP/s at 1024^3 versus
13.8 TFLOP/s for v31_f16_64x64). That single mis-selection explains
v31_mixed's 0.53x. Verified by counting kernel= lines in the arm logs
(sinclair-100-full run, v0.9.7.1 branch).

Apex 4.1's N21 preset fixes exactly this on the RX 6950 XT: packed16 logs
show 15x v31_f16_64x64 with zero V2.2 GEMM kernels in the training step,
matrix_calls=0, matrix_shape_fallbacks=0, loss_scale=128 with 0 retries,
validation loss within 3.4e-4 of the FP32 control.

## GEMM micro-benchmarks (same engine, stock clocks)
| Benchmark | RX 6950 XT | RX 6700 XT |
|---|---:|---:|
| Single-dispatch 1024^3 FP32 | 4,937.9 GFLOP/s | 2,804.4 GFLOP/s |
| Batched 1024^3 FP32 (auto-tuned) | 5,268.7 GFLOP/s | 2,815.2 GFLOP/s |
| Batched native FP16 (old path) | 4,495–6,112 GFLOP/s | 2,225.4 GFLOP/s |
| V3.1 packed FP16 1024^3 (best tile) | 13,783.6 GFLOP/s | — |

## Reproduction
Build (any machine with VS 2022 + CMake + Vulkan SDK or an equivalent
extracted toolchain):

    cmake -S . -B build41 -G "Visual Studio 17 2022" -A x64
    cmake --build build41 --config Release --target biocompute_info biocompute_apex_v2

Apex 4.1 dual qualification (100 steps):

    python tools/apex41.py --build build41 --dual --steps 100

Legacy control on the same build:

    python tools/sinclair_benchmark.py --build build41 --synthetic --steps 100 --arms v22_deep --device 0 --out control-41

1,000-step steady state + best-mode pair (driver in this branch):

    python pair_test.py

Note: apex41.py expects the executables at the build root or build/Release
with a matching extension; when MSVC places them under Release/ only, copy
them to the build root before running (upstream alpha path bug).

## Evidence layout (this directory)
| Folder | Contents |
|---|---|
| apex41-dual/ | 100-step Apex 4.1 dual qualification: summary.json, inventory.txt, per-mode options.txt + train.log (fp32, mixed32, packed16, secondary_solo, primary_pair, secondary_pair) |
| apex41-control-100/ | legacy v22_deep control on the same build: summary.json/md, logs, options |
| pair-test-1000/ | 1,000-step solo packed16 + concurrent pair logs and options |

All logs are verbatim engine output with local absolute paths stripped.
Checkpoints and corpora are not included (regenerable; see pair_test.py).

## Gates
Apex 4.1 runner: passed=True (no missing dispatches, no precision fallback,
no nonfinite metrics, no retries, loss deltas within 0.05 vs FP32).
sinclair_benchmark gates: all_arms_passed, fp32_bit_identical,
fp32_tuned_close, mixed_within_delta, recovery — all true on every run
reported above.
