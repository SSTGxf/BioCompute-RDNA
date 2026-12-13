# Physical RX 5700 XT evidence — December 13, 2026

Source: collaborator evidence packet supplied by Seth on December 13, 2026. Physical AMD Radeon RX 5700 XT (RDNA 1), Seth's PC, Release builds. The reported measurements and test counts below are not software Vulkan CI results. Raw logs and sensor traces have not been independently inspected.

## Physical regression tests

| BioCompute | Revision | Tests passed | Duration |
|---|---|---:|---:|
| v0.9.3 | v0.9.3 source milestone | 75/75 | 21.64 s |
| v0.9.3.1 | [61b198c](https://github.com/SSTGxf/BioCompute-RDNA/commit/61b198c) | 84/84 | 22.65 s |
| v0.9.4 / Apex Tech V2 | [7a19f4b](https://github.com/SSTGxf/BioCompute-RDNA/commit/7a19f4b) | 88/88 | 24.64 s |

v0.9.3 included Apex graph and endurance tests. v0.9.3.1 included resident LM and profiler import tests. v0.9.4 included dropout, invalid configuration and native resume tests. These suites do not demonstrate full-scale Sinclair training.

## Single-dispatch GEMM

1024 × 1024 × 1024, 20 repetitions, legacy tuning path.

| Version | FP32 GFLOP/s | Native FP16 GFLOP/s |
|---|---:|---:|
| v0.9.2 | 1,396.501 (variant 6) | 1,221.341 (variant 2) |
| v0.9.3 | 1,375.869 (variant 6) | ~1,162 (variant 2; 1.84746 ms) |

The best reported single-dispatch FP32 result remains v0.9.2. Batched results below belong to a separate timing category.

## Apex batched GEMM

1024 cube, batch 16. Both precision modes reportedly passed for v0.9.3 and v0.9.4. v0.9.3 used 20 repetitions; the v0.9.4 repetition count was not specified in the supplied packet.

| Version | FP32 selected GFLOP/s | FP32 config / ms | Native FP16 selected GFLOP/s | FP16 config / ms | FP16 same-run control speedup |
|---|---:|---|---:|---|---:|
| v0.9.3 | ~1,988 | -1 / 1.08019 | ~1,699 | 8 / 1.2638625 | 1.215× |
| v0.9.3.1 | Not captured | — | Not captured | — | — |
| v0.9.4 | 1,942.073 | -1 / 1.10576875 | 2,031.488 | 28 / 1.05709875 | 1.504× |

Configuration -1 denotes the retained control, not a new Apex shader. v0.9.3's best new FP32 candidate was config 16 (depth 32, 128-thread workgroup, swizzle 0) at 1,762.271 GFLOP/s; the batched control was faster. No new FP32 candidate has been shown to beat the control by the required selection margin.

The source reports speedup_vs_v092 as base / best within the current benchmark invocation, not as division by the historical single-dispatch v0.9.2 measurement. The 1.504× result is therefore a same-run control comparison.

The v0.9.4 native FP16 result is the first reported result above 2 TFLOP/s, about 19.6% higher than v0.9.3 batched FP16 and about 4.6% higher than the v0.9.4 batched FP32 control. Config 28 is a ping-pong candidate (depth 16, 128-thread workgroup, swizzle 0). Relative to nominal stock peak, v0.9.4 FP32 reaches approximately 19.9% and FP16 10.4%; these are nominal ratios, not measured utilization.

v0.9.3.1 benchmark collection stalled with no process running on the PC. Its test results stand; there are no captured GFLOP/s values for this release. Do not interpolate or substitute results.

Batching affects dispatch amortization and potentially clock behavior. Do not compare these numbers as isolated kernel gains against single-dispatch results. Clock variation is a possible explanation, not a measured fact.

## Limits and next gates

- Temperature, power, sustained clocks, utilization, VRAM usage and overclock status remain unknown for these runs.
- No new telemetry installation or physical endurance run is authorized by this evidence packet. Seth stopped the earlier telemetry installation; obtain his explicit go before any such run.
- BioCompute v0.9.4.1 retains Apex Tech V2, introduces Control Center V1 and Native Runtime API V1; RX 5700 XT is primary and RX 9070 XT development is frozen.
- Full native Sinclair training, comparable validation loss, and sustained hardware stability remain unproven. No T4 superiority claim is supported.
- Next authorized physical run must capture temperature, power, clocks and utilization alongside performance, subject to available sensors and explicit authorization. Missing measurements must be marked unavailable.
- v0.9.4.1 integration is the next physical gate, followed by v0.9.5 optimization and validation. Software CI and packaging evidence are tracked separately in the README.

