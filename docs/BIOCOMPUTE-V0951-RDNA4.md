# BioCompute v0.9.5.1 — RX 9070 XT (RDNA 4) candidate

Based on the v0.9.5 RDNA 1 candidate. Physical RX 9070 XT evidence does not yet exist. Main and the v0.9.5 branch are preserved independently.

## Native runtime options
- `fast_path=1`, `rdna4=1`: explicit matching AMD RX 9070 XT adapter check, additional FP32 tuning candidates with device/driver/shader-specific validated cache, inherited fast path.
- `autotune=1`: optional FP32 discovery; do not combine with mixed.
- `mixed=1`, `matrix=1`, `matrix_wave=32` or 64: experimental FP16 input / FP32 accumulator cooperative matrices. Requires actual driver extension, exact 16x16x16 tuple, feature checks, subgroup control, shader compiler support and four-layout CPU reference startup self-test. Explicit request fails closed if unavailable; rerun with matrix off. Nonaligned operations use packed-input FP32 arithmetic. Nonfinite training guard retries in FP32. No FP8 or BF16 training claim.
- FP32 master weights, AdamW state, checkpoint layout, model dimensions and corpus remain unchanged. Matrix bias uses separate FP32 epilogue. The ordinary fast path remains opt-in and is the conservative first physical test.
- No automatic overclocking, telemetry installation, or assumed 9070 XT speed.

## Acceptance
Build using current Vulkan SDK; inspect adapter inventory and exact driver. First run normal FP32 and packed FP32 matched corpus comparisons. Test matrix separately, with both supported wave sizes, compare held-out loss, checkpoint recovery and end-to-end throughput. Matrix startup validation is not sufficient to establish full training parity. The 5700 XT remains a separate control. Do not enable experimental paths by default without reproducible physical evidence.

## Diagnostics and benchmark protocol
Inventory now reports UUIDs, negotiated API, subgroup control, LDS/storage limits, and advertised cooperative-matrix tuples without enabling them. Use `biocompute_info` and retain its raw output. The package includes the existing standalone FP16/BF16/FP8 matrix benchmark executables (compiler/driver feature dependent), not BF16 or FP8 training.

For a separate, explicitly unmatched-arithmetic experiment, set `fast_path`, `rdna4`, `mixed`, and `matrix` true in settings, select the actual adapter, and use `tools/compare_v095.py --matrix-experiment` with same-build control. This records matrix calls and fallback counts; the validation gate requires actual matrix execution and no nonfinite precision fallback. Test 100 then 1000 steps and both supported waves. The gate is not a claim of equivalent arithmetic or verified learning quality. Matrix unsupported or failed self-test stops before training; turn it off to use portable paths.
