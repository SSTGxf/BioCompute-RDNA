# BioCompute hardware research: Navi 10 / RX 5700 XT
Version 0.8.0 | Research notes, engineering decisions and reproducibility protocol

## 1. Evidence and boundaries
This is an engineering study of a first-generation RDNA graphics processor as a
general-purpose Vulkan accelerator. Published device peaks, calculated limits,
collaborator-reported observations, and untested hypotheses are distinguished.
No claim of beating a T4 or of production-scale AI training is made.

The collaborator reported 27/27 physical GPU tests passing on the prior
v0.6-era build (exact tested commit and raw logs not independently supplied),
13.56 seconds total, and native FP16 feature enabled. At 1024x1024x1024:
FP32 3.0694 ms, 699.643 GFLOP/s, max error 8.58e-5; native FP16 3.41714 ms,
628.445 GFLOP/s, max error 0 under the restricted exact-product input distribution.
Toy AdamW regression: 40 steps, MSE 0.147799 to 0.000751055, GPU interval
approximately 0.115 ms/step, errors below 3e-6. These are a useful baseline, not
a verified long-running training benchmark. Copy bandwidth was not yet reported.
Local heap reported as 8,573,157,376 bytes: heap size, not free VRAM.
No v0.7/v0.8 physical measurement is available at publication.

## 2. Reference specifications
AMD's RX 5700 XT launch and support specifications [1,2] report 40 CUs,
2,560 stream processors, 8 GB GDDR6, 1,605 MHz base, 1,755 MHz game,
up to 1,905 MHz boost, 9.75 TFLOP/s FP32, and 448 GB/s bandwidth.
The reference memory bus is 256 bits, 14 Gbit/s per pin. RDNA 1 is the
Navi generation (gfx1010 for Navi 10 [7]). Partner boards may differ.
Theoretical FP32 throughput assumes 2 floating-point operations per
fused multiply-add per lane per cycle. At clock f in GHz:
P32 = 2560 * 2 * f / 1000 TFLOP/s.
Packed half arithmetic can in suitable cases double the per-lane
operation rate; not every instruction or mixed-precision algorithm
achieves that rate. Theoretical FP16 peak is about 19.5 TFLOP/s.
No dedicated matrix/tensor core on this generation. Do not import
RDNA 3 WMMA, RDNA 2 cache assumptions or CDNA MFMA into gfx1010.

| Profile (illustrative except reference) | Clock GHz | FP32 TFLOP/s | Packed FP16 ceiling | VRAM GB/s |
|---|---:|---:|---:|---:|
| AMD reference boost | 1.905 | 9.754 | 19.507 | 448 |
| AMD reference game clock | 1.755 | 8.986 | 17.971 | 448 |
| Hypothetical OC | 2.1 | 10.752 | 21.504 | 486.4 at 15.2 Gbit/s |
| Hypothetical OC | 2.2 | 11.264 | 22.528 | 512 at 16 Gbit/s |

Bandwidth = effective pin rate * bus width / 8. Clocks in the OC rows
are user discussion targets, not measured sustained clocks, not
instructions to change voltage, and not guaranteed stable. Board cooling,
power limit, memory timing and chip quality affect achieved performance.
Do not automate voltage, firmware or clock changes.

## 3. Compute architecture and occupancy
AMD describes native 32-wide wave execution, and wave64 as another
possible shader mode [3,4]. A workgroup size of 64 is compatible with
either; it is not proof that a particular driver compiled to wave32.
Navi combines pairs of CUs in workgroup processors [5,6]. Scheduling,
vector registers (VGPRs), scalar registers, LDS, barriers, and active
waves jointly determine latency hiding. More waves alone do not ensure
better performance. A wide register tile can reduce global loads and
still lose by increasing register pressure or scratch spills.

v0.6: 8x8 invocations, 16x16 output tile, depth 16, 4 outputs/lane.
v0.7: keep 8x8 invocations and depth 16, compare 16x32 (8 outputs/lane)
and 32x32 (16 outputs/lane). Tiled data is shared; each lane accumulates
multiple outputs in private vec4 variables. Interleaved row/column
mapping and padded LDS row strides are intended to improve reuse and
reduce some bank-conflict patterns. They do not establish bank-conflict
freedom. Edge guards handle irregular shapes without skipping barriers.

| Tile MxN | Output values/lane | Explicit LDS bytes | Ideal tile input FLOP/B FP32* |
|---|---:|---:|---:|
| 16x16 baseline | 4 | 2176 | 4.00 |
| 16x32 | 8 | 3200 | 5.33 |
| 32x32 | 16 | 4288 | 8.00 |

*Ignoring output writes, inter-workgroup cache reuse and padding reads.
For depth Kt=16, arithmetic work 2*Mt*Nt*Kt, input bytes
4*Kt*(Mt+Nt). Actual external traffic may differ radically. The 32x32
tile has twice the baseline's input reuse, but does not promise 2x speed.

v0.8 adds paired binary16 word loads on even A/B row strides, avoiding
redundant unpacking in that source path. Odd strides retain scalar
loads because packed words can straddle rows. The compiler might
already optimize some duplicate loads; measure rather than assume.
No explicit hardware wave-size override; log the reported subgroup
size and use actual ISA/capture tools to verify per-shader wave mode.
No measured occupancy, VGPR count, instruction count, spill rate or LDS
conflict data is claimed yet.

## 4. Roofline analysis
Williams et al. [8] describe a throughput upper bound using operational
intensity I and sustainable bandwidth: min(Ppeak, bandwidth * I).
Using advertised ceilings (not sustainable measurements), stock
5700 XT FP32 crossover is 9,750/448 = 21.76 FLOP/byte, and the ideal
packed FP16 crossover is 43.53 FLOP/byte. Hypothetical 2.2 GHz/512 GB/s
profile FP32 crossover is 22 FLOP/byte.
NVIDIA T4 reference FP32 8.1 TFLOP/s, memory 320 GB/s nominal (NVIDIA
lists 320+), 65 TFLOP/s mixed Tensor precision, 16 GB GDDR6 [9].
The FP32 crossover is ~25.3 FLOP/byte; Tensor mixed ~203 FLOP/byte.
At low intensity the 5700 XT nominal bandwidth can be an advantage.
At high intensity the T4's tensor engine can dominate. A model exceeding
8 GB of VRAM cannot simply benefit from the AMD card's faster bandwidth;
offload and transfers matter.

For 1024-square FP32 GEMM, conventional operation count is
2*1024^3 = 2,147,483,648. Ideal compulsory A/B reads and C write
are 3*1024^2*4 bytes, I=170.67 FLOP/B. Actual tile reloads, caches,
LDS traffic, registers, instruction scheduling and workgroup occupancy
matter. A low measured GEMM rate cannot be blamed on global bandwidth
alone. The v0.6 reported FP32 result is ~7.18% of AMD's advertised
peak; FP16 result is ~3.22% of ideal packed arithmetic. These comparisons
do not isolate a bottleneck. With equivalent work the reported FP16
path is slower than FP32; conversion and arithmetic instruction mix are
candidate explanations, not confirmed causes.

Example low-intensity FP32 operations: addition of two vectors with one
output (1 FLOP / 12 compulsory bytes), elementwise activations, copies
and optimizer state movement. GEMM has reuse and higher compute
intensity. Batch-one decoding with weights fetched each step may be
bandwidth-limited; long sequence training is not the same workload.
A device-local buffer copy measures effective reads+writes / interval;
it does not necessarily measure DRAM pins due to caches, implementation
and copy scheduling. Use several buffer sizes beyond caches.

## 5. Precision and ISA
Vulkan shaderFloat16 controls arithmetic, not arbitrary 16-bit storage
interfaces [10]. BioCompute stores pairs of binary16 in uint words;
packed mode converts to FP32 and computes/accumulates FP32. Native
mode in v0.6-v0.8 multiplies in half then converts the product to FP32
before accumulation. This has different numerical semantics from
FP16 inputs multiplied and accumulated in FP32 with an exact/wider
product. Do not compare native vs tensor-core training as if equivalent.

Native half uses a deliberately restricted exact binary16 input grid
(multiples of 1/16 within [-1,1]); packed FP32 mode uses multiples
of 1/1024. The reference is FP64 sum then FP32 output. The native grid
avoids half-product rounding and is not a validation of arbitrary half
inputs, subnormals, NaNs, overflow, gradient underflow or dynamic loss
scaling. Tests check finite values, full output coverage (poisoned
before dispatch), tolerances and fused bias/ReLU. Packed/native mode
must be evaluated separately on matching input distributions if
comparing speed and quality. A reported zero max error is not a
general FP16 accuracy guarantee.

AMD documents packed half instructions in its architecture programming
documentation [11]. An f16vec4 in GLSL is not evidence of a particular
machine opcode. Inspect generated ISA for packed multiply/FMA, FP32
conversion, LDS loads and stores, register allocation and scratch.
Packed FMA with half accumulation would change semantics and should
be a separate experimental path, with error bounds and training checks.
Mixed-precision training needs FP32 master weights and optimizer state,
range tests, controlled casting and loss scaling. None is introduced
by these GEMM candidates.

## 6. Driver and profiling protocol
Use a supported Vulkan driver and SDK; record vendor/device ID, API,
driver version, shaderFloat16 feature, subgroup size, queue timestamp
width, heap size, and shared-memory limit from runtime output.
The capability path inherited from v0.6 checks Vulkan 1.1 with KHR
shader float16/int8 extension. It may conservatively skip on devices
that expose only the Vulkan 1.2 core path. Do not infer feature support
from marketing name alone. The shaders require no CUDA or ROCm.
Native support must not be confused with native packed throughput.

Radeon GPU Analyzer (RGA) [12,13]: select gfx1010 if the installed
version supports that target; use compatible archived versions if needed.
Compile identical SPIR-V and inspect generated ISA, VGPR/SGPR allocation,
LDS and scratch. Record RGA version, driver/compiler path and flags.
An offline compile is a prediction, not live timing. Preserve outputs
outside version control or in a dedicated benchmark artifact.

Radeon GPU Profiler (RGP) [14]: on compatible driver/tool versions
capture representative Vulkan dispatches, check wave occupancy, event
timing, barriers, queue bubbles and resource limiters. Compare repeated
runs at identical workload and clocks. Use supported monitoring tools
to record sustained GPU/memory clock, junction and edge temperature,
board power (where available), fan and throttling, sampling interval.
The v0.8 runner accepts those observations as notes; it does not
sample sensors or hardware counters automatically.

Vulkan timestamp queries [15]: convert ticks with timestampPeriod,
mask timestampValidBits on wrap, use completed query results; when
unavailable report host submit/wait timing separately. Device timer
covers the recorded dispatch scope, not CPU-side command recording,
initial allocation, data upload, CPU reference or readback. Do not
mix GPU and wall times in a speedup. A kernel timed with debug
readback between iterations is not a sustained training benchmark.

## 7. Reproducible experiment
1. Record repository commit, binary/shader SHA256 and driver/device
   properties. Use release builds. Keep previous build as control.
2. Run CTest on the physical GPU, ensure native tests do not skip
   on a previously native-capable RX 5700 XT. Confirm selected GPU
   index matches the actual card. CI software Vulkan is not hardware evidence.
3. Test baseline/tile16/tile32 on identical shapes and seed. v0.8
   rotates candidate order after each round, two warmups, measured
   median and p10/p90, CPU reference for every output per repetition.
   Auto selects fastest observed median, preferring baseline within
   3%. This is descriptive tuning on the same sample, not a confidence
   test or a persistent runtime dispatch policy. Re-run winners on
   independent sessions before integration; keep baseline fallback.
4. Shapes: square 256/512/1024; transformer-like 32x768x768,
   128x768x768, 512x1024x128; odd 257x513x127. Maximum dimension 1024
   because of full CPU reference cost. Very large model shapes and
   occupancy at production scale remain untested.
5. Run 1/4/16/64/128 MiB copy sweep, where allocation limits allow.
   Effective read+write GB/s = 2*bytes/(seconds*1e9). Verify bitwise
   identical output on every repetition. No claim of sustained DRAM
   bandwidth solely from this benchmark.
6. Repeat stock sessions, then separately validated OC sessions if
   desired. Record actual conditions, no automatic OC. Avoid concurrent
   graphics load and allow temperatures to stabilize. Report failures,
   not just best run. Compare times on same timing source and precision.
7. On T4 repeat same Vulkan workload if compatible. Also compare
   optimized CUDA/cuBLAS/PyTorch under equivalent numerical objectives.
   Record model size, batch, sequence length, precision, optimizer,
   steps, data, loss, peak memory, wall time and energy if possible.
   Report kernel and end-to-end results separately; no artificial
   disabling of tensor cores for the real-world comparison.
8. Only integrate a candidate after parity and reproducible hardware
   gains. The v0.6 PyTorch bridge and training executable retain the
   old default dispatch. Transfer costs, activation residency,
   full-model backward parity and checkpoint support are open work.

## 8. Open research hypotheses / experiments
- Evaluate wave32 vs wave64 only when supported and verifiable; tune
  group size 32/64/128 rather than assume 64 is optimal.
- Compare coalescing and LDS layouts, including swizzles and K depth
  8/16/32. Use ISA/counters to identify bank conflicts and occupancy.
- Explore explicitly vectorized FP32 loads with validated alignment and
  fallback; current FP32 storage remains scalar uint access.
- Investigate double buffering / pipelining and unrolling after
  measuring register pressure. Benchmark separate interior/edge variants.
- Try larger GEMMs with sampled or independent BLAS reference as a
  distinct benchmark tier; preserve full-reference correctness tests.
- Investigate fused epilogues and optimizer kernels to cut memory
  traffic, persistent tensors and fewer queue submissions. Test
  end-to-end rather than extrapolate GEMM speedup.
- Build robust binary16 input/product rounding tests, underflow and
  overflow handling, loss scaling and FP32 master state before
  mixed-precision training. Investigate packed arithmetic without
  changing the declared numerical contract.
- Measure PCIe upload/download, device memory budget, fragmentation
  and allocator overhead. Host-visible staging is not GPU-local DRAM.
- Avoid extrapolating a 1024-square benchmark or toy convergence test
  into LLM token throughput. Compare sustained training at equal loss.

## References (public research sources; accessed December 2026)
[1] AMD RX 5700 XT official specifications:
https://www.amd.com/en/support/downloads/drivers.html/graphics/radeon-rx/radeon-rx-5000-series/amd-radeon-rx-5700-xt.html
[2] AMD launch specification table (2019):
https://ir.amd.com/news-events/press-releases/detail/899/amd-unleashes-ultimate-pc-gaming-platform-with-worldwide-availability-of-amd-radeon-rx-5700-series-graphics-cards-and-amd-ryzen-3000-series-desktop-processors
[3] AMD GPUOpen RDNA performance guide (includes later generations; only applicable concepts used):
https://gpuopen.com/learn/rdna-performance-guide/
[4] AMD GPUOpen occupancy explained:
https://gpuopen.com/learn/occupancy-explained/
[5] AMD RDNA architecture portal / whitepaper:
https://gpuopen.com/rdna/
[6] AMD HIP hardware implementation overview (cross-generation):
https://rocm.docs.amd.com/projects/HIP/en/latest/understand/hardware_implementation.html
[7] AMD RGA Navi gfx1010 target example:
https://gpuopen.com/learn/radeon-gpu-analyzer-2-2-direct3d12-compute/
[8] Williams, Waterman, Patterson, Roofline model:
https://escholarship.org/uc/item/5tz795vq
[9] NVIDIA T4 official specifications:
https://www.nvidia.com/en-eu/data-center/tesla-t4/
[10] Khronos Vulkan shader features:
https://docs.vulkan.org/guide/latest/extensions/shader_features.html
[11] AMD GPU architecture programming documentation (RDNA 1 ISA):
https://gpuopen.com/amd-gpu-architecture-programming-documentation/
[12] Radeon GPU Analyzer:
https://gpuopen.com/rga/
[13] RGA manuals:
https://gpuopen.com/manuals/rga_manual/
[14] Radeon GPU Profiler:
https://gpuopen.com/rgp/
[15] Khronos Vulkan query specification:
https://docs.vulkan.org/spec/latest/chapters/queries.html


## 9. v0.9 — bandwidth diagnosis and sustained dispatch

Physical v0.8 results relayed by the collaborator (20 repeats, 1024 cube,
reported GPU timer, raw logs not independently inspected):

| Measurement | Baseline candidate | Selected v0.8 candidate |
|---|---:|---:|
| FP32 GFLOP/s | 601.489 | 866.900 |
| Native half GFLOP/s | 621.249 | 1166.350 |

Compared with the prior v0.6 session, these represent +23.9% FP32 and
+85.6% native half. The more comparable same-session gains are 1.441x
and 1.877x. The prior exact-product input limitations still apply.
Physical v0.8 tests reportedly passed 43/43 in 16.44 seconds.
The 64 MiB transfer copy reportedly achieved 35.518 GB/s effective
read+write, median 3.77884 ms, min 1.57576 ms. The minimum implies
about 85.18 GB/s: substantial run-to-run variation. Neither result
identifies a DRAM bandwidth bottleneck for GEMM. No actual clocks,
power readings, profiler counters or selected variant ID were supplied.

### Three-way bandwidth diagnosis

biocompute_stream compares vkCmdCopyBuffer against scalar uint and
128-bit uvec4 compute copies. The two compute shaders have 128
invocations per workgroup and grid-stride loops. Vector mode requires
16-byte elements, naturally aligned at zero descriptor offset; MiB
sizes meet this condition. Actual vector ISA must be checked with RGA;
source vector type alone does not guarantee a 128-bit machine load.
The sweep varies 256/1024/4096 requested groups and reports actual
dispatch groups (clamped to element count and device limits). Transfer
mode has no workgroup parameter.

Buffers are separate device-local allocations; report actual memory
type, heap and flags. Vulkan distinguishes host visibility from
device locality [16]; host visibility is not proof of system-memory
placement. A software Vulkan implementation can expose unified memory.
No inference about PCIe versus GDDR from flags alone.

A standalone poisoned-destination copy is checked bitwise first.
Then ping-pong copies run in one submission with explicit read/write
dependencies between passes. Both buffers are validated after each
timed batch. Timing includes between-pass dependencies but excludes
allocation, upload, poison fill, readback and CPU validation. Multi-pass
checks do not independently validate every intermediate copy.
Report one-pass versus eight-pass intervals and effective read+write
bytes; higher throughput on a longer batch suggests short-burst
overhead or clock/cache effects, not a confirmed cause. A faster
compute path than transfer path suggests path-specific limitations.
A size-dependent falloff may indicate cache effects. Use RGP and
clock traces to discriminate explanations. Retain 128 MiB per-buffer
cap and obey maxStorageBufferRange; no 256 MiB claim.

### GEMM candidates and subgroup controls

Add 64x32 output tile with K depth 16, 64 invocations, 32 output
accumulators per invocation and 6464 bytes explicit shared storage.
Ideal FP32 tile input intensity excluding output and cross-tile reuse:
2*64*32/(4*(64+32)) = 10.67 FLOP/B. Compare against 16x16,
16x32 and 32x32. Larger tile may spill or reduce wave occupancy.
The shader's FP16 contract remains unchanged. No automatic
promotion to the training or linear ABI default.

Optional requested subgroup 32/64 uses VK_EXT_subgroup_size_control
only if the extension, feature, compute stage and requested limits
are exposed; unsupported requests explicitly skip (77). This is an
extension-path implementation under Vulkan 1.1, not exhaustive
Vulkan 1.3 core feature negotiation. No required full subgroup flag
is requested. Default driver-selected mode stays available. This
controls requested GEMM pipeline subgroup width; it does not set
the GPU clock or independently measure occupancy. AMD describes
register/LDS resource limits and compiler wave selection [17,18].
Use RGA for ISA and RGP for live wave occupancy and stalls [19].
The software path may skip both wave widths; it is not a Navi result.

The tuner optionally records up to 16 dispatches per timing sample,
with compute write dependencies and device-resident inputs. Every
candidate must first pass a standalone reference check; the final
result of each timed batch is also validated. Per-dispatch timings
are batch interval divided by dispatch count, so they include
amortized barrier costs. Compare equal timing scopes and batch sizes.
Not an end-to-end training throughput test.

### Next physical gates

1. Run full CTest on the same RX 5700 XT and compare to the v0.8 build.
2. Run 64 MiB transfer/scalar/vector, one and eight passes, same
   sustained clock conditions. Compare against the original single-copy
   executable with identical bytes. Repeat at 16 and 128 MiB.
3. Run GEMM default/32/64 (if supported), batch 1 and 8, same inputs,
   then compare independent sessions. Record min/median/p90 and failures.
4. Capture actual sustained GPU and memory clocks, junction temperature,
   board power and RGP/RGA version and counters. The harness records
   operator notes and raw results but does not automate sensor or ISA
   collection. No automatic clock changes.
5. Do not adopt tuned kernels in production training until physical
   parity and speed are demonstrated on representative training shapes.

[16] Khronos Vulkan memory allocation:
https://docs.vulkan.org/spec/latest/chapters/memory.html
[17] AMD RDNA performance guide:
https://gpuopen.com/learn/rdna-performance-guide/
[18] AMD occupancy explained:
https://gpuopen.com/learn/occupancy-explained/
[19] AMD Radeon GPU Profiler:
https://gpuopen.com/rgp/
[20] Khronos subgroup size control:
https://docs.vulkan.org/refpages/latest/refpages/source/VK_EXT_subgroup_size_control.html
