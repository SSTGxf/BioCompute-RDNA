# BioCompute v0.9.2: RDNA 1 and RDNA 4 architecture tuning

## Hardware targets
The RX 5700 XT (Navi 10, gfx1010) remains the existing physical reference.
The RX 9070 XT (Navi 48, gfx1201, RDNA 4) is a new compatibility target,
not a physically verified device. No RX 9070 XT performance results exist yet.

| Reference hardware | RX 5700 XT | RX 9070 XT |
|---|---:|---:|
| Architecture | RDNA 1 | RDNA 4 |
| Compute units | 40 | 64 |
| Stream processors | 2560 | 4096 |
| VRAM | 8 GB GDDR6 | 16 GB GDDR6 |
| Nominal bandwidth | 448 GB/s | 640 GB/s |
| Advertised FP32 peak | 9.75 TFLOP/s | 48.7 TFLOP/s |
| Reference board power | 225 W | 304 W |
| Dedicated AI accelerators | None | 128 |

AMD published specifications [1–3]. RDNA 4 FP32 peak incorporates its
dual-issue arithmetic capability; actual instruction mix, dependencies,
register pressure and clocks determine utilization. Matrix acceleration
has a different arithmetic contract and must be benchmarked separately.
Neither the theoretical FP32 ratio (~5x) nor the bandwidth ratio (~1.43x)
predicts an observed speedup. Partner board limits and driver vary.

## Runtime compatibility
Negotiate loader API up to Vulkan 1.3 and use the lesser of instance and
physical device API for core-feature decisions. Native shaderFloat16
uses the core path at 1.2+, extension path otherwise. Subgroup size
control uses core 1.3+ or EXT path, with capability checks. Shader
SPIR-V target remains Vulkan 1.1 for existing driver compatibility.
The RX 5700 XT and RX 9070 XT names are reporting labels only; features
and limits determine eligibility. Unknown devices retain generic path.
Log device/driver UUIDs, PCI vendor/device IDs, API and queue family,
reported subgroup width, storage and LDS limits, driver version.

When Vulkan headers include VK_KHR_cooperative_matrix, enumerate the
driver's advertised feature and matrix tuples (component types,
dimensions, scope). Do not enable that extension or dispatch matrix
instructions in this release. Missing headers or driver support are
explicitly reported. RDNA 4 has AI accelerators, but their use requires
a distinct cooperative-matrix kernel and numerical proof [4–6].
Do not force RDNA 3/4 cooperative matrix operations on RDNA 1.
Keep ordinary FP32/packed/native fallback. Recent community reports
of driver-specific cooperative matrix issues [7] are another reason
to require a driver-specific correctness gate before promotion.

## Candidate inventory
IDs 0–3 are preserved; IDs 4–6 are additive.
| ID | CLI name | Output tile | K depth | Notes |
|---|---|---|---|---|
| 0 | baseline | 16x16 | 16 | control |
| 1 | tile16 | 16x32 | 16 | v0.8 |
| 2 | tile32 | 32x32 | 16 | v0.9 physical winner |
| 3 | tile64 | 64x32 | 16 | v0.9 slower on prior hardware test |
| 4 | depth8 | 32x32 | 8 | 2208 bytes LDS |
| 5 | depth32 | 32x32 | 32 | 8448 bytes LDS |
| 6 | vector16 | 32x32 | 16 | aligned 128-bit FP32 source loads |

All use 64 workgroup invocations. Variant 6 requires K and N divisible
by four and FP32 inputs. It uses vec4 SSBO reads and supports partial
M/tile edges; invalid shape/precision is excluded or rejected.
Actual vector ISA must be confirmed, not assumed from GLSL.
Depth candidates retain scalar packed-word input semantics and the
same native half-rounded product with FP32 accumulation. No new
mixed-precision contract is introduced. Different K depths trade
LDS consumption, synchronization, loop cost and register pressure.
Every timed candidate passes full CPU output parity; no automatic
changes to the existing training or linear bridge kernel defaults.

## Tuning recommendation database
tools/tune_arch.py runs two separate processes per shape/precision/
subgroup combination. Discovery chooses fastest median; confirmation
requires the same candidate to beat baseline by >=3% in both sessions.
Otherwise recommend baseline. Reject mismatched identity, timing
source, or candidate sets. Store raw logs and times, per-entry keys
including device/driver UUID, shader and binary hashes, shape,
precision, subgroup request, epilogue, batch and timing source.
This is a persistent JSON recommendation database, not a runtime
cache loader or production dispatch policy. Revalidate on driver,
hardware, shader, precision or workload changes. The second run is
a local independent process, not a blinded independent hardware
session; repeat across thermally comparable sessions before promotion.

## Build and test
From repository root:
```powershell
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
.\build\Release\biocompute_tune.exe fp32 1024 1024 1024 build 0 auto 20 plain 1 0
.\build\Release\biocompute_tune.exe native 1024 1024 1024 build 0 auto 20 plain 1 0
python tools/tune_arch.py --build build --device 0 --notes "Stock, record driver and actual clocks" --out build/rdna-tuning.json
```
On Linux use build/biocompute_tune. Use actual adapter index, not
assumed 0. Existing CTest assumes 0. On multi-GPU machines isolate the
desired Vulkan adapter for the suite or run individual CLI commands
with explicit index. The tuning sweep includes default/32/64 and
records unsupported wave requests as skips. Append --quick --repeats 3
for a smoke. Use different report filenames for each GPU/session.

Endurance report supports variant IDs 0–6 with precision/alignment
validation. For 9070 XT use --expected-name "RX 9070 XT" plus the
verified matching LibreHardwareMonitor sensor identifier (see
ENDURANCE-V091.md). Select recommended variant separately for each
precision; do not reuse RX 5700 XT selections blindly. Keep the
same shapes and operation count for cross-generation comparisons.
No clock modifications or automatic sensor installation.

## Profiling and follow-up
Use Radeon GPU Analyzer for gfx1010/gfx1201 on versions supporting
each architecture and Radeon GPU Profiler for live compatible
captures [8–9]. Record compiler, driver, target and exact SPIR-V hash.
Inspect actual vector/packed instructions, VGPR/SGPR usage, LDS
bank conflicts, scratch spills and occupancy. No automated ISA
collection or occupancy counter sampling in v0.9.2.
Workgroup size alternatives, swizzles, double-buffered tiles,
native packed accumulation and matrix-core kernels remain separate
research items, not completed features. A future RDNA 4 matrix path
must query exact supported type/shape/scope tuples, use proper
storage and alignment, validate arbitrary inputs and tails,
and remain opt-in until real silicon parity and stable gains.

## Sources
[1] AMD RX 5700 XT specifications:
https://www.amd.com/en/support/downloads/drivers.html/graphics/radeon-rx/radeon-rx-5000-series/amd-radeon-rx-5700-xt.html
[2] AMD RX 9070 XT specifications:
https://www.amd.com/en/products/graphics/desktops/radeon/9000-series/amd-radeon-rx-9070XT.html
[3] AMD GPU architecture specifications:
https://rocm.docs.amd.com/en/docs-7.2.3/reference/gpu-arch-specs.html
[4] Khronos shader features:
https://docs.vulkan.org/guide/latest/extensions/shader_features.html
[5] Khronos subgroup guide:
https://docs.vulkan.org/guide/latest/subgroups.html
[6] Khronos cooperative matrix extension:
https://docs.vulkan.org/refpages/latest/refpages/source/VK_KHR_cooperative_matrix.html
[7] Community report of a driver-specific RX 9070 XT cooperative matrix issue:
https://github.com/ggml-org/llama.cpp/issues/34131
[8] AMD Radeon GPU Analyzer:
https://gpuopen.com/rga/
[9] AMD Radeon GPU Profiler:
https://gpuopen.com/rgp/
