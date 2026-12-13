# BioCompute v0.9.3 — Project Apex

## Release boundaries and baseline
Freeze v0.9.2 control at 2bf4e41. The reported physical RX 5700 XT result
(1024 cube, 20 repeats) was FP32 1396.501 GFLOP/s, variant 6, and native
FP16 1221.341 GFLOP/s, variant 2. Prior v0.9 sustained copy result was
145.134 GB/s. These collaborator-provided measurements are not independently
verified raw logs. No v0.9.3 physical speedup, sustained telemetry, 9070 XT
compatibility, or T4 superiority is claimed at implementation.

Apex is additive and opt-in. Ordinary engine, training executable and
BioGPT linear bridge keep their original kernel choices. The primary targets
are Navi 10/gfx1010 and Navi 48/gfx1201. Hardware features, not marketing
names alone, determine eligibility. A device with a matrix feature is
not necessarily a device with verified matrix correctness.

## 1. Apex Compute and Precision
54 compiled shader configurations:
- K tile depths 8, 16, 32.
- Workgroups 32, 64, 128 invocations (8 x 4, 8 x 8, 8 x 16).
- Padded LDS layout or experimental XOR-swizzled layout.
- FP32, packed binary16 storage with FP32 arithmetic, and half-rounded
  native FP16 products accumulated in FP32.

Each uses a 32x32 output tile. Each invocation owns contiguous four
columns, and 2, 4 or 8 rows depending on workgroup. FP32 uses vec4 input
reads; packed modes read four uint words (eight halves) per 128-bit source
vector; all use vec4 output stores. These are source-level vector types,
not guaranteed machine instruction widths. Verify via RGA/disassembly.
Apex aligned candidates require N,K multiples of 4 for FP32 or 8 for
packed/native. M may be odd. For other strides auto uses the previous
safe scalar path; an explicit misaligned Apex request fails rather than
overread. Full numerical reference per sample, poison before batch,
standalone candidate check, rotated order and timestamp/submit distinction.
Native-rounded exercises half-product rounding on the 1/1024 input grid
with an independent nearest-even FP16 reference, rather than relying
only on exact products from the original 1/16 grid. This does not establish
arbitrary subnormal/overflow/NaN semantics or mixed-precision training.

Config IDs 0–17: depth=8<<(ID/6), local_y=4<<((ID/2)%3), swizzle=ID%2
(integer division). Baseline is ID -1, using v0.9.2 variant 6 for aligned
FP32, variant 2 for the other compatible modes, or original fallback.
Endurance variant IDs 7–24 map to Apex IDs 0–17. Old IDs 0–6 unchanged.
Tuner uses driver-selected subgroup for Apex; explicit wave-size tuning
remains available in the earlier biocompute_tune. A workgroup size is
not a guarantee of subgroup width. LDS swizzle is a hypothesis, not
proof of fewer bank conflicts. The 32/64/128 choices test register reuse
vs occupancy. Double buffering, split-K, transposed/batched GEMM,
packed-half accumulation, BF16/INT8/FP8 kernels remain future work.

## 2. Apex Intelligence
tools/apex_tune.py records two separate processes with different seeded
inputs. A candidate must beat the strong v0.9.2 control by >=3% in both
runs; otherwise baseline wins. No comparisons across different timing
sources, identities, or eligible candidate sets. JSON records raw logs,
device/driver UUID, IDs, shape, precision, batch, epilogue, driver,
binary/shader SHA256 and cache key hash. --reuse rechecks current control,
identity and selected candidate with another seed; a lost gain returns
baseline recommendation. This is benchmark-level selection/reuse, not
automatic dispatch inside training or the PyTorch bridge. Changing drivers,
hardware, shaders or binary invalidates cache. Independent process runs
are not independent external lab replication.

## 3. Apex Memory and Execution
Opt-in bounded 8 MiB device-local allocation blocks (maximum 16 blocks)
suballocate aligned, nonoverlapping buffer regions by Vulkan memory type.
Dedicated-required/preferred, large, host staging or unsuccessful pool
allocations take the dedicated path. Blocks are freed at engine destruction,
not per tensor; no general free-list allocator, compaction or memory-budget
extension in this release. Allocated bytes include reserved block bytes.
The graph demonstrates resident two-linear GELU/residual/layernorm forward,
five operations with one submission, CPU reference, and comparison of
rerecord vs command-buffer replay. Reuse descriptor sets only for identical
buffer bindings within a command recording; no reset before replay.
Sequential fence waits prevent overlapping uses. An in-memory Vulkan
pipeline cache is used; no on-disk compiled pipeline cache serialization.
Graph is fixed-shape forward only, not an arbitrary scheduler or full
GPU-resident transformer training. No asynchronous transfer queue or
automatic gradient graph in Apex. Previous training parity tests remain.

## 4. Apex Matrix (experimental)
Separate explicit executable for KHR cooperative matrix 16x16x16
FP16 A/B, FP32 C/result, subgroup scope, non-saturating tuple.
Requires Vulkan 1.2+, compiler support, exact advertised matrix tuple,
compute stage, native FP16, 16-bit storage, Vulkan memory model,
explicit subgroup 32 or 64 and full-subgroup support. Shader is optional
at configure if installed glslc does not support its extension. Runtime
checks presence and feature chain before creating device. No default
enablement, no hidden fallback that could misrepresent matrix execution.
All dimensions must be multiples of 16. Unsupported feature returns 77;
compile/pipeline/numerical failures are not success. A user can run
ordinary Apex after a skip. CPU reference uses FP16 inputs with wider
product/FP32 sum, not native half-rounded-product semantics.
Test on RX 9070 XT first with 16/32/64 shapes; do not run large
benchmarks or train until parity. Driver-specific failures have been
reported in community projects; record raw driver and validation logs.
No confirmed hardware execution or matrix throughput claim yet.

## 5. Build / hardware commands
Use Release MSVC with Vulkan SDK and Python. From repo root:
```powershell
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
.\build\Release\biocompute_apex.exe fp32 1024 1024 1024 build 0 auto 20 1 plain
.\build\Release\biocompute_apex.exe packed 1024 1024 1024 build 0 auto 20 1 plain
.\build\Release\biocompute_apex.exe native 1024 1024 1024 build 0 auto 20 1 plain
.\build\Release\biocompute_apex.exe native-rounded 65 72 40 build 0 auto 5 1 bias
.\build\Release\biocompute_apex_graph.exe 128 640 build 0 20
python tools/apex_validate.py --build build --device 0 --cases 120 --out build/apex-validation.json
python tools/apex_tune.py --build build --device 0 --notes "Record actual driver, clocks, power, temperatures" --out build/apex-tuning.json
python tools/apex_tune.py --build build --device 0 --notes "Independent repeat" --reuse build/apex-tuning.json --out build/apex-recheck.json
```
Use actual Vulkan adapter index, not necessarily 0. Linux executables
usually reside directly in build/. Use --quick --repeats 3 for short
tuner smoke. CTest uses device 0. The randomized campaign records
individual outcomes and native capability skips; do not count skips
as physical passes. For Vulkan validation-layer diagnosis, if installed,
set VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation, run short cases and
inspect errors; disable layers for performance benchmarking.

For RX 9070 XT only after confirming correct device and compatible
driver/SDK, start with:
```powershell
.\build\Release\biocompute_apex_matrix.exe 16 16 16 build 0 32 3
.\build\Release\biocompute_apex_matrix.exe 32 64 32 build 0 32 5
```
Repeat with wave 64 if supported. If unsupported, record skip; if
numerical mismatch or driver error, stop using that path and use
ordinary Apex. Do not interpret matrix compiler support as GPU support.

## 6. Physical release acceptance
First run CTest and randomized campaign on real RX 5700 XT, then 9070 XT.
Benchmark all eligible configurations at same timing scope and shape.
Run selected IDs independently, then 60–300 second endurance via
tools/endurance_report.py (Apex config+7). Run separately per precision
if winners differ. Verify correct sensor identity, temperatures, clocks,
power scope and sampling coverage. Use --expected-name "RX 9070 XT"
for that adapter. Native-rounded is an accuracy benchmark, not a
separate endurance mode. Keep stock and OC reports separate.
Use RGA for gfx1010/gfx1201 ISA/register/spill inspection and RGP for
live occupancy, stalls and barriers. Automated ISA/counter import not
implemented. Compare actual BioGPT CPU/bridge throughput using existing
benchmark_biogpt.py, which still uses old kernels. Full training,
equivalent validation loss and GPU energy require later integration.
Targets of 2.5 TFLOP/s FP32, 3 TFLOP/s native FP16 and 250 GB/s sustained
copy on the 5700 XT remain aspirational, not release results.

## Public research references
- Khronos cooperative matrix GLSL:
  https://docs.vulkan.org/glslext/latest/glslext/khr/GLSL_KHR_cooperative_matrix.html
- Vulkan runtime SPIR-V constraints:
  https://docs.vulkan.org/refpages/latest/refpages/source/RuntimeSpirv.html
- Khronos shader feature and subgroup guides:
  https://docs.vulkan.org/guide/latest/extensions/shader_features.html
  https://docs.vulkan.org/guide/latest/subgroups.html
- AMD architecture specifications:
  https://rocmdocs.amd.com/en/develop/reference/gpu-specs.html
- AMD performance guide, RGA and RGP:
  https://gpuopen.com/learn/rdna-performance-guide/
  https://gpuopen.com/rga/
  https://gpuopen.com/rgp/
- Example community driver issue, not verified on our card:
  https://github.com/ggml-org/llama.cpp/issues/34131
