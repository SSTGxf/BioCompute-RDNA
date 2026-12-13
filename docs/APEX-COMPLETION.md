# Apex v0.9.3.1 — completion update

Control: v0.9.3 commit 567795e. Existing physical performance reference
remains v0.9.2 (RX 5700 XT 1396.501 FP32 and 1221.341 native FP16
GFLOP/s reported by collaborator). No new physical hardware measurements.

## Compute
108 precision-specific Apex shader binaries: original 54 and 54
ping-pong LDS candidates, 36 configuration IDs per eligible precision.
IDs 0–17 retain previous mapping; 18–35 use the same depth/workgroup/
swizzle settings with two LDS banks. The next tile is loaded into the
other bank before current-tile arithmetic. One workgroup barrier per
iteration after initial load; driver scheduling determines actual overlap.
LDS allocation doubles, so candidates are gated on device limits.
This is not a guarantee of asynchronous hardware prefetch or speedup.
Endurance IDs 7–42 map to Apex configs 0–35. Original IDs unchanged.
No default training dispatch changes.

Split-K prototype splits K into 2–16 contiguous chunks, writes separate
FP32 partial matrices, then reduces in a second GPU dispatch. Uneven
K and odd matrix edges are supported. Bias/ReLU applied once after
reduction. No floating-point atomic order dependence. Scratch scales
with split count; this is an experimental reference kernel, not a
claim of superior throughput or a production tuning candidate.

Packed BF16 (nearest-even conversion) and FP8 E4M3FN finite storage
paths use ordinary FP32 shader computation. They validate against the
quantized CPU inputs, not the unquantized model. Current benchmark
input distribution is bounded; overflow, NaN/Inf and production
scaling recipes are not covered. No claim that packed storage implies
native arithmetic or increased throughput.

## Native low precision matrix path
Separate optional executable with BF16 or FP8 E4M3 inputs and FP32
accumulation/output, subgroup scope, 16x16 output, K depth 16/32.
Uses packed uint word arrays; offsets/strides are in 32-bit word units.
All dimensions aligned, finite normal input grid (zero permitted).
The compiler must support GLSL extensions and build the specific
shader; unavailable shaders are not installed. The runtime requires
the exact advertised tuple, KHR cooperative matrix, feature chain,
full subgroup, compatible shader headers, and BF16/FP8-specific
extensions/features. Existing conservative FP16/storage16 gates remain.
Unsupported returns 77; errors or numerical mismatch fail. Never
silently report portable fallback as matrix execution. FP8 native
code remains experimental pending actual compiler/driver/device
verification. RX 5700 XT uses ordinary portable compute paths.

Sources:
https://docs.vulkan.org/refpages/latest/refpages/source/VK_KHR_shader_bfloat16.html
https://docs.vulkan.org/refpages/latest/refpages/source/VK_EXT_shader_float8.html
https://docs.vulkan.org/glslext/latest/glslext/khr/GLSL_KHR_cooperative_matrix.html
https://github.com/KhronosGroup/GLSL/blob/main/extensions/ext/GL_EXT_float8_e5m2_e4m3.txt

## Memory and execution
Two-slot mapped, coherent staging ring with independent command
buffers and fences. uploadAsync returns after submitting the transfer;
slot reuse waits its fence. Transfer and compute use the same queue,
with explicit barriers for host writes and GPU dependencies. This
overlaps host work with GPU transfer where possible, not a proven
dedicated DMA/compute overlap. Single owner thread; no concurrent
queue access. The graph regression submits multiple uploads then
consumes data in the compute graph. Existing sync methods remain.
Arena still uses bounded bump allocation with dedicated fallback;
no free-list reuse/compaction, eviction, or separate transfer queue.

## Resident training
Two experimental training executables:
- apex_transformer: single-head causal pre-norm attention + residuals,
  two-layer GELU MLP, six trainable weight matrices, MSE objective.
- apex_lm: trainable token and position embeddings, single causal
  transformer block, independent vocabulary projection and cross-entropy
  gradient. Nine trainable tensors, including all attention/MLP weights.
  All parameters, activations, gradients and AdamW state stay on the
  device during the 20-step measured training loop. CPU records and
  submits commands, but does not compute gradients or read/write
  tensors between steps. Setup and post-run readback excluded.
Both have independent CPU forward and finite-difference first-step
gradient tests for every trainable tensor plus final forward parity
and lower training loss. These are tiny fixed-sequence demonstrations
(sequence/width 2–16, LM vocabulary 8). They are not Sinclair's 54M
model, full BioGPT training integration, multi-layer/multihead
scheduling, dataset streaming or mixed-precision loss scaling.
GPU optimizer uses existing FP32 AdamW. Actual model checkpoint
compatibility and time-to-equivalent-validation-loss remain open.

## Diagnostics
apex_profile_import.py imports a profiler CSV with explicit JSON map
of normalized metric -> exact CSV column. Supported normalized fields:
vgpr, sgpr, lds_bytes, scratch_bytes, occupancy_pct, wave_count,
duration_ns, stall_pct. Missing counters stay missing, invalid ranges
fail. Optional AMD ISA text parser counts static opcodes, candidate
vector loads, packed half and matrix instructions. Counts are heuristic
text analysis, not runtime execution counts. Evidence records shader,
CSV and ISA hashes and attested GPU/driver/tool version. RGA/RGP capture
itself still requires installed compatible external tools and a real GPU.
No fabricated occupancy or vendor-specific automatic capture.

## Build and testing
From repo root, Release:
```powershell
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
.\build\Release\biocompute_apex.exe fp32 1024 1024 1024 build 0 auto 20 1 plain
.\build\Release\biocompute_apex.exe native 1024 1024 1024 build 0 auto 20 1 plain
.\build\Release\biocompute_apex_extra.exe split 32 128 1024 build 0 4 10
.\build\Release\biocompute_apex_extra.exe bf16 35 39 67 build 0 4 10
.\build\Release\biocompute_apex_extra.exe fp8 35 39 67 build 0 4 10
.\build\Release\biocompute_apex_transformer.exe 5 4 build 0
.\build\Release\biocompute_apex_lm.exe 5 4 build 0
```
Use the actual adapter index. On 9070 XT only, check shader presence
and exact capabilities; begin small:
```powershell
.\build\Release\biocompute_apex_matrix_low.exe bf16 16 16 16 build 0 32 16 3
.\build\Release\biocompute_apex_matrix_low.exe fp8 16 16 32 build 0 32 32 3
```
Stop using the native path on numerical or driver errors; record skips.
Keep stock/overclock reports separate, use prior control and matched
precision, run 60–300 second endurance before thermal claims.
The standard suite tests portable code and invalid native shapes;
it does not run native matrix hardware tests automatically.
