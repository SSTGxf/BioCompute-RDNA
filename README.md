# BioCompute-RDNA v0.9.4.1

**Apex Tech V2** — native training technology generation 2. RX 5700 XT is the primary development target; RX 9070 XT development is frozen.

Private Vulkan AI compute research for AMD RDNA 1, initially targeting the RX 5700 XT and comparing against the Tesla T4. The integration bridge lives here; BioLLM and Yamanaka repositories remain unchanged.

## Milestones included

| Version | Implemented |
|---|---|
| 0.1 | Original square FP32 benchmark, retained as biocompute |
| 0.2 | Device-local buffers, reusable host-coherent staging, rectangular register-tiled FP32 GEMM, device limits and heap reporting, device copy bandwidth |
| 0.3 | Packed binary16 inputs, independent bit-pattern check, FP32 accumulation, optional native FP16 multiplication with FP32 accumulation |
| 0.4 | Fused linear+bias+ReLU, GELU, residual addition, stable row softmax, row layer normalization, multi-dispatch forward graph with reusable tensors |
| 0.5 | FP32 transpose, ReLU/MSE gradients, bias reduction, SGD and fixed-hyperparameter AdamW kernels; two-layer MLP training graph with CPU parity |
| 0.6 | C ABI for linear forward/backward; opt-in PyTorch autograd adapter preserving tied parameters and state_dict keys; BioGPT smoke script |
| 0.7 | Opt-in 16x32 and 32x32 register-blocked GEMM candidates, FP32/packed/native modes, numerical parity and fused epilogue checks |
| 0.8 | Aligned packed-word loading, shape-specific candidate benchmarking, timing percentiles, 1–128 MiB verified copy profiler, JSON evidence harness and RX 5700 XT research documentation |

The newer runtime uses 64-lane workgroups, 16x16 shared tiles with padding and four FP32 output accumulators per lane. It prefers non-host-visible device-local memory where available. This is an optimization candidate, not proof of RDNA-specific peak utilization. It reports actual allocated bytes including staging, not total VRAM usage or current free memory.

Native FP16 requires the Vulkan 1.1 KHR shader float16/int8 extension and shaderFloat16 feature. On devices where this path is not exposed, native mode explicitly skips (exit 77); packed mode still uses binary16 storage and FP32 arithmetic without requiring native FP16. Native mode rounds each multiplication to binary16 before FP32 accumulation. It is not equivalent to tensor-core mixed precision. Packed test inputs are multiples of 1/1024; native tests use multiples of 1/16 so products are exactly representable. More demanding rounding, overflow and underflow tests are required before training.

## Build

Install a current Vulkan SDK with glslc, GPU driver, CMake 3.24+ and C++17 compiler. On Windows run a Visual Studio developer shell.

```sh
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

Windows, from the repository root:

```powershell
.\build\Release\biocompute.exe 256 .\build\matmul.spv 0
.\build\Release\biocompute_engine.exe gemm 256 256 256 build 0
.\build\Release\biocompute_engine.exe packed 256 256 256 build 0
.\build\Release\biocompute_engine.exe native 256 256 256 build 0
.\build\Release\biocompute_engine.exe neural 33 65 31 build 0
.\build\Release\biocompute_engine.exe copy 1024 1024 1 build 0
```

On Linux with a single-config generator use `./build/biocompute_engine` and the same arguments. Replace device index 0 with the actual RX 5700 XT index printed at startup. For the original benchmark use the same device and dimensions.

New CLI: `biocompute_engine MODE M N K shader_dir device_index`. Dimensions 1–1024 (reference validation cost). Modes:
- gemm: FP32 rectangular matrix multiplication.
- packed: FP16 input storage, FP32 multiplication and accumulation.
- native: FP16 multiplication, FP32 accumulation when supported.
- neural: FP32 GEMM, fused bias/ReLU and a device-resident linear/GELU/residual/layernorm/softmax forward graph. Layernorm has no learned affine terms.
- copy: device-local M*N float copy; K is a positive unused placeholder.

All GEMM and copy benchmarks check every repetition against independent CPU references, with two warmups and ten timed repetitions. GPU timestamp and submit/wait timings are reported separately; upload/readback and host reference are excluded from GEMM timing. Copy effective read+write bandwidth is 2*bytes/time, not a guaranteed measurement of external GDDR bandwidth (cache and driver behavior matter). Small shapes are for correctness, not sustained GPU performance.

CI uses Mesa Lavapipe software Vulkan on Linux, including odd/partial tile dimensions, odd packed tails, neural graph reference, extreme softmax, copy and invalid shape tests. Native FP16 tests may skip if unavailable. These tests do not establish Windows driver compatibility or physical GPU speed.

## GPU training smoke (v0.5)

Windows: ` .\\build\\Release\\biocompute_train.exe build 0 40 ` (remove surrounding spaces).
Linux: `./build/biocompute_train build 0 40`.

This fixed synthetic regression MLP uses ReLU, MSE, FP32 forward and
backward, and GPU AdamW (betas .9/.999, eps 1e-8, weight decay .01,
learning rate .025). Parameters, activations and moments stay allocated
on device. Each step is one command submission; debug readbacks and an
independent CPU calculation validate gradients, parameters and moments
after every step. The test requires loss reduction, with at least 65%
reduction at 40 steps. These are training correctness checks, not
production throughput numbers. SGD is implemented separately; this
training smoke exercises AdamW.

## Experimental BioLLM integration (v0.6)

The shared library is `build/Release/biocompute_linear.dll` on Windows
with Visual Studio, or `build/libbiocompute_linear.so` on Linux.
Install PyTorch in the Python environment. To run parity using the actual
BioLLM model code, clone BioLLM separately and point to its checkout:

```powershell
python tests/test_torch_bridge.py build/Release/biocompute_linear.dll build --biollm ../BioLLM --device 0
```

Without --biollm the test uses a synthetic tied-weight PyTorch model.
On Linux change the library path to the .so above. The test compares
logits, loss, all gradients and parameter updates against CPU PyTorch
over two AdamW steps.

From a Python script with the BioCompute-RDNA/python directory on
sys.path:

```python
from biocompute import Backend, install_linear
# model is an existing CPU float32 BioGPT model; install before creating optimizer.
with Backend("build/Release/biocompute_linear.dll", "build", device=0) as backend:
    replaced = install_linear(model, backend)
    print(replaced)
    # Construct torch.optim.AdamW and run ordinary forward/backward here.
    # All model calls must finish before the context closes.
```

Only selected nn.Linear operations use Vulkan FP32; inputs, weights and
outputs are transferred per call. The default weight-size cap is
1,048,576 elements; larger linear layers stay on CPU. Shapes outside
the native limits fail explicitly. Original Parameter objects and tied
weights are retained. Attention, embeddings, dropout, normalization,
loss, and the PyTorch optimizer stay on CPU. This is not a torch
device, not an arbitrary autograd engine, not mixed-precision training,
and does not support higher-order gradients. Do not use it with CUDA
tensors, autocast, torch.compile or multiprocessing. The adapter owns
a bounded cache of native sessions, serializes dispatches and requires
explicit close. It may be much slower than CPU at this stage because
of transfer and pipeline overhead. No change to the production BioLLM
training entrypoint or frozen Yamanaka research pipeline.

## Remaining research

First benchmark stock RX 5700 XT, then a separately stability-tested overclock. Never overclock automatically. Record sustained clocks, power, temperatures, driver, shape and precision. Compare with T4 using identical Vulkan shapes and separately optimized CUDA reference. Larger buffers, timing distributions, persistent transformer tensors, affine normalization, attention/backward, embeddings, mixed-precision training, checkpoint integration and full-model parity remain future work. The limited linear bridge is not full-model GPU training. No T4 performance win is claimed.


## v0.7/v0.8 optimization laboratory

Read [RDNA 1 / RX 5700 XT research](docs/RDNA1-5700XT-RESEARCH.md)
for architecture, theoretical limits, roofline calculations, prior
reported hardware baseline, profiling tools, precise numerical
contracts, benchmark protocol, remaining experiments and sources.

Build Release as above. Run the numerical suite first. CTest defaults
to device 0, so confirm that it is the intended GPU on multi-GPU PCs.
Then from the repository root on Windows:

```powershell
.\build\Release\biocompute_tune.exe fp32 1024 1024 1024 build 0 auto 15
.\build\Release\biocompute_tune.exe packed 1024 1024 1024 build 0 auto 15
.\build\Release\biocompute_tune.exe native 1024 1024 1024 build 0 auto 15
.\build\Release\biocompute_bandwidth.exe 64 build 0 15
python tools/benchmark_rdna.py --build build --device 0 --profile stock --notes "Record actual driver, clocks, power and thermals; unknown if unavailable" --out build/rdna-stock.json
```

For Linux use the single-config binaries in build/. Select actual
device index instead of 0 when needed. For a small sanity check append
--quick --repeats 3 to the Python command and choose a new output path.

The tuner compares baseline, tile16 (16 rows x 32 columns), and tile32
(32x32), using equal inputs and full independent CPU reference checks
on each dispatch. Pass baseline/tile16/tile32 instead of auto to test
one candidate, and optionally append plain/bias/relu to test epilogues.
Native half uses the same restricted numerical semantics as v0.6.
No mixed-precision training claim. Candidate selection is a local
benchmark recommendation, not a persisted training dispatch policy.
Existing training and bridge behavior remain unchanged. The runner
records actual binary/shader hashes, commit, raw logs, timing and
operator-attested conditions. It does not change clocks, collect
telemetry or report hardware counters. No measured speedup on the
RX 5700 XT for these versions until physical testing.


## v0.9 Navi 10 performance laboratory

New 64x32 GEMM candidate, optional feature-gated wave32/wave64 requests,
1–16 resident dispatches per timing sample, three sustained bandwidth
paths (transfer, scalar compute, 128-bit vector compute), memory type
logging and a reproducible profiling sweep. Previous candidates are
retained. Training and the BioLLM bridge retain their existing kernel
defaults pending physical parity and measured gains.

Windows Release build from repository root (replace GPU index as needed):
```powershell
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
.\build\Release\biocompute_stream.exe transfer 64 build 0 10 8 1024
.\build\Release\biocompute_stream.exe scalar 64 build 0 10 8 1024
.\build\Release\biocompute_stream.exe vector 64 build 0 10 8 1024
.\build\Release\biocompute_tune.exe fp32 1024 1024 1024 build 0 auto 20 plain 8 0
.\build\Release\biocompute_tune.exe native 1024 1024 1024 build 0 auto 20 plain 8 0
python tools/profile_navi.py --build build --device 0 --profile stock --notes "Record actual driver, sustained clocks, power and temperature" --out build/navi-stock.json
```

On Linux use the single-config executables under build/. The final
tuner argument is subgroup request 0 (default), 32 or 64; unsupported
requests skip explicitly. The penultimate argument is dispatch count.
Repeat with batch=1 for comparison with v0.8. The Python full sweep
can be lengthy; use --quick --repeats 3 for a smoke and a separate
output file. See [hardware research section 9](docs/RDNA1-5700XT-RESEARCH.md#9-v09--bandwidth-diagnosis-and-sustained-dispatch).
No automatic overclock, sensor collection, hardware-counter capture,
or measured v0.9 hardware speedup is claimed.


## v0.9.1 sustained performance and telemetry

See [the endurance and telemetry protocol](docs/ENDURANCE-V091.md)
for Windows LibreHardwareMonitor WMI setup, 60–300 second GEMM
tests, sensor alignment, completeness gates, reported v0.9 evidence
and actual BioGPT CPU/linear-bridge throughput commands.

The new biocompute_endurance executable defaults in the Python
wrapper to the physical v0.9 winner (variant 2). It retains the old
GEMM kernels and training defaults. Use tools/endurance_report.py
with an explicitly matched sensor GPU or --no-telemetry for an
engineering-only test. Missing telemetry is not a successful physical
validation. The optional tools/benchmark_biogpt.py benchmarks
synthetic tokens using a local BioGPT checkout; it does not modify
BioLLM. No automatic overclock or T4 superiority claim.


## v0.9.2 RDNA 1 + RDNA 4 architecture tuning

See [RX 5700 XT / RX 9070 XT architecture and validation protocol](docs/RDNA4-V092.md).
The new release recognizes the 9070 XT as a target, negotiates core Vulkan
1.2/1.3 FP16 and subgroup features with extension fallback, reports matrix
capabilities if available, and retains all previous kernels. Three new
candidates explore K depth 8/32 and aligned FP32 vector loads.
The architecture tuner saves driver/device/shader-bound recommendations
after separate discovery and confirmation runs; it does not automatically
change production dispatch. The RX 9070 XT is not physically validated.
Cooperative matrix acceleration is discovery-only, not enabled.


## v0.9.3 — Project Apex

See [Apex architecture, build commands and validation protocol](docs/APEX-V093.md).
54 new precision-specific vector GEMM shaders, correctness-gated tuning
and cache revalidation, optional device-local memory arena and reusable
resident forward graph, endurance support for new kernel IDs, and an
explicit experimental KHR cooperative-matrix executable. RDNA 1 remains
the reference target; RDNA 4 matrix execution requires compiler and
driver feature gates and physical correctness validation.
Legacy training/bridge dispatch remains unchanged. Do not mistake
software Vulkan validation for measured physical speed or complete
GPU-resident BioGPT training.


## v0.9.3.1 — Apex completion update
See [completion scope, test commands and hardware gates](docs/APEX-COMPLETION.md).
Adds 54 ping-pong kernels (108 total precision-specific Apex shaders),
split-K, portable BF16/FP8, opt-in native low-precision matrix candidates,
host-asynchronous uploads, profiler evidence import, and resident
causal transformer block and tiny token LM training prototypes. The
existing full BioGPT bridge and training defaults remain unchanged.


## BioCompute v0.9.4 — Apex Tech V2

Apex Tech is versioned separately from the BioCompute software. This release introduces Apex Tech V2, a native multilayer multihead Sinclair-style FP32 Vulkan runtime, direct-transpose vector GEMM, tied embeddings, dropout, affine normalization, gradient clipping, Sinclair AdamW, token corpus input and native resume checkpoints. The earlier integration bridge remains unchanged.

See [Apex Tech V2 architecture and validation protocol](docs/APEX-TECH-V2.md) for commands, numerical requirements, remaining work and physical hardware gates. Full-scale Sinclair and physical performance are not yet verified.


## BioCompute v0.9.4.1 — Native Integration and Control Center V1

Apex Tech remains V2. Adds a functional Windows Control Center, native CLI, Sinclair YAML/BPE integration, optional offline checkpoint weight migration, scheduled training, accumulation, activation recomputation, safe stop/checkpoint, greedy native generation, runtime shape tuning, experimental packed FP16/FP32 GEMMs, allocation caps, compilation cache and hardware inventory/telemetry.

[Installation, architecture and remaining physical validation gates](docs/BIOCOMPUTE-V0941.md). The Windows Control Center workflow packages the UI executable; the local packaging script combines it with a native Windows engine build. Developer preview, not v1.0.
