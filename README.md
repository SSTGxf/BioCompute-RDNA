# BioCompute-RDNA v0.4.0

Private Vulkan AI compute research for AMD RDNA 1, initially targeting the RX 5700 XT and comparing against the Tesla T4. BioLLM and Yamanaka are unchanged.

## Milestones included

| Version | Implemented |
|---|---|
| 0.1 | Original square FP32 benchmark, retained as biocompute |
| 0.2 | Device-local buffers, reusable host-coherent staging, rectangular register-tiled FP32 GEMM, device limits and heap reporting, device copy bandwidth |
| 0.3 | Packed binary16 inputs, independent bit-pattern check, FP32 accumulation, optional native FP16 multiplication with FP32 accumulation |
| 0.4 | Fused linear+bias+ReLU, GELU, residual addition, stable row softmax, row layer normalization, multi-dispatch forward graph with reusable tensors |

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

## Remaining research

First benchmark stock RX 5700 XT, then a separately stability-tested overclock. Never overclock automatically. Record sustained clocks, power, temperatures, driver, shape and precision. Compare with T4 using identical Vulkan shapes and separately optimized CUDA reference. Larger buffers, timing distributions, training-specific shapes, affine normalization, attention, autograd, backward operators, optimizer updates and PyTorch parity remain future work. No complete training engine, BioLLM integration, or T4 performance win is claimed yet.
