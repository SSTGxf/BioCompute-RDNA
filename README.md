# BioCompute-RDNA v0.1

Private research project for native Vulkan AI compute acceleration on AMD RDNA 1. Initial target: RX 5700 XT, compared with Tesla T4. Separate from BioLLM; no biological data, credentials or pretrained weights are included.

## Current implementation

- Native C++17 Vulkan 1.1 compute host and device selection.
- Shared-memory tiled FP32 matrix multiplication with partial-tile support.
- Host-coherent buffers, explicit synchronization and GPU timestamp timing.
- Two warmups, ten measured dispatches, median GPU and submit/wait timing.
- Nonfinite-output detection on every dispatch; double-precision CPU reference for every final output element.
- CTest cases for dimensions 1, 15, 16, 17, 256 and 257.
- Linux software-Vulkan CI using Mesa Lavapipe. This checks numerical functionality, not RX 5700 XT performance.

## Build

Install the Vulkan SDK (including glslc), a Vulkan-capable driver, CMake 3.24+ and a C++17 compiler. On Windows use a Visual Studio developer shell.

```sh
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

From the repository root, Windows:

```powershell
.\build\Release\biocompute.exe 256 .\build\matmul.spv 0
.\build\Release\biocompute.exe 257 .\build\matmul.spv 0
```

Linux with a single-config generator:

```sh
./build/biocompute 256 build/matmul.spv 0
./build/biocompute 257 build/matmul.spv 0
```

Arguments: square matrix dimension (1–1024), SPIR-V path, Vulkan device index. The executable prints detected devices; choose the target GPU index rather than assuming 0. CTest uses index 0. GPU timing is the measured device execution scope, excluding initial allocation and input upload; host submit/wait is also reported. The host-visible memory design is a correctness baseline, not an optimized device-local implementation.

## Research roadmap

1. Establish stock-clock numerical correctness on real RDNA 1 and T4 hardware.
2. Add device-local storage, staging, rectangular GEMM, separate transfer benchmarks, optimized register/shared-memory tiling and capability-based tuning.
3. Add packed FP16 when hardware supports it, FP32 accumulation, fused operations, and numerical checks against PyTorch.
4. Build tensor storage and memory reuse, forward/backward operators and optimizer support. Validate gradients and complete training steps before isolated BioLLM integration.
5. Compare stock and stable overclocked RX 5700 XT against T4 with identical shapes, datasets, precision and training targets. Report throughput, wall time, VRAM, power, clocks, numerical failures and convergence. Separate comparable Vulkan FP32 tests from optimized CUDA tensor-core tests.

Do not overclock automatically. Record actual sustained clocks and reject unstable results. No hardware speed advantage, training acceleration, or working full training backend is claimed in v0.1. Yamanaka's current CPU pipeline remains unchanged.
