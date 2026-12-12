# BioCompute-RDNA v0.6.0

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
