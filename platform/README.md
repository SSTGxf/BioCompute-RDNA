# BioCompute Platform (0.9.7-dev)

Tensor library, automatic differentiation, neural network modules, training and inference runtimes, a backend-independent device layer (CPU reference + Vulkan) and SDKs for C++, C and Python. Architecture: [docs/PLATFORM-ARCHITECTURE.md](../docs/PLATFORM-ARCHITECTURE.md). Apex Tech contract: [docs/APEX-INTERFACE.md](../docs/APEX-INTERFACE.md).

**Developer preview. Validated on the CPU reference backend and Mesa Lavapipe software Vulkan; physical RX 5700 XT validation is pending.**

## Build

Requirements: CMake 3.20+, a C++17 compiler. For the Vulkan backend: Vulkan headers and `glslc` at build time (or `-DBIOCOMPUTE_PREBUILT_KERNELS=<bc_embedded_kernels.hpp>`); only a Vulkan driver at run time.

```sh
cmake -S platform -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure          # gpu tests skip without Vulkan
```

The repository root build includes the platform automatically (`-DBIOCOMPUTE_BUILD_PLATFORM=OFF` to disable). Options: `BIOCOMPUTE_WITH_VULKAN` (ON), `BIOCOMPUTE_PLATFORM_TESTS`, `BIOCOMPUTE_PLATFORM_EXAMPLES`.

Windows (Visual Studio developer PowerShell, Vulkan SDK installed):

```powershell
cmake -S platform -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

Cross-compiling a self-contained Windows package from Linux: `-DCMAKE_TOOLCHAIN_FILE=platform/cmake/toolchain-mingw64.cmake -DBC_VULKAN_INCLUDE=<dir containing vulkan/>` (see `.github/workflows/platform.yml`).

## Python SDK

No compilation step: the package binds the C ABI with ctypes.

```sh
export PYTHONPATH=platform/python
export BIOCOMPUTE_LIBRARY=build/libbiocompute.so      # biocompute.dll on Windows
python -m biocompute info                             # devices, Vulkan status
python -m biocompute selftest --device gpu:0          # device vs CPU + tiny training
python platform/python/examples/quickstart.py
```

```python
import biocompute as bc

device = bc.device("gpu:0")
model = bc.nn.Sequential(bc.nn.Linear(640, 2560), bc.nn.GELU(), bc.nn.Linear(2560, 640)).to(device)
optimizer = bc.optim.AdamW(model.parameters(), lr=0.001)
x = bc.randn((128, 640), device=device)
target = bc.randn((128, 640), device=device)
optimizer.zero_grad()
loss = bc.nn.mse_loss(model(x), target)
loss.backward()
optimizer.step()
```

| Namespace | Contents |
|---|---|
| `bc` | `Tensor`, `device`, `devices`, factories (`tensor`, `from_numpy`, `zeros`, `ones`, `full`, `randn`, `rand`, `arange`), dtypes, `no_grad`, `gradcheck`, `save`/`load`, `ops()`, `set_fallback_policy`, errors |
| `bc.functional` | elementwise, `matmul`, `linear`, reductions, `softmax`, norms, `embedding`, `dropout`, losses, `scaled_dot_product_attention`, `cat` |
| `bc.nn` | `Module`, layers, `Sequential`, `MultiheadAttention`, `TransformerBlock`, `TransformerLM`, `register_module`, `build`, `mse_loss`, `cross_entropy` |
| `bc.optim` | `AdamW`, `SGD`, `decay_groups`, `WarmupCosine`, `StepLR`, `ConstantLR`, `LinearWarmup`, `clip_grad_norm_`, `GradScaler` |
| `bc.data` | `TensorDataset`, `DataLoader`, `TokenDataset` (.u32 corpora) |
| `bc.train` | `TrainConfig`, `Trainer` (callbacks, metrics JSONL, checkpoints, resume, safe stop) |
| `bc.inference` | `SamplingConfig`, `generate` (KV cache, batching, streaming), `quantize` |
| `bc.biollm` | `SinclairTokenizer`, `load_yaml`, `model_config`, `training_config`, `encode_corpus`, Apex weight import/export, `convert_torch_checkpoint` (optional PyTorch), `save_model`/`load_model` |

Errors raise `bc.BioComputeError` subclasses with a `kind` (`ShapeMismatch`, `Unsupported`, `OutOfMemory`, `DeviceLost`, ...) and a message naming the offending shapes, devices or dtypes. The SDK checks the native ABI version at import and `bc.check_version("0.9.7")` guards scripts.

## Native tools and examples

* `biocompute_lm` — PyTorch-free Sinclair-architecture training and inference (`biocompute_lm` with no arguments prints usage).
* `bc_example_mlp`, `bc_example_custom_op` — C++ API and custom operation registration.
* Studio — `python tools/studio/biocompute_studio.py`.

## Environment variables

| Variable | Effect |
|---|---|
| `BIOCOMPUTE_LIBRARY` | Path of the native library for the Python SDK |
| `BIOCOMPUTE_DEFAULT_DEVICE` | Default device for factories (`cpu`, `gpu:0`) |
| `BIOCOMPUTE_FALLBACK` | `allow` (default), `warn`, `error` for CPU fallbacks |
| `BIOCOMPUTE_CPU_THREADS` | CPU reference backend threads |
| `BIOCOMPUTE_DISABLE_VULKAN=1` | Do not load the Vulkan loader |
| `BIOCOMPUTE_VULKAN_LIBRARY` | Explicit Vulkan loader path |
| `BIOCOMPUTE_PIPELINE_CACHE` | Persist the Vulkan pipeline cache (validated per vendor/device/UUID) |
| `VK_DRIVER_FILES` | Standard Vulkan loader override (CI uses Lavapipe) |

## Tests

* `platform/tests/*.cpp` — 52 native tests, each on `cpu:0`; `dev_*` tests also on `gpu:0`. References are written independently in the tests (loops in double precision), not with library calls.
* `platform/python/tests` — SDK tests with numpy references; BioLLM tokenizer equality when a BioLLM checkout is present (`BIOLLM_ROOT`).
* `platform/tests/cli_end_to_end.py` — native train → resume → export → generate → Apex round trip.
* `tools/studio/test_studio_core.py` — Studio logic, headless.
