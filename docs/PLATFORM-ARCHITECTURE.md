# BioCompute Platform architecture (0.9.7-dev)

**Status: development branch `biocompute/platform-next`. Validated on the CPU reference backend and Mesa Lavapipe (software Vulkan) only. Not yet run on a physical RX 5700 XT.**

BioCompute was a specialized Vulkan transformer runtime (Apex Tech V2.x executables). The platform adds a general-purpose framework beside it, in `platform/`, without modifying any Apex Tech source, shader or test:

> Apex Tech supplies acceleration. BioCompute supplies the ecosystem.

## Module map

| Module | Where | What exists now |
|---|---|---|
| **Runtime** | `include/biocompute/ops.hpp`, `graph.hpp`, `src/runtime.cpp`, `src/ops_core.cpp` | Op registry (schemas, per-backend kernels, backward formulas), dispatcher, acceleration-provider hook, F16→F32 promotion, capability fallback with policy (allow/warn/error), per-op profiling, traced execution graphs with replay on new shapes, error codes, versioning |
| **Tensor** | `tensor.hpp`, `src/tensor.cpp`, `src/backends/*` | Strided tensors and views (reshape, permute, transpose, slice with step, select, expand, flatten), broadcasting, matmul (batched, broadcast batch, strided operands), elementwise, reductions, softmax, concatenation, device transfers; dtypes f32, f16 (storage), f64, i32, i8 |
| **Autograd** | `autograd.hpp`, `src/runtime.cpp` | Reverse-mode engine (topological, priority by recording order), accumulation, `retain_grad`, `grad()`, detach, no-grad mode, in-place safety checks, memory-aware release of saved tensors, finite-difference `gradcheck` in float64 |
| **NN** | `nn.hpp`, `src/nn.cpp`, `python/biocompute/nn` | Linear (+INT8 weight-only), Embedding, LayerNorm, RMSNorm, Dropout, GELU (erf and tanh), ReLU, SiLU, Softmax, Sequential, MultiheadAttention (causal, KV cache), TransformerBlock, TransformerLM (Sinclair layout, tied head), JSON/decorator module registry for custom layers |
| **Train** | `optim.hpp`, `data.hpp`, `train.hpp`, `checkpoint.hpp` | Fused AdamW/SGD (momentum, Nesterov), decay/no-decay groups, BioLLM warmup-cosine, step/constant/warmup schedules, device-side gradient clipping, dynamic loss scaling, datasets/loaders, Trainer (accumulation, validation, JSONL metrics, periodic/final checkpoints, exact resume, safe stop by signal or stop file) |
| **Inference** | `inference.hpp` | Greedy/temperature/top-k/top-p sampling, KV-cached batched generation, streaming callbacks, EOS, model bundles; INT8 weight-only quantization; INT4 is an interface that raises Unsupported |
| **Device** | `device.hpp`, `vulkan_interop.hpp`, `src/backends/` | Backend interface: discovery, allocation, transfers, fill, kernel registration/dispatch (SPIR-V), synchronization, capability reporting, statistics, memory limits, device-loss recovery; CPU reference and Vulkan backends |
| **Distributed** | `distributed.hpp` | Enumeration, measured transfer model and cost estimate, proportional partitioning, placement plans, host-mediated data parallelism (sequential; not multi-GPU validated) |
| **SDK** | `biocompute.h`, `python/biocompute`, `tools/biocompute_lm.cpp` | C++ API, stable C ABI (v1), ctypes Python package with type hints, examples, `python -m biocompute` diagnostics, native CLI |
| **Studio** | `tools/studio/` | Tk desktop app driving the SDK and CLI; launches the unchanged Control Center V1 for Apex Tech |

## Execution flow

```
bc.matmul(a, b) ─► functional API (broadcast, 1-D promotion)
                 ─► call("matmul", inputs, attrs)            dispatcher
                      1. device check (one device per op)
                      2. acceleration providers (Apex Tech hook)
                      3. F16 inputs → F32 when the backend lacks F16 arithmetic
                      4. contiguity if the schema requires it
                      5. backend kernel, or CPU fallback (counted in stats)
                      6. autograd node (saves only what backward reads)
                      7. graph tracer record (top-level calls)
```

Backends never see autograd. Backward formulas are written with the same functional API, so every gradient also runs on the tensors' device.

## Device layer

* **CPU reference** (`cpu_backend.cpp`, `cpu_kernels.cpp`): defines the numerical contract (double accumulation in reductions/matmul), thread pool (`BIOCOMPUTE_CPU_THREADS`). Logical devices `cpu:0..7` share the host but keep separate statistics, used for distributed and recovery tests.
* **Vulkan** (`vulkan_backend.cpp`, `vulkan_kernels.cpp`, `kernels/*.comp`):
  * the loader is opened at run time (`vulkan-1.dll` / `libvulkan.so.1`); no SDK link, and a machine without Vulkan still runs on the CPU;
  * 10 compute kernels compiled to SPIR-V at build time and embedded in the library;
  * caching allocator with size classes, deferred frees until the GPU finishes, retry after draining on allocation failure, optional per-device limit;
  * operations record into one of two command buffers and are submitted lazily (every 256 dispatches, on readback or `synchronize`), so the host runs ahead of the GPU;
  * timestamps give measured `gpu_ms`; `VK_ERROR_DEVICE_LOST` marks the backend lost; `reset_device` creates a fresh context.
* Unsupported dtype/kernel combinations throw `Unsupported` inside the kernel and the dispatcher falls back to the CPU. Currently on CPU only: float64 arithmetic, INT8 linear/quantization, strided float16 copies.

The platform kernels are portable reference implementations (a 32×32-tile GEMM, workgroup-per-row reductions). They are not the Apex Tech tuned kernels; see [APEX-INTERFACE.md](APEX-INTERFACE.md) for how Apex accelerates the platform.

## Memory and ownership

`Tensor` → `TensorImpl` (shape, strides, offset, dtype, autograd meta) → `Storage` (backend + buffer). Views share storage. Storage holds its backend, so a backend lives until its last tensor is gone. Autograd nodes keep detached aliases of only the tensors their backward reads, and release them once used unless `retain_graph` is set. Tests check that device `bytes_in_use` returns to its baseline after training-style graphs.

## Versioning and compatibility

| Item | Value | Rule |
|---|---|---|
| Platform version | `0.9.7-dev` | `BIOCOMPUTE_VERSION_*`; milestones are not declared complete early |
| C ABI | 1 | Additions keep 1; removals/changes increment. The Python SDK refuses a mismatched library |
| Checkpoint format | 1 | Readers reject newer formats with `VersionMismatch` |
| Apex Tech | V2.2 executables unchanged; V3 via provider interface | See APEX-INTERFACE.md |

Checkpoint container: magic `BIOCKPT\x01`, JSON header (metadata + tensor table with CRC32), 64-byte aligned payloads, atomic write through `.partial` and rename.

## Validation levels

| Level | Where | Status |
|---|---|---|
| Unit/numeric vs independent references | `platform/tests` (C++), `platform/python/tests` (numpy) | Passing on CPU and Lavapipe |
| Gradient correctness | finite differences in float64 (`gradcheck`), device-vs-CPU backward parity | Passing |
| Integration | CLI end-to-end (train → exact resume → export → generate → Apex round trip), Studio core | Passing on CPU and Lavapipe |
| Software Vulkan (Lavapipe) | same suites with `gpu:0` | Passing; not a performance measurement |
| CI | `.github/workflows/platform.yml` (Linux Lavapipe, CPU-only, MinGW package, MSVC CPU tests) | See the pull request for run results |
| Physical GPU (RX 5700 XT) | `platform/packaging/windows/run_platform_tests.ps1` | **Not yet run** |

## Known limitations

* Platform GEMM throughput is far below Apex Tech; full Sinclair training at Apex speed requires the Apex provider (not yet implemented).
* No native float16 arithmetic kernels; float16 is storage plus float32 compute.
* Embedding backward on Vulkan scans all tokens per vocabulary row (deterministic, O(V·N) comparisons).
* Large single-row reductions use two passes; layer-norm weight gradients reduce rows sequentially per column.
* Data parallelism executes replicas sequentially through the host. Multi-GPU training is not validated.
* Yamanaka has two parts. Its sequence model (`configs/yamanaka.yaml`) uses the same BioGPT architecture with a 25-token amino-acid vocabulary, so `TransformerLM` and `biollm.model_config` can host it; the amino-acid tokenizer is not ported yet. The Yamanaka State engines (v0.2–v0.2.3) are NumPy/scikit-learn statistical pipelines (ridge, ElasticNet, cohort diagnostics), not transformer workloads; no integration was attempted or is claimed.

## Roadmap position

| Release | Scope | Status on this branch |
|---|---|---|
| 0.9.7 | modularization, Apex V3 compatibility, runtime interfaces | Platform modules, runtime/device interfaces and Apex provider + weight interchange implemented; Apex V3 provider itself pending V3 |
| 0.9.8 | compiler integration, tensor infrastructure, backend abstraction | Tensor library and backend abstraction implemented; compiler integration not started |
| 0.9.9 | autograd, nn, SDK, training, Studio | Implemented at developer-preview level; physical validation pending |
| 1.0 | stable APIs, validated training/inference, docs, physical benchmarks, packaging | Not reached |
