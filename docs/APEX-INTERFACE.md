# BioCompute ↔ Apex Tech interface

BioCompute (the platform) and Apex Tech (the acceleration engine) are developed in parallel. This document is the contract between them, so either side can change internally without breaking the other.

## Ownership

| Area | Owner | Files |
|---|---|---|
| Apex Tech V2.x / V3 kernels, executables, Control Center V1, `ci.yml` | Apex Tech development | `src/`, `shaders/`, `tests/`, `tools/` (existing), `.github/workflows/ci.yml` |
| Platform runtime, SDK, Studio, `platform.yml` | BioCompute platform | `platform/` (including `platform/CHANGELOG.md`), `tools/studio/`, `tools/build_studio.ps1`, `.github/workflows/platform.yml`, `docs/PLATFORM-*.md`, this file |
| Shared | both | root `CMakeLists.txt` (the platform adds one `add_subdirectory` block right after `enable_testing()`), `README.md` (the platform appends one section at the end); the root `CHANGELOG.md` belongs to the Apex Tech branch |

The platform branch changes no Apex source, shader, test or tool. Apex V2.2 executables build and pass their 93 CTest cases unchanged with the platform enabled (91 passed, 2 subgroup-size skips, identical to `main` on Lavapipe).

## Integration point 1: acceleration providers (in-process)

```cpp
class AccelerationProvider {
    virtual std::string name() const;            // "apex-tech"
    virtual std::string version() const;         // "3.0.0"
    virtual bool accepts(const std::string& op, const std::vector<Tensor>& inputs, const Attrs&) const;
    virtual std::vector<Tensor> run(const std::string& op, const std::vector<Tensor>& inputs, const Attrs&);
};
bc::register_provider(DeviceKind::Vulkan, std::make_shared<ApexProvider>());
```

* Consulted before built-in kernels for every dispatched op on that device kind. `accepts` decides per shape/dtype (for example Apex-tuned GEMM for `matmul` when M, N, K match a validated configuration). Returning `false` leaves the reference kernel in charge, so partial coverage is safe.
* Ops and their attributes are listed by `bc.ops()` / `registry().to_json()`. Candidate ops for Apex: `matmul` (strided, batched), `layer_norm` / `layer_norm_backward`, `softmax_last` / `softmax_backward`, `cross_entropy_rows` / `_backward`, `adamw_`, `embedding_backward`, `unary` with `fn=gelu`.
* Outputs must match the reference within the tolerances in `platform/tests` (validated by running the device parity tests with the provider registered).

### Running Apex kernels on BioCompute's stream (preferred)

```cpp
auto backend = bc::get_backend(Device::parse("gpu:0"));
backend->register_kernel("apex_v3_gemm_64x64", spirv_words);   // compiles a pipeline
backend->dispatch("apex_v3_gemm_64x64", {&bufA, &bufB, &bufC}, &push, sizeof push, gx, gy, gz);
```

Kernels use descriptor set 0 with up to 8 storage buffers and 128 bytes of push constants (`kVkBindings`, `kVkPushBytes`). Dispatches join BioCompute's batched command stream with full barriers, so ordering, memory lifetime and timestamps work without extra synchronization. Tensor buffers come from `tensor.storage()->buffer`; element offsets from `tensor.offset()`.

### Sharing the Vulkan device (advanced)

`biocompute/vulkan_interop.hpp` returns `VkInstance`, `VkPhysicalDevice`, `VkDevice`, queue family and `VkBuffer` handles. Callers recording their own command buffers must call `synchronize()` first and must not free BioCompute buffers.

## Integration point 2: weight interchange (out-of-process)

The Apex V2 executables accept initial weights through the `initial_weights=` option (format written by `tools/biocompute_cli.py convert`: float32 tensors concatenated in a fixed order, no header). The platform reads and writes exactly that order:

```
biocompute_lm apex-export --model model.bcpt --out initial.bin      # platform -> Apex V2.x
biocompute_lm apex-import --weights initial.bin --config model.json --out model.bcpt
```

Python: `bc.biollm.write_apex_weights(path, model)`, `bc.biollm.read_apex_weights(path, config)`. The CLI end-to-end test checks that export followed by import reproduces greedy generation exactly. Apex native training checkpoints (`BTC2` header, Apex optimizer layout) are not converted; optimizer state starts fresh across the boundary.

## Compatibility rules

* **Apex V2.2**: untouched; interchange through initial weights.
* **Apex V3**: integrate as a provider. Version the provider (`version()`), keep op names/attributes as listed by the registry, and add any new fused op as a new registry entry with a CPU reference kernel and a backward formula so autograd and fallback keep working.
* **ABI**: providers are C++ in-process components linked against the platform's C++ API. The C ABI (`biocompute.h`) is for hosts such as Python; it does not expose provider registration in ABI v1.
* **Catalyst**: an automated optimizer would target the same provider/`register_kernel` surface. It is not integrated on this branch.
