# BioCompute Platform changelog

Entries describe what exists in the source tree. Release milestones are declared only when their requirements are met; see `docs/PLATFORM-ARCHITECTURE.md` for validation levels.

## BioCompute Platform 0.9.7-dev — branch `biocompute/platform-next` (unreleased)

Added (no Apex Tech source, shader, test or tool changed):

- **Runtime**: operation registry and dispatcher with per-backend kernels, acceleration-provider hook (Apex Tech integration point), F16→F32 promotion, CPU capability fallback with allow/warn/error policy, per-op profiling, traced execution graphs with replay on new shapes, structured error codes, version and ABI constants.
- **Tensor**: strided tensors and views, broadcasting, batched/strided matmul, elementwise, reductions, softmax, concatenation, device transfers; float32, float16 (storage), float64, int32, int8.
- **Autograd**: reverse-mode engine, gradient accumulation, `retain_grad`, `grad()`, detach/no-grad, in-place safety, memory-aware release of saved tensors, float64 finite-difference `gradcheck`.
- **NN**: Linear, Embedding, LayerNorm, RMSNorm, Dropout (device-independent counter-hash masks), GELU/ReLU/SiLU, Softmax, Sequential, MultiheadAttention with KV cache, TransformerBlock, Sinclair-compatible TransformerLM; custom layer registry.
- **Train**: fused AdamW/SGD, BioLLM warmup-cosine schedule, device-side gradient clipping, dynamic loss scaling, datasets and loaders, Trainer with accumulation, validation, JSONL metrics, CRC-checked atomic checkpoints, exact resume and safe interruption.
- **Inference**: sampling (greedy, temperature, top-k, top-p), KV-cached batched streaming generation, model bundles, INT8 weight-only quantization (INT4: interface only, raises Unsupported).
- **Device**: backend interface with CPU reference backend and Vulkan backend (run-time loader, embedded SPIR-V, caching allocator, lazy two-frame submission, timestamps, device-loss recovery, memory limits, kernel registration/dispatch, interop handles).
- **Distributed foundations**: enumeration, measured transfer model, partitioning, placement, host-mediated data parallelism (sequential; multi-GPU not validated).
- **SDK**: C++ API, stable C ABI v1, Python package (`platform/python/biocompute`), `python -m biocompute` diagnostics, examples.
- **Native CLI** `biocompute_lm`: PyTorch-free Sinclair-architecture training/inference, Apex V2 initial-weight import/export.
- **BioLLM integration**: Sinclair tokenizer (exact match with BioLLM's tokenizer), YAML config import, optional PyTorch checkpoint migration.
- **Studio** (`tools/studio`): modular desktop app over the SDK and CLI; launches Control Center V1 unchanged.
- **Build/CI**: root CMake builds `platform/` (opt-out `BIOCOMPUTE_BUILD_PLATFORM`), MinGW cross-build of a self-contained Windows DLL, prebuilt-kernel option, `.github/workflows/platform.yml`.

Validation: CPU reference and Mesa Lavapipe software Vulkan only. Physical RX 5700 XT validation pending (`platform/packaging/windows/run_platform_tests.ps1`).

## Earlier versions

BioCompute v0.1 through v0.9.6 (Apex Tech V2.2) are documented in `README.md` and `docs/`.
