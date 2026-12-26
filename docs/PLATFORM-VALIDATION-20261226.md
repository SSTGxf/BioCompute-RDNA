# BioCompute Platform validation record — December 26, 2026

Environment: cloud sandbox, 2 vCPU Intel Xeon @ 2.10 GHz, 7 GiB RAM, Ubuntu 24.04, GCC 13, Python 3.13, **no GPU**. "gpu:0" below is **Mesa Lavapipe (llvmpipe, LLVM 20.1.2), software Vulkan 1.4**. Nothing here measures RX 5700 XT behaviour or performance.

## Regression and unit tests

| Suite | Result |
|---|---|
| Existing Apex Tech CTest (root build, Lavapipe) | 93 cases: 91 passed, 2 skipped (subgroup 32/64 unsupported), 0 failed — identical to `main` before the platform was added |
| Platform native tests (`bc_platform_tests`) | 37 tests on cpu:0 (3 device-only tests skip on CPU) + 15 `dev_*` tests on gpu:0: all passed |
| Platform examples + CLI end-to-end | 4 passed (CLI on cpu and gpu:0: train, exact resume, export, streamed generation, KV-cache equivalence, Apex V2 weight round trip) |
| Python SDK (numpy references, BioLLM tokenizer equality) | 14 passed on cpu, 14 passed on gpu:0 |
| Studio core (headless) | 10 passed |
| Full root CTest | 150 cases, 0 failed (5 skips listed above) |

Gradients: every differentiable operation passes float64 central-difference checks; a transformer-style graph's gradients on gpu:0 match the CPU reference within 2e-5 absolute / 2e-4 relative.

## Sinclair on the real BioLLM corpus (CPU reference backend)

Corpus `data/corpus.txt` (3,732,306 bytes) encoded with the Sinclair tokenizer (`model/sinclair-v0.1/tokenizer.json`, 8,000 tokens): 834,699 tokens; 792,965 train / 41,734 validation (val_frac 0.05). Tokenization matched BioLLM's own `BPETokenizer` exactly on the first 200,000 characters.

**Reduced configuration** (2 layers, 4 heads, width 128, context 128, vocab 8,000; 1,436,416 parameters), `biocompute_lm train`, batch 8, AdamW (0.9, 0.95), lr 3e-4 → 3e-5 warmup-cosine, 150 steps:

| Step | Train loss | Validation loss (4 batches) |
|---:|---:|---:|
| 10 | 8.906 | |
| 50 | | 7.612 |
| 100 | | 6.934 |
| 150 | 7.108 | 6.756 |

About 880 tokens/s on 2 CPU threads; 215 s wall time. A 24-token sample after 150 steps contains mostly frequent tokens (expected this early).

**Full Sinclair architecture** (10 layers, 10 heads, width 640, context 128, vocab 8,000; 54,419,200 parameters, matching BioLLM), 3 steps, batch 8: losses 9.038, 9.045, 8.390 (initial ≈ ln 8000 = 8.99); 42–72 s per step on 2 CPU threads; validation loss after step 3: 7.985 (1 batch); peak host memory reported by the CPU backend 1.62 GB. This confirms the native path executes the full architecture end to end without PyTorch. It says nothing about GPU throughput.

## Windows build

Cross-compiled with MinGW-w64 GCC 13 (posix threads): `biocompute.dll` imports only KERNEL32 and msvcrt; executables additionally import `biocompute.dll`. **Not executed**: Wine in the sandbox failed to start (`free(): invalid pointer` even for `cmd /c echo`). Windows execution is covered by the MSVC CI job (CPU tests) and must be confirmed on the physical machine with `run_platform_tests.ps1`.

## GitHub Actions (commit d5010cc, run 51988827294)

| Job | Result |
|---|---|
| linux-lavapipe (Ubuntu 24.04, Mesa 25.2.8 Lavapipe) | 57/57 platform tests (3 device-only skips on CPU), SDK selftest and quickstart on gpu:0 passed |
| linux-cpu-only (`BIOCOMPUTE_WITH_VULKAN=OFF`) | 37 CPU tests passed (3 device-only skips) |
| windows-mingw-package | Windows x64 package artifact built |
| windows-msvc (windows-latest, MSVC, prebuilt kernels) | 56 tests: all CPU tests, examples and CLI end-to-end passed; GPU tests skipped (no GPU on hosted runners) |
| BioCompute Vulkan CI (existing `ci.yml`, root build incl. platform) | passed |

The first CI run (commit 35fe0a5) crashed once in `platform.gpu.dev_module_to_device_keeps_identity` on the 4-core runner, without output, and could not be reproduced locally (30/30 passes; clean under AddressSanitizer/UBSan). Commit d5010cc made Vulkan teardown safe during process exit and the runner flush its output; the next run passed. If the crash recurs, the flushed `RUN`/`PASS` lines will show whether it happens during the test or at exit.

## Not validated

Physical RX 5700 XT (correctness, throughput, memory, stability), RX 9070 XT, native Windows runtime, Studio rendering on Windows, multi-GPU, INT8 accuracy on a trained Sinclair model, Apex Tech provider (not yet written).
