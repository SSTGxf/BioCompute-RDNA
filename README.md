# BioCompute-RDNA

<p align="center">
  <img src="https://img.shields.io/badge/TYPE-Training-17b8a6?style=for-the-badge" alt="TYPE Training" />
  <img src="https://img.shields.io/badge/GPU-RX%205700%20XT-64748b?style=for-the-badge" alt="GPU RX 5700 XT" />
  <img src="https://img.shields.io/badge/API-Vulkan%20%7C%20DirectX%2011-2563eb?style=for-the-badge" alt="API Vulkan and DirectX 11" />
  <img src="https://img.shields.io/badge/ARCH-RDNA%201%20%2F%202-22c55e?style=for-the-badge" alt="ARCH RDNA 1 and 2" />
</p>

**Apex Tech 4.2 "Project Phoenix" · hardware-test candidate · [architecture, results and limitations](docs/APEX42-PHOENIX.md)**

One command on Windows (prebuilt package from the *BioCompute Windows hardware-test package* Actions artifact, or a source checkout with Visual Studio C++, Vulkan SDK, CMake and Python):

```powershell
.\Test-Apex42.cmd --quick
.\Test-Apex42.cmd --model 54 --steps 100
.\Test-Apex42.cmd --model 147 --steps 100
.\Test-Apex42.cmd --dual --steps 100     # RX 6950 XT + RX 6700 XT, independent jobs
.\Test-Apex42.cmd --full
```

V4.2 adds a capability-based architecture dispatcher (N10/N21/N22), the GEMM V5 packed-FP16 family with measured, correctness-gated kernel selection, whole-step graph replay for mixed and packed FP16 with GPU-resident loss scaling, and a bounded streaming checkpoint engine. **No V4.2 path has run on a physical Radeon yet**; software-Vulkan and offline-compiler (RGA) results are labelled as such. V4.1 remains selectable: [V4.1 RX 6950 XT and dual-GPU instructions](docs/APEX41.md), `Test-Apex41.cmd`.

Independent Vulkan compute and language-model training research for AMD Radeon RDNA GPUs, with a native transformer runtime, Windows Control Center and reproducible benchmarks. Sinclair from [BioLLM](https://github.com/SSTGxf/BioLLM) is the primary model target.

## DirectX 11 backend — Project Fermi v0.1 (hardware-test candidate)

BioCompute now has a unified compute backend interface with a native **Direct3D 11** backend
(feature level 11_0, HLSL cs_5_0) beside Vulkan, aimed first at legacy GPUs such as the
GeForce GTX 570 (GF110). It ships in the same package: `biocompute_backend.exe` (no Vulkan,
Python, CUDA or VC++ runtime needed), Fermi GEMM kernels F0–F9 with CPU-reference validation,
a memory engine for 1280 MiB cards, Catalyst-compatible kernel tuning, Trinity worker profiles
and a new **Backends / DX11** page in Control Center.

```bat
Test-DX11-Fermi.cmd          :: on the GTX 570 PC: detect GPU, validate, tune, full suite, 30 min stability
Test-DX11-Fermi.cmd -Quick
```

**No DX11 path has run on a physical GPU yet.** Validation so far is offline (kernels executed
via software Vulkan, MinGW build, live loopback Trinity) and CI (real Direct3D 11 code path on
WARP, labelled software). Performance targets (150–1,000 GFLOP/s) are goals, not results.
[Architecture, methodology, validation status and limitations](docs/DX11-FERMI-V01.md).

## Latest physical results — Apex V4.1

Sinclair 54.4M, batch 8, context 128, 1,000 steps per worker.

| GPU / configuration | Precision | Training tok/s | End-to-end tok/s |
|---|---|---:|---:|
| RX 6950 XT solo | Packed FP16 | 24,340 | 23,794 |
| RX 6950 XT paired | Packed FP16 | 24,751 | 24,193 |
| RX 6700 XT paired | FP32 | 17,264 | 16,868 |
| Combined concurrent rates | Mixed workers | **42,015** | **41,062** |

Both paired workers passed. These are independent jobs, not synchronized single-model training; the sum of rates is not the full-workload wall-clock throughput. Synthetic benchmark loss does not establish model intelligence.

[RDNA 2 validation report](docs/RDNA2-VALIDATION-20261228.md) · [Raw 1,000-step logs](evidence/rdna2-validation-20261228/pair-test-1000) · [Phoenix V4.2 notes](docs/APEX42-PHOENIX.md) · [Latest CI and hardware packages](https://github.com/SSTGxf/BioCompute-RDNA/actions)

Historical V3.1, V3, V2.2 and RDNA 4 notes remain in the version history and [changelog](CHANGELOG.md). V4.2 physical Radeon validation is pending; historical performance figures are not current release claims.

## Download and run

### Windows Control Center

The [Windows Actions workflow](https://github.com/SSTGxf/BioCompute-RDNA/actions/workflows/control-center.yml) builds the unsigned **BioCompute-Control-Center.exe**. Sign in with repository access, select the successful run for your exact main commit, scroll to **Artifacts**, download **BioCompute-Control-Center-v0.9.6-candidate**, and extract it.

**The artifact contains the UI only**, not the native compute executables or SPIR-V shaders. To assemble the complete local package, install a current Vulkan SDK with glslc, GPU driver, CMake 3.24+, Visual Studio C++17 build tools and Python 3.12. From a Visual Studio developer PowerShell in the repository root:

```powershell
git pull origin main
.\tools\package_biocompute.ps1
.\package\BioCompute-Control-Center.exe
```

In Control Center, open Settings and select the absolute path of the `package` folder as the build/shader directory. Refresh Hardware inventory, choose the correct Vulkan adapter index, save settings and run the small native smoke test. The EXE is not a driver installer. Physical Windows UI and GPU operation still require testing.

Actions artifacts are temporary, not permanent GitHub Release downloads.

### Build the native engine

```sh
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

Windows Release examples:

```powershell
.\build\Release\biocompute_info.exe
.\build\Release\biocompute_apex_v2.exe 2 4 8 2 2 16 3 build 0 0 .001
```

For single-configuration Linux builds use the executables directly under `build/`. Replace device index 0 as appropriate; CTest defaults to adapter 0. The UI can also run from source with Python Tk and PyYAML: `python tools/control_center.py`.

## Current capabilities

| Component | Version / status |
|---|---|
| BioCompute | **v0.9.8** — hardware-test candidate |
| Apex Tech | **V4.2.0 Phoenix** — opt-in (`apex_v42`); V4.1, V3.1, V3 and V2.2 retained |
| Control Center | **V1** — Windows UI packaged in CI |
| Native Runtime API | **V1** — Python process/CLI interface |
| Radeon RX 5700 XT | Primary physical research target |
| Radeon RX 9070 XT | Experimental candidate profile; physical validation pending |
| DirectX 11 backend | **v0.1 Project Fermi** — hardware-test candidate; physical validation pending |
| BioCompute v1.0 | Not released |

| Area | Implemented in current source |
|---|---|
| Compute | FP32 rectangular and direct-transpose GEMM, aligned vector kernels, legacy Apex candidates, separate packed/native FP16 benchmarks |
| Native training | Configurable multilayer/multihead causal transformer, affine normalization, GELU, dropout, tied embeddings, GPU gradients and AdamW |
| Workflow | Sinclair YAML and BPE import, token corpus training, gradient accumulation, warmup/cosine schedule, held-out loss, periodic checkpoints and safe stop |
| Memory | Device-local pooling, adjacent activation aliasing, scratch reuse, optional recomputation, bounded cached checkpoint staging and explicit allocation limit |
| Optimization | V3 register-blocked GEMMs (vec4 LDS, 4x4-8x8 thread tiles, split-K); correctness-gated tuning with persistent winners, now combinable with graph replay; whole-step graph with GPU-side clipping and AdamW; Catalyst-driven variant sweeps (optional) |
| Precision | Default FP32; V3.1 packed-FP16 GEMMs (FP32 or chunked FP16 accumulation), adaptive loss scaling, nonfinite fallback; cooperative matrix only when measured faster |
| Inference | Native greedy token generation from native checkpoints |
| Desktop | Settings persistence, real runtime controls, training and benchmark launch, reported loss chart and logs |
| Diagnostics | Vulkan adapter inventory, optional driver heap budgets, measured tokens/sec and optional matched LibreHardwareMonitor WMI telemetry |

Native C++/Vulkan execution does not require PyTorch, CUDA or ROCm. Python supplies the frontend, tokenization and orchestration. Apex Tech V2 is a specialized transformer runtime, not a general-purpose PyTorch device or complete replacement for every PyTorch operator.

## Version history

These are documented development milestones, not a claim that each version has a separate GitHub Release asset or tag.

| BioCompute version | Major changes |
|---|---|
| **v0.9.8 candidate** | Apex Tech V4.2 Phoenix: architecture dispatcher, GEMM V5 packed-FP16 family with measured selection, Graph V2 for FP16, Checkpoint Engine V3, hardware probe, one-command evidence package. [Notes](docs/APEX42-PHOENIX.md) |
| **v0.9.7.1 candidate** | Apex Tech V3.1: packed-FP16 GEMMs, cooperative-matrix probe, barrier elision, Catalyst kernel profiles, Apex Compiler V1, Guard, Profiler V2, full Sinclair benchmark, one-command evidence ZIP. [Notes](docs/BIOCOMPUTE-V0971.md) |
| **v0.9.7 candidate** | Apex Tech V3: register-blocked GEMM family, graph replay with tuning, whole-step graph, Apex Adaptive (Catalyst) sweeps, profiler report, single PowerShell hardware-test entry point. [Notes](docs/BIOCOMPUTE-V097.md) |
| **v0.9.6 candidate** | Deep V2.2 attention/gradient fusion, forward/backward graph replay, split-K/ping-pong tuning, cached checkpoint streaming, adaptive precision and kernel diagnostics. [Notes](docs/BIOCOMPUTE-V096.md) |
| **v0.9.5.1 candidate** | RX 9070 XT profile, expanded tuning, opt-in cooperative matrix training and capability diagnostics. [Notes](docs/BIOCOMPUTE-V0951-RDNA4.md) |
| **v0.9.5 candidate** | Apex Tech V2.1 execution, tiled attention, fused optimizer, transfer and descriptor improvements. [Notes](docs/BIOCOMPUTE-V095-DEV.md) |
| **v0.9.4.1** | Native integration, Control Center V1, Runtime API V1, scheduling, gradient accumulation, activation recomputation, checkpoint migration, greedy generation, runtime tuning and experimental mixed precision. [Notes](docs/BIOCOMPUTE-V0941.md) |
| **v0.9.4** | **Apex Tech V2**: configurable multilayer/multihead training, affine normalization, tied embeddings, dropout, direct-transpose vector GEMM, native corpus training and resume. [Notes](docs/APEX-TECH-V2.md) |
| **v0.9.3.1** | 108 precision-specific Apex GEMM shader configurations, including 54 ping-pong additions; split-K, portable BF16/FP8 storage, optional matrix experiments, asynchronous host uploads and tiny resident training prototypes. [Notes](docs/APEX-COMPLETION.md) |
| **v0.9.3** | Project Apex: 54 precision-specific vector GEMM shaders, correctness-gated tuning, cache revalidation, device memory arena and resident forward graph. [Notes](docs/APEX-V093.md) |
| **v0.9.2** | RDNA 1/RDNA 4 capability negotiation, architecture tuning database, new GEMM candidates and matrix capability discovery. [Notes](docs/RDNA4-V092.md) |
| **v0.9.1** | Sustained GEMM endurance runner, optional Windows telemetry and BioGPT bridge throughput tools. [Notes](docs/ENDURANCE-V091.md) |
| **v0.9** | Navi 10 performance laboratory: batched dispatch, 64×32 candidate, subgroup feature gates and three bandwidth paths. |
| **v0.8** | Aligned packed-word loading, shape-specific tuning, timing distributions, bandwidth profiler and JSON evidence. |
| **v0.7** | Register-blocked 16×32 and 32×32 GEMM candidates and precision/epilogue parity. |
| **v0.6** | Native linear C ABI and optional PyTorch autograd bridge. |
| **v0.5** | GPU MLP training smoke, transpose, gradients, SGD and AdamW. |
| **v0.4** | Fused linear/bias/ReLU, GELU, residual, softmax and non-affine layer normalization. |
| **v0.3** | Packed binary16 input storage and feature-gated native half multiplication with FP32 accumulation. |
| **v0.2** | Device-local buffers, staging, rectangular GEMM and copy bandwidth. |
| **v0.1** | Original square FP32 Vulkan benchmark. |

Apex Tech is versioned independently of BioCompute. v0.9.3.2 was used in planning, but a separate released source milestone under that number is not established by the available repository history; the documented Apex Tech V2 implementation is v0.9.4.

## Validation

### Current validation status

Apex V4.2 is a hardware-test candidate. See the [Phoenix report](docs/APEX42-PHOENIX.md) for software Vulkan and offline compiler evidence, and the [RDNA 2 report](docs/RDNA2-VALIDATION-20261228.md) for physical V4.1 evidence. The following older CI and hardware results are retained for historical comparison.


The [v0.9.4.1 CI run](https://github.com/SSTGxf/BioCompute-RDNA/actions/runs/49102715147) for commit [17c6036](https://github.com/SSTGxf/BioCompute-RDNA/commit/17c6036cf57e7fcfdc0817392fe6b3a4fc6756d0) completed successfully:

- **90 CTest cases: 88 passed, zero failed, two skipped** (unsupported requested subgroup sizes).
- Independent small-model PyTorch parity for logits, gradients and optimizer updates passed.
- Native integration, checkpoint resume, device inventory, legacy bridge and benchmark/tuning evidence checks passed.
- [Windows Control Center packaging](https://github.com/SSTGxf/BioCompute-RDNA/actions/runs/49102715169) succeeded and uploaded an EXE.

The numerical CI uses Mesa Lavapipe software Vulkan. Packaging is not a physical desktop UI or GPU test. These results do not establish full Sinclair correctness, Navi 10 throughput, thermal stability or time to equal validation loss.

### Physical RX 5700 XT validation — December 13, 2026

The collaborator's physical-card evidence is tracked separately from software Vulkan CI.

| BioCompute version | Physical tests passed | Duration |
|---|---:|---:|
| v0.9.3 | 75/75 | 21.64 s |
| v0.9.3.1 | 84/84 | 22.65 s |
| v0.9.4 / Apex Tech V2 | 88/88 | 24.64 s |
| v0.9.4.1 | Operator-reported 1,000-step Sinclair training PASS; not a full regression-suite count | 1,047.83 s reported |

**Apex batched GEMM — 1024 cube, batch 16**

| Version | FP32 GFLOP/s | Native FP16 GFLOP/s |
|---|---:|---:|
| v0.9.3 | ~1,988 (control) | ~1,699 (config 8) |
| v0.9.3.1 | Not captured | Not captured |
| v0.9.4 | 1,942.073 (control) | **2,031.488 (config 28)** |

Both captured releases reportedly passed both precision modes. v0.9.4 FP16 achieved 1.504× its same-run control; FP32 retained the legacy control. The single-dispatch FP32 record remains 1,396.501 GFLOP/s at v0.9.2. These are distinct benchmark categories. The v0.9.3 single-dispatch results were 1,375.869 FP32 and approximately 1,162 native FP16 GFLOP/s.

Temperature, power, sustained clocks, utilization, VRAM usage and overclock status were not captured. These historical runs did not establish full Sinclair training or a matched T4 comparison; later V4.1 physical Sinclair results are listed above. No additional telemetry installation or endurance run without Seth's explicit authorization.

[Full physical evidence packet, configurations and limitations](docs/RX5700XT-PHYSICAL-EVIDENCE-20261213.md).

### Historical RX 5700 XT performance

Collaborator-reported historical GEMM measurements recorded in the engineering notes; raw hardware evidence was not independently reproduced.

| Version | FP32 GFLOP/s | Native FP16 GFLOP/s |
|---|---:|---:|
| v0.6 | 699.643 | 628.445 |
| v0.8 | 866.900 | 1,166.350 |
| v0.9 | 866.424 | 1,164.907 |
| v0.9.2 | 1,396.501 | 1,221.341 |

The v0.9 16-pass transfer test reported **145.134 GB/s effective read+write**. This is not a direct measurement of external VRAM bus bandwidth. Later batched dispatch measurements use a different timing scope and cannot be treated as isolated kernel speedups.

Sources: [Navi 10 research](docs/RDNA1-5700XT-RESEARCH.md), [Endurance notes](docs/ENDURANCE-V091.md), [Apex baseline](docs/APEX-V093.md). The separately reported full Sinclair training baseline is documented in the v0.9.5 engineering notes; no superiority over Tesla T4 is established.

Native FP16 benchmark multiplication rounds the product to binary16 before FP32 accumulation. The experimental mixed training path instead unpacks binary16 operands and uses FP32 FMA. Unsupported native FP16 benchmark modes explicitly skip. Neither mode implies tensor-core acceleration.

## Sinclair native training

The runtime accepts Sinclair's target architecture: 10 layers, 10 heads, width 640, context 128, vocabulary 8,000 (54,419,200 parameters). Full-scale 54.4M execution has passed physical V4.1 testing; V4.2 physical validation and real-corpus model quality remain separate gates. Microbatch size is limited to 8 and at most 1,024 tokens; gradient accumulation supports larger effective batches. Existing YAML batch sizes outside the runtime limits must be adjusted.

```powershell
python tools/biocompute_cli.py encode tokenizer.json train.txt train.u32
python tools/biocompute_cli.py encode tokenizer.json val.txt val.u32
python tools/biocompute_cli.py train --config path/to/sinclair.yaml --build build --train train.u32 --val val.u32 --output run.bin
```

YAML import requires PyYAML. Use the same saved tokenizer for both corpora, with a genuine independent validation split. Offline migration from an existing trusted PyTorch checkpoint is available with `python tools/biocompute_cli.py convert checkpoint.pt initial-weights.bin` (requires PyTorch only for conversion). Pass the weights with `--initial` to start a fresh native run; the PyTorch optimizer state is not imported. Native checkpoints preserve native optimizer moments and step and support `--resume`.

See [v0.9.4.1 engineering notes](docs/BIOCOMPUTE-V0941.md) for the full command syntax, generation, settings and recovery instructions.

### Legacy PyTorch bridge

The original optional C ABI / Python autograd bridge remains available under `python/biocompute.py`. It accelerates selected FP32 linear operations and retains original parameters and tied weights. Other operations and the PyTorch optimizer remain on CPU, with per-call transfers; larger or unsupported layers may remain on CPU. This is separate from native training. BioLLM's default training backend has not been changed.

## Benchmark and profiling tools

| Tool | Purpose |
|---|---|
| biocompute_engine / biocompute_train | Original compute and synthetic training validation |
| biocompute_tune / biocompute_apex | Correctness-checked GEMM candidate timing |
| biocompute_bandwidth / biocompute_stream | Effective read/write bandwidth tests |
| biocompute_endurance | Sustained GEMM testing |
| tools/benchmark_rdna.py / tools/profile_navi.py | Reproducible benchmark evidence |
| tools/apex_tune.py / tools/apex_validate.py | Candidate discovery and validation |
| tools/endurance_report.py | Optional matched physical telemetry and endurance evidence |
| biocompute_info | Adapter inventory and supported memory budget reporting |
| biocompute_apex_v3_gemm | V3 kernel validation, Sinclair GEMM benchmark, single-variant evaluation |
| tools/run_apex_v31_hardware_tests.ps1 | One-command V3.1 hardware test producing an evidence ZIP (V3 script retained) |
| tools/sinclair_benchmark.py / tools/apex_compiler.py | Matched full-Sinclair arms with gates / Apex Compiler V1 |
| tools/catalyst_adapter.py / tools/apex_profile_report.py | Correctness-gated variant sweeps and Catalyst configs / JSON profiler report |

Use the linked version-specific notes for exact arguments. No tool automatically overclocks hardware. Telemetry requires the operator to match the physical sensor adapter to the Vulkan adapter; absent sensors are not fabricated.

## Remaining gates before v1.0

- Validate the full Sinclair architecture on physical RX 5700 XT, including forward/backward and real-corpus 100/1,000-step training.
- Compare validation loss and time to equivalent learning against PyTorch using matched data, configuration and precision.
- Verify sustained hardware stability, Windows UI/runtime operation, checkpoint recovery and measured training throughput.
- Complete general reusable allocation, dynamic memory-budget management, persistent tuning-winner validation, native FP16 training arithmetic and dynamic loss scaling as appropriate.
- Integrate the validated backend into BioLLM's own UI/training workflow. Split-K and wavefront overrides are not currently native training controls.

**BioCompute v0.9.4.1 is a developer preview, not v1.0.** Existing benchmark and bridge paths are retained. RX 9070 XT development has resumed with an opt-in profile and experimental matrix training; physical verification remains pending.

## Engineering documentation

- [Apex Tech V4.2 — Project Phoenix (architecture, compatibility, methodology, limitations)](docs/APEX42-PHOENIX.md)
- [Offline RGA analysis of all GEMM kernels, gfx1010/gfx1030/gfx1031](docs/evidence/phoenix-rga-20261228.md)
- [Apex Tech V4.1 — RX 6950 XT and dual-GPU tests](docs/APEX41.md)
- [BioCompute v0.9.7.1 — Apex Tech V3.1 and one-command hardware test](docs/BIOCOMPUTE-V0971.md)
- [BioCompute v0.9.7 — Apex Tech V3 and physical test procedure](docs/BIOCOMPUTE-V097.md)
- [BioCompute v0.9.4.1 — installation and native integration](docs/BIOCOMPUTE-V0941.md)
- [Apex Tech V2 — architecture and validation](docs/APEX-TECH-V2.md)
- [Apex v0.9.3.1 — expansion](docs/APEX-COMPLETION.md)
- [Project Apex v0.9.3](docs/APEX-V093.md)
- [RDNA architecture tuning v0.9.2](docs/RDNA4-V092.md)
- [Endurance and telemetry v0.9.1](docs/ENDURANCE-V091.md)
- [RX 5700 XT research and historical benchmarks](docs/RDNA1-5700XT-RESEARCH.md)

- [Physical RX 5700 XT evidence — December 13, 2026](docs/RX5700XT-PHYSICAL-EVIDENCE-20261213.md)
