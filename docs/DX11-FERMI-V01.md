# BioCompute native DirectX 11 backend v0.1 — Project Fermi (hardware-test candidate)

**Status: hardware-test candidate. Nothing in this release has run on the GTX 570 (or any
physical GPU through Direct3D 11) yet.** No benchmark figure in this document is a GTX 570
measurement. Every result is labelled by where it came from:

| Label | Meaning |
|---|---|
| **offline** | Linux development machine: unit tests, the CPU reference backend, the HLSL kernels compiled to SPIR-V with glslang and executed on Mesa lavapipe (software Vulkan), a MinGW cross-compile of the D3D11 backend, and a live loopback Trinity host + worker. Proves logic and numerics, never GPU speed. |
| **CI (software)** | GitHub Actions. Linux: everything above on lavapipe. Windows: the real Direct3D 11 code path on **WARP** (Microsoft's software rasterizer, explicitly requested with `--allow-software` and labelled `software` in every result), the real HLSL `cs_5_0` compiler (`d3dcompiler_47`), the packaged launcher in a CI smoke mode. |
| **physical** | `Test-DX11-Fermi.cmd` on the i7-4790 / GTX 570 node. Pending. |

One BioCompute, multiple backends: the DX11 backend is a component of this repository and
of the existing package, not a separate product. The Apex Vulkan runtime (V4.2 Phoenix, V4.1,
V3.1 …), its executables, shaders, checkpoints and tests are unchanged.

## First physical run (GTX 570, driver 388.13, 2026-12-28)

Partial, operator-reported from a screenshot. Full evidence zip not yet returned.

- Direct3D 11 selected `NVIDIA GeForce GTX 570` (adapter 1); software adapters were not used.
- **CPU-reference validation and memory tests passed on the physical GPU**, including the
  row-chunked TDR path (5 dispatches). DirectCompute execution on the GTX 570 is established.
- **GPU timestamp queries do not bracket compute work on this driver**: a 1024³ GEMM
  reported 0–1 timer ticks, which gave `inf` and 67,108,864 GFLOP/s. No throughput from that
  run is valid. Fix: every timed call now also waits on an event query (signalled after all
  earlier GPU work completes). Timestamps that don't fit that host-measured time are discarded,
  and the host time is used, labelled `timing_source: host-event` (an upper bound on GPU time,
  including submission latency). Any result above the stated peak is rejected (`timing-invalid`)
  and never cached.

## Run it on the GTX 570 node

From the **BioCompute-DX11-Fermi-hardware-test-package** Actions artifact (or the full
package; both contain the same `biocompute_backend.exe`), on the i7-4790:

```bat
Test-DX11-Fermi.cmd               :: validation, memory tests, tuning, full suite, 30 min stability
Test-DX11-Fermi.cmd -Quick        :: quick suite, 5 min stability (about 15 minutes)
Test-DX11-Fermi.cmd -SkipStress
```

It needs nothing else: no Python, Vulkan runtime, CUDA or Visual C++ redistributable
(`biocompute_backend.exe` imports only `d3d11.dll`, `dxgi.dll` and Windows system DLLs; CI
fails the build otherwise). It picks the Direct3D 11 adapter whose name contains "GTX 570"
from vendor 0x10de, never the Intel HD 4600 and never WARP, and stops with the adapter list
if it cannot find it. Send back the `fermi-evidence-<time>.zip` it prints (logs, JSON, CSV,
Markdown summary, adapter and driver identity, `nvidia-smi` snapshots where available).

Nothing changes clocks, voltages, fans, power limits, firmware or drivers. Over Remote
Desktop, Windows may hide the GPU from the session; if the adapter is missing, enable the
group policy *Use hardware graphics adapters for all Remote Desktop Services sessions*. The
scope reports the GTX 570 is detected through RDP; actual DirectCompute execution is what this
run establishes.

## Architecture (Phase 1)

```mermaid
flowchart LR
  CLI["biocompute_backend CLI<br/>Control Center · Catalyst · Trinity"] --> REG["Registry<br/>discovery · ranking · selection"]
  REG --> DX["Direct3D 11 backend<br/>FL 11_0 · cs_5_0"]
  REG --> VK["Vulkan backend (portable)<br/>run-time loader · SPIR-V from the same HLSL"]
  REG --> CPU["CPU reference backend"]
  DX & VK & CPU --> MEM["Memory engine<br/>budget · pool · offload · chunking"]
  DX & VK --> K["Fermi kernels F0–F8<br/>F9 selection · tuning cache"]
  APEX["Apex V4.2 Vulkan runtime<br/>(unchanged executables)"]
```

`src/backend/backend.hpp` is the shared interface: adapter and capability discovery,
automatic and manual backend selection, explicit adapter selection (`--adapter 1`,
`--adapter "GTX 570"`, `vendor:10de`, `device:1086`, `luid:…`, `warp`), buffers, synchronous
and asynchronous readback, dispatch, synchronisation, GPU timing and memory statistics. A
CUDA or other CPU backend is one more implementation of `ComputeBackend` plus one factory in
`registry.cpp`.

Automatic selection ranks hardware before software, discrete before integrated, larger
dedicated memory first, then Vulkan before DX11 on the same device (so a Radeon keeps the
Vulkan path). Software adapters are never chosen without `--allow-software`; a request that
matches only a software adapter fails with the adapter list instead of falling back.

What is deliberately not unified in v0.1: the Apex training runtime keeps its own specialised
executables (`biocompute_apex_v2` …). Routing them through this interface would mean
rewriting working Vulkan code, which the scope rules out. The unified Vulkan backend runs the
portable Fermi kernels (and serves as the Linux CI vehicle for them); it is not the Radeon
performance path.

## Direct3D 11 foundation (Phase 2) — `src/backend/dx11_backend.cpp`

| Requirement | Implementation |
|---|---|
| Adapter enumeration | DXGI 1.1 `EnumAdapters1`: name, vendor/device/subsystem/revision, dedicated and shared memory, LUID, UMD driver version (shown as NVIDIA marketing version, e.g. 388.13) |
| Physical GPU selection | device created on the selected `IDXGIAdapter1` with `D3D_DRIVER_TYPE_UNKNOWN`; never `D3D_DRIVER_TYPE_HARDWARE` defaults |
| Feature level | requests 11_1 then 11_0; refuses anything below 11_0 |
| Shader compile and cache | `D3DCompile` (`d3dcompiler_47.dll`, loaded at run time) for `cs_5_0`, `O3`; HLSL embedded in the binary; bytecode cached on disk keyed by source hash, macros and target |
| Buffers and views | raw (`ByteAddressBuffer`) buffers with SRV/UAV views, so kernels can use 16-byte `Load4` |
| Constants | one dynamic constant buffer, `WRITE_DISCARD` per dispatch |
| Hazards | all CS SRV/UAV slots cleared before binding and after each call; output aliasing an input is rejected |
| GPU timing | `TIMESTAMP_DISJOINT` + two `TIMESTAMP` queries, checked against a host-timed event query (GPU idle -> completion); implausible timestamps (seen on GTX 570 / 388.13) fall back to the host event time, labelled per result; disjoint samples discarded |
| Staging and readback | persistent staging pool (upload and readback), reuse gated by event queries; `download_async` / `readback_ready` / `readback_take` |
| Persistent allocation | memory engine pool (below); buffers recycled across calls |
| Device removal | `DXGI_ERROR_DEVICE_REMOVED/RESET/HUNG` mapped to `DeviceLost` with `GetDeviceRemovedReason`; `recover()` recreates the device on the same adapter, invalidates every pre-loss buffer handle and reuses cached bytecode; buffers created afterwards work (unit-tested after the independent review found they did not). Benchmarks record the event, mark the case and continue; not yet exercised by a real TDR |
| TDR safety | dispatches split into row chunks of at most `--max-gflop-per-dispatch` (default 4 GFLOP), each flushed separately (Fermi is preempted only between DMA buffers), so no single submission approaches the 2 s watchdog, even for F0 at 4096³. Untested on Fermi; lower the limit if a TDR is seen |
| RDP / no session | no window, swap chain or display dependency; see the RDP note above |
| No silent WARP | WARP / Basic Render Driver flagged `software`, refused unless `--allow-software`; `--require-hardware` makes it fatal; results carry `validation_class` |

## Fermi Kernel Engine V1 (Phase 3) — `shaders/dx11/`

C = act(A·B + bias), FP32, row-major, any M, N, K (guarded loads and stores, aligned
`Load4` only where the row is 16-byte aligned).

| ID | Kernel | Configuration |
|---|---|---|
| F0 | reference, one thread per output, global loads | 16×16 threads |
| F1 | shared-memory tiling | 8×8, K slice 8 |
| F2 | shared-memory tiling | 16×16, K slice 16 |
| F3 | rectangular tiling, 32 columns per warp row | 32×8, K slice 16 |
| F4 | register-blocked | 64×64 tile, 4×4 per thread, 256 threads, BK 16 |
| F5 | F4 + vectorized `float4` global loads | |
| F6 | F5 + fully unrolled accumulation | |
| F7 | F6 + double-buffered shared tiles with register prefetch (one barrier per K slice) | 16.6 KB shared |
| F8 | F7 with fused bias + GELU/ReLU epilogue, compared with F7 + separate epilogue pass | |
| F9 | automatic per-shape selection: tuning cache entry for this exact GPU, driver and kernel version, else a heuristic over kernels validated on this device; the choice is revalidated on the shape before timing | |

GF110 considerations built into the template (`fermi_gemm_rb.hlsl`): a strided
thread-to-output mapping so a warp reads one or two consecutive shared words per step
(broadcast/conflict-free on 32 four-byte banks) and writes 128-byte contiguous C segments;
A stored k-major with a configurable pad against transposing-store bank conflicts; the
standard search space keeps 4–32 accumulators per thread (GF110 allows 63 registers per
thread, so 8×8 register blocks would spill and appear only in the exhaustive space); shared memory ≤ 32 KB (cs_5_0) and
the tuner's standard space keeps 64–256 threads per group for occupancy on 16 SMs with 48 KB
shared and 32 K registers each. These are design inputs; which configuration wins on the
GTX 570 is what the tuner measures.

**Correctness gate.** Before any timing, the output buffer is filled with NaN, the kernel
runs once and the result is compared with a double-precision CPU reference using a per-element
rounding bound (8·√K·ε·Σ|a·b| + 1e-6). At the small K of the validation shapes (≤ 260) this
catches a single wrong or missing product term; at K in the thousands a single missing term can
hide inside rounding noise (an independent check measured 5 % undetected at K = 1024, 23 % at
K = 4096), while tile-, K-tail- and indexing-class bugs are still caught. That is why `validate`
uses small-K, non-aligned shapes, plus a row-chunked pass of every kernel (5–17 dispatches per
call) for the TDR chunking path. The output of the last timed call is validated again, so a
kernel that is right once and wrong under repetition is reported `unstable`. Shapes up to 2³¹
multiply-adds are checked completely; larger ones check every column of at least 96 rows
including all tile boundaries. A kernel that fails, or produces a non-finite value, is never
eligible for F9 or the cache.

**GELU overflow (found by Windows CI).** The first CI run on WARP produced NaN in the fused
GELU for large pre-activations: the Direct3D compiler lowers `tanh` to an exponential ratio that
overflows to inf/inf. Software Vulkan did not show it. The epilogue now uses the saturating form
1 − 2/(e^{2u}+1) with a clamped argument; the same lowering applies on real D3D11 GPUs.

## Memory engine (Phase 4) — `src/backend/memory.cpp`

Configurable budget (`--budget-mib`, default 1024 MiB), further capped at dedicated VRAM minus
128 MiB driver reserve and at 90 % of the OS video-memory budget when DXGI 1.4 reports one; a
persistent pool with best-fit reuse (64 KiB granularity, ≤ 25 % waste), per-tag tracking,
eviction of cached blocks before failing, one retry after releasing the cache when the
driver refuses an allocation, peak in-use and peak total reporting, `HostOffload`
(stash/restore device buffers in host memory) and `chunked_gemm`, which plans row and column
panels so a GEMM larger than the budget runs through device panels with B column panels
packed on the host. Staging buffers live in system memory and are reported separately.

`biocompute_backend memtest` checks the budget ceiling, pool reuse, recovery after an
allocation failure, peak reporting, host offload round-trip, asynchronous readback, chunked
GEMM under a 1 MiB budget and TDR dispatch chunking.

## Catalyst (Phase 5) — `tools/catalyst_dx11.py`, `biocompute_backend tune`

Every configuration of the standard space (819) was executed offline on two non-aligned shapes
with fused bias + GELU on software Vulkan: zero numerical rejections. (That run also exposed a
tuner that kept every compiled pipeline resident until lavapipe crashed; candidates are now
released after measurement.)

Tunable: thread-group shape (via tile ÷ register block), tile dimensions, K slice, register
blocking, loop unrolling, vector loads, shared-memory padding, double buffering and the
fused epilogue. Search spaces: `quick` (7 built-ins + 24), `standard` (≈820 configurations
within GF110-oriented limits), `exhaustive` (≈8 100). Each candidate runs in its own process
(a crash, TDR or compile failure rejects that candidate only) and must pass, in order:
compiles, correct, stable (relative MAD ≤ 5 %), faster than the best built-in by ≥ 3 %, and
reproducible in fresh interleaved processes (drift ≤ 10 %). Winners are written to a
tab-separated kernel cache keyed by backend, vendor, device, driver version, kernel source
version, M×N×K and epilogue — the same file the runtime's F9 reads and
`biocompute_backend tune` writes. `plan` emits a Catalyst `--app-benchmark` configuration
(fixed F7 vs the cached winner) so Catalyst's own paired benchmarking can confirm it.
Results: `sweep.json`, `winners.json`, `candidates.csv`. The Catalyst repository itself is not
modified.

## Trinity (Phase 6) — `tools/trinity_bridge.py`

Trinity's authentication and security model are untouched: the bridge opens no ports, holds
no credentials (it calls Trinity's own CLI with the operator's `control.json`), and workers run
only BioCompute profiles their owner approved locally with fixed absolute arguments.

1. On the GTX 570 node: `python tools/trinity_bridge.py profiles --package <dx11 package> --peak-gflops 1530.4 --out frag.json`,
   review it, merge `profiles` into that worker's private Trinity config, restart the worker.
   Profiles: capabilities, validate, memtest, quick bench, Fermi suite (two halves, each
   under Trinity's 3600 s profile limit), tune, 30-minute stability. All but capabilities
   carry `--require-hardware` and `--summary-only` (Trinity keeps 24 KB of stdout; full
   results stay in the worker's job folder).
2. Autonomous operation without RDP: `trinity_bridge.py install-task` prints (does not run)
   the `Register-ScheduledTask` commands that start the worker at boot under a standard
   account.
3. On the host: `discover [--probe]` (worker backends, GPUs, memory), `run <node> <profile>`
   (progress, Ctrl+C cancels the Trinity job, `--retries` resubmits failed or lost jobs,
   results synchronised into `%LOCALAPPDATA%\BioCompute\trinity-results`), `history`.

Workloads are independent per worker; nothing is synchronised across Ethernet.

## Control Center (Phase 7)

New page **Backends / DX11** in the existing Control Center: Automatic / Vulkan / DirectX 11,
adapter table from `biocompute_backend list --json` (click to select), this computer or a
Trinity worker, validation, memory test, quick benchmark, full Fermi suite, 30-minute
stability, Catalyst optimisation (level and cache file), live GFLOP/s from the running job,
kernel comparison table, memory report, Trinity worker status, benchmark history and JSON/CSV
export. Temperature and clocks come from `nvidia-smi` when it reports them; otherwise the page
says *unavailable* (Direct3D 11 itself exposes no sensors).

## Performance targets and methodology (Phase 8)

GTX 570 Superclocked nominal FP32 peak used for percentages: 1,530.4 GFLOP/s
(480 × 2 × 1,594 MHz shader clock, 797 MHz core, as stated in the scope). Engineering
targets — **targets, not results**: 150 (minimum viable), 300 (baseline), 500 (primary),
750 (stretch), 1,000 GFLOP/s (experimental).

Suite (`--suite fermi`): square 128–4096, rectangular (2048×512×1024, 4096×256×1024,
1024×1024×4096 …), irregular (1000³, 1023×1025×1027, 2047×2049×2051, 127×4093×509 …) and
Sinclair projections (1024×640×640, 1024×2560×640 …). Each case: NaN-poisoned validation run,
warm-up, repeated timed calls (bounded by `--max-case-seconds`), and per case it reports GPU
time (median, p10, p90, p95, min, MAD), end-to-end time (upload A and B, GEMM, download C),
upload and download time, transfer overhead, sustained GFLOP/s (2MNK / median GPU time;
epilogue FLOPs not counted), percentage of the stated peak, numerical error, peak memory and,
per shape, the fastest kernel and the F9 choice. This is isolated GEMM utilisation, not
full-model training MFU.

## BioLLM preparation (Phase 9) — `src/backend/ops.hpp`

Implemented: FP32 GEMM, fused bias + ReLU, fused bias + GELU (forward). Declared, not
implemented, reported as *planned* by `biocompute_backend list`: attention, softmax, layer
normalisation, standalone GELU, embeddings, backpropagation (transposed GEMMs), gradient
accumulation, AdamW, activation checkpointing, CPU optimizer offload. **Training on the DX11
backend is not supported in v0.1.**

## Validation status (Phase 10)

| Requirement | Offline | CI | Physical |
|---|---|---|---|
| Existing Vulkan regression suite | all pass, 2 subgroup skips as on main (lavapipe) | Linux CI | — |
| DX11 shaders compile | glslang HLSL → SPIR-V, F0–F8 and all 819 standard configurations (also executed) | Windows: `d3dcompiler_47` cs_5_0 for F0–F8 and the quick space (gating), standard space (informational) | pending |
| CPU-reference numerical validation | F0–F9, chunked dispatch, on lavapipe and CPU | Windows: F0–F9 on WARP (first run found the GELU overflow above) | pending |
| Adapter selection verified | ranking, software refusal tests | WARP refused without flag | pending (GTX 570 vs HD 4600) |
| No silent software fallback | tested | tested | — |
| Memory allocation and recovery | memtest on lavapipe and CPU | memtest on WARP | pending |
| Catalyst integration | sweep → cache → F9 (CPU, lavapipe) | Linux and Windows | pending |
| Trinity integration | live loopback host + worker | Linux CI with a Trinity checkout | pending (LAN, no-RDP worker) |
| Windows CI build and package | MinGW cross-compile | MSVC build, package, slim DX11 artifact, launcher smoke on WARP | — |
| 30-minute stability test | provided; short runs on lavapipe | 12 s smoke on WARP | pending |

"Pending" means it requires the physical GTX 570. The CI column describes what the workflows
run; the pull request links the runs and states which passed.

## Command reference

```text
biocompute_backend list [--json]
biocompute_backend validate  [--backend dx11 --adapter "GTX 570" --require-hardware]
biocompute_backend bench     --suite quick|standard|fermi [--shapes MxNxK,...] [--kernels F0,F7] [--tuning-cache FILE]
                             [--peak-gflops X --peak-source TEXT] [--out DIR] [--summary-only]
biocompute_backend tune      --level quick|standard|exhaustive --shapes ... --tuning-cache FILE
biocompute_backend candidate --kernel rb_BM64_BN64_BK16_TM4_TN4_V1_U1_D1_P1 --shapes 1024x1024x1024 [--act gelu --bias]
biocompute_backend space     --level standard          (search space as JSON)
biocompute_backend compile   --level standard          (compile every configuration, no execution)
biocompute_backend stress    --minutes 30 --kernel auto --shapes 2048x2048x2048
biocompute_backend memtest
```

Common options: `--backend auto|dx11|vulkan|cpu`, `--adapter`, `--allow-software`,
`--require-hardware`, `--budget-mib`, `--max-gflop-per-dispatch`, `--cache-dir`.

## Known limitations

- No physical GPU has executed the DX11 backend. WARP exercises the API path but not driver
  behaviour, performance, TDR, device removal or RDP/session-0 behaviour on Fermi.
- Device-removal recovery is implemented and reachable but has not seen a real TDR.
- Per-resource size on D3D11 is max(128 MiB, VRAM/4): about 320 MiB on a 1280 MiB GTX 570.
  `chunked_gemm` plans panels under that limit; the benchmark itself reports out-of-budget
  rather than chunking automatically.
- The tuning cache key has the activation but not whether a bias is added; tune with and
  without bias into separate cache files if both matter.
- `KernelSelector` returns cache entries without revalidating them; the benchmark and stress
  commands revalidate the selected kernel before use, other callers must do the same.
- Telemetry depends on `nvidia-smi`; on GeForce Fermi with driver 388.13 several fields may be
  reported as not supported and are then shown as unavailable.
- The portable Vulkan backend has no device-loss recovery (it reports and stops).
- fxc-specific code generation (register allocation, unrolling) is only visible on Windows;
  glslang validates the same source's logic, not fxc's output.
