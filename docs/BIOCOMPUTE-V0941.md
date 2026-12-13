# BioCompute v0.9.4.1
**Powered by Apex Tech V2 | Control Center V1 | Native Runtime API V1**

Developer preview. RX 5700 XT / Navi 10 remains the physical research target. RX 9070 XT development remains frozen; no existing RDNA 4 implementation is removed.

## Windows installation

Install a supported Vulkan SDK (including glslc), AMD driver, CMake 3.24+, a C++17 compiler and Python 3.12 for the packaging process. From a Visual Studio developer PowerShell:

```powershell
git pull origin main
.\tools\package_biocompute.ps1
.\package\BioCompute-Control-Center.exe
```

In Settings, choose the absolute path to the package directory, select the correct Vulkan adapter index after refreshing Hardware inventory, and save settings. Run the small native smoke test before enabling an actual workload.

Alternatively build the engine normally and run `python tools/control_center.py` with Python Tk and PyYAML installed. `tools/build_control_center.ps1` builds only the self-contained UI executable. The GitHub Actions Windows artifact also contains only the UI; select a separately compiled engine/shader directory. The EXE is unsigned. It has not been physically launched or tested on the target PC.

## Implemented Control Center V1

Overview: reported loss chart, optimizer step, current LR, measured tokens/sec and engine allocation. Training: native corpus mode, model shape, scheduler, optimizer settings, gradient accumulation, output and resume paths, stop-and-checkpoint, encode corpus and import YAML. Apex Tech: real scalar/optimized dispatch switch, opt-in live shape tuning and experimental packed FP16 inputs with FP32 arithmetic. Memory: pooled allocation, explicit allocation limit, activation recomputation, optional persistent pipeline compilation cache. Benchmark: verified FP32, packed or native FP16 test, selected Apex candidate and dispatch batch. Generate: native greedy generation with saved BPE. Hardware: adapter inventory, driver heap budgets where supported, optional live LibreHardwareMonitor WMI readings. Diagnostics: process output and log export. Settings persist locally.

The WMI adapter ID and exact name must be explicitly matched to the Vulkan adapter by the operator. Sensors are not fabricated if absent, and power scope is the displayed sensor name. Hardware memory budgets are a driver snapshot, not a guarantee of future free memory; the configured engine allocation cap counts staging and is enforced during allocation. The allocation cap is not a dynamic free-list allocator.

## Native Runtime API / CLI

```powershell
python tools/biocompute_cli.py info --config path/to/sinclair.yaml --build build
python tools/biocompute_cli.py encode tokenizer.json train.txt train.u32
python tools/biocompute_cli.py encode tokenizer.json val.txt val.u32
python tools/biocompute_cli.py train --config path/to/sinclair.yaml --build build --train train.u32 --val val.u32 --output run.bin
python tools/biocompute_cli.py generate --config path/to/sinclair.yaml --build build --checkpoint run.bin --tokenizer tokenizer.json --prompt "The cell" --count 16
```

YAML import needs PyYAML. The exact existing BPE vocabulary and merge order are reused. Export train and validation from a source-independent split before training; separate filenames do not prove independence. Checkpoint .pt conversion is a separate optional CPU PyTorch migration process:

```powershell
python tools/biocompute_cli.py convert checkpoint.pt initial-weights.bin
```

It checks tensor names, shapes, finite values and tied token/output weights using weights_only loading. It writes raw FP32 weights in native parameter order, not a resumable native checkpoint. Pass --initial to a fresh corpus run (or choose imported weights in the UI). Existing PyTorch checkpoint optimizer state is not imported. Only process trusted local checkpoints.

Native execution needs no PyTorch, CUDA or ROCm. Python is a frontend. Native checkpoint recovery retains AdamW moments and optimizer step; use the same architecture, corpora, LR schedule, accumulation, clip and decay on resume. The target step count may be increased without changing the fixed schedule horizon. The stop-file request is checked between complete optimizer steps; no pause midway through GPU dispatch. The checkpoint file must be new. Periodic snapshots are separate files; final evaluation uses four held-out sampled batches.

## Engineering notes

- LR warmup/cosine, configurable gradient clip and decay, AdamW betas .9/.95, averaged microbatch gradients, tokens/sec, periodic checkpoint and graceful stop.
- Activation recomputation preserves each layer input and reuses forward activation buffers, replaying the same dropout masks during backward.
- Autotune is opt-in, benchmarks scalar, optimized and eligible existing Apex candidates on first live shape; verifies finite outputs against scalar FP32 and uses an in-process selection map. It is not persistent benchmark recommendation ingestion and not a guarantee of faster overall training. Persistent Vulkan *pipeline compilation* cache uses matching cache header vendor, device and UUID. This is separate from tuning winners.
- Experimental mixed path packs GEMM operands to binary16 and unpacks into FP32 FMA accumulation. All parameters, AdamW state, loss and sensitive reductions remain FP32. Nonfinite loss or gradient norm before update retries the entire step in FP32 and disables mixed for the rest of the process. Finite underflow/rounding can still change learning. No native half arithmetic or dynamic loss scaling in this training path. Mixed and runtime autotuning cannot be enabled together.
- Shared process API builds argument vectors without shell execution. This is not an in-process general tensor ABI. BioLLM's existing default backend is unchanged.

## Validation and remaining gates

Software Vulkan CI runs small-model numerical and independent PyTorch parity tests, corpus/resume and integrated settings tests. It cannot establish Navi 10 performance. Full 54,419,200-parameter training, 100/1000-step real corpus runs, time to equal validation loss, sustained power/temperature and memory behavior require physical validation. No new TFLOPS or bandwidth claim is made.

Outstanding: full physical Windows engine/UI verification; general free-list tensor allocator and dynamic VRAM budget enforcement; durable driver/binary-scoped tuning winner database; dynamic loss scaling and native FP16 training arithmetic; split-K and wavefront overrides in training; full BioLLM UI backend integration. Existing benchmark tools still expose their original capabilities. No unsupported feature is represented as an active training control.

This is not BioCompute v1.0. Do not replace the established Sinclair training route until full-scale native validation succeeds.
