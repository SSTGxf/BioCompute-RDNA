# Supernova 4.3 development build

Use a clean checkout or a clean extracted Windows package. From source, install
Visual Studio 2022 C++ tools, CMake 3.24+, Vulkan SDK with glslc and Python
3.9+ with Tk and PyYAML. For CPU-only source tests omit Vulkan and Python.
The package includes both desktop launchers. Its Python test runner still
requires Python. To build that package locally use PowerShell from the repo
root and run ./tools/package_biocompute.ps1 -Zip.

## Test order

Run each command separately. Inspect the exit code, summary.json and logs.
No hardware results have been recorded for this branch.

| Command | What it checks |
| --- | --- |
| Test-Supernova.cmd --cpu | Standalone AVX/scalar AdamW, tails, threading and nonfinite rejection |
| Test-Supernova.cmd --quick | 54M FP32, mixed and packed training including checkpoint validation |
| Test-Supernova.cmd --ui | Original eight-tab Control Center V1 with Apex Tech options |
| Test-Supernova.cmd --zero --zero-threads 4 | Compare CPU AdamW with GPU AdamW and resume the CPU path |
| Test-Supernova.cmd --compare-v6 --steps 100 --repeats 3 | Alternate V5/V6 order for both half modes. Recommend V6 per mode only with three pairs, median gain of at least 3%, no skips or fallbacks and loss drift at most 0.05. No configuration changes are made. |
| Test-Supernova.cmd --quick --v6 | Repeat with padded LDS half kernels |
| Test-Supernova.cmd --quick --attention-replay | Reconstruct attention probabilities before gradient use |
| Test-Supernova.cmd --trinity --primary 0 --secondary 1 | One FP32 model on two distinct local Vulkan adapters |
| Test-Supernova.cmd --dual --steps 100 | Two independent training jobs |
| Test-Supernova.cmd --model 350 | Experimental batch-one, 27-layer, width-1024 FP32 capacity trial |

Start with the quick run before launching the source UI. Select build43 as
the build directory if needed. Classic preferences use classic.json in the
BioCompute settings folder, initially reading existing settings. The extended
interface remains available as BioCompute-Control-Center-Extended.exe or
python tools/control_center_extended.py. Neither launcher changes driver settings.

## Runtime options

Use apex_v43=1/2/3 for FP32, mixed or packed. The previous apex_v42 entry
remains available. The grouped half graph uploads token IDs, targets and
step controls together. gemm_v6=1 selects padded variants of the Phoenix
shader family for half modes. V5 configuration IDs are reused. Compare
identical workloads with and without padding. The runner records gemm_v6.
attention_replay=1 shares the probability and masked probability buffers
across layers. It trades recomputation for memory, keeping the original
128-token context limit.

zero_adam=1 places both FP32 moment vectors in system memory. zero_threads
selects 1–64 threads, zero_vector=0 forces the scalar path. CPU offload
uses synchronous checkpoints with the same byte layout. It transfers 12
bytes per parameter per step, excluding checkpoint I/O. The 350M-class
experiment automatically enables CPU moments and attention replay. Allow
about 4.2 GB per checkpoint and at least 10 GB free disk for that test.
No 8 GB VRAM fit or speedup is guaranteed.

trinity_peer selects a second adapter on this computer. Requires FP32,
corpus mode and accumulation=2. The same seeds and microbatches are used
as serial accumulation. The primary collects gradients via host memory,
updates weights once and broadcasts them. The peer has no independent
optimizer updates. MFU is suppressed for the pair. This is an equal split
with synchronous transfers, intended for correctness testing.

The --zero and --trinity tests default to four steps. They validate FNV
sidecars, compare all final FP32 weights and moments (maximum absolute
error and relative L2 both at most 1e-4), then require byte-identical
resume from the halfway checkpoint. Intermediate synthetic checkpoints
are removed. The runner writes a supernova-evidence-*.zip with logs
and results. Review before sharing. CPU self-test prints to the console.

## Remaining development

No network execution, pipeline partitioning, automatic backend scheduling,
full V6 kernel redesign, online long-context attention, incremental V4
checkpoints, quantized optimizer, AVX-512/AMX or cross-repository
BioLLM/Catalyst integration is claimed here. Zero is a local backend in
BioCompute. Trinity here is the local two-adapter test. Existing architecture
and shader checks remain in effect.
