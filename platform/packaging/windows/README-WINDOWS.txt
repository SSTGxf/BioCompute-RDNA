BioCompute Platform 0.9.7-dev - Windows x64 test package
=========================================================

What this is
  The BioCompute Platform runtime (tensor library, autograd, nn, training,
  inference, Vulkan + CPU backends) built as a self-contained DLL, the native
  biocompute_lm training/inference tool, the test suite and the Python SDK.
  It does not replace or modify the Apex Tech / Control Center executables.

Requirements
  * Windows 10/11 x64 with a GPU driver that provides Vulkan 1.1+ (vulkan-1.dll).
    The Vulkan SDK is NOT required to run.
  * Optional: Python 3.10+ (for the SDK, Studio and steps 3-6), plus
      python -m pip install numpy      (Python SDK tests)

Quick checks (PowerShell in this folder)
  .\bin\biocompute_lm.exe info                         # devices + capabilities (JSON)
  $env:PYTHONPATH = "$PWD\python"
  $env:BIOCOMPUTE_LIBRARY = "$PWD\bin\biocompute.dll"
  python -m biocompute info
  python -m biocompute selftest --device gpu:0
  python python\examples\quickstart.py --device gpu:0

BioCompute Studio (desktop app; Python with Tkinter)
  $env:PYTHONPATH = "$PWD\python"
  $env:BIOCOMPUTE_LIBRARY = "$PWD\bin\biocompute.dll"
  python studio\biocompute_studio.py
  In Settings, point "biocompute_lm executable" to bin\biocompute_lm.exe.

Full validation run (writes evidence-<timestamp>\ with logs and summary.json)
  powershell -ExecutionPolicy Bypass -File .\run_platform_tests.ps1 -Device gpu:0
  # with the real Sinclair corpus from a BioLLM checkout:
  powershell -ExecutionPolicy Bypass -File .\run_platform_tests.ps1 -Device gpu:0 -BioLLM C:\path\to\BioLLM

Native Sinclair training without Python or PyTorch
  .\bin\biocompute_lm.exe train --config sinclair_full.json --train train.u32 --val val.u32 `
      --out run.bcpt --device gpu:0 --steps 500 --batch 8 --lr 3e-4 --min-lr 3e-5 --warmup 50 `
      --metrics run.jsonl --stop-file STOP
  Create a file named STOP (or press Ctrl+C) to stop safely; a checkpoint is written.
  Resume with --resume run.bcpt. Token files (.u32) come from tools\biocompute_cli.py encode
  or from biocompute.biollm.encode_corpus.

Apex Tech V2 interchange
  .\bin\biocompute_lm.exe apex-export --model model.bcpt --out initial.bin
  biocompute_apex_v2.exe ... --corpus train.u32 val.u32 out.bin   (options file: initial_weights=initial.bin)
  .\bin\biocompute_lm.exe apex-import --weights initial.bin --config sinclair_full.json --out model.bcpt

Status and limits (please read)
  * Validated in CI/sandbox on the CPU reference backend and on Mesa Lavapipe
    (software Vulkan). This package has NOT yet been run on a physical RX 5700 XT;
    that is what run_platform_tests.ps1 is for.
  * The platform's GEMM is a portable reference kernel; it is not the Apex Tech
    tuned GEMM and its throughput is expected to be well below Apex results.
  * float16 is supported for storage; float16 arithmetic is computed through
    float32. float64 and INT8 kernels run on the CPU (automatic fallback).
  * INT4 quantization is not implemented. Multi-GPU training is not validated.
