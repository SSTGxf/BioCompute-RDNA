# v0.9.1 Sustained Performance and Telemetry

## v0.9 physical evidence (collaborator supplied, 2026-12-13)

RX 5700 XT, Windows driver 32.0.21045.29003, local heap 8,573,157,376
bytes, native FP16 available, default subgroup 64, MSVC 19.44,
Vulkan SDK 1.4.363.0, Release commit af8bb3d. Reported physical suite:
54/54 passed, 20.06 seconds; raw logs were not independently inspected.
Do not infer individual subgroup coverage from an aggregate test count.

At 1024 cube, 20 repeats, variant 2 FP32 866.424 GFLOP/s (2.47856 ms),
native FP16 1164.907 GFLOP/s (1.84348 ms). Variant 3 FP32 602.643,
native FP16 1051.853 GFLOP/s; keep variant 2 as the endurance default.
These are approximately unchanged from v0.8. Same-session speedups
1.442x and 1.874x versus the corresponding baseline.
Single 64 MiB copy 34.823 GB/s effective read+write; 16-pass
transfer 145.134, scalar 135.575, vector 143.555 GB/s. This is
4.17x single-copy throughput for transfer, not proof of clock
or submission effects specifically. No temperature/power/clocks
were recorded in those runs. Reported actual BioGPT bridge parity:
two losses 3.13813186 and 3.12098193 on both CPU and bridge, seven
linear replacements, gradients and AdamW within tolerance.

## Build and validate
Install current Vulkan SDK, MSVC, CMake and Python. From root:
```powershell
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```
The suite runs short synthetic endurance tests, not long hardware
tests or thermal stress certification.

## Windows telemetry
Use LibreHardwareMonitor from its official project:
https://github.com/LibreHardwareMonitor/LibreHardwareMonitor
Enable GPU monitoring and ensure its root/LibreHardwareMonitor WMI
provider is accessible to the account launching Python. Do not
install drivers or elevate privileges automatically. Install pywin32
in the chosen Python environment:
```powershell
python -m pip install pywin32
python tools/endurance_report.py --list-gpus
```
Choose the exact hardware identifier from this inventory, and verify
that it matches the physical Vulkan adapter index. The collector
checks the expected RX 5700 XT name in both providers but cannot
prove physical identity when identical adapters are installed.
Do not use a GPU index as a sensor identifier. For example, replace
SENSOR_ID below with the returned identifier:
```powershell
python tools/endurance_report.py --build build --device 0 --sensor-gpu SENSOR_ID --profile stock --notes "Actual stock conditions and driver version" --precision both --seconds 60 --warmup 20 --batch 16 --variant 2 --out build/endurance-stock.json
```
Change the output filename for every independent session. The command
does not alter power limits, clocks or fan controls. Monitor the
system during physical testing; stop if hardware behaves abnormally.

The collector polls WMI at a target 0.5-second interval while the
benchmark runs. Actual cadence and query duration are retained.
It records all available GPU sensor rows, with exact IDs, names,
types and values. Matching uses exact sensor type/name combinations.
Missing or ambiguous sensors are not fabricated. If your provider
uses other names, inspect raw rows and update the explicit map with
verified units and scope. GPU PPT, package/core power and total
board power are not interchangeable. The reported GFLOP/s per
sensor watt uses the named sensor and is not a wall-outlet efficiency
measure. Hotspot is optional; edge temperature, core/memory clocks,
load and a power sensor are required for the completeness gate.
The gate also requires at least 60 measured seconds, valid GPU
timing, name match, no collector errors, >=90% complete throughput
windows, and observed sample gaps <=1 second. Sampling cadence is
not proof of sensor refresh cadence or hardware-counter validity.
No unsupported sensor is silently substituted.

## Endurance methodology
The executable uses the existing kernels and exact binary16 test
grids. Default variant 2, 1024 cube, 16 dispatches/submission,
20-second warmup then 60 measured seconds (up to 300). Small 1s
runs are allowed for software engineering checks only. Inputs are
device-resident; output is poisoned before batches. An independent
CPU reference checks one standalone dispatch, post-warmup output,
and final output of each approximately one-second window. This does
not independently validate every intermediate dispatch.
GPU timestamp throughput excludes host submission/recording and
reference readbacks; wall throughput includes these measurement
overheads. Both include relevant inter-dispatch dependencies in
their respective scopes. GPU busy fraction is sum of timestamped
intervals divided by measured wall interval, not a hardware
utilization counter. UTC window timestamps align telemetry; steady
clock sets elapsed time. Clock jumps can invalidate alignment.
Report preserves raw logs, binary/shader SHA256, commit, samples,
per-window median/min/max sensors, throughput and coverage.
A >10% drop in last-third median wall throughput versus first
third is a diagnostic flag, not proof of thermal throttling.
Correlate with sensor traces and repeat sessions.

For a non-telemetry engineering smoke (Linux or Windows):
```sh
python tools/endurance_report.py --build build --device 0 --precision fp32 --shape 33 65 31 --seconds 1 --warmup 0 --batch 4 --no-telemetry --out build/endurance-smoke.json
```
This is explicitly engineering_only, never thermal validation.

## Actual BioGPT end-to-end bridge throughput
Use a local compatible BioLLM checkout and PyTorch:
```powershell
python tools/benchmark_biogpt.py --library build/Release/biocompute_linear.dll --shaders build --biollm ../BioLLM --device 0 --threads 4 --steps 20 --warmup 3 --out build/biogpt-throughput.json
```
On Linux use build/libbiocompute_linear.so. Fixed synthetic-token
batches, identical initial parameters and AdamW, warmup steps
excluded from throughput, loss trajectory and final weights checked.
CPU vs mixed CPU/Vulkan linear bridge only, includes per-step
transfer/optimizer costs. Report actual results even if bridge is
slower. This is not all-GPU BioGPT, real corpus validation,
time to equivalent validation loss, or a Tesla T4 comparison.
Repeat in alternating order across independent sessions before
drawing performance conclusions. T4 comparison still requires
matched model, corpus, numerical objective, training and validation.

References: LibreHardwareMonitor sensor model and source
https://github.com/LibreHardwareMonitor/LibreHardwareMonitor
Khronos timestamp query specification
https://docs.vulkan.org/spec/latest/chapters/queries.html
