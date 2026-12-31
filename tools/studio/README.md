# BioCompute Studio

Desktop workbench for the BioCompute Platform. It evolves Control Center V1 without replacing it: the
Apex Tech page launches the unchanged `tools/control_center.py` (or `BioCompute-Control-Center.exe`).

```sh
python tools/studio/biocompute_studio.py
```

Requirements: Python 3.10+ with Tkinter, the platform SDK (`platform/python`, found automatically in a
checkout), the native library and the `biocompute_lm` tool from a platform build. PyYAML is optional.

| Setting / variable | Purpose |
|---|---|
| `BIOCOMPUTE_LIBRARY` or Settings → Native library | `biocompute.dll` / `libbiocompute.so` |
| Settings → biocompute_lm executable | native training / inference tool (auto-detected in `build/`) |
| Settings → BioLLM repository | default tokenizer, corpus and Sinclair YAML locations |
| Settings → Work folder | default location for `model.json`, `train.u32`, `run.bcpt` |

Settings persist to `%LOCALAPPDATA%\BioCompute\studio_settings.json` (Windows) or
`~/.biocompute/studio_settings.json`. Benchmark history goes to `studio_bench_history.jsonl` in the same folder.

Pages: Dashboard, Models, Architecture, Datasets, Training, Inference, Hardware, Apex Tech, Catalyst
(not available in this build), Memory & Profiling, Checkpoints, Benchmark History, Settings & Logs.
Charts and metrics are drawn only from values reported by the native runtime or the `biocompute_lm`
process; nothing is simulated. Training runs as a subprocess; "Stop safely" creates the run's stop file so
the trainer finishes the current step and writes a checkpoint.

Headless tests of the non-UI logic:

```sh
PYTHONPATH=platform/python:tools/studio BIOCOMPUTE_LIBRARY=<path to library> \
  python -m unittest discover -s tools/studio -p "test_*.py"
```

Windows one-folder build: `.\tools\build_studio.ps1 -Native <folder with biocompute.dll and biocompute_lm.exe>`.
