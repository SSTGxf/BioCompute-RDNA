# Evidence files

| File | Source | What it is |
|---|---|---|
| `phoenix-rga-20261228.json` / `.md` | offline compiler (AMD Radeon GPU Analyzer 2.12.0.56, `-s vk-spv-offline`) | VGPRs, spills, LDS, occupancy estimate and per-K-tile instruction mix of every V3, V3.1 and Phoenix V5 GEMM kernel for gfx1010 (RX 5700 XT), gfx1030 (RX 6950 XT) and gfx1031 (RX 6700 XT). Reproduce with `python tools/phoenix_rga.py --rga <rga> --out x.json --markdown x.md`. |

Offline compiler analysis is not a hardware measurement. Rows marked with an upper-bound estimate
in the JSON (`"estimate": "scaled_upper_bound_density"`) are kernels whose K loop the parser could
not nest (V3.1 128x128 and 128x64 FP16 accumulate); their density excludes overhead outside the
FMA loop and is therefore optimistic. Physical results arrive as `apex42-evidence-*.zip` files
from `Test-Apex42.cmd`.
