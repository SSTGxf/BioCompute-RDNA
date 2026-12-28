# Apex Tech 4.1 Alpha 1 · RX 6950 XT and optional RX 6700 XT

On Windows x64 install Visual Studio 2022 C++ build tools, CMake 3.24+, a recent Vulkan SDK with glslc and Python 3.9+. Open a fresh terminal at the repo root. Allow 10 GB free for temporary snapshots. Use an ASCII checkout path.

```powershell
.\Test-Apex41.cmd --dual --steps 100
```

The script builds the native trainer, shaders and inventory, then runs synthetic Sinclair 54M. Omit --dual for the 6950 XT alone. A quick check defaults to 10 steps. With multiple matching adapters pass explicit indices from build41\Release\biocompute_info.exe using --primary 1 --secondary 0. Index overrides allow testing other AMD boards. Only the matching 6950 XT selects N21.

For a 147M FP32 smoke test use `python tools/apex41.py --build build41 --model 147 --steps 10 --fp32-only`. This uses D1024, 16 heads and 11 layers. Large checkpoints use synchronous writes to stay below the async snapshot limit. Start with the 54M case.

The primary runs FP32 with whole-step replay, mixed FP16 inputs with FP32 sums, then packed FP16 partial sums. Native option apex_v4 selects these modes with 1, 2 and 3. The 6950 XT profile targets 80 output tiles for wide FP32 GEMMs and tries 64x64 packed or 128x64 mixed where enough tiles exist. This heuristic needs physical validation. The runner caps allocations at 14336 MiB on the 6950 XT and 6144 MiB elsewhere. Half modes use dynamic scaling without replay. The original V3.1 kernels remain in use.

The dual test measures an independent FP32 workload on the second GPU alone and alongside primary FP32. Separate processes have isolated data and checkpoints. No shared model, pooled VRAM or gradient synchronization. The secondary always uses 54M with a different seed. primary_tps_ratio below 1 indicates primary slowdown. Check logs for overlap and repeat with idle GPUs. Different job durations can limit overlap.

The evidence ZIP contains device identifiers, driver metadata, options, logs and summary.json. Review before sharing. Temporary synthetic tokens and checkpoints are discarded. The runner rejects missing dispatches, precision fallback, nonfinite metrics, retries, loss deltas over 0.05 versus FP32 or paired drift over 0.0001. These are smoke checks. Synthetic loss cannot establish answer quality.

For a matching legacy control after building, run the following on the primary adapter (replace 0 with its index). Use a fresh output directory each time.

```powershell
python tools/sinclair_benchmark.py --build build41 --synthetic --steps 100 --arms v22_deep --device 0 --out control-100
```

Match steps and hardware across runs. Compare end-to-end throughput including validation and checkpoint drain separately from training-only throughput. The runner uses the legacy synthetic generator, seeds, warmup and halfway save cadence for 54M. Run `python tests/test_apex41.py` for adapter and simulated dual tests.
