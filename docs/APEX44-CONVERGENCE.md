# Apex V4.4 Convergence (integration preview)

Branch only; main is not modified. This preview retains Phoenix's existing
runtime option/version ABI (`apex_v42` / `4.2.0-phoenix`) until qualification.
No new physical throughput or release claim is made.

## Integration provenance

- Base: Genesis 2027 `59cb24da373b21facfde55dd4398ff880b2377a9`,
  descended from main `8f46e7a6babd971159f0e976f88d0afae6e58503`.
- Aarya checkpoint staging fix: `dfd766bdb4376c766f88c104aac9103abe2bde03`.
- Aarya batch headroom: `28ded50a7243fcb58a1d226b4639d1906d025740`.
- Aarya's 59,653 tok/s dual independent jobs: `1e03d83c895ea1efa87553c68a97a0d955e1f7e8`.
  This is RDNA2 packed16 evidence, not Navi 10 or synchronized training.
- Muse candidate57: Seth's final Momentum V2.2 report, 2026-12-31.
  Historical FP32 confirmation 12,997.1 tok/s / 44.836% MFU; endurance
  838/1000 incomplete. Corrected Genesis precision typo and retained its
  profile validator. Runtime SPIR-V and the per-shape profile are absent;
  no executable candidate57 is fabricated or automatically applied.

## Changes

1. Prefer host-cached coherent staging/readback memory where available;
   log the checkpoint staging memory property. Existing fallback retained.
2. Accept B=1..32, T<=128, R=B*T<=4096; increase async small-upload
   capacity and allocation together to 64 KiB. This is a shape limit, not
   a promise that all shapes fit all GPUs.
3. Allow explicit `phoenix_graph=0` for FP32 as well as FP16. Profiling
   (`profile_gpu=1` or `profile_kernels=1`, not both) requires graph off.
   Deliberately retain the Engine graph/profiler mutual-exclusion guard:
   reusing timestamp queries across graph replays is not a profiling method.
4. Opt-in `vram_guard=1` requires live VK_EXT_memory_budget telemetry at
   initialization. Clamp the runtime allocation ceiling to the lesser of
   the configured/profile ceiling and reported remaining device-local
   budget minus a 512 MiB reserve. It conservatively includes host staging,
   is sampled after initial staging allocation, and is not an OS-wide hard
   reservation or continuous thermal monitor. Default runtime behavior is
   unchanged unless the flag is set.
5. Sequential RDNA1 batch screening; batch 8 reference plus 12/16/24/32.
   Screen candidates under live guard and explicit ceiling; reject wrong
   adapter, precision degradation, skipped steps, missing checkpoint or
   metrics, missing telemetry, nonfinite loss, and incomplete runs.
   Stop on unexpected failure; only explicit configured allocation-budget
   rejections are treated as a failed candidate. Select highest median
   end-to-end throughput among complete repeats meeting numerical smoke
   tolerance (batch-8 validation loss + 0.02; smaller batch wins ties).
   Screening uses fixed steps and hence unequal token counts across
   batches; meaningful convergence requires matched token budgets and
   real corpus tests. The report is always screening-only.
6. Native functional regression and offline unit tests wired into CTest.

## Run on an idle RX 5700 XT

Build the usual Phoenix Windows package first (or CMake build).
Dry plan (no GPU work):

```sh
python tools/convergence_benchmark.py --build build --out convergence-plan
```

When authorized, with external thermal monitoring and no competing
training, execute a short FP32 screen:

```sh
python tools/convergence_benchmark.py --build build --device 0 --precision fp32 --budget-mib 6144 --steps 20 --repeats 2 --out convergence-fp32 --execute
```

Separate mixed32 and packed16 runs are supported, never silently mixed with
FP32 results. Output directories must be fresh; raw logs, option files,
binary/shader hashes and a JSON result are preserved. Synthetic corpora and
checkpoint payloads are temporary; checkpoint presence/sidecar are checked,
not independently rehashed. Driver usage is sampled, not a true continuous
peak. This utility does not control fans or voltage, or implement Catalyst's
thermal controller. Stop if temperatures/telemetry are unsafe.

## Qualification still required

- Full compile, native CTest (software Vulkan checks are not performance).
- On RX 5700 XT: matched FP32 baseline and actual candidate57 SPIR-V
  revalidation, then serial batch/precision confirmation with fixed voltage,
  thermal evidence, realistic corpus and equal token-budget comparisons.
- Fix the Momentum controller finalization/thermal persistence separately;
  complete 1,000-step endurance and rollback validation before release.
- Verify N21/N22 regression, device/driver-specific memory budget behavior,
  and artifact packaging before considering a main merge.
