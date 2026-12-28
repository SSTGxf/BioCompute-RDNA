# Phoenix 4.2.1 development build

Based on apex-v4.2-phoenix. No new physical performance results yet.

## Checkpoint comparison

Use the same trainer invocation, model, precision, input, checkpoint interval,
tuning cache state, seed, adapter and storage for both runs. Use fresh output paths.
Append checkpoint_cached=0 for direct mapped reads or checkpoint_cached=1
(default) for preferred cached coherent staging and a reusable CPU copy.
These are trainer key=value options. Both modes use persistent ordered I/O and
checksum workers. Compare against the original branch separately for the total change.

Two staging buffers and one optional CPU buffer use up to three times
checkpoint_chunk_mib (64 MiB each by default), capped per buffer at payload
size rounded up to at least 1 MiB. A failed CPU allocation falls back to direct
reads. Inspect staging_cached and cached on the begin line. Host snapshots
still block training to protect live tensors. Data and checksum are renamed
separately, so an interrupted pair still requires verification before resume.

Run python tools/phoenix_compare.py direct.log cached.log --out comparison
on raw UTF-8 trainer stdout (one successful invocation per file). CSV and JSON
include change_pct against the first run. Check precision, skip counts and
workload manually. Times are cumulative and overlap. Transfer counts CPU fence
poll/wait time, serialize measures fwrite, sync includes flush and publication.
The new copy, hash and validate timers separate CPU work. Do not sum them as wall time.

## Other changes

Phoenix graph control uploads share one submission. Loss readback prefers
cached host memory. V5 tuning tries the default first when available and
checks the time budget between candidates after finding a valid configuration.
No shader math changes in this build.

## Validation

Run ctest -R phoenix_stream_host --output-on-failure from the build directory.
Without Vulkan, compile tests/phoenix_stream.cpp with C++17 and threads.
The test uses immediate in-memory transfers and real filesystem writes.
GCC/Clang x86-64 builds dispatch AVX2 at runtime. Standard MSVC builds
use scalar exponent checks unless compiled for AVX2.

Before release run the Vulkan suite, compare resumed and uninterrupted
training, and collect repeated matched 30-minute Radeon runs including
checkpoint-disabled controls. Hardware throughput and MFU goals remain unverified.
