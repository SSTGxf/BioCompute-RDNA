# Evidence — RDNA2 Phoenix 4.2 validation, 2026-12-28

Verbatim engine logs and option files from the Apex 4.2 (Phoenix) physical
validation on AMD RDNA2 (RX 6950 XT primary `n21`, RX 6700 XT secondary
`n22`), including the Checkpoint Engine V3 staging-placement fix.
Local absolute paths have been stripped; no checkpoints or corpora are
included (both regenerable — see `pair_test42.py`).

See `docs/RDNA2-PHOENIX42-20261228.md` for the regression diagnosis, the
fix and the results summary.

| Folder | Run |
|---|---|
| `pair-test42-1000/` | 1,000-step steady state: solo packed16 per card, concurrent pairs B (packed16 x2) and C (packed16 + fp32), post-fix |
| `pair-test42-b32-1000/` | Same suite at batch 32 (batch-headroom branch): combined 59,653 tok/s, validation kept (8.991-8.996) |

Key markers in the post-fix logs: `checkpoint_v3_staging_host_cached=1`,
`checkpoint_v3_checksum_s` ~1.9 (was 159.6 pre-fix), `profile_checkpoint_s`
~1.2 (was 143.0 pre-fix).