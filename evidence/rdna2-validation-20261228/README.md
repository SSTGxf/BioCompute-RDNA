# Evidence — RDNA2 validation, 2026-12-28

Verbatim engine logs and summaries from the Apex 4.1 alpha physical
validation on AMD RDNA2 (RX 6950 XT primary, RX 6700 XT secondary).
Local absolute paths have been stripped; no checkpoints or corpora are
included (both regenerable — see `pair_test.py` and `tools/apex41.py`).

See `docs/RDNA2-VALIDATION-20261228.md` for the results summary, the
kernel-selection finding and reproduction commands.

| Folder | Run |
|---|---|
| `apex41-dual/` | 100-step Apex 4.1 dual-GPU qualification (all modes + paired) |
| `apex41-control-100/` | legacy v22_deep control on the same build |
| `pair-test-1000/` | 1,000-step steady state + best-mode concurrent pair |
