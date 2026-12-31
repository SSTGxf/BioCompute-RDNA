# Genesis 2027 Changelog, BioCompute-RDNA

Branch `genesis-2027`, branched from `main` at
`8f46e7a6babd971159f0e976f88d0afae6e58503`. No merge to `main`.
No clock, voltage, power, driver, or VBIOS changes. No physical GPU
benchmark was run for these entries; a Momentum campaign may still have
been finishing and physical runs stay one at a time.

## Added

- `docs/CATALYST-BENCHMARK-INTERFACE.md`: standardized Catalyst contract,
  baseline and candidate57 evidence, gate and classification rules.
- `tools/catalyst_profile.py`: offline profile schema validator, MFU and
  improvement arithmetic, packed-FP16 headroom helper. Standard library only.
- `profiles/candidate57-rdna1.json`: autotuning profile for candidate 57,
  12,848 tok/s at 44.32% MFU confirmed versus 43.31% MFU baseline best,
  kernel knobs explicit `null` until transcribed from the campaign ledger.
- `docs/PACKED-FP16-INVESTIGATION.md`: why the FP16 champion gain is small
  at this shape and the ordered physical questions to answer next.
- `tests/test_catalyst_profile.py`: offline unit tests, no GPU required.

## Classification

Implemented and tested offline. Physical validation of anything new here is
pending an explicit go and a free test PC. Candidate57's numbers themselves
are `physical_confirmed` campaign evidence, transcribed, not re-measured.


## Convergence correction

The final Momentum report identifies candidate57 as FP32 with known kernel
identifier; its 500-step result is 12,997.1 tok/s, 44.836% MFU. Endurance
was incomplete (838/1000). The original Genesis text above is historical;
the current JSON and interface document supersede its precision/knob description.
