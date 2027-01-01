# Division I Computational Intelligence — Genesis 2027 Great Overhaul (offline)

Local scoped implementation only. No GitHub writes/pushes/branches/PRs. No Seth PC access.
Coordinator copies/builds serialized on target hardware; VM results below are offline/unit only,
not GPU/physical validation.

## BioCompute-RDNA Apex V5 (`biocompute_apex_v5/`)
- `workload_signature.py` deterministic canonical workload hash; baseline shape batch8 ctx128 width640 L10 H10 vocab8000.
- `kernel_qualification.py` SQLite qualification DB + gates. Candidate57 seeded historical only:
  12997.1 tok/s, MFU 44.836, endurance 838/1000 incomplete, not deployed, cannot be promoted in-place.
- `memory_arena.py` lifetime-aware aligned arena planner, peak/live-peak/fragmentation, budget fit.
- `checkpoint_manifest.py` manifest build/validate, shard sha256/size/path safety, optional hash verify.
- `catalyst_adapter.py` proposal/result schema; clock/voltage/power/driver/VBIOS/threshold/auto-merge forbidden.

## BioLLM Cortex (`biollm_cortex/`)
- `model_registry.py` Sinclair registry (context 128 tokens), balanced-benchmark winner gate, Yamanaka v0.2.3 frozen.
- `dataset_hygiene.py` commercial-safe license gate (OpenStax needs written permission), exact/near dedup, split leakage.
- `yamanaka_tokenizer.py` protein tokenizer + deterministic StateConfig. GATE: no extraction/training, no clinical claims.
- `deterministic_replay.py` hash-chained replay log + seeded sampling.

## Run (offline)
```
python3 -m compileall -q .
python3 -m unittest discover -s tests -v
```

## Classification
- BioCompute-RDNA: offline scaffolding/gating logic, ready for coordinator integration; no kernel/GPU claim.
- BioLLM: offline registry/hygiene/tokenizer/replay plumbing; no training/extraction/clinical claim.
