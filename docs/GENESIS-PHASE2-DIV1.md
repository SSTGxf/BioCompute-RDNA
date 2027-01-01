# Genesis Phase II Division I (BioCompute)

Opt-in `genesis=1` kernel registry + memory planning in the apex_v2
execution path (`src/genesis_registry.hpp`, `tools/genesis_registry.py`).
Default `genesis=0` leaves execution unchanged. Offline synthetic tests:
ctest `genesis_registry`, `genesis_registry_py`. No physical GPU claim.
candidate57 historical only: 12997.1 tok/s, MFU 44.836, 838/1000
endurance incomplete, not deployed, never selectable/promotable in-place.
Memory estimate is a planning bound, not a measurement. Engine allocation
still uses its existing pooled arena.
