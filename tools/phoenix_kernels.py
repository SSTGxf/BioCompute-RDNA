"""Apex Tech V4.2 kernel variant tables (single source for tools and tests).

The CMake build declares the same variants; tests/test_phoenix.py checks that every
entry here has a matching CMake rule and that the C++ tables agree on order.
"""

# V3.1 packed-FP16 GEMMs (unchanged, retained as the V4.1 reference family).
V31_HALF = [
    {"name": "v31_f16_128x128_acc32", "defines": {"BM": 128, "BN": 128, "TM": 8, "TN": 8, "BK": 16, "FLUSH": 0}},
    {"name": "v31_f16_128x128_acc16", "defines": {"BM": 128, "BN": 128, "TM": 8, "TN": 8, "BK": 16, "FLUSH": 16}},
    {"name": "v31_f16_128x64_acc32", "defines": {"BM": 128, "BN": 64, "TM": 8, "TN": 4, "BK": 16, "FLUSH": 0}},
    {"name": "v31_f16_128x64_acc16", "defines": {"BM": 128, "BN": 64, "TM": 8, "TN": 4, "BK": 16, "FLUSH": 16}},
    {"name": "v31_f16_64x64_acc32", "defines": {"BM": 64, "BN": 64, "TM": 4, "TN": 4, "BK": 16, "FLUSH": 0}},
    {"name": "v31_f16_64x64_acc16", "defines": {"BM": 64, "BN": 64, "TM": 4, "TN": 4, "BK": 16, "FLUSH": 16}},
]

# V3 FP32 GEMMs (unchanged).
V3_FP32 = [
    {"name": "v3_64x64", "defines": {"BM": 64, "BN": 64, "TM": 4, "TN": 4, "SPLIT": 1}},
    {"name": "v3_128x64", "defines": {"BM": 128, "BN": 64, "TM": 8, "TN": 4, "SPLIT": 1}},
    {"name": "v3_64x128", "defines": {"BM": 64, "BN": 128, "TM": 4, "TN": 8, "SPLIT": 1}},
    {"name": "v3_128x128", "defines": {"BM": 128, "BN": 128, "TM": 8, "TN": 8, "SPLIT": 1}},
    {"name": "v3_32x32", "defines": {"BM": 32, "BN": 32, "TM": 4, "TN": 4, "SPLIT": 1}},
]

# ---------------------------------------------------------------------------------------
# Phoenix GEMM V5 packed-FP16 family.
#
# The raw search space is tiles {32x32 .. 128x256} x thread tiles {4,8,16} x K tiles
# {8,16,32,64} x fold intervals {0 (FP32 accumulate), 4, 8, 16, 32, 64}. prune() removes
# candidates that cannot compile, cannot launch, or are known by construction to be
# impractical on RDNA 1/2, and records why. Only the survivors listed in BUILT are compiled
# into the package; the remainder stay reproducible through tools/phoenix_rga.py.
TILES = [(32, 32), (64, 32), (32, 64), (64, 64), (64, 128), (128, 64), (128, 128), (128, 256)]
THREAD_TILES = [4, 8, 16]
K_TILES = [8, 16, 32, 64]
FOLDS = [0, 4, 8, 16, 32, 64]
WORKGROUPS = (64, 128, 256)
MAX_LDS = 32768          # keep two workgroups per CU on 64 KiB LDS
MAX_ACC_VGPR = 112       # accumulators only; leaves room for operands and addresses
MAX_PREFETCH_VGPR = 32   # register prefetch of the next K tile


def describe(bm, bn, tm, tn, bk, fold):
    threads = (bm // tm) * (bn // tn)
    acc = tm * tn + (tm * tn // 2 if fold else 0)
    lds = bk * (bm + bn) // 4 * 8
    a_units = -(-bm * bk // 4 // threads)
    b_units = -(-bn * bk // 4 // threads)
    prefetch = 2 * (max(a_units, 4 * -(-bm * bk // 16 // threads)) + max(b_units, 4 * -(-bn * bk // 16 // threads)))
    return {"threads": threads, "acc_vgpr": acc, "lds": lds, "prefetch_vgpr": prefetch}


def prune(bm, bn, tm, tn, bk, fold):
    """Returns None for a viable candidate, otherwise the rejection reason."""
    if bm % tm or bn % tn or tm % 4 or tn % 4:
        return "thread tile must divide the block and be a multiple of 4 (uvec2 LDS units)"
    d = describe(bm, bn, tm, tn, bk, fold)
    if d["threads"] not in WORKGROUPS:
        return f"workgroup of {d['threads']} invocations (allowed {WORKGROUPS})"
    if fold and fold < bk and bk % fold:
        return "fold interval must divide BK"
    if fold > bk and fold % bk:
        return "fold interval must be a multiple of BK"
    if d["acc_vgpr"] > MAX_ACC_VGPR:
        return f"{d['acc_vgpr']} accumulator VGPRs exceed {MAX_ACC_VGPR} (occupancy/spill risk)"
    if d["lds"] > MAX_LDS:
        return f"{d['lds']} B LDS exceeds {MAX_LDS}"
    if d["prefetch_vgpr"] > MAX_PREFETCH_VGPR:
        return f"{d['prefetch_vgpr']} prefetch VGPRs exceed {MAX_PREFETCH_VGPR}"
    if bk < 8 or (bk == 8 and bm * bn >= 128 * 128):
        return "BK 8 on large tiles doubles barriers per FMA"
    return None


def search_space():
    viable, rejected = [], []
    for bm, bn in TILES:
        for tm in THREAD_TILES:
            for tn in THREAD_TILES:
                for bk in K_TILES:
                    for fold in FOLDS:
                        why = prune(bm, bn, tm, tn, bk, fold)
                        item = {"bm": bm, "bn": bn, "tm": tm, "tn": tn, "bk": bk, "fold": fold}
                        (rejected if why else viable).append(dict(item, reason=why) if why else item)
    return viable, rejected


def v5_name(bm, bn, tm, tn, bk, fold):
    t = (bm // tm) * (bn // tn)
    return f"p5_{bm}x{bn}_t{t}_k{bk}_" + (f"f{fold}" if fold else "acc32")


# Built set (order is the pipeline-slot order, 171 + index): FP32-accumulate and fold-16 for each practical tile/workgroup shape, the
# full fold sweep (4..64) on the 64x64 / 128-invocation tile, and one opt-in
# experimental 128x256 FP32-accumulate tile (rejected by prune() for packed folding).
_BUILT = [
    (32, 32, 4, 4, 16, 0), (32, 32, 4, 4, 16, 16),
    (64, 32, 4, 4, 16, 0), (64, 32, 4, 4, 16, 16),
    (64, 64, 4, 4, 16, 0), (64, 64, 4, 4, 16, 16),
    (64, 64, 8, 4, 16, 0), (64, 64, 8, 4, 16, 4), (64, 64, 8, 4, 16, 8), (64, 64, 8, 4, 16, 16),
    (64, 64, 8, 4, 16, 32), (64, 64, 8, 4, 16, 64), (64, 64, 8, 4, 32, 16), (64, 64, 8, 4, 32, 32),
    (64, 128, 4, 8, 16, 0), (64, 128, 4, 8, 16, 16),
    (128, 64, 8, 4, 16, 0), (128, 64, 8, 4, 16, 16), (128, 64, 8, 8, 16, 16),
    (128, 128, 8, 8, 16, 0), (128, 128, 8, 8, 16, 16), (128, 128, 8, 8, 16, 64),
    (128, 256, 8, 16, 16, 0),
]
EXPERIMENTAL = {(128, 256, 8, 16, 16, 0)}
V5_HALF = []
for _bm, _bn, _tm, _tn, _bk, _fold in _BUILT:
    V5_HALF.append({
        "name": v5_name(_bm, _bn, _tm, _tn, _bk, _fold),
        "bm": _bm, "bn": _bn, "tm": _tm, "tn": _tn, "bk": _bk, "fold": _fold,
        "threads": (_bm // _tm) * (_bn // _tn),
        "experimental": (_bm, _bn, _tm, _tn, _bk, _fold) in EXPERIMENTAL,
        "defines": {"BM": _bm, "BN": _bn, "TM": _tm, "TN": _tn, "BK": _bk, "FOLD": _fold},
    })
V5_SLOT_BASE = 171
assert len(V5_HALF) <= 28, "V5 pipelines occupy slots 171-198"


def cmake_lines():
    """The variant file consumed by CMakeLists.txt (name:BM:BN:TM:TN:BK:FOLD)."""
    return [f"{v['name']}:{v['bm']}:{v['bn']}:{v['tm']}:{v['tn']}:{v['bk']}:{v['fold']}" for v in V5_HALF]


def cpp_table():
    rows = ",".join(f"{{{v['bm']},{v['bn']},{v['bk']},{v['fold']},{(v['bm']//v['tm'])*(v['bn']//v['tn'])},{1 if v['experimental'] else 0},\"{v['name']}.spv\"}}" for v in V5_HALF)
    return rows


if __name__ == "__main__":
    import json, sys
    viable, rejected = search_space()
    if "--write" in sys.argv:
        from pathlib import Path
        root = Path(__file__).resolve().parent.parent
        (root / "shaders" / "phoenix_v5_variants.txt").write_text("\n".join(cmake_lines()) + "\n")
        (root / "src" / "phoenix_v5_table.inc").write_text(
            "// Generated by tools/phoenix_kernels.py --write. {bm,bn,bk,fold,threads,experimental,spv}\n" + cpp_table() + "\n")
    print(json.dumps({"raw": len(viable) + len(rejected), "viable": len(viable), "rejected": len(rejected), "built": len(V5_HALF)}))
