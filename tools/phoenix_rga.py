#!/usr/bin/env python3
"""Phoenix offline compiler analysis (Apex Tech V4.2).

Compiles GEMM shader variants with glslc and AMD Radeon GPU Analyzer (RGA,
``-s vk-spv-offline``) for RDNA targets and reports, per variant and ASIC:

* VGPR / SGPR use, VGPR spills, scratch bytes and LDS bytes (RGA statistics);
* an occupancy estimate (wave32, 1024 VGPRs and 20 waves per SIMD on RDNA 1/2,
  64 KiB LDS per workgroup processor);
* the hot loop: the backward-branch loop with the most FMA instructions, with its
  per-iteration counts of packed FP16 FMAs (v_pk_fma_f16), mixed FMAs
  (v_fma_mix_f32), FP32 FMAs (v_fmac_f32/v_fma_f32), LDS reads, moves and
  conversions, plus an "FMA density" = useful lane-FMAs per VALU instruction
  (v_pk_fma_f16 counts as 2).

This is OFFLINE COMPILER ANALYSIS only. It is not a hardware measurement; it
cannot see clocks, memory latency, cache behaviour or driver-chosen wave size.
The Windows driver uses the same PAL/LLPC compiler family but may make different
choices. Results are labelled ``source=rga_offline`` in the JSON output.

Usage:
  python tools/phoenix_rga.py --rga /path/to/rga --out phoenix-rga.json [--asic gfx1010 ...]
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHADERS = ROOT / "shaders"

# (name, shader, defines). Mirrors the CMake variant tables; Phoenix V5 entries are added
# from tools/phoenix_kernels.py so this tool and the build cannot drift apart.
def variants():
    sys.path.insert(0, str(ROOT / "tools"))
    import phoenix_kernels  # noqa: E402
    out = []
    for v in phoenix_kernels.V31_HALF:
        out.append((v["name"], "apex_v31_gemm_f16.comp", v["defines"]))
    for v in phoenix_kernels.V5_HALF:
        out.append((v["name"], "phoenix_gemm_f16.comp", v["defines"]))
    for v in phoenix_kernels.V3_FP32:
        out.append((v["name"], "apex_v3_gemm.comp", v["defines"]))
    return out

FMA_PK = re.compile(r"^\s*v_pk_fma_f16\b")
FMA_MIX = re.compile(r"^\s*v_fma_mix(lo|hi)?_f(16|32)\b")
FMA_32 = re.compile(r"^\s*v_(fmac|fma|mac|mad)_f32(_e32|_e64)?\b")
VALU = re.compile(r"^\s*v_")
LDS_READ = re.compile(r"^\s*ds_read")
LDS_WRITE = re.compile(r"^\s*ds_write")
MOV = re.compile(r"^\s*v_mov_b32")
CVT = re.compile(r"^\s*v_cvt_")
PERM = re.compile(r"^\s*v_(perm_b32|pack_b32_f16|lshl_or_b32|and_or_b32|lshrrev_b32|bfi_b32)")
SCRATCH = re.compile(r"^\s*(scratch_|buffer_(store|load)_dword[^ ]*\s.*\boff(set)?\b.*s\[0:3\])")
BARRIER = re.compile(r"^\s*s_barrier\b")
LABEL = re.compile(r"^(_L\d+):")
BRANCH = re.compile(r"^\s*s_(cbranch_\w+|branch)\s+(_L\d+)")


def instructions(isa_text):
    lines = []
    for raw in isa_text.splitlines():
        code = raw.split("//")[0].rstrip()
        if not code.strip():
            continue
        lines.append(code)
    return lines


def loops(lines):
    labels = {}
    for i, line in enumerate(lines):
        m = LABEL.match(line.strip())
        if m:
            labels[m.group(1)] = i
    found = []
    for i, line in enumerate(lines):
        m = BRANCH.match(line)
        if m and m.group(2) in labels and labels[m.group(2)] < i:
            found.append((labels[m.group(2)], i))
    return found


def is_fma(x):
    return bool(FMA_PK.match(x) or FMA_MIX.match(x) or FMA_32.match(x))


def hot_loop(lines):
    """Innermost loop with the most FMA instructions (static body)."""
    best = None
    for start, end in loops(lines):
        body = lines[start:end + 1]
        fmas = sum(1 for x in body if is_fma(x))
        if fmas and (best is None or fmas > best[0] or (fmas == best[0] and len(body) < len(best[1]))):
            best = (fmas, body)
    return best[1] if best else []


def tile_loop(lines, lane_fma_per_tile):
    """Dynamic VALU estimate for one K tile: the barrier-containing loop with the most FMAs,
    with nested loops weighted by the trip count needed to issue the tile's FMAs."""
    all_loops = loops(lines)
    outer = None
    for start, end in all_loops:
        body = lines[start:end + 1]
        if not any(BARRIER.match(x) for x in body):
            continue
        fmas = sum(1 for x in body if is_fma(x))
        if fmas and (outer is None or fmas > outer[2]):
            outer = (start, end, fmas)
    if not outer:
        # No barrier-carrying loop holds FMAs: fall back to the FMA-richest loop.
        for start, end in all_loops:
            fmas = sum(1 for x in lines[start:end + 1] if is_fma(x))
            if fmas and (outer is None or fmas > outer[2]):
                outer = (start, end, fmas)
    if not outer:
        return None
    start, end, _ = outer
    stats = classify(lines[start:end + 1])
    for s2, e2 in all_loops:
        if start < s2 and e2 < end:
            inner = classify(lines[s2:e2 + 1])
            if inner["lane_fma"]:
                trips = max(1, round((lane_fma_per_tile - (stats["lane_fma"] - inner["lane_fma"])) / inner["lane_fma"]))
                for key in ("instructions", "valu", "v_pk_fma_f16", "v_fma_mix", "fp32_fma", "lds_read", "v_mov", "v_cvt", "pack_permute", "lane_fma"):
                    stats[key] += (trips - 1) * inner[key]
    stats["estimate"] = "nested_trip_count"
    if stats["lane_fma"] and stats["lane_fma"] < 0.85 * lane_fma_per_tile:
        # The compiler split the K tile across a loop structure this parser cannot nest
        # (e.g. V3.1's partially unrolled K loop). Scale the FMA-carrying loop to a full tile;
        # overhead outside it is not counted, so density is an upper bound.
        f = lane_fma_per_tile / stats["lane_fma"]
        for key in ("instructions", "valu", "v_pk_fma_f16", "v_fma_mix", "fp32_fma", "lds_read", "v_mov", "v_cvt", "pack_permute", "lane_fma"):
            stats[key] = int(round(stats[key] * f))
        stats["estimate"] = "scaled_upper_bound_density"
    stats["fma_density"] = round(stats["lane_fma"] / stats["valu"], 4) if stats["valu"] else 0.0
    stats["valu_per_k_step"] = None
    return stats


def classify(body):
    count = lambda rx: sum(1 for x in body if rx.match(x))
    pk, mix, f32 = count(FMA_PK), count(FMA_MIX), count(FMA_32)
    valu = count(VALU)
    lane_fma = 2 * pk + mix + f32
    return {
        "instructions": len(body), "valu": valu, "v_pk_fma_f16": pk, "v_fma_mix": mix, "fp32_fma": f32,
        "lds_read": count(LDS_READ), "lds_write": count(LDS_WRITE), "v_mov": count(MOV), "v_cvt": count(CVT),
        "pack_permute": count(PERM), "barriers": count(BARRIER),
        "lane_fma": lane_fma, "fma_density": round(lane_fma / valu, 4) if valu else 0.0,
    }


def occupancy(vgprs, lds, threads):
    # RDNA 1/2 wave32: 1024 VGPRs per SIMD lane, granule 8; up to 20 waves per SIMD.
    # A workgroup processor (2 CUs, 4 SIMDs) shares 128 KiB LDS in WGP mode; a CU-mode
    # workgroup sees 64 KiB. Waves of one workgroup are spread over the SIMDs of a CU.
    if vgprs <= 0:
        return None
    granule = (vgprs + 7) // 8 * 8
    waves_vgpr = min(20, 1024 // granule)
    waves_per_group = max(1, (threads + 31) // 32)
    groups_lds = (65536 // lds) if lds else 64
    # Two SIMDs per CU in CU mode.
    groups_vgpr = (2 * waves_vgpr) // waves_per_group
    groups = max(0, min(groups_lds, groups_vgpr))
    return {"vgpr_waves_per_simd": waves_vgpr, "workgroups_per_cu": groups,
            "waves_per_simd": min(20, groups * waves_per_group // 2)}


def analyse(rga, glslc, name, shader, defines, asic, work):
    spv = work / f"{name}.spv"
    args = [glslc, "--target-env=vulkan1.1", "-O"] + [f"-D{k}={v}" for k, v in defines.items()] + [str(SHADERS / shader), "-o", str(spv)]
    subprocess.run(args, check=True, capture_output=True)
    out = work / f"{name}_{asic}"
    out.mkdir(exist_ok=True)
    r = subprocess.run([rga, "-s", "vk-spv-offline", "-c", asic, "--isa", str(out / "isa.txt"), "-a", str(out / "stats.csv"), "--comp", str(spv)],
                       capture_output=True, text=True)
    isa = next(out.glob("*isa*comp*.txt"), None)
    stats = next(out.glob("*stats*comp*.csv"), None)
    if r.returncode or not isa or not stats:
        return {"name": name, "asic": asic, "status": "compile_failed", "log": (r.stdout + r.stderr)[-600:]}
    head, row = stats.read_text().strip().splitlines()[:2]
    st = dict(zip(head.split(","), row.split(",")))
    lines = instructions(isa.read_text())
    threads = (int(defines["BM"]) // int(defines["TM"])) * (int(defines["BN"]) // int(defines["TN"]))
    vgprs, lds = int(st["USED_VGPRs"]), int(st["USED_LDS_BYTES"])
    total = classify(lines)
    loop = classify(hot_loop(lines))
    bk = int(defines.get("BK", 16))
    tile = tile_loop(lines, int(defines["TM"]) * int(defines["TN"]) * bk)
    if tile:
        tile["valu_per_k_step"] = round(tile["valu"] / bk, 2)
    return {
        "name": name, "asic": asic, "status": "ok", "source": "rga_offline", "shader": shader, "defines": defines,
        "threads": threads, "vgprs": vgprs, "sgprs": int(st["USED_SGPRs"]), "vgpr_spills": int(st["VGPR_SPILLS"]),
        "sgpr_spills": int(st["SGPR_SPILLS"]), "scratch_bytes": int(st["SCRATCH_MEM"]), "lds_bytes": lds,
        "isa_bytes": int(st["ISA_SIZE"]), "occupancy": occupancy(vgprs, lds, threads),
        "whole_kernel": total, "hot_loop": loop, "k_tile": tile,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rga", default=shutil.which("rga") or "rga")
    ap.add_argument("--glslc", default=shutil.which("glslc") or "glslc")
    ap.add_argument("--asic", action="append", default=None)
    ap.add_argument("--only", action="append", default=None, help="variant name substring filter")
    ap.add_argument("--out", default="phoenix-rga.json")
    ap.add_argument("--markdown", default=None)
    a = ap.parse_args()
    asics = a.asic or ["gfx1010", "gfx1030", "gfx1031"]
    version = subprocess.run([a.rga, "--version"], capture_output=True, text=True).stdout.strip().splitlines()
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for name, shader, defines in variants():
            if a.only and not any(s in name for s in a.only):
                continue
            for asic in asics:
                res = analyse(a.rga, a.glslc, name, shader, defines, asic, work)
                results.append(res)
                if res["status"] == "ok":
                    h = res["k_tile"] or res["hot_loop"]
                    print(f"{asic} {name:28s} vgpr={res['vgprs']:3d} spill={res['vgpr_spills']} scratch={res['scratch_bytes']} lds={res['lds_bytes']:5d} "
                          f"waves/simd={res['occupancy']['waves_per_simd']:2d} k-tile: lane_fma={h['lane_fma']} valu={h['valu']} mov={h['v_mov']} "
                          f"cvt={h['v_cvt']} density={h['fma_density']}", flush=True)
                else:
                    print(f"{asic} {name} {res['status']}", flush=True)
    doc = {"tool": "phoenix_rga", "source": "rga_offline", "rga_version": version[-1] if version else "unknown",
           "note": "Offline compiler analysis. Not a physical GPU measurement.", "results": results}
    Path(a.out).write_text(json.dumps(doc, indent=1))
    if a.markdown:
        rows = ["| ASIC | Kernel | VGPRs | Spills | LDS | Waves/SIMD | Lane FMAs per K tile | VALU per K tile | v_mov | FMA density |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in results:
            if r["status"] != "ok":
                rows.append(f"| {r['asic']} | {r['name']} | compile failed | | | | | | | |")
                continue
            h = r["k_tile"] or r["hot_loop"]
            rows.append(f"| {r['asic']} | {r['name']} | {r['vgprs']} | {r['vgpr_spills']} | {r['lds_bytes']} | {r['occupancy']['waves_per_simd']} | {h['lane_fma']} | {h['valu']} | {h['v_mov']} | {h['fma_density']} |")
        Path(a.markdown).write_text("\n".join(rows) + "\n")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
