#!/usr/bin/env python3
"""Analytical (simulated) TFLOP/s for the gfx1100 WMMA GEMM kernels — no gfx1100 GPU needed.

Roofline with explicit assumptions:

  gfx1100 (RDNA3): 2 SIMD32 per CU, wave32. FP32 VALU single-issue = 32 lanes * 2 FLOP
  = 64 FLOP/cycle/SIMD.  WMMA throughput = 2x FP32 VALU -> 128 FLOP/cycle/SIMD, i.e. one
  16x16x16x16 f16 WMMA (8192 FLOP) occupies the pipe for 64 cycles per wave.
  instruction issue: 1 instr/cycle/SIMD (VOPD dual-issue ignored -> conservative).
  LDS: ds_read_b128 = 4 cycles (512 B/wave at 128 B/cycle), ds_write_b32 = 1 cycle.
  memory: per workgroup-k-tile bytes = (BM + BN) * BK * 2 (f16); bound = min(DRAM, L2).
    DRAM  = 960 GB/s (RX 7900 XTX GDDR6), Infinity Cache (L2) = 96 MB @ ~5.3 TB/s.
    two scenarios: all-miss (DRAM only) and L2-resident (cache absorbs the reuse).
  occupancy: waves/SIMD = min(512 // vgpr, LDS-based, 16); pipe util = min(1, occ/2)
    (>=2 waves per SIMD are assumed enough to hide WMMA latency).
"""
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GHISC = os.path.join(ROOT, "target", "release", "ghisc.exe")

DEVICES = {
    # name: (CUs, GHz, DRAM GB/s, L2 GB/s, L2 MB)
    "RX 7900 XTX": (96, 2.50, 960.0, 5300.0, 96),
    "RX 7900 XT": (84, 2.40, 800.0, 5300.0, 96),
    "RX 7900 GRE": (80, 2.245, 576.0, 5300.0, 96),
}
FP32_VALU = 64.0     # FLOP/cycle/SIMD
WMMA_FPC = 128.0     # 2x FP32 VALU
FLOP_PER_WMMA = 8192.0

OP = re.compile(r"^\s+([a-z][a-z0-9_]+)")
ADDR = re.compile(r"^v_(add|sub|mul|lshl|lshr|and|or|xor|mov)")


def parse(path):
    p = subprocess.run([GHISC, "info", path], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    lines = p.stdout.splitlines()
    l0 = next(i for i, l in enumerate(lines) if l.strip() == ".Lfor_0:")
    l1 = next(i for i in range(l0 + 1, len(lines)) if lines[i].strip() == ".Lendfor_1:")
    counts, total, barrier, addr = {}, 0, 0, 0
    vgpr = 0
    shared = 0
    for l in lines:
        t = l.strip()
        if t.startswith(".amdhsa_next_free_vgpr "):
            vgpr = int(t.split()[-1])
        if t.startswith("; kernel"):
            m = re.search(r"shared=(\d+)", t)
            if m:
                shared = int(m.group(1))
    for l in lines[l0 + 1:l1]:
        m = OP.match(l)
        if not m:
            continue
        op = m.group(1)
        counts[op] = counts.get(op, 0) + 1
        total += 1
        if op == "s_barrier":
            barrier += 1
        if ADDR.match(op):
            addr += 1
    return counts, total, barrier, addr, vgpr, shared


def estimate(path, cus, ghz, dram, l2, l2mb):
    counts, total, barrier, addr, vgpr, shared = parse(path)
    wmma = counts.get("v_wmma_f32_16x16x16_f16", 0)
    r128 = counts.get("ds_read_b128", 0)
    w32 = counts.get("ds_write_b32", 0)
    gld = counts.get("global_load_dwordx4", 0) + counts.get("global_load_dwordx2", 0) + counts.get("global_load_dword", 0)
    fpc = WMMA_FPC
    peak = cus * 2 * fpc * ghz * 1e9
    c_wmma = wmma * FLOP_PER_WMMA / fpc
    c_issue = float(total)
    c_lds = r128 * 4.0 + w32 * 1.0
    # waves per workgroup from tile geometry: FLOPs per k-tile = BM*BN*BK*2 = waves * wmma * 8192
    m = re.search(r"_(\d+)x(\d+)x(\d+)", os.path.basename(path))
    BM, BN, BK = (int(x) for x in m.groups()) if m else (128, 64, 32)
    waves_wg = max(1, round(BM * BN * BK * 2 / (wmma * FLOP_PER_WMMA))) if wmma else 4
    # occupancy estimate: 512 VGPR / SIMD, 64 KB LDS / SIMD (128 KB per WGP / 2), max 16 waves/SIMD
    occ_vgpr = 512 // max(1, vgpr)
    occ_lds = 65536 // max(1, shared // waves_wg) if shared else 16
    occ = max(1, min(occ_vgpr, occ_lds, 16))
    util = min(1.0, occ / 2.0)
    cycles = max(c_wmma, c_issue, c_lds) / util
    flops = wmma * FLOP_PER_WMMA            # per wave per k-tile
    compute_tf = (flops / cycles) / fpc * (cus * 2 * fpc * ghz * 1e9) / 1e12
    # memory: bytes per workgroup per k-tile = (BM + BN) * BK * 2 (f16 in), FLOPs = BM*BN*BK*2
    bytes_kt = (BM + BN) * BK * 2
    ai = (BM * BN * BK * 2) / bytes_kt
    dram_tf = dram * 1e9 * ai / 1e12
    l2_tf = l2 * 1e9 * ai / 1e12
    return {
        "name": os.path.basename(path).replace(".Ghisprog", ""), "wmma": wmma, "total": total,
        "r128": r128, "w32": w32, "gld": gld, "barrier": barrier, "addr": addr,
        "vgpr": vgpr, "shared": shared, "occ": occ, "util": util,
        "c_wmma": c_wmma, "c_issue": c_issue, "c_lds": c_lds, "cycles": cycles,
        "peak": peak / 1e12, "compute_tf": compute_tf, "dram_tf": dram_tf, "l2_tf": l2_tf,
        "bound": min(compute_tf, dram_tf), "bound_l2": min(compute_tf, l2_tf),
        "addr_share": addr / max(1, total), "barrier_share": barrier / max(1, total),
        "mem_share": (r128 + w32 + gld) / max(1, total),
    }


def main():
    names = sys.argv[1:] or [
        "kernels/gemm/hgemm_wmma_128x64x32.Ghisprog",
        "kernels/gemm/hgemm_wmma_128x64x64.Ghisprog",
        "kernels/gemm/hgemm_wmma_128x128x32.Ghisprog",
        "kernels/gemm/hgemm_wmma_64x128x32.Ghisprog",
        "kernels/gemm/hgemm_wmma_64x64x32.Ghisprog",
    ]
    for dev, (cus, ghz, dram, l2, l2mb) in DEVICES.items():
        peak = cus * 2 * WMMA_FPC * ghz / 1e3
        print(f"\n== {dev}: {cus} CU x 2 SIMD32 @ {ghz} GHz, WMMA peak {peak:.1f} TFLOP/s "
              f"(2x FP32 VALU {peak/2:.1f}), DRAM {dram:.0f} GB/s ==")
        print(f"{'kernel':30}{'wmma':>5}{'loop':>5}{'vgpr':>5}{'LDS':>7}{'occ':>4}"
              f"{'TF_comp':>8}{'TF_dram':>8}{'TF_L2':>7}{'bound':>7}{'boundL2':>8}"
              f"{'addr%':>7}{'bar%':>6}{'mem%':>6}")
        for n in names:
            p = n if os.path.isabs(n) else os.path.join(ROOT, n)
            r = estimate(p, cus, ghz, dram, l2, l2mb)
            print(f"{r['name']:30}{r['wmma']:5d}{r['total']:5d}{r['vgpr']:5d}{r['shared']:7d}{r['occ']:4d}"
                  f"{r['compute_tf']:8.1f}{r['dram_tf']:8.1f}{r['l2_tf']:7.1f}{r['bound']:7.1f}{r['bound_l2']:8.1f}"
                  f"{r['addr_share']*100:6.1f}%{r['barrier_share']*100:5.1f}%{r['mem_share']*100:5.1f}%")


if __name__ == "__main__":
    main()
