#!/usr/bin/env python3
"""M2 GEMM autotune: generate candidate tiles, benchmark with ghisgemm, rank.

Only touches kernel .Ghisprog files + this script (the host binary ghisgemm is
used as-is: it compiles the kernel through the same cached path as everything else).

Usage:
  python autotune_gemm.py [--quick]
Writes candidates to <workspace>/.tmp_m2/ (not shipped) and prints the ranking.
"""
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TMP = os.path.join(ROOT, ".tmp_m2")
GHISGEMM = os.path.join(ROOT, "target", "release", "ghisgemm.exe")

sys.path.insert(0, HERE)
import gen_gemm_sprint as G  # noqa: E402

TFLOP = re.compile(r"([0-9.]+) TFLOP/s")
WORST = re.compile(r"worst abs diff \(f64 ref\) = ([0-9.eE+-]+)")


def run_ghisgemm(path, m, n, k, f16in, check, rep):
    args = [GHISGEMM, path, "--m", str(m), "--n", str(n), "--k", str(k),
            "--check", "1" if check else "0", "--rep", str(rep)]
    if f16in:
        args += ["--f16in", "1"]
    p = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = p.stdout + p.stderr
    m1 = TFLOP.search(out)
    if not m1:
        return None, out.strip().splitlines()[-1][:120] if out.strip() else "no output"
    w = WORST.search(out)
    return (float(m1.group(1)), float(w.group(1)) if w else None), ""


def sgemm_candidates():
    seen = set()
    out = []
    for BK in (8, 16, 32):
        for WX in (8, 16):
            for WY in (8, 16):
                for TM in (4, 8, 16):
                    for TN in (4, 8, 16):
                        BM, BN = WY * TM, WX * TN
                        if (BM, BN) not in ((64, 64), (64, 128), (128, 64), (128, 128)):
                            continue
                        if TM * TN > 128 or TM * TN < 32:
                            continue
                        NT = WX * WY
                        if not (64 <= NT <= 256):
                            continue
                        KG, CG = BK // 4, BN // 4
                        if (BM * KG) % NT or (BK * CG) % NT:
                            continue
                        if TN % 4:
                            continue
                        key = (BK, TM, TN, WX, WY)
                        if key in seen:
                            continue
                        seen.add(key)
                        out.append(key)
    return out


def hgemm_candidates():
    out = []
    for BM in (64, 128):
        for BN in (64, 128, 256):
            for BK in (8, 16, 32):
                for TM in (8, 16):
                    for TN in (8, 16):
                        if BM % TM or BN % TN:
                            continue
                        if TM * TN > 128 or TM * TN < 64:
                            continue
                        TML, TNL = BN // TN, BM // TM
                        NT = TML * TNL
                        if not (64 <= NT <= 256):
                            continue
                        KG, BK2, CG = BK // 8, BK // 2, BN // 4
                        if BK < 8 or (BM * KG) % NT or (BK2 * CG) % NT:
                            continue
                        if TN % 4 or BK2 % 1:
                            continue
                        out.append((BM, BN, BK, TM, TN))
    return out


def main():
    quick = "--quick" in sys.argv
    os.makedirs(TMP, exist_ok=True)
    m = 2048 if quick else 2048
    results = {"sgemm": [], "hgemm": []}

    print("== SGEMM v5 sweep (%dx%dx%d) ==" % (m, m, m))
    for i, (BK, TM, TN, WX, WY) in enumerate(sgemm_candidates()):
        try:
            name = G.gen_sgemm_v5(BK=BK, TM=TM, TN=TN, WX=WX, WY=WY, outdir=TMP)
        except AssertionError:
            continue
        path = os.path.join(TMP, name + ".Ghisprog")
        r, err = run_ghisgemm(path, m, m, m, False, False, 3)
        if r is None:
            print("  skip %-34s %s" % (name, err))
            continue
        print("  %-34s %6.2f TFLOP/s" % (name, r[0]))
        results["sgemm"].append((r[0], name))
    results["sgemm"].sort(reverse=True)

    print("== HGEMM f16 v4 sweep (%dx%dx%d) ==" % (m, m, m))
    for (BM, BN, BK, TM, TN) in hgemm_candidates():
        try:
            name = G.gen_hgemm_f16_v4(BM=BM, BN=BN, BK=BK, TM=TM, TN=TN, outdir=TMP)
        except AssertionError:
            continue
        path = os.path.join(TMP, name + ".Ghisprog")
        r, err = run_ghisgemm(path, m, m, m, True, False, 3)
        if r is None:
            print("  skip %-34s %s" % (name, err))
            continue
        print("  %-34s %6.2f TFLOP/s" % (name, r[0]))
        results["hgemm"].append((r[0], name))
    results["hgemm"].sort(reverse=True)

    print()
    for kind in ("sgemm", "hgemm"):
        print("TOP %s (2048^3):" % kind)
        for tf, name in results[kind][:5]:
            print("   %6.2f  %s" % (tf, name))
    # 4096 re-run of the top 3 of each
    print()
    for kind in ("sgemm", "hgemm"):
        for tf, name in results[kind][:3]:
            path = os.path.join(TMP, name + ".Ghisprog")
            r, err = run_ghisgemm(path, 4096, 4096, 4096, kind == "hgemm", False, 3)
            if r:
                print("4096  %-34s %6.2f TFLOP/s" % (name, r[0]))


if __name__ == "__main__":
    main()
