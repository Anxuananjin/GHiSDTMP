#!/usr/bin/env python3
"""gfx1100 (RDNA3) WMMA FP16 GEMM kernel generator.

C[m,n] = A[m,k] * B[k,n] with the same packing as the v0.0.2 native-f16 HGEMM
(`ghisgemm --f16in 1`):
    a: [m, k/2] u32   a[row,q]  = pack_f16(A[row,2q],   A[row,2q+1])
    b: [k/2, n] u32   b[p,col]  = pack_f16(B[2p,col],   B[2p+1,col])
    c: [m, n]   f32

Layout (all wave32; workgroup = `threads` = waves*32):
  block tile BM x BN, K tile BK (f16)  ->  WK = BK/2 u32 words, KSTEPS = BK/16
  wave grid WM x WN (WM = BM/32, WN = BN/(16*NT)); each wave owns MT x NT WMMA
  16x16 tiles; MT = BM/WM/16 = 2 always (32 rows per wave).
  accumulators: MT*NT x 8 f32 VGPRs via GHiSDTMP `wmma_init` / `wmma`.

  LDS, double buffered:
    as_ : [u32; 2 * BM * WK]   A row-major   [row][WK]
    bs_ : [u32; 2 * BN * WK]   B column-major [col][WK]  (transposed at staging, so a
                               WMMA B fragment (16 k values of one column) is one ld8)
  k loop (single barrier per iteration):
    prefetch next tile's global ld4 into registers
    compute the current tile from LDS: per k step, ld8 A fragments and B fragments
    (double buffered across k steps: load kk+1 before wmma kk), 4..8 WMMA per step
    store the prefetched registers into the other LDS buffer
    barrier()

Fragment layouts are the RDNA3 WMMA ones (AMD ROCm optimization guide, "RDNA3
dense WMMA builtins"):
  A/B: lane L covers row/col (L mod 16); 8 VGPRs hold k = 0..15 as f16x2.
       Lanes 0-15 and 16-31 read the same row/col: matrix replication is built in.
  D  : lane L, VGPR g -> row g*2 + (L/16), col L mod 16.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "kernels", "gemm")


def gen(BM=128, BN=64, BK=32, threads=256, NT=2):
    """NT = WMMA tiles per wave along N; wave tile = 32 x (16*NT)."""
    waves = threads // 32
    WM = BM // 32
    WN = waves // WM
    MT = 2
    assert BM == WM * 32 and BN == WN * NT * 16, (BM, BN, threads, NT, WM, WN)
    assert BK % 16 == 0
    WK = BK // 2
    KSTEPS = BK // 16
    AW = BM * WK
    BW = BN * WK
    a_chunks = AW // 4
    b_chunks = BW // 4
    assert a_chunks % threads == 0 and b_chunks % threads == 0
    a_per = a_chunks // threads
    b_per = b_chunks // threads
    qchunks = WK // 4
    bchunks = BN // 4
    name = f"hgemm_wmma_{BM}x{BN}x{BK}"
    A = []
    ap = A.append
    ap(f"# GHiSDTMP gfx1100 WMMA FP16 GEMM {BM}x{BN}x{BK}: RDNA3 v_wmma_f32_16x16x16_f16.")
    ap(f"# workgroup {threads} ({waves} waves): wave grid {WM}x{WN}; wave tile {BM // WM}x{BN // WN} = {MT}x{NT} WMMA tiles.")
    ap("# Double-buffered LDS (A row-major, B column-major so each B fragment is one ld8),")
    ap("# global ld4 prefetch of the next k tile, one barrier per k tile, ld8 fragments double-buffered.")
    ap("# Input packing: a [m, k/2] u32 f16x2 along k; b [k/2, n] u32 f16x2 along k; c [m, n] f32.")
    ap(f"#[workgroup({threads}, 1, 1)]")
    ap("#[target(gfx1100)]")
    ap("fn %s(a: ptr<u32>, b: ptr<u32>, c: ptr<f32>, m: u32, n: u32, k: u32):" % name)
    ap(f"    shared as_: [u32; {2 * AW}]")
    ap(f"    shared bs_: [u32; {2 * BW}]")
    ap("    let tid = lid.x")
    ap("    let w = tid >> 5")
    ap("    let lane = tid & 31")
    ap("    let lr = lane & 15")
    ap("    let half = lane >> 4")
    ap(f"    let bm = wid.y * {BM}")
    ap(f"    let bn = wid.x * {BN}")
    ap(f"    let wm = w & {WM - 1}")
    ap(f"    let wn = w >> {(WM - 1).bit_length()}")
    ap("    let k2 = k >> 1")
    # ---- staging coordinates (hoisted) ----
    for i in range(a_per):
        ap(f"    let cA{i} = tid + {i * threads}")
        ap(f"    let rowA{i} = cA{i} >> {qchunks.bit_length() - 1}")
        ap(f"    let qA{i} = cA{i} & {qchunks - 1}")
        ap(f"    let arow{i} = (bm + rowA{i}) * k2 + qA{i} * 4")
        ap(f"    let ash{i} = rowA{i} * {WK} + qA{i} * 4")
    for i in range(b_per):
        ap(f"    let cB{i} = tid + {i * threads}")
        ap(f"    let pB{i} = cB{i} >> {bchunks.bit_length() - 1}")
        ap(f"    let cqB{i} = cB{i} & {bchunks - 1}")
        ap(f"    let brow{i} = pB{i} * n + bn + cqB{i} * 4")
        ap(f"    let bsc{i} = cqB{i} * 4")
    # ---- WMMA fragment coordinates ----
    for mt in range(MT):
        ap(f"    let arowm{mt} = (wm * {32} + {mt * 16} + lr) * {WK}")
    for nt in range(NT):
        ap(f"    let bcoln{nt} = (wn * {16 * NT} + {nt * 16} + lr) * {WK}")
    # ---- accumulators ----
    for mt in range(MT):
        for nt in range(NT):
            names = ", ".join(f"d{mt}{nt}_{g}" for g in range(8))
            ap(f"    wmma_init({names})")
    # ---- prologue: stage k tile 0 into LDS buffer 0 ----
    ap("    # prologue: tile 0 -> LDS buffer 0")
    for i in range(a_per):
        ap(f"    let (qa{i}_0, qa{i}_1, qa{i}_2, qa{i}_3) = ld4(a, arow{i})")
    for i in range(b_per):
        ap(f"    let (qb{i}_0, qb{i}_1, qb{i}_2, qb{i}_3) = ld4(b, brow{i})")
    for i in range(a_per):
        for j in range(4):
            ap(f"    as_[ash{i} + {j}] = qa{i}_{j}")
    for i in range(b_per):
        ap(f"    bs_[(bsc{i} + {j}) * {WK} + pB{i}] = qb{i}_{j}".replace("{j}", str(j)))
    ap("    barrier()")
    ap(f"    for kt in range(k >> {BK.bit_length() - 1}):")
    ap("        let buf = kt & 1")
    ap(f"        let knext = min((kt + 1) * {WK}, k2 - {WK})")
    ap("        # prefetch next k tile (global -> registers)")
    for i in range(a_per):
        ap(f"        let (pa{i}_0, pa{i}_1, pa{i}_2, pa{i}_3) = ld4(a, arow{i} + knext)")
    for i in range(b_per):
        ap(f"        let (pb{i}_0, pb{i}_1, pb{i}_2, pb{i}_3) = ld4(b, brow{i} + knext * n)")
    ap("        # fragment base addresses (hoisted)")
    ap(f"        let abuf = buf * {AW}")
    ap(f"        let bbuf = buf * {BW}")
    for mt in range(MT):
        ap(f"        let abA{mt} = abuf + arowm{mt}")
    for nt in range(NT):
        ap(f"        let abB{nt} = bbuf + bcoln{nt}")
    # fragments double-buffered across k steps
    for mt in range(MT):
        names = ", ".join(f"fa{mt}_0_{q}" for q in range(8))
        ap(f"        let ({names}) = ld8(as_, abA{mt})")
    for nt in range(NT):
        names = ", ".join(f"fb{nt}_0_{q}" for q in range(8))
        ap(f"        let ({names}) = ld8(bs_, abB{nt})")
    for kk in range(KSTEPS):
        if kk + 1 < KSTEPS:
            for mt in range(MT):
                names = ", ".join(f"fa{mt}_{kk + 1}_{q}" for q in range(8))
                ap(f"        let ({names}) = ld8(as_, abA{mt} + {(kk + 1) * 8})")
            for nt in range(NT):
                names = ", ".join(f"fb{nt}_{kk + 1}_{q}" for q in range(8))
                ap(f"        let ({names}) = ld8(bs_, abB{nt} + {(kk + 1) * 8})")
        for mt in range(MT):
            for nt in range(NT):
                acc = ", ".join(f"d{mt}{nt}_{g}" for g in range(8))
                av = ", ".join(f"fa{mt}_{kk}_{q}" for q in range(8))
                bv = ", ".join(f"fb{nt}_{kk}_{q}" for q in range(8))
                ap(f"        wmma({acc}, {av}, {bv})")
    ap("        # write the prefetched tile into the other LDS buffer")
    ap("        let nbuf = 1 - buf")
    ap(f"        let nbA = nbuf * {AW}")
    ap(f"        let nbB = nbuf * {BW}")
    for i in range(a_per):
        ap(f"        let na{i} = nbA + ash{i}")
        for j in range(4):
            ap(f"        as_[na{i} + {j}] = pa{i}_{j}")
    for i in range(b_per):
        ap(f"        let nb{i} = nbB + pB{i} + bsc{i} * {WK}")
        for j in range(4):
            ap(f"        bs_[nb{i} + {j * WK}] = pb{i}_{j}")
    ap("        barrier()")
    ap("    # store accumulators: lane L, VGPR g -> row g*2 + (L/16), col L mod 16")
    for mt in range(MT):
        for nt in range(NT):
            for g in range(8):
                ap(f"    let gr_{mt}{nt}_{g} = bm + wm * 32 + {mt * 16} + {g * 2} + half")
                ap(f"    let gc_{mt}{nt}_{g} = bn + wn * {16 * NT} + {nt * 16} + lr")
                ap(f"    if gr_{mt}{nt}_{g} < m and gc_{mt}{nt}_{g} < n:")
                ap(f"        c[gr_{mt}{nt}_{g} * n + gc_{mt}{nt}_{g}] = d{mt}{nt}_{g}")
    return name, "\n".join(A) + "\n"


def main():
    os.makedirs(OUT, exist_ok=True)
    made = []
    for (BM, BN, BK, threads, NT) in [
        (128, 64, 32, 256, 2),
        (128, 64, 64, 256, 2),
        (128, 128, 32, 256, 4),
        (64, 128, 32, 128, 4),
        (64, 64, 32, 128, 2),
    ]:
        try:
            name, src = gen(BM, BN, BK, threads, NT)
        except AssertionError as e:
            print("skip", BM, BN, BK, threads, NT, e)
            continue
        with open(os.path.join(OUT, name + ".Ghisprog"), "w", encoding="utf-8", newline="\n") as f:
            f.write(src)
        made.append(name)
    print("generated:", " ".join(made))


if __name__ == "__main__":
    main()
