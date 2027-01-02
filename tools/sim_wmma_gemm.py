#!/usr/bin/env python3
"""Reference simulator for the gfx1100 WMMA GEMM kernels (no GPU required).

Mirrors, index for index, what tools/gen_gemm_wmma.py emits:
  * global staging -> LDS (A row-major [row][WK], B column-major [col][WK])
  * ld8 WMMA fragment loads per (lane, tile, k step)
  * v_wmma_f32_16x16x16_f16 semantics with the RDNA3 fragment layouts:
      A: lane L covers row (L mod 16) of the 16x16 tile; 8 words = k 0..15 (f16x2)
      B: lane L covers col (L mod 16) of the 16x16 tile; 8 words = k 0..15
      lanes 0-15 and 16-31 read the same row/col (matrix replication)
      D: lane L, word g -> row g*2 + (L//16), col L mod 16
  * accumulator store mapping

Compared against a float32-accumulating reference of the f16 inputs.
"""
import numpy as np


def pack_a(A):  # [m,k] f16 -> [m, k/2] u32 (a[row,q] = pack_f16(A[row,2q], A[row,2q+1]))
    a16 = np.asarray(A, dtype=np.float16).view(np.uint16).astype(np.uint32)
    return (a16[:, 0::2] | (a16[:, 1::2] << 16)).astype(np.uint32)


def pack_b(B):  # [k,n] f16 -> [k/2, n] u32 (b[p,col] = pack_f16(B[2p,col], B[2p+1,col]))
    b16 = np.asarray(B, dtype=np.float16).view(np.uint16).astype(np.uint32)
    return (b16[0::2, :] | (b16[1::2, :] << 16)).astype(np.uint32)


def words_to_f16(w):
    """u32 f16x2 word -> (lo, hi) as float64."""
    lo = np.asarray(w & 0xFFFF, dtype=np.uint16).view(np.float16).astype(np.float64)
    hi = np.asarray((w >> 16) & 0xFFFF, dtype=np.uint16).view(np.float16).astype(np.float64)
    return lo, hi


def run(a, b, m, n, k, BM, BN, BK, threads, NT):
    waves = threads // 32
    WM = BM // 32
    WN = waves // WM
    MT = 2
    WK = BK // 2
    KSTEPS = BK // 16
    AW = BM * WK
    BW = BN * WK
    qchunks = WK // 4
    bchunks = BN // 4
    a_per = AW // 4 // threads
    b_per = BW // 4 // threads
    nb = (m + BM - 1) // BM
    mb = (n + BN - 1) // BN
    C = np.zeros((m, n), dtype=np.float32)
    k2 = k // 2
    ntiles = k // BK
    # a/b are [*, k/2] u32; f16 view for convenience
    a_lo, a_hi = words_to_f16(a)
    b_lo, b_hi = words_to_f16(b)

    def gather_a(word_idx):
        return a_lo[:, word_idx], a_hi[:, word_idx]

    for by in range(nb):
        for bx in range(mb):
            bm, bn = by * BM, bx * BN
            lds_a = np.zeros((2, AW), dtype=np.uint32)
            lds_b = np.zeros((2, BW), dtype=np.uint32)
            D = np.zeros((waves, MT, NT, 16, 16), dtype=np.float32)

            def stage(buf, kt):
                for tid in range(threads):
                    for i in range(a_per):
                        ca = tid + i * threads
                        rowA = ca >> (qchunks.bit_length() - 1)
                        qA = ca & (qchunks - 1)
                        for j in range(4):
                            idx = kt * WK + qA * 4 + j
                            r = bm + rowA
                            if r < m and idx < k2:
                                lds_a[buf, rowA * WK + qA * 4 + j] = a[r, idx]
                    for i in range(b_per):
                        cb = tid + i * threads
                        pB = cb >> (bchunks.bit_length() - 1)
                        cqB = cb & (bchunks - 1)
                        for j in range(4):
                            col = cqB * 4 + j
                            cc = bn + col
                            if cc < n and kt * WK + pB < k2:
                                lds_b[buf, col * WK + pB] = b[kt * WK + pB, cc]

            stage(0, 0)
            for kt in range(ntiles):
                buf = kt & 1
                for w in range(waves):
                    wm = w & (WM - 1)
                    wn = w >> (WM - 1).bit_length()
                    for kk in range(KSTEPS):
                        # fragments per lane: lane L -> lr = L & 15
                        # A: row (wm*32 + mt*16 + lr), 8 words at arow*WK + kk*8
                        # B: col (wn*16*NT + nt*16 + lr), 8 words at bcol*WK + kk*8
                        for mt in range(MT):
                            # A tile 16 rows x 16 k (rows from lanes 0..15; 16..31 mirror)
                            Aval = np.zeros((16, 16), dtype=np.float64)
                            for lr in range(16):
                                arow = wm * 32 + mt * 16 + lr
                                for q in range(8):
                                    w16 = lds_a[buf, arow * WK + kk * 8 + q]
                                    lo, hi = words_to_f16(w16)
                                    Aval[lr, 2 * q] = lo
                                    Aval[lr, 2 * q + 1] = hi
                            for nt in range(NT):
                                Bval = np.zeros((16, 16), dtype=np.float64)
                                for lr in range(16):
                                    bcol = wn * 16 * NT + nt * 16 + lr
                                    for q in range(8):
                                        w16 = lds_b[buf, bcol * WK + kk * 8 + q]
                                        lo, hi = words_to_f16(w16)
                                        Bval[2 * q, lr] = lo
                                        Bval[2 * q + 1, lr] = hi
                                D[w, mt, nt] += (Aval @ Bval).astype(np.float32)
                if kt + 1 < ntiles:
                    stage(buf ^ 1, kt + 1)
            # store: lane L, word g -> row g*2 + (L//16), col L mod 16
            for w in range(waves):
                wm = w & (WM - 1)
                wn = w >> (WM - 1).bit_length()
                for mt in range(MT):
                    for nt in range(NT):
                        for g in range(8):
                            for lane in range(32):
                                lr = lane & 15
                                half = lane >> 4
                                row = g * 2 + half
                                gr = bm + wm * 32 + mt * 16 + row
                                gc = bn + wn * 16 * NT + nt * 16 + lr
                                if gr < m and gc < n:
                                    C[gr, gc] = D[w, mt, nt, row, lr]
    return C


def check(name, BM, BN, BK, threads, NT, m, n, k, seed=7, tol=2e-2):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((m, k)).astype(np.float16)
    B = rng.standard_normal((k, n)).astype(np.float16)
    a = pack_a(A)
    b = pack_b(B)
    ref = (A.astype(np.float32) @ B.astype(np.float32))
    C = run(a, b, m, n, k, BM, BN, BK, threads, NT)
    diff = float(np.abs(C - ref).max())
    rel = diff / max(1e-9, float(np.abs(ref).max()))
    ok = rel < tol
    print(f"{name}: max|C-ref|={diff:.3e} rel={rel:.3e} ({'OK' if ok else 'FAIL'})")
    return ok


def main():
    cases = [
        ("hgemm_wmma_64x64x32", 64, 64, 32, 128, 2),
        ("hgemm_wmma_128x64x32", 128, 64, 32, 256, 2),
        ("hgemm_wmma_128x64x64", 128, 64, 64, 256, 2),
        ("hgemm_wmma_128x128x32", 128, 128, 32, 256, 4),
        ("hgemm_wmma_64x128x32", 64, 128, 32, 128, 4),
    ]
    allok = True
    for (name, BM, BN, BK, threads, NT) in cases:
        # two k tiles to exercise the double buffer + one non-multiple block
        m = BM + 13
        n = BN + 5
        k = 2 * BK
        allok &= check(name, BM, BN, BK, threads, NT, m, n, k)
    print("ALL", "OK" if allok else "FAIL")


if __name__ == "__main__":
    main()
