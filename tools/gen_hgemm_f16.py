#!/usr/bin/env python3
"""GHiSDTMP HGEMM for native f16 inputs (packed as u32 f16x2 words).

Memory layouts (all little-endian):
  a: [m, k/2]  u32   a[row, q]       = pack_f16(A[row, 2q], A[row, 2q+1])   (f16 row-major)
  b: [k/2, n]  u32   b[p, col]       = pack_f16(B[2p, col], B[2p+1, col])   (k-pairs packed)
  c: [m, n]    f32

Kernel keeps the v3 structure (16-byte global ld4 staging, hoisted bases,
double-buffered shared ld4, swizzled column quads to avoid LDS bank conflicts)
but stages raw u32 words with zero f32->f16 conversion.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "kernels", "gemm")


def gen(BM, BN, BK, TM, TN, name=None, no_global=False, prefetch=True):
    TML = BN // TN
    TNL = BM // TM
    NT = TML * TNL
    assert BK % 8 == 0 and BN % 4 == 0
    KG = BK // 8              # quads (4 u32 f16x2 words = 8 f16 values of k) per row
    BK2 = BK // 2             # f16x2 pairs per k tile
    CG = BN // 4
    nA4 = BM * KG // NT
    nB4 = BK2 * CG // NT
    assert BM * KG % NT == 0 and BK2 * CG % NT == 0, (BM, BN, BK, TM, TN, nA4, nB4)
    sh_kg = KG.bit_length() - 1
    sh_cg = CG.bit_length() - 1
    ASR = BM + 4
    BSN = BN + 4
    name = name or f"hgemm_f16_{BM}x{BN}x{BK}_t{TM}x{TN}"
    A = []
    ap = A.append
    ap(f"# GHiSDTMP HGEMM (native f16 u32 inputs, dot2 f32 acc): {BM}x{BN}, K-tile {BK}, thread {TM}x{TN}.")
    ap(f"#[workgroup({TML}, {TNL}, 1)]")
    ap(f"fn {name}(a: ptr<u32>, b: ptr<u32>, c: ptr<f32>, m: u32, n: u32, k: u32):")
    ap(f"    shared as_: [u32; {BK2 * ASR}]")
    ap(f"    shared bs_: [u32; {BK2 * BSN}]")
    ap("    let tx = lid.x")
    ap("    let ty = lid.y")
    ap(f"    let tid = tx + ty * {TML}")
    ap(f"    let bm = wid.y * {BM}")
    ap(f"    let bn = wid.x * {BN}")
    ap(f"    let ar = ty * {TM}")
    ap(f"    let bc = tx * {TN}")
    for i in range(TM):
        for j in range(TN):
            ap(f"    let mut acc{i}_{j} = 0.0")
    # hoisted staging indices (word units)
    for i in range(nA4):
        ap(f"    let ia{i} = tid + {i * NT}")
        ap(f"    let ma{i} = ia{i} >> {sh_kg}")
        ap(f"    let aq{i} = ia{i} & {KG - 1}")
        ap(f"    let arow{i} = (bm + ma{i}) * (k >> 1) + aq{i} * 4")
        ap(f"    let ash{i} = aq{i} * {4 * ASR} + ma{i}")
    for i in range(nB4):
        ap(f"    let ib{i} = tid + {i * NT}")
        ap(f"    let pb{i} = ib{i} >> {sh_cg}")
        ap(f"    let bcq{i} = ib{i} & {CG - 1}")
        ap(f"    let brow{i} = pb{i} * n + bn + bcq{i} * 4")
        ap(f"    let bsh{i} = pb{i} * {BSN} + bcq{i} * 4")
    ap(f"    for kt in range(k >> {BK.bit_length() - 1}):")
    ap(f"        let k0 = kt * {BK // 2}")
    ap(f"        let kn = kt * {BK2} * n")
    for i in range(nA4):
        if no_global:
            ap(f"        let a0_{i} = 1")
            ap(f"        let a1_{i} = 0")
            ap(f"        let a2_{i} = 0")
            ap(f"        let a3_{i} = 0")
        else:
            ap(f"        let (a0_{i}, a1_{i}, a2_{i}, a3_{i}) = ld4(a, arow{i} + k0)")
    for i in range(nA4):
        for j in range(4):
            ap(f"        as_[ash{i} + {j * ASR}] = a{j}_{i}")
    for i in range(nB4):
        if no_global:
            for j in range(4):
                ap(f"        let b{j}_{i} = 1")
        else:
            ap(f"        let (b0_{i}, b1_{i}, b2_{i}, b3_{i}) = ld4(b, brow{i} + kn)")
    for i in range(nB4):
        for j in range(4):
            ap(f"        bs_[bsh{i} + {j}] = b{j}_{i}")
    ap("        barrier()")
    def emit_lds(p):
        for g in range(TM // 4):
            names = ", ".join(f"ap{p}_{'abcd'[q]}{g}" for q in range(4))
            ap(f"        let ({names}) = ld4(as_, {p * ASR + g * 4} + ar)")
        for g in range(TN // 4):
            names = ", ".join(f"bp{p}_{'abcd'[q]}{g}" for q in range(4))
            ap(f"        let ({names}) = ld4(bs_, {p * BSN + g * 4} + tx * {TN})")
    if prefetch:
        emit_lds(0)
    for p in range(BK2):
        if prefetch:
            if p + 1 < BK2:
                emit_lds(p + 1)
        else:
            emit_lds(p)
        for i in range(TM):
            rg = "abcd"[i % 4]
            ig = i // 4
            for j in range(TN):
                cg = "abcd"[j % 4]
                jg = j // 4
                ap(f"        acc{i}_{j} = dot2(ap{p}_{rg}{ig}, bp{p}_{cg}{jg}, acc{i}_{j})")
    ap("        barrier()")
    for i in range(TM):
        ap(f"    let gr{i} = bm + ar + {i}")
    for j in range(TN):
        ap(f"    let gc{j} = bn + tx * {TN} + {j}")
    for i in range(TM):
        for j in range(TN):
            ap(f"    if gr{i} < m and gc{j} < n:")
            ap(f"        c[gr{i} * n + gc{j}] = acc{i}_{j}")
    return name, "\n".join(A) + "\n"


def main():
    made = []
    combos = [(128, 128, 32, 16, 8), (128, 128, 32, 8, 8), (128, 128, 16, 16, 8),
              (128, 128, 16, 8, 8), (64, 128, 32, 8, 8), (64, 128, 32, 4, 8),
              (128, 64, 32, 8, 8), (128, 128, 64, 16, 8), (64, 128, 64, 8, 8),
              (128, 256, 32, 16, 8), (256, 128, 32, 16, 8), (128, 128, 32, 8, 16),
              (64, 128, 16, 8, 8), (64, 64, 32, 4, 4)]
    for (BM, BN, BK, TM, TN) in combos:
        try:
            name, src = gen(BM, BN, BK, TM, TN)
        except AssertionError as e:
            print("skip", BM, BN, BK, TM, TN, e)
            continue
        os.makedirs(OUT, exist_ok=True)
        with open(os.path.join(OUT, f"{name}.Ghisprog"), "w", encoding="utf-8", newline="\n") as f:
            f.write(src)
        made.append(name)
    print("generated:", " ".join(made))


if __name__ == "__main__":
    main()
