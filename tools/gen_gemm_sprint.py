#!/usr/bin/env python3
"""M2 GEMM sprint generators: SGEMM v5 (fp32) and HGEMM f16 v4.

Only kernel text is produced here — no compiler or host change.

SGEMM v5 (fp32):
  * global staging uses `ld4` (global_load_dwordx4): each thread loads its quads
    16 bytes at a time instead of 4 scalar dword loads + 4 address chains.
  * software pipeline: tile kt+1's global ld4 is issued BEFORE the compute of tile
    kt and consumed after it, so the DRAM latency overlaps the BK FMA batches.
  * shared reads stay double-buffered ld4 (as in v4).

HGEMM f16 v4 (native f16x2 u32 inputs):
  * same global ld4 double-buffer pipeline as SGEMM v5 (v3/f16 had none).
  * hoisted column base `bc0 = tx*TN` so each B ld4 costs one shift, not mul+shift.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "kernels", "gemm")


def write(name, text, outdir=None):
    d = outdir or OUT
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, name + ".Ghisprog"), "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    return name


# ---------------------------------------------------------------------------
# SGEMM v5
# ---------------------------------------------------------------------------
def gen_sgemm_v5(BK=16, TM=16, TN=8, WX=8, WY=8, tag="", outdir=None):
    BM = WY * TM
    BN = WX * TN
    ASP = BM + 4
    BSP = BN + 4
    NT = WX * WY
    KG = BK // 4
    CG = BN // 4
    nA4 = BM * KG // NT
    nB4 = BK * CG // NT
    assert BM * KG % NT == 0 and BK * CG % NT == 0
    shA = KG.bit_length() - 1
    shB = CG.bit_length() - 1
    NV = TN // 4
    name = f"sgemm_{BM}x{BN}x{BK}_t{TM}x{TN}_v5" + tag
    A = []
    ap = A.append
    ap(f"# GHiSDTMP SGEMM v5: FP32 {BM}x{BN}x{BK}, workgroup {WX}x{WY}, thread {TM}x{TN}.")
    ap("# ld4 (16B) global staging + software-pipelined prefetch of the next k-tile.")
    ap(f"#[workgroup({WX}, {WY}, 1)]")
    ap("fn %s(a: ptr<f32>, b: ptr<f32>, c: ptr<f32>, m: u32, n: u32, k: u32):" % name)
    ap(f"    shared as_: [f32; {BK * ASP}]")
    ap(f"    shared bs_: [f32; {BK * BSP}]")
    ap("    let tx = lid.x")
    ap("    let ty = lid.y")
    ap(f"    let tid = tx + ty * {WX}")
    ap(f"    let bm = wid.y * {BM}")
    ap(f"    let bn = wid.x * {BN}")
    ap(f"    let ar = ty * {TM}")
    # one B base register per thread; the other quads are literal offsets from it
    ap("    let bc0 = tx * 4")
    for i in range(TM):
        for j in range(TN):
            ap(f"    let mut acc{i}{j} = 0.0")
    # hoisted staging geometry (word units)
    for i in range(nA4):
        ap(f"    let ia{i} = tid + {i * NT}")
        ap(f"    let ma{i} = ia{i} >> {shA}")
        ap(f"    let ga{i} = ia{i} & {KG - 1}")
        ap(f"    let arow{i} = (bm + ma{i}) * k + ga{i} * 4")
        ap(f"    let ash{i} = ga{i} * {4 * ASP} + ma{i}")
    for i in range(nB4):
        ap(f"    let ib{i} = tid + {i * NT}")
        ap(f"    let kb{i} = ib{i} >> {shB}")
        ap(f"    let gb{i} = ib{i} & {CG - 1}")
        ap(f"    let brow{i} = kb{i} * n + bn + gb{i} * 4")
        ap(f"    let bsh{i} = kb{i} * {BSP} + gb{i} * 4")
    # prologue: stage k-tile 0
    for i in range(nA4):
        ap(f"    let (p0_{i}, p1_{i}, p2_{i}, p3_{i}) = ld4(a, arow{i})")
    for i in range(nB4):
        ap(f"    let (q0_{i}, q1_{i}, q2_{i}, q3_{i}) = ld4(b, brow{i})")
    for i in range(nA4):
        for c in range(4):
            ap(f"    as_[ash{i} + {c * ASP}] = p{c}_{i}")
    for i in range(nB4):
        for c in range(4):
            ap(f"    bs_[bsh{i} + {c}] = q{c}_{i}")
    ap("    barrier()")
    ap(f"    for kt in range(k >> {BK.bit_length() - 1}):")
    ap(f"        let knext = min((kt + 1) * {BK}, k - {BK})")
    ap("        let knnext = knext * n")
    # prefetch next tile (in flight during the compute below)
    for i in range(nA4):
        ap(f"        let (a0_{i}, a1_{i}, a2_{i}, a3_{i}) = ld4(a, arow{i} + knext)")
    for i in range(nB4):
        ap(f"        let (b0_{i}, b1_{i}, b2_{i}, b3_{i}) = ld4(b, brow{i} + knnext)")
    # compute on shared (double-buffered ld4 reads)
    def emit_lds(kk):
        aoff = kk * ASP
        boff = kk * BSP
        for v in range(TM // 4):
            names = ", ".join(f"x{v*4+q}_{kk}" for q in range(4))
            ap(f"        let ({names}) = ld4(as_, {aoff + v*4} + ar)")
        for v in range(NV):
            names = ", ".join(f"y{v*4+q}_{kk}" for q in range(4))
            ap(f"        let ({names}) = ld4(bs_, {boff + v * WX * 4} + bc0)")
    emit_lds(0)
    for kk in range(BK):
        if kk + 1 < BK:
            emit_lds(kk + 1)
        for i in range(TM):
            for j in range(TN):
                ap(f"        acc{i}{j} = fma(x{i}_{kk}, y{j}_{kk}, acc{i}{j})")
    ap("        barrier()")
    for i in range(nA4):
        for c in range(4):
            ap(f"        as_[ash{i} + {c * ASP}] = a{c}_{i}")
    for i in range(nB4):
        for c in range(4):
            ap(f"        bs_[bsh{i} + {c}] = b{c}_{i}")
    ap("        barrier()")
    for i in range(TM):
        for j in range(TN):
            ap(f"    c[(bm + ar + {i}) * n + bn + bc0 + {(j // 4) * WX * 4 + (j % 4)}] = acc{i}{j}")
    return write(name, "\n".join(A) + "\n", outdir)


# ---------------------------------------------------------------------------
# HGEMM f16 v4 (native f16x2 u32 inputs, dot2)
# ---------------------------------------------------------------------------
def gen_hgemm_f16_v4(BM=128, BN=128, BK=32, TM=16, TN=8, tag="", outdir=None):
    TML = BN // TN
    TNL = BM // TM
    NT = TML * TNL
    assert BK % 8 == 0 and BN % 4 == 0
    KG = BK // 8
    BK2 = BK // 2
    CG = BN // 4
    nA4 = BM * KG // NT
    nB4 = BK2 * CG // NT
    assert BM * KG % NT == 0 and BK2 * CG % NT == 0, (BM, BN, BK, TM, TN)
    sh_kg = KG.bit_length() - 1
    sh_cg = CG.bit_length() - 1
    ASR = BM + 4
    BSN = BN + 4
    name = f"hgemm_f16_{BM}x{BN}x{BK}_t{TM}x{TN}_v4" + tag
    A = []
    ap = A.append
    ap(f"# GHiSDTMP HGEMM f16 v4: {BM}x{BN}x{BK} native u32 f16x2, workgroup {TML}x{TNL}, thread {TM}x{TN}.")
    ap("# ld4 global staging with software-pipelined prefetch of the next k-tile.")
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
    ap(f"    let bc0 = tx * {TN}")
    for i in range(TM):
        for j in range(TN):
            ap(f"    let mut acc{i}_{j} = 0.0")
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
    # prologue: stage k-tile 0
    for i in range(nA4):
        ap(f"    let (p0_{i}, p1_{i}, p2_{i}, p3_{i}) = ld4(a, arow{i})")
    for i in range(nB4):
        ap(f"    let (q0_{i}, q1_{i}, q2_{i}, q3_{i}) = ld4(b, brow{i})")
    for i in range(nA4):
        for j in range(4):
            ap(f"    as_[ash{i} + {j * ASR}] = p{j}_{i}")
    for i in range(nB4):
        for j in range(4):
            ap(f"    bs_[bsh{i} + {j}] = q{j}_{i}")
    ap("    barrier()")
    # k is in f16 elements: BK f16 per tile -> k/2 u32 words, BK/2 words per tile
    ap(f"    for kt in range(k >> {BK.bit_length() - 1}):")
    ap(f"        let knext = min((kt + 1) * {BK // 2}, (k >> 1) - {BK2})")
    ap(f"        let knnext = knext * n")
    for i in range(nA4):
        ap(f"        let (a0_{i}, a1_{i}, a2_{i}, a3_{i}) = ld4(a, arow{i} + knext)")
    for i in range(nB4):
        ap(f"        let (b0_{i}, b1_{i}, b2_{i}, b3_{i}) = ld4(b, brow{i} + knnext)")
    def emit_lds(p):
        for g in range(TM // 4):
            names = ", ".join(f"x{p}_{'abcd'[q]}{g}" for q in range(4))
            ap(f"        let ({names}) = ld4(as_, {p * ASR + g * 4} + ar)")
        for g in range(TN // 4):
            names = ", ".join(f"y{p}_{'abcd'[q]}{g}" for q in range(4))
            ap(f"        let ({names}) = ld4(bs_, {p * BSN + g * 4} + bc0)")
    emit_lds(0)
    for p in range(BK2):
        if p + 1 < BK2:
            emit_lds(p + 1)
        for i in range(TM):
            rg = "abcd"[i % 4]
            ig = i // 4
            for j in range(TN):
                cg = "abcd"[j % 4]
                jg = j // 4
                ap(f"        acc{i}_{j} = dot2(x{p}_{rg}{ig}, y{p}_{cg}{jg}, acc{i}_{j})")
    ap("        barrier()")
    for i in range(nA4):
        for j in range(4):
            ap(f"        as_[ash{i} + {j * ASR}] = a{j}_{i}")
    for i in range(nB4):
        for j in range(4):
            ap(f"        bs_[bsh{i} + {j}] = b{j}_{i}")
    ap("        barrier()")
    for i in range(TM):
        ap(f"    let gr{i} = bm + ar + {i}")
    for j in range(TN):
        ap(f"    let gc{j} = bn + bc0 + {j}")
    for i in range(TM):
        for j in range(TN):
            ap(f"    if gr{i} < m and gc{j} < n:")
            ap(f"        c[gr{i} * n + gc{j}] = acc{i}_{j}")
    return write(name, "\n".join(A) + "\n", outdir)


def main():
    made = []
    # SGEMM candidates: (BK, TM, TN, WX, WY)
    for (BK, TM, TN, WX, WY) in [
        (16, 16, 8, 8, 8), (16, 8, 16, 8, 8), (16, 16, 8, 16, 8),
        (32, 16, 8, 8, 8), (16, 8, 8, 16, 16), (32, 8, 8, 16, 16),
    ]:
        try:
            made.append(gen_sgemm_v5(BK=BK, TM=TM, TN=TN, WX=WX, WY=WY))
        except AssertionError as e:
            print("skip sgemm", BK, TM, TN, WX, WY, e)
    # HGEMM f16 candidates
    for (BM, BN, BK, TM, TN) in [
        (128, 128, 32, 16, 8), (128, 128, 16, 16, 8), (128, 128, 64, 16, 8),
        (64, 128, 32, 8, 8), (128, 64, 32, 8, 8), (128, 128, 32, 8, 16),
    ]:
        try:
            made.append(gen_hgemm_f16_v4(BM=BM, BN=BN, BK=BK, TM=TM, TN=TN))
        except AssertionError as e:
            print("skip hgemm", BM, BN, BK, TM, TN, e)
    print("generated:", " ".join(made))


if __name__ == "__main__":
    main()
