# GHiSDTMP GEMM kernel generator: FP32 SGEMM (fma).
# Writes kernels/gemm/*.Ghisprog
#
#   C[M,N] = A[M,K] * B[K,N]   (row-major everywhere, f32)
#
# SGEMM design (v2):
#   workgroup (WX, WY) threads, each thread owns a TM x TN accumulator tile.
#   block tile BM = WX*TM, BN = WY*TN, BK k-slice staged in shared memory.
#   All per-thread global addresses (row base * k, step between rows, column
#   offset, shared-memory slot base) are hoisted out of the k loop; inside the
#   loop the load addresses advance by a single add each.  The BK k-steps are
#   fully unrolled and software-pipelined: ld4 of step kk+1 is issued before
#   the FMAs of kk.

import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "kernels", "gemm")


def w(name, lines):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    return name


def gen_sgemm(BK=16, TM=8, TN=8, WX=8, WY=8):
    """SGEMM v2: per-thread row/shared-slot bases are hoisted out of the k loop.
    C[M,N] = A[M,K] * B[K,N], all f32 row-major.  Block tile BM x BN = (WY*TM) x (WX*TN),
    K-tile BK staged in shared memory as [k][row] (A) and [k][col] (B) with +4 padding."""
    BM = WY * TM
    BN = WX * TN
    ASP = BM + 4
    BSP = BN + 4
    NT = WX * WY
    nA = BM * BK // NT          # A elements per thread per k-tile
    nB = BK * BN // NT          # B elements per thread per k-tile
    assert BM * BK % NT == 0 and BK * BN % NT == 0
    assert WX * WY <= 1024
    shA = BK.bit_length() - 1   # log2(BK)
    shBN = BN.bit_length() - 1  # log2(BN)
    name = f"sgemm_{BM}x{BN}x{BK}" + (f"_t{TM}x{TN}" if (TM, TN) != (8, 8) else "")
    A = []
    ap = A.append
    ap(f"# GHiSDTMP GEMM: FP32 SGEMM {BM}x{BN}x{BK}, workgroup {WX}x{WY}, thread {TM}x{TN}, v2 hoisted.")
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
    ap(f"    let bc = tx * {TN}")
    for i in range(TM):
        for j in range(TN):
            ap(f"    let mut acc{i}{j} = 0.0")
    # ---- hoisted address terms (constant across the k loop) ----
    for i in range(nA):
        ap(f"    let ia{i} = tid + {i * NT}")
        ap(f"    let ma{i} = ia{i} >> {shA}")
        ap(f"    let ka{i} = ia{i} & {BK - 1}")
        ap(f"    let arow{i} = (bm + ma{i}) * k + ka{i}")
        ap(f"    let ash{i} = ka{i} * {ASP} + ma{i}")
    for i in range(nB):
        ap(f"    let ib{i} = tid + {i * NT}")
        ap(f"    let kb{i} = ib{i} >> {shBN}")
        ap(f"    let cb{i} = ib{i} & {BN - 1}")
        ap(f"    let brow{i} = kb{i} * n + bn + cb{i}")
        ap(f"    let bsh{i} = kb{i} * {BSP} + cb{i}")
    ap(f"    for kt in range(k >> {BK.bit_length() - 1}):")
    ap(f"        let k0 = kt * {BK}")
    # ---- all global loads of the tile issued first ----
    for i in range(nA):
        ap(f"        let av{i} = a[arow{i} + k0]")
    for i in range(nB):
        ap(f"        let bv{i} = b[brow{i} + k0 * n]")
    # ---- store to shared ----
    for i in range(nA):
        ap(f"        as_[ash{i}] = av{i}")
    for i in range(nB):
        ap(f"        bs_[bsh{i}] = bv{i}")
    ap("        barrier()")
    # ---- compute: fully unrolled over BK, double-buffered shared loads ----
    def emit_lds(kk):
        aoff = kk * ASP
        boff = kk * BSP
        for v in range(TM // 4):
            names = ", ".join(f"a{v*4+q}_{kk}" for q in range(4))
            ap(f"        let ({names}) = ld4(as_, {aoff + v*4} + ar)")
        for v in range(TN // 4):
            names = ", ".join(f"b{v*4+q}_{kk}" for q in range(4))
            ap(f"        let ({names}) = ld4(bs_, {boff + v*4} + bc)")
    emit_lds(0)
    for kk in range(BK):
        if kk + 1 < BK:
            emit_lds(kk + 1)
        for i in range(TM):
            for j in range(TN):
                ap(f"        acc{i}{j} = fma(a{i}_{kk}, b{j}_{kk}, acc{i}{j})")
    ap("        barrier()")
    for i in range(TM):
        for j in range(TN):
            ap(f"    c[(bm + ar + {i}) * n + bn + bc + {j}] = acc{i}{j}")
    return name, w(name + ".Ghisprog", A)


def gen_sgemm_vec(BK=16, TM=8, TN=8, WX=8, WY=8):
    """SGEMM v3: global loads use 16-byte ld4 (4 consecutive f32); per-thread address
    terms are hoisted; shared stores fold the 4 elements into immediate offsets."""
    BM = WY * TM
    BN = WX * TN
    ASP = BM + 4
    BSP = BN + 4
    NT = WX * WY
    nA4 = BM * BK // (4 * NT)   # ld4 loads of A per thread per k-tile
    nB4 = BK * BN // (4 * NT)   # ld4 loads of B per thread per k-tile
    assert BM * BK % (4 * NT) == 0 and BK * BN % (4 * NT) == 0
    KG = BK // 4                 # 4-float k groups in A tile
    CG = BN // 4                 # 4-float column groups in B tile
    shA_g = (KG).bit_length() - 1   # log2(KG)
    shB_g = (CG).bit_length() - 1   # log2(CG)
    name = f"sgemm_{BM}x{BN}x{BK}" + (f"_t{TM}x{TN}" if (TM, TN) != (8, 8) else "") + "_v"
    A = []
    ap = A.append
    ap(f"# GHiSDTMP GEMM: FP32 SGEMM {BM}x{BN}x{BK}, workgroup {WX}x{WY}, thread {TM}x{TN}, v3 ld4 staging.")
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
    ap(f"    let bc = tx * {TN}")
    for i in range(TM):
        for j in range(TN):
            ap(f"    let mut acc{i}{j} = 0.0")
    # hoisted terms
    for i in range(nA4):
        ap(f"    let ia{i} = tid + {i * NT}")
        ap(f"    let ma{i} = ia{i} >> {shA_g}")
        ap(f"    let ga{i} = ia{i} & {KG - 1}")
        ap(f"    let arow{i} = (bm + ma{i}) * k + ga{i} * 4")
        ap(f"    let ash{i} = ga{i} * {4 * ASP} + ma{i}")
    for i in range(nB4):
        ap(f"    let ib{i} = tid + {i * NT}")
        ap(f"    let kb{i} = ib{i} >> {shB_g}")
        ap(f"    let gb{i} = ib{i} & {CG - 1}")
        ap(f"    let brow{i} = kb{i} * n + bn + gb{i} * 4")
        ap(f"    let bsh{i} = kb{i} * {BSP} + gb{i} * 4")
    ap(f"    for kt in range(k >> {BK.bit_length() - 1}):")
    ap(f"        let k0 = kt * {BK}")
    for i in range(nA4):
        ap(f"        let (av0_{i}, av1_{i}, av2_{i}, av3_{i}) = ld4(a, arow{i} + k0)")
    for i in range(nB4):
        ap(f"        let (bv0_{i}, bv1_{i}, bv2_{i}, bv3_{i}) = ld4(b, brow{i} + k0 * n)")
    for i in range(nA4):
        for c in range(4):
            ap(f"        as_[ash{i} + {c * ASP}] = av{c}_{i}")
    for i in range(nB4):
        for c in range(4):
            ap(f"        bs_[bsh{i} + {c}] = bv{c}_{i}")
    ap("        barrier()")
    def emit_lds(kk):
        aoff = kk * ASP
        boff = kk * BSP
        for v in range(TM // 4):
            names = ", ".join(f"a{v*4+q}_{kk}" for q in range(4))
            ap(f"        let ({names}) = ld4(as_, {aoff + v*4} + ar)")
        for v in range(TN // 4):
            names = ", ".join(f"b{v*4+q}_{kk}" for q in range(4))
            ap(f"        let ({names}) = ld4(bs_, {boff + v*4} + bc)")
    emit_lds(0)
    for kk in range(BK):
        if kk + 1 < BK:
            emit_lds(kk + 1)
        for i in range(TM):
            for j in range(TN):
                ap(f"        acc{i}{j} = fma(a{i}_{kk}, b{j}_{kk}, acc{i}{j})")
    ap("        barrier()")
    for i in range(TM):
        for j in range(TN):
            ap(f"    c[(bm + ar + {i}) * n + bn + bc + {j}] = acc{i}{j}")
    return name, w(name + ".Ghisprog", A)


if __name__ == "__main__":
    made = []
    made.append(gen_sgemm(BK=16, WX=8, WY=8)[0])
    made.append(gen_sgemm(BK=16, WX=16, WY=8)[0])
    made.append(gen_sgemm(BK=16, WX=16, WY=16)[0])
    made.append(gen_sgemm(BK=16, TM=8, TN=16, WX=8, WY=8)[0])
    made.append(gen_sgemm(BK=16, TM=8, TN=16, WX=8, WY=16)[0])
    made.append(gen_sgemm(BK=8, TM=8, TN=16, WX=8, WY=16)[0])
    made.append(gen_sgemm(BK=16, WX=16, WY=16, TM=8, TN=8)[0])
    made.append(gen_sgemm_vec(BK=16, WX=8, WY=8)[0])
    made.append(gen_sgemm_vec(BK=16, WX=16, WY=8)[0])
    made.append(gen_sgemm_vec(BK=16, WX=16, WY=16)[0])
    made.append(gen_sgemm_vec(BK=32, WX=8, WY=8)[0])
    made.append(gen_sgemm_vec(BK=32, WX=16, WY=8)[0])
    made.append(gen_sgemm_vec(BK=32, WX=16, WY=16)[0])
    print("generated:", " ".join(made))
