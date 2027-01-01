# SGEMM v4: double-buffered global loads.
# The next k-tile's global loads are issued right after the LDS write/barrier and
# before the compute loop, so their DRAM latency overlaps the BK FMA batches.
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "kernels", "gemm")


def gen_sgemm_db(BK=16, TM=8, TN=8, WX=16, WY=16):
    BM = WY * TM
    BN = WX * TN
    ASP = BM + 4
    BSP = BN + 4
    NT = WX * WY
    nA4 = BM * BK // (4 * NT)
    nB4 = BK * BN // (4 * NT)
    assert BM * BK % (4 * NT) == 0 and BK * BN % (4 * NT) == 0
    KG = BK // 4
    CG = BN // 4
    shA_g = KG.bit_length() - 1
    shB_g = CG.bit_length() - 1
    name = f"sgemm_{BM}x{BN}x{BK}" + (f"_t{TM}x{TN}" if (TM, TN) != (8, 8) else "") + "_v4"
    A = []
    ap = A.append
    ap(f"# GHiSDTMP GEMM: FP32 SGEMM {BM}x{BN}x{BK}, workgroup {WX}x{WY}, thread {TM}x{TN}, v4 global double-buffer.")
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
    assert TN % 4 == 0
    NV = TN // 4
    for v in range(NV):
        ap(f"    let bc{v} = tx * 4 + {v * WX * 4}")
    for i in range(TM):
        for j in range(TN):
            ap(f"    let mut acc{i}{j} = 0.0")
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
    # mutable prefetch registers (init 0), prologue loads kt=0
    for i in range(nA4):
        for c in range(4):
            ap(f"    let mut av{c}_{i} = a[arow{i} + {c}]")
    for i in range(nB4):
        for c in range(4):
            ap(f"    let mut bv{c}_{i} = b[brow{i} + {c}]")
    ap(f"    for kt in range(k >> {BK.bit_length() - 1}):")
    ap(f"        let k0 = kt * {BK}")
    # ---- write staged registers to shared ----
    for i in range(nA4):
        for c in range(4):
            ap(f"        as_[ash{i} + {c * ASP}] = av{c}_{i}")
    for i in range(nB4):
        for c in range(4):
            ap(f"        bs_[bsh{i} + {c}] = bv{c}_{i}")
    ap("        barrier()")
    # ---- prefetch next k-tile into the same registers (clamped at the last tile) ----
    ap(f"        let knext = min(k0 + {BK}, k - {BK})")
    for i in range(nA4):
        for c in range(4):
            ap(f"        av{c}_{i} = a[arow{i} + knext + {c}]")
    ap("        let knnext = knext * n")
    for i in range(nB4):
        for c in range(4):
            ap(f"        bv{c}_{i} = b[brow{i} + knnext + {c}]")
    # ---- compute ----
    def emit_lds(kk):
        aoff = kk * ASP
        boff = kk * BSP
        for v in range(TM // 4):
            names = ", ".join(f"a{v*4+q}_{kk}" for q in range(4))
            ap(f"        let ({names}) = ld4(as_, {aoff + v*4} + ar)")
        for v in range(NV):
            names = ", ".join(f"b{v*4+q}_{kk}" for q in range(4))
            ap(f"        let ({names}) = ld4(bs_, {boff} + bc{v})")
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
            ap(f"    c[(bm + ar + {i}) * n + bn + bc{j // 4} + {j % 4}] = acc{i}{j}")
    return name, "\n".join(A) + "\n"


if __name__ == "__main__":
    made = []
    for (BK, WX, WY) in [(16, 16, 16), (16, 16, 8), (32, 16, 16), (32, 16, 8)]:
        name, src = gen_sgemm_db(BK=BK, WX=WX, WY=WY)
        os.makedirs(OUT, exist_ok=True)
        with open(os.path.join(OUT, name + ".Ghisprog"), "w", encoding="utf-8", newline="\n") as f:
            f.write(src)
        made.append(name)
    print("generated:", " ".join(made))
