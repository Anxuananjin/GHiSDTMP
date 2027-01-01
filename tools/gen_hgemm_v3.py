#!/usr/bin/env python3
"""GHiSDTMP HGEMM v3: f16 inputs (converted from f32 in shared), f32 accumulate, v_dot2_f32_f16.

Differences from v2:
  * global staging uses 16-byte ld4 (`ld4(a, idx)` -> global_load_dwordx4): A quads
    along k (2 f16x2 pairs), B quads along n;
  * all per-thread row/column/shared-slot bases are hoisted out of the k loop;
  * the shared-memory ld4 pair loads are software-pipelined (double buffered):
    the loads for pair p+1 are issued before the dot2 block of pair p.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "kernels", "gemm")


def gen(BM, BN, BK, TM, TN, name=None, no_global=False, swz=False):
    assert BK % 4 == 0 and BN % 4 == 0
    TML = BN // TN
    TNL = BM // TM
    NT = TML * TNL
    BK2 = BK // 2
    KG = BK // 4
    CG = BN // 4
    nA4 = BM * KG // NT
    nB4 = BK2 * CG // NT
    assert BM * KG % NT == 0 and BK2 * CG % NT == 0, (BM, BN, BK, TM, TN, nA4, nB4)
    sh_kg = KG.bit_length() - 1
    sh_cg = CG.bit_length() - 1
    ASR = BM + 4
    BSN = BN + 4
    name = name or f"hgemm_{BM}x{BN}x{BK}_t{TM}x{TN}_v3"
    A = []
    ap = A.append
    ap(f"# GHiSDTMP HGEMM v3 (dot2 f16->f32): block {BM}x{BN}, K-tile {BK}, thread tile {TM}x{TN}.")
    ap(f"#[workgroup({TML}, {TNL}, 1)]")
    ap(f"fn {name}(a: ptr<f32>, b: ptr<f32>, c: ptr<f32>, m: u32, n: u32, k: u32):")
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
    # hoisted shared staging indices
    for i in range(nA4):
        ap(f"    let ia{i} = tid + {i * NT}")
        ap(f"    let ma{i} = ia{i} >> {sh_kg}")
        ap(f"    let aq{i} = ia{i} & {KG - 1}")
        ap(f"    let arow{i} = (bm + ma{i}) * k + aq{i} * 4")
        ap(f"    let ash{i} = aq{i} * {2 * ASR} + ma{i}")
    for i in range(nB4):
        ap(f"    let ib{i} = tid + {i * NT}")
        ap(f"    let pb{i} = ib{i} >> {sh_cg}")
        ap(f"    let bcq{i} = ib{i} & {CG - 1}")
        ap(f"    let brow{i} = pb{i} * 2 * n + bn + bcq{i} * 4")
        ap(f"    let bsh{i} = pb{i} * {BSN} + bcq{i} * 4")
    ap(f"    for kt in range(k >> {BK.bit_length() - 1}):")
    ap(f"        let k0 = kt * {BK}")
    ap(f"        let kn = kt * {BK} * n")
    # ---- stage A: ld4 quads along k -> 2 packed pairs per quad ----
    for i in range(nA4):
        if no_global:
            ap(f"        let a0_{i} = 1.0")
            ap(f"        let a1_{i} = 0.0")
            ap(f"        let a2_{i} = 0.0")
            ap(f"        let a3_{i} = 0.0")
        else:
            ap(f"        let (a0_{i}, a1_{i}, a2_{i}, a3_{i}) = ld4(a, arow{i} + k0)")
    for i in range(nA4):
        ap(f"        as_[ash{i}] = pack_f16(a0_{i}, a1_{i})")
        ap(f"        as_[ash{i} + {ASR}] = pack_f16(a2_{i}, a3_{i})")
    # ---- stage B: two ld4 rows (k=2p, 2p+1) -> 4 packed pairs ----
    for i in range(nB4):
        if no_global:
            for j in range(8):
                ap(f"        let b{j}_{i} = 1.0")
        else:
            ap(f"        let (b0_{i}, b1_{i}, b2_{i}, b3_{i}) = ld4(b, brow{i} + kn)")
            ap(f"        let (b4_{i}, b5_{i}, b6_{i}, b7_{i}) = ld4(b, brow{i} + kn + n)")
    for i in range(nB4):
        for j in range(4):
            ap(f"        bs_[bsh{i} + {j}] = pack_f16(b{j}_{i}, b{4 + j}_{i})")
    ap("        barrier()")
    # ---- compute: double-buffered shared loads across pairs ----
    def emit_lds(p):
        for g in range(TM // 4):
            names = ", ".join(f"ap{p}_{'abcd'[q]}{g}" for q in range(4))
            ap(f"        let ({names}) = ld4(as_, {p * ASR + g * 4} + ar)")
        for g in range(TN // 4):
            names = ", ".join(f"bp{p}_{'abcd'[q]}{g}" for q in range(4))
            if swz:
                ap(f"        let ({names}) = ld4(bs_, {p * BSN + g * TML * 4} + tx * 4)")
            else:
                ap(f"        let ({names}) = ld4(bs_, {p * BSN + g * 4} + bc)")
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
                ap(f"        acc{i}_{j} = dot2(ap{p}_{rg}{ig}, bp{p}_{cg}{jg}, acc{i}_{j})")
    ap("        barrier()")
    # ---- store (guarded for boundary tiles) ----
    for i in range(TM):
        ap(f"    let gr{i} = bm + ar + {i}")
    for j in range(TN):
        if swz:
            ap(f"    let gc{j} = bn + ({(j // 4)} * {TML} + tx) * 4 + {j % 4}")
        else:
            ap(f"    let gc{j} = bn + bc + {j}")
    for i in range(TM):
        for j in range(TN):
            ap(f"    if gr{i} < m and gc{j} < n:")
            ap(f"        c[gr{i} * n + gc{j}] = acc{i}_{j}")
    return name, "\n".join(A) + "\n"


def main():
    made = []
    combos = [(128, 128, 16, 8, 8), (64, 128, 16, 4, 8), (128, 64, 16, 8, 4),
              (64, 64, 16, 4, 4), (128, 128, 32, 8, 8), (64, 128, 32, 4, 8),
              (128, 128, 16, 8, 16), (256, 128, 16, 8, 8)]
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
