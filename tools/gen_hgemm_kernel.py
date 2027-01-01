#!/usr/bin/env python3
"""Generate GHiSDTMP HGEMM (f16 inputs, f32 accumulate) using v_dot2_f32_f16.

C = A * B with A[M,K] f32, B[K,N] f32 (values converted to f16 in shared memory),
C[M,N] f32.  dot2 multiplies packed f16x2 pairs: (A[m,2p],A[m,2p+1]) dot
(B[2p,n],B[2p+1,n]).

Shared layout:
  as_: u32[ BM rows x (BK/2) pairs ]  -> as_[p * ASR + m]   (ASR = BM + pad)
  bs_: u32[ (BK/2) x BN cols ]        -> bs_[p * BSN + n]   (BSN = BN + pad)

v2: per-thread global row/pair bases and shared slot indices are hoisted out of
the k loop; inside the loop each load address is one add from its base, and the
second element of a pair uses the 12-bit immediate offset of global_load.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "kernels", "gemm")


def gen(BM, BN, BK, TM, TN, name=None, ASP=1, BSP=1):
    TML = BN // TN          # threads along x (columns)
    TNL = BM // TM          # threads along y (rows)
    NT = TML * TNL
    BK2 = BK // 2           # f16 pairs per k-tile
    nA = BM * BK2 // NT      # pairs per thread for A
    nB = BN * BK2 // NT      # pairs per thread for B
    assert BM * BK2 % NT == 0 and BN * BK2 % NT == 0
    assert (BK2 & (BK2 - 1)) == 0
    sh = BK2.bit_length() - 1
    ASR = BM + 4
    BSN = BN + 4
    name = name or f"hgemm_{BM}x{BN}x{BK}_t{TM}x{TN}"
    A = []
    ap = A.append
    ap(f"# GHiSDTMP HGEMM (dot2 f16->f32): block {BM}x{BN}, K-tile {BK}, thread tile {TM}x{TN}, v2 precomputed.")
    ap(f"#[workgroup({TML}, {TNL}, 1)]")
    ap(f"fn {name}(a: ptr<f32>, b: ptr<f32>, c: ptr<f32>, m: u32, n: u32, k: u32):")
    ap(f"    shared as_: [u32; {BK2 * ASR}]")
    ap(f"    shared bs_: [u32; {BK2 * BSN}]")
    ap(f"    let tid = lid.x + lid.y * {TML}")
    ap(f"    let tx = lid.x")
    ap(f"    let ty = lid.y")
    ap(f"    let bm = wid.y * {BM}")
    ap(f"    let bn = wid.x * {BN}")
    for i in range(TM):
        for j in range(TN):
            ap(f"    let mut acc{i}_{j} = 0.0")
    # ---- hoisted per-thread address terms ----
    # A: load slot i covers pair (tid + i*NT): row ma = idx >> sh, pair pa = idx & (BK2-1)
    #    word address in a = (bm + ma) * k + pa*2 + k0
    for i in range(nA):
        idx = i * NT
        # tid varies; split into a constant part and tid part is not possible (ma/pa depend on tid)
        ap(f"    let ia{i} = tid + {idx}")
        ap(f"    let ma{i} = ia{i} >> {sh}")
        ap(f"    let pa{i} = ia{i} & {BK2 - 1}")
        ap(f"    let arow{i} = (bm + ma{i}) * k + pa{i} * 2")
        ap(f"    let ash{i} = pa{i} * {ASR} + ma{i}")
    for i in range(nB):
        idx = i * NT
        ap(f"    let ib{i} = tid + {idx}")
        ap(f"    let nb{i} = ib{i} >> {sh}")
        ap(f"    let pb{i} = ib{i} & {BK2 - 1}")
        ap(f"    let brow{i} = pb{i} * 2 * n + bn + nb{i}")
        ap(f"    let bsh{i} = pb{i} * {BSN} + nb{i}")
    ap(f"    for kt in range(k >> {(BK).bit_length()-1}):")
    ap(f"        let k0 = kt * {BK}")
    ap(f"        let kn = kt * {BK} * n")
    # ---- load A pairs ----
    for i in range(nA):
        ap(f"        let ba{i} = arow{i} + k0")
        ap(f"        let av0_{i} = a[ba{i}]")
        ap(f"        let av1_{i} = a[ba{i} + 1]")
    for i in range(nA):
        ap(f"        as_[ash{i}] = pack_f16(av0_{i}, av1_{i})")
    # ---- load B pairs ----
    for i in range(nB):
        ap(f"        let bb{i} = brow{i} + kn")
        ap(f"        let bv0_{i} = b[bb{i}]")
        ap(f"        let bv1_{i} = b[bb{i} + n]")
    for i in range(nB):
        ap(f"        bs_[bsh{i}] = pack_f16(bv0_{i}, bv1_{i})")
    ap("        barrier()")
    # ---- compute ----
    for p in range(BK2):
        for g in range(TM // 4):
            ap(f"        let (ap{p}_a{g}, ap{p}_b{g}, ap{p}_c{g}, ap{p}_d{g}) = ld4(as_, {p} * {ASR} + ty * {TM} + {g * 4})")
        for g in range(TN // 4):
            ap(f"        let (bp{p}_a{g}, bp{p}_b{g}, bp{p}_c{g}, bp{p}_d{g}) = ld4(bs_, {p} * {BSN} + tx * {TN} + {g * 4})")
        for i in range(TM):
            rg = "abcd"[i % 4]
            ig = i // 4
            for j in range(TN):
                cg = "abcd"[j % 4]
                jg = j // 4
                ap(f"        acc{i}_{j} = dot2(ap{p}_{rg}{ig}, bp{p}_{cg}{jg}, acc{i}_{j})")
    ap("        barrier()")
    # ---- store ----
    for i in range(TM):
        ap(f"    let gr{i} = bm + ty * {TM} + {i}")
    for j in range(TN):
        ap(f"    let gc{j} = bn + tx * {TN} + {j}")
    for i in range(TM):
        for j in range(TN):
            ap(f"    if gr{i} < m and gc{j} < n:")
            ap(f"        c[gr{i} * n + gc{j}] = acc{i}_{j}")
    return name, "\n".join(A) + "\n"


def main():
    made = []
    for (BM, BN, BK, TM, TN) in [(64, 64, 16, 4, 4), (64, 128, 16, 4, 8), (128, 64, 16, 8, 4),
                                 (128, 128, 16, 8, 8), (128, 128, 16, 8, 16), (128, 128, 32, 8, 8),
                                 (128, 128, 32, 8, 16)]:
        name, src = gen(BM, BN, BK, TM, TN, name=f"hgemm_{BM}x{BN}x{BK}_t{TM}x{TN}")
        os.makedirs(OUT, exist_ok=True)
        with open(os.path.join(OUT, f"{name}.Ghisprog"), "w", encoding="utf-8", newline="\n") as f:
            f.write(src)
        made.append(name)
    print("generated:", " ".join(made))


if __name__ == "__main__":
    main()
