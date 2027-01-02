#!/usr/bin/env python3
"""GHiSDTMP LLM batch (prefill) kernels: NT tokens per call, weights read once.

Batched GEMV: each workgroup owns R rows; weight words are loaded once into
registers and reused for all NT tokens; the tokens' Q8 activations are read
from global memory via ld4/ld2 (L1/L2 cached) instead of being staged in LDS,
keeping shared memory usage tiny (occupancy-friendly).

Outputs are row-major [NT, n_rows]: y[t * n_rows + row].
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'kernels', 'llm')


def w(name, lines):
    os.makedirs(OUT, exist_ok=True)
    txt = '\n'.join(lines) + '\n'
    with open(os.path.join(OUT, name), 'w', newline='\n', encoding='utf-8') as f:
        f.write(txt)
    return txt


def q4k_scale_words(u):
    if u < 4:
        return (f"((sc0 >> {8*u}) & 63)", f"((sc1 >> {8*u}) & 63)")
    t = u - 4
    d6 = f"(((sc2 >> {8*t}) & 15) | (((sc0 >> {8*t+6}) & 3) << 4))"
    m6 = f"(((sc2 >> {8*t+4}) & 15) | (((sc1 >> {8*t+6}) & 3) << 4))"
    return d6, m6


def reduce_block(ap, NT, lpr, R):
    """Per-token reduction across the lpr lanes (q groups) and final write."""
    for t in range(NT):
        ap(f"    red[{t*64} + tid] = y{t}")
    ap("    barrier()")
    for t in range(NT):
        ap(f"    if tid < {R}:")
        ap(f"        let mut s{t} = 0.0")
        ap(f"        for qq in range({lpr}):")
        ap(f"            s{t} += red[{t*64} + qq * {R} + tid]")
        ap("        if row < n_rows:")
        ap("            if add_res != 0:")
        ap(f"                s{t} += resid[{t} * n_rows + row]")
        ap(f"            y[{t} * n_rows + row] = s{t}")


def gen_q4k_q8_gemv_b(NT, lpr, K):
    R = 64 // lpr
    NBLK = K // 256
    BB = NBLK // lpr
    NG = K // 32
    XQW = K // 4
    name = f"q4k_q8_gemv_b{NT}_l{lpr}_k{K}"
    A = []
    ap = A.append
    ap(f"# GHiSDTMP LLM: batched Q4_K GEMV (int8 dot4), {NT} tokens/call, {lpr} lanes/row, K={K}, R={R}.")
    ap("#[workgroup(64, 1, 1)]")
    ap(f"fn {name}(w: ptr<u32>, xq: ptr<u32>, xs: ptr<f32>, xb: ptr<u32>, y: ptr<f32>, resid: ptr<f32>, n_rows: u32, wbase: u32, add_res: u32):")
    ap(f"    shared red: [f32; {NT * 64}]")
    ap("    let tid = lid.x")
    ap(f"    let q = tid >> {(R-1).bit_length()}")
    ap(f"    let r = tid & {R-1}")
    ap(f"    let row = wid.x * {R} + r")
    for t in range(NT):
        ap(f"    let mut y{t} = 0.0")
    ap(f"    let gbase = wbase + wid.x * {NBLK * 36 * R}")
    ap(f"    for bb in range({BB}):")
    ap(f"        let bown = q * {BB} + bb")
    ap(f"        let bbase = gbase + bb * {36 * 64} + tid")
    ap("        let h0 = w[bbase]")
    ap("        let dd = lo_f16(h0)")
    ap("        let dmn = hi_f16(h0)")
    ap("        let sc0 = w[bbase + 64]")
    ap("        let sc1 = w[bbase + 128]")
    ap("        let sc2 = w[bbase + 192]")
    for i in range(4):
        u0 = 2 * i
        u1 = 2 * i + 1
        d6a, m6a = q4k_scale_words(u0)
        d6b, m6b = q4k_scale_words(u1)
        ap(f"        let wd0_{i} = dd * to_f32({d6a})")
        ap(f"        let wd1_{i} = dd * to_f32({d6b})")
        ap(f"        let wm0_{i} = dmn * to_f32({m6a})")
        ap(f"        let wm1_{i} = dmn * to_f32({m6b})")
        for j in range(8):
            ap(f"        let qv{j}_{i} = w[bbase + {(4 + i * 8 + j) * 64}]")
        for j in range(8):
            ap(f"        let ql{j}_{i} = qv{j}_{i} & 252645135")
            ap(f"        let qh{j}_{i} = (qv{j}_{i} >> 4) & 252645135")
        for t in range(NT):
            sfx = f"{t}_{i}"
            xo = t * XQW + i * 16
            ap(f"        let (xl0_{sfx}, xl1_{sfx}, xl2_{sfx}, xl3_{sfx}) = ld4(xq, {t*XQW} + bown * 64 + {i*16})")
            ap(f"        let (xl4_{sfx}, xl5_{sfx}, xl6_{sfx}, xl7_{sfx}) = ld4(xq, {t*XQW} + bown * 64 + {i*16 + 4})")
            ap(f"        let (xh0_{sfx}, xh1_{sfx}, xh2_{sfx}, xh3_{sfx}) = ld4(xq, {t*XQW} + bown * 64 + {i*16 + 8})")
            ap(f"        let (xh4_{sfx}, xh5_{sfx}, xh6_{sfx}, xh7_{sfx}) = ld4(xq, {t*XQW} + bown * 64 + {i*16 + 12})")
            ap(f"        let (xs0_{sfx}, xs1_{sfx}) = ld2(xs, {t*NG} + bown * 8 + {2*i})")
            ap(f"        let (xb0_{sfx}, xb1_{sfx}) = ld2(xb, {t*NG} + bown * 8 + {2*i})")
            ap(f"        let mut a0_{sfx} = 0")
            ap(f"        let mut a1_{sfx} = 0")
            for j in range(8):
                ap(f"        a0_{sfx} = dot4(ql{j}_{i}, xl{j}_{sfx}, a0_{sfx})")
                ap(f"        a1_{sfx} = dot4(qh{j}_{i}, xh{j}_{sfx}, a1_{sfx})")
            ap(f"        let f0_{sfx} = to_f32_i32(a0_{sfx})")
            ap(f"        let f1_{sfx} = to_f32_i32(a1_{sfx})")
            ap(f"        let bs0_{sfx} = to_f32_i32(xb0_{sfx})")
            ap(f"        let bs1_{sfx} = to_f32_i32(xb1_{sfx})")
            ap(f"        y{t} = fma(wd0_{i} * xs0_{sfx}, f0_{sfx}, y{t})")
            ap(f"        y{t} = fma(0.0 - wm0_{i} * xs0_{sfx}, bs0_{sfx}, y{t})")
            ap(f"        y{t} = fma(wd1_{i} * xs1_{sfx}, f1_{sfx}, y{t})")
            ap(f"        y{t} = fma(0.0 - wm1_{i} * xs1_{sfx}, bs1_{sfx}, y{t})")
    reduce_block(ap, NT, lpr, R)
    return name, w(name + ".Ghisprog", A)


def gen_q6k_i8_gemv_b(NT, lpr, K):
    R = 64 // lpr
    NBLK = K // 256
    BB = NBLK // lpr
    NG = K // 32
    XQW = K // 4
    WORDS = 69
    name = f"q6k_i8_gemv_b{NT}_l{lpr}_k{K}"
    A = []
    ap = A.append
    ap(f"# GHiSDTMP LLM: batched Q6_K GEMV (int8 dot4), {NT} tokens/call, {lpr} lanes/row, K={K}, R={R}.")
    ap("#[workgroup(64, 1, 1)]")
    ap(f"fn {name}(w: ptr<u32>, xq: ptr<u32>, xs: ptr<f32>, xb: ptr<u32>, y: ptr<f32>, resid: ptr<f32>, n_rows: u32, wbase: u32, add_res: u32):")
    ap(f"    shared red: [f32; {NT * 64}]")
    ap("    let tid = lid.x")
    ap(f"    let q = tid >> {(R-1).bit_length()}")
    ap(f"    let r = tid & {R-1}")
    ap(f"    let row = wid.x * {R} + r")
    for t in range(NT):
        ap(f"    let mut y{t} = 0.0")
    ap(f"    let gbase = wbase + wid.x * {BB * WORDS * 64}")
    ap(f"    for bb in range({BB}):")
    ap(f"        let bown = q * {BB} + bb")
    ap(f"        let bbase = gbase + bb * {WORDS * 64} + tid")
    ap("        let h0 = w[bbase]")
    ap("        let dd = lo_f16(h0)")
    for swi in range(4):
        ap(f"        let sw{swi} = w[bbase + {(1 + swi) * 64}]")
    for u in range(8):
        e0 = 2 * u
        e1 = e0 + 1
        for tag, e in (("0", e0), ("1", e1)):
            wsn = e // 4
            sh = (e % 4) * 8
            ap(f"        let sb{tag}_{u} = (sw{wsn} >> {sh}) & 255")
            ap(f"        let sf{tag}_{u} = to_f32((sb{tag}_{u} + 128) & 255) - 128.0")
        ap(f"        let wd0_{u} = dd * sf0_{u}")
        ap(f"        let wd1_{u} = dd * sf1_{u}")
        for k in range(8):
            ap(f"        let wv_{u}_{k} = w[bbase + {(5 + u * 8 + k) * 64}]")
        for t in range(NT):
            sfx = f"{t}_{u}"
            ap(f"        let (xq0_{sfx}, xq1_{sfx}, xq2_{sfx}, xq3_{sfx}) = ld4(xq, {t*XQW} + bown * 64 + {u*8})")
            ap(f"        let (xq4_{sfx}, xq5_{sfx}, xq6_{sfx}, xq7_{sfx}) = ld4(xq, {t*XQW} + bown * 64 + {u*8 + 4})")
            ap(f"        let mut t0_{sfx} = 0")
            ap(f"        let mut t1_{sfx} = 0")
            for k in range(8):
                tgt = f"t0_{sfx}" if k < 4 else f"t1_{sfx}"
                ap(f"        {tgt} = dot4(wv_{u}_{k}, xq{k}_{sfx}, {tgt})")
            ap(f"        let xg_{sfx} = xs[{t*NG} + bown * 8 + {u}]")
            ap(f"        y{t} = fma(wd0_{u} * xg_{sfx}, to_f32_i32(t0_{sfx}), y{t})")
            ap(f"        y{t} = fma(wd1_{u} * xg_{sfx}, to_f32_i32(t1_{sfx}), y{t})")
    reduce_block(ap, NT, lpr, R)
    return name, w(name + ".Ghisprog", A)


def gen_f16_gemv_b(NT, lpr, K):
    R = 64 // lpr
    SL = K // lpr
    PAIRS = K // 2 // lpr
    U = 4 if (PAIRS % 4 == 0) else 2
    name = f"f16_gemv_b{NT}_l{lpr}_k{K}"
    A = []
    ap = A.append
    ap(f"# GHiSDTMP LLM: batched F16 GEMV, {NT} tokens/call, {lpr} lanes/row, K={K}, R={R}, {U}-way.")
    ap("#[workgroup(64, 1, 1)]")
    ap(f"fn {name}(w: ptr<u32>, x: ptr<f32>, y: ptr<f32>, resid: ptr<f32>, n_rows: u32, wbase: u32, add_res: u32):")
    ap(f"    shared red: [f32; {NT * 64}]")
    ap("    let tid = lid.x")
    ap(f"    let q = tid >> {(R-1).bit_length()}")
    ap(f"    let r = tid & {R-1}")
    ap(f"    let row = wid.x * {R} + r")
    for t in range(NT):
        ap(f"    let mut y{t} = 0.0")
    ap(f"    let gbase = wbase + wid.x * {64 * PAIRS}")
    ap(f"    for po in range({PAIRS // U}):")
    for u in range(U):
        ap(f"        let wv{u} = w[gbase + (po * {U} + {u}) * 64 + tid]")
    for t in range(NT):
        for u in range(U):
            ap(f"        let (xa{t}_{u}, xb{t}_{u}) = ld2(x, {t * K} + q * {SL} + po * {2 * U} + {2 * u})")
        for u in range(U):
            ap(f"        y{t} = fma(lo_f16(wv{u}), xa{t}_{u}, y{t})")
            ap(f"        y{t} = fma(hi_f16(wv{u}), xb{t}_{u}, y{t})")
    reduce_block(ap, NT, lpr, R)
    return name, w(name + ".Ghisprog", A)


def gen_embed_q4k_b(NT, K):
    NBLK = K // 256
    A = []
    ap = A.append
    ap("# GHiSDTMP LLM: batched Q4_K embedding dequant (one workgroup per token).")
    ap("#[workgroup(64, 1, 1)]")
    ap("fn embed_q4k_b(w: ptr<u32>, toks: ptr<u32>, out: ptr<f32>, embed_base: u32):")
    ap("    let tb = wid.x")
    ap("    let tok = toks[tb]")
    ap(f"    let wbase = embed_base + tok * {NBLK * 36}")
    ap("    let tid = lid.x")
    ap(f"    if tid < {NBLK}:")
    ap("        let bbase = wbase + tid * 36")
    ap("        let h0 = w[bbase]")
    ap("        let d = lo_f16(h0)")
    ap("        let dmin = hi_f16(h0)")
    ap("        let sc0 = w[bbase + 1]")
    ap("        let sc1 = w[bbase + 2]")
    ap("        let sc2 = w[bbase + 3]")
    ap(f"        let ob = tb * {K} + tid * 256")
    for i in range(4):
        u0 = 2 * i
        u1 = 2 * i + 1
        d6a, m6a = q4k_scale_words(u0)
        d6b, m6b = q4k_scale_words(u1)
        ap(f"        let dsb0_{i} = d * to_f32({d6a})")
        ap(f"        let msb0_{i} = 0.0 - dmin * to_f32({m6a})")
        ap(f"        let dsb1_{i} = d * to_f32({d6b})")
        ap(f"        let msb1_{i} = 0.0 - dmin * to_f32({m6b})")
        for j in range(8):
            tg = f"{i}_{j}"
            ap(f"        let mut qv_{tg} = w[bbase + {4 + i * 8 + j}]")
            for b in range(4):
                ap(f"        out[ob + {u0*32 + 4*j + b}] = fma(dsb0_{i}, to_f32(qv_{tg} & 15), msb0_{i})")
                ap(f"        qv_{tg} = qv_{tg} >> 4")
                ap(f"        out[ob + {u1*32 + 4*j + b}] = fma(dsb1_{i}, to_f32(qv_{tg} & 15), msb1_{i})")
                ap(f"        qv_{tg} = qv_{tg} >> 4")
    return "embed_q4k_b", w("embed_q4k_b.Ghisprog", A)


def gen_rope_qkv_b():
    A = []
    ap = A.append
    ap("# GHiSDTMP LLM: batched fused RoPE(q)+RoPE(k)+kv store; grid = (heads, NT).")
    ap("# RoPE pairs (i, i+64); k lanes t < 32 own pairs (2t,2t+64) and (2t+1,2t+65) — race-free.")
    ap("#[workgroup(64, 1, 1)]")
    ap("fn rope_qkv_b(q: ptr<f32>, k: ptr<f32>, v: ptr<f32>, cache: ptr<u32>, cos_t: ptr<f32>, sin_t: ptr<f32>, kbase: u32, vbase: u32, ctx: u32, pp: ptr<u32>, qstride: u32, kstride: u32):")
    ap("    let tb = wid.y")
    ap("    let pos = pp[tb]")
    ap("    let h = wid.x")
    ap("    let t = lid.x")
    ap("    let qb = tb * qstride + h * 128")
    ap("    let c = cos_t[pos * 64 + t]")
    ap("    let s = sin_t[pos * 64 + t]")
    ap("    let a = q[qb + t]")
    ap("    let b = q[qb + t + 64]")
    ap("    q[qb + t] = a * c - b * s")
    ap("    q[qb + t + 64] = a * s + b * c")
    ap("    if h < 8:")
    ap("        if t < 32:")
    ap("            let kb2 = tb * kstride + h * 128")
    ap("            let i0 = 2 * t")
    ap("            let i1 = i0 + 1")
    ap("            let c0 = cos_t[pos * 64 + i0]")
    ap("            let s0 = sin_t[pos * 64 + i0]")
    ap("            let c1 = cos_t[pos * 64 + i1]")
    ap("            let s1 = sin_t[pos * 64 + i1]")
    ap("            let ka0 = k[kb2 + i0]")
    ap("            let ka1 = k[kb2 + i1]")
    ap("            let kb0 = k[kb2 + 64 + i0]")
    ap("            let kb1 = k[kb2 + 64 + i1]")
    ap("            let nk0 = ka0 * c0 - kb0 * s0")
    ap("            let nk1 = ka1 * c1 - kb1 * s1")
    ap("            let nk2 = ka0 * s0 + kb0 * c0")
    ap("            let nk3 = ka1 * s1 + kb1 * c1")
    ap("            k[kb2 + i0] = nk0")
    ap("            k[kb2 + i1] = nk1")
    ap("            k[kb2 + 64 + i0] = nk2")
    ap("            k[kb2 + 64 + i1] = nk3")
    ap("            let dst = h * ctx * 64 + pos * 64 + t")
    ap("            cache[kbase + dst] = pack_f16(nk0, nk1)")
    ap("            cache[kbase + dst + 32] = pack_f16(nk2, nk3)")
    ap("            cache[vbase + dst] = pack_f16(v[kb2 + i0], v[kb2 + i1])")
    ap("            cache[vbase + dst + 32] = pack_f16(v[kb2 + 64 + i0], v[kb2 + 64 + i1])")
    return "rope_qkv_b", w("rope_qkv_b.Ghisprog", A)


def gen_attn_batch(max_ctx):
    A = []
    ap = A.append
    ap(f"# GHiSDTMP LLM: batched causal GQA attention, one workgroup per (head, token); ctx <= {max_ctx}.")
    ap("#[workgroup(64, 1, 1)]")
    ap("fn attn_batch(q: ptr<f32>, cache: ptr<u32>, out: ptr<f32>, kbase: u32, vbase: u32, ctx: u32, pp: ptr<u32>, qstride: u32, nmax: u32):")
    ap("    let tb = wid.y")
    ap("    let n_pos = pp[tb] + 1")
    ap("    let ntiles = (nmax + 63) >> 6")
    ap("    shared qpk: [u32; 64]")
    ap("    shared ksh: [u32; 4160]")
    ap(f"    shared scores: [f32; {max_ctx}]")
    ap("    shared red: [f32; 64]")
    ap("    shared rsh: [f32; 4]")
    ap("    let h = wid.x")
    ap("    let t = lid.x")
    ap("    let kvh = h >> 2")
    ap("    let qb = tb * qstride + h * 128")
    ap("    qpk[t] = pack_f16(q[qb + 2 * t], q[qb + 2 * t + 1])")
    ap("    let khead = kbase + kvh * ctx * 64")
    ap("    for tile in range(ntiles):")
    ap("        let p0 = tile * 64")
    ap("        if p0 < n_pos:")
    ap("            for i in range(64):")
    ap("                let pos = p0 + i")
    ap("                if pos < n_pos:")
    ap("                    ksh[i * 65 + t] = cache[khead + pos * 64 + t]")
    ap("                else:")
    ap("                    ksh[i * 65 + t] = 0")
    ap("        barrier()")
    ap("        if p0 < n_pos:")
    ap("            let pos = p0 + t")
    ap("            if pos < n_pos:")
    ap("                let mut s = 0.0")
    ap("                let row = t * 65")
    ap("                for d in range(64):")
    ap("                    s = dot2(qpk[d], ksh[row + d], s)")
    # llama.cpp kq_scale = 1/sqrt(head_dim) = 1/sqrt(128) (Qwen3 attention scaling).
    ap("                scores[pos] = s * 0.08838834764831845")
    ap("        barrier()")
    ap("    barrier()")
    ap("    let mut mx = 0.0 - 1000000000.0")
    ap("    for i in range(ntiles):")
    ap("        let pos = i * 64 + t")
    ap("        if pos < n_pos:")
    ap("            let v = scores[pos]")
    ap("            if v > mx:")
    ap("                mx = v")
    ap("    red[t] = mx")
    ap("    barrier()")
    ap("    if t == 0:")
    ap("        let mut m = red[0]")
    ap("        for i in range(1, 64):")
    ap("            let v = red[i]")
    ap("            if v > m:")
    ap("                m = v")
    ap("        rsh[0] = m")
    ap("    barrier()")
    ap("    let mm = rsh[0]")
    ap("    let mut sum = 0.0")
    ap("    for i in range(ntiles):")
    ap("        let pos = i * 64 + t")
    ap("        if pos < n_pos:")
    ap("            let e = exp2((scores[pos] - mm) * 1.4426950408889634)")
    ap("            scores[pos] = e")
    ap("            sum += e")
    ap("    red[t] = sum")
    ap("    barrier()")
    ap("    if t == 0:")
    ap("        let mut s = 0.0")
    ap("        for i in range(64):")
    ap("            s += red[i]")
    ap("        rsh[1] = 1.0 / s")
    ap("    barrier()")
    ap("    let invs = rsh[1]")
    ap("    for i in range(ntiles):")
    ap("        let pos = i * 64 + t")
    ap("        if pos < n_pos:")
    ap("            scores[pos] = scores[pos] * invs")
    ap("    barrier()")
    ap("    let vhead = vbase + kvh * ctx * 64")
    ap("    let mut acc0 = 0.0")
    ap("    let mut acc1 = 0.0")
    ap("    for tile in range(ntiles):")
    ap("        let p0 = tile * 64")
    ap("        if p0 < n_pos:")
    ap("            for i in range(64):")
    ap("                let pos = p0 + i")
    ap("                if pos < n_pos:")
    ap("                    let p = scores[pos]")
    ap("                    let wv = cache[vhead + pos * 64 + t]")
    ap("                    acc0 = fma(p, lo_f16(wv), acc0)")
    ap("                    acc1 = fma(p, hi_f16(wv), acc1)")
    ap("    out[qb + 2 * t] = acc0")
    ap("    out[qb + 2 * t + 1] = acc1")
    return "attn_batch", w("attn_batch.Ghisprog", A)


def main():
    made = []
    NTS = [8]
    for NT in NTS:
        for lpr, K in [(4, 4096), (4, 12288)]:
            made.append(gen_q4k_q8_gemv_b(NT, lpr, K)[0])
        made.append(gen_q6k_i8_gemv_b(NT, 4, 12288)[0])
        made.append(gen_q6k_i8_gemv_b(NT, 4, 4096)[0])
        made.append(gen_f16_gemv_b(NT, 8, 4096)[0])
        made.append(gen_embed_q4k_b(NT, 4096)[0])
    made.append(gen_rope_qkv_b()[0])
    made.append(gen_attn_batch(4096)[0])
    print("generated:", " ".join(made))


if __name__ == "__main__":
    main()
