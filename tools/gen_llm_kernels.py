# Generates GHiSDTMP LLM kernels into kernels/llm/*.Ghisprog (offline; runtime never runs Python).
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'kernels', 'llm')


def w(name, lines):
    os.makedirs(OUT, exist_ok=True)
    txt = '\n'.join(lines) + '\n'
    with open(os.path.join(OUT, name), 'w', newline='\n', encoding='utf-8') as f:
        f.write(txt)
    return txt


def xpad(s):
    return f"({s} * 32 + ({s} >> 3) * 4)"


def bpad(s):
    return f"({s} + ({s} >> 5))"


# ---------------- Q4_K GEMV ----------------
# Layout per group of R=64/lpr rows:
#   word index base(g) + bown * 36*R + w * R + r
#   bown = q*BB + bb ; words 0 = (d | dmin<<16), 1..3 = scales, 4..35 = qs words
def q4k_scale_words(u):
    # returns (d6_expr, m6_expr) for sub-block index u (0..7) with sc0,sc1,sc2 in scope
    if u < 4:
        return (f"((sc0 >> {8*u}) & 63)", f"((sc1 >> {8*u}) & 63)")
    t = u - 4
    d6 = f"(((sc2 >> {8*t}) & 15) | (((sc0 >> {8*t+6}) & 3) << 4))"
    m6 = f"(((sc2 >> {8*t+4}) & 15) | (((sc1 >> {8*t+6}) & 3) << 4))"
    return d6, m6


def gen_q4k_gemv(lpr, K):
    R = 64 // lpr
    NSUB = K // 32
    BB = (K // 256) // lpr
    XSH = NSUB * 32 + (NSUB // 8) * 4 + 4
    BSH = NSUB + NSUB // 32 + 2
    name = f"q4k_gemv_l{lpr}_k{K}"
    A = []
    ap = A.append
    ap(f"# GHiSDTMP LLM: Q4_K GEMV v2 (block loads issued up front, 4-way accumulators), {lpr} lanes/row, K={K}, R={R}.")
    ap(f"#[workgroup(64, 1, 1)]")
    ap(f"fn {name}(w: ptr<u32>, x: ptr<f32>, y: ptr<f32>, resid: ptr<f32>, n_rows: u32, wbase: u32, add_res: u32):")
    ap(f"    shared xsh: [f32; {XSH}]")
    ap(f"    shared bsh: [f32; {BSH}]")
    ap(f"    shared red: [f32; 64]")
    ap(f"    let tid = lid.x")
    ap(f"    let q = tid >> {(R-1).bit_length()}")
    ap(f"    let r = tid & {R-1}")
    ap(f"    let row = wid.x * {R} + r")
    ap(f"    for i in range({K // 64}):")
    ap(f"        let idx = i * 64 + tid")
    ap(f"        let s = idx >> 5")
    ap(f"        let o = idx & 31")
    ap(f"        xsh[s * 32 + (s >> 3) * 4 + o] = x[idx]")
    ap(f"    barrier()")
    ap(f"    for j in range({NSUB // 64}):")
    ap(f"        let s = j * 64 + tid")
    ap(f"        let mut acc = 0.0")
    ap(f"        for i in range(32):")
    ap(f"            acc += xsh[s * 32 + (s >> 3) * 4 + i]")
    ap(f"        bsh[{bpad('s')}] = acc")
    ap(f"    barrier()")
    ap(f"    let gbase = wbase + wid.x * {(K // 256) * 36 * R}")
    ap(f"    let mut yacc = 0.0")
    ap(f"    for bb in range({BB}):")
    ap(f"        let bown = q * {BB} + bb")
    ap(f"        let bbase = gbase + bb * {36 * 64} + tid")
    ap(f"        let h0 = w[bbase]")
    ap(f"        let sc0 = w[bbase + 64]")
    ap(f"        let sc1 = w[bbase + 128]")
    ap(f"        let sc2 = w[bbase + 192]")
    for i in range(4):
        for j in range(8):
            wd = 4 + i * 8 + j
            ap(f"        let qw_{i}_{j} = w[bbase + {wd * 64}]")
    ap(f"        let d = lo_f16(h0)")
    ap(f"        let dmin = hi_f16(h0)")
    for i in range(4):
        u0 = 2 * i
        u1 = 2 * i + 1
        d6a, m6a = q4k_scale_words(u0)
        d6b, m6b = q4k_scale_words(u1)
        ap(f"        let dsb0_{i} = d * to_f32({d6a})")
        ap(f"        let msb0_{i} = dmin * to_f32({m6a})")
        ap(f"        let dsb1_{i} = d * to_f32({d6b})")
        ap(f"        let msb1_{i} = dmin * to_f32({m6b})")
        ap(f"        let s0_{i} = bown * 8 + {u0}")
        ap(f"        let s1_{i} = s0_{i} + 1")
        ap(f"        let x0b_{i} = {xpad(f's0_{i}')}")
        ap(f"        let x1b_{i} = {xpad(f's1_{i}')}")
        for k in range(4):
            ap(f"        let mut ea{k}_{i} = 0.0")
            ap(f"        let mut eb{k}_{i} = 0.0")
        for j in range(8):
            t = f"{i}_{j}"
            ap(f"        let (xa0_{t}, xa1_{t}, xa2_{t}, xa3_{t}) = ld4(xsh, x0b_{i} + {4*j})")
            ap(f"        let (xb0_{t}, xb1_{t}, xb2_{t}, xb3_{t}) = ld4(xsh, x1b_{i} + {4*j})")
            for b in range(4):
                ap(f"        ea{b}_{i} = fma(to_f32((qw_{t} >> {8*b}) & 15), xa{b}_{t}, ea{b}_{i})")
                ap(f"        eb{b}_{i} = fma(to_f32((qw_{t} >> {8*b+4}) & 15), xb{b}_{t}, eb{b}_{i})")
        ap(f"        let ae_{i} = (ea0_{i} + ea1_{i}) + (ea2_{i} + ea3_{i})")
        ap(f"        let ao_{i} = (eb0_{i} + eb1_{i}) + (eb2_{i} + eb3_{i})")
        ap(f"        yacc = fma(dsb0_{i}, ae_{i}, yacc)")
        ap(f"        yacc = fma(0.0 - msb0_{i}, bsh[{bpad(f's0_{i}')}], yacc)")
        ap(f"        yacc = fma(dsb1_{i}, ao_{i}, yacc)")
        ap(f"        yacc = fma(0.0 - msb1_{i}, bsh[{bpad(f's1_{i}')}], yacc)")
    ap(f"    red[tid] = yacc")
    ap(f"    barrier()")
    ap(f"    if tid < {R}:")
    ap(f"        let mut sr = 0.0")
    ap(f"        for qq in range({lpr}):")
    ap(f"            sr += red[qq * {R} + tid]")
    ap(f"        if row < n_rows:")
    ap(f"            if add_res != 0:")
    ap(f"                sr += resid[row]")
    ap(f"            y[row] = sr")
    return name, w(name + ".Ghisprog", A)


def gen_q6k_gemv(lpr, K):
    R = 64 // lpr
    NSUB = K // 32
    NSUB16 = K // 16
    BB = (K // 256) // lpr
    XSH = NSUB * 32 + (NSUB // 8) * 4 + 4
    BSH16 = NSUB16 + NSUB16 // 32 + 2
    name = f"q6k_gemv_l{lpr}_k{K}"
    A = []
    ap = A.append
    ap(f"# GHiSDTMP LLM: Q6_K GEMV, {lpr} lanes per row, K={K}, R={R} rows/wave.")
    ap(f"#[workgroup(64, 1, 1)]")
    ap(f"fn {name}(w: ptr<u32>, x: ptr<f32>, y: ptr<f32>, resid: ptr<f32>, n_rows: u32, wbase: u32, add_res: u32):")
    ap(f"    shared xsh: [f32; {XSH}]")
    ap(f"    shared bsh16: [f32; {BSH16}]")
    ap(f"    shared red: [f32; 64]")
    ap(f"    let tid = lid.x")
    ap(f"    let q = tid >> {(R-1).bit_length()}")
    ap(f"    let r = tid & {R-1}")
    ap(f"    let row = wid.x * {R} + r")
    ap(f"    for i in range({K // 64}):")
    ap(f"        let idx = i * 64 + tid")
    ap(f"        let s = idx >> 5")
    ap(f"        let o = idx & 31")
    ap(f"        xsh[s * 32 + (s >> 3) * 4 + o] = x[idx]")
    ap(f"    barrier()")
    ap(f"    for j in range({NSUB16 // 64}):")
    ap(f"        let g = j * 64 + tid")
    ap(f"        let s = g >> 1")
    ap(f"        let hf = g & 1")
    ap(f"        let mut acc = 0.0")
    ap(f"        for i in range(16):")
    ap(f"            acc += xsh[s * 32 + (s >> 3) * 4 + hf * 16 + i]")
    ap(f"        bsh16[{bpad('g')}] = acc")
    ap(f"    barrier()")
    ap(f"    let gbase = wbase + wid.x * {(K // 256) * 56 * R}")
    ap(f"    let mut yacc = 0.0")
    ap(f"    for bb in range({BB}):")
    ap(f"        let bown = q * {BB} + bb")
    ap(f"        let bbase = gbase + bown * {56 * R} + r")
    ap(f"        let h0 = w[bbase]")
    ap(f"        let d = lo_f16(h0)")
    ap(f"        let scw0 = w[bbase + {1 * R}]")
    ap(f"        let scw1 = w[bbase + {2 * R}]")
    ap(f"        let scw2 = w[bbase + {3 * R}]")
    ap(f"        let scw3 = w[bbase + {4 * R}]")
    for hh in range(2):
        for j in range(16):
            ap(f"        let ql{hh}_{j} = w[bbase + {(5 + hh * 16 + j) * R}]")
        for j in range(8):
            ap(f"        let qh{hh}_{j} = w[bbase + {(37 + hh * 8 + j) * R}]")
        for qt in range(4):
            sw = [["scw0", "scw0", "scw1", "scw1"], ["scw2", "scw2", "scw3", "scw3"]][hh][qt]
            sh = 16 if (qt & 1) else 0
            tag = f"{hh}_{qt}"
            ap(f"        let sw_{tag} = {sw}")
            ap(f"        let sb0_{tag} = (sw_{tag} >> {sh}) & 255")
            ap(f"        let sb1_{tag} = (sw_{tag} >> {sh + 8}) & 255")
            ap(f"        let sf0_{tag} = to_f32((sb0_{tag} + 128) & 255) - 128.0")
            ap(f"        let sf1_{tag} = to_f32((sb1_{tag} + 128) & 255) - 128.0")
            ap(f"        let dsc0_{tag} = d * sf0_{tag}")
            ap(f"        let dsc1_{tag} = d * sf1_{tag}")
            ap(f"        let s_{tag} = bown * 8 + {hh * 4 + qt}")
            ap(f"        let xb_{tag} = {xpad(f's_{tag}')}")
            ap(f"        let mut aa{tag} = 0.0")
            ap(f"        let mut ab{tag} = 0.0")
            for j in range(8):
                qlw = j + (8 if (qt == 1 or qt == 3) else 0)
                nibsh = 4 if qt >= 2 else 0
                qhsh = 2 * qt
                t = f"{tag}_{j}"
                ap(f"        let (xc0_{t}, xc1_{t}, xc2_{t}, xc3_{t}) = ld4(xsh, xb_{tag} + {4*j})")
                ap(f"        let qlv_{t} = ql{hh}_{qlw}")
                ap(f"        let qhv_{t} = qh{hh}_{j} >> {qhsh}")
                for b in range(4):
                    ap(f"        let qi_{t}_{b} = ((qlv_{t} >> {8*b + nibsh}) & 15) | (((qhv_{t} >> {8*b}) & 3) << 4)")
                    tgt = f"aa{tag}" if j < 4 else f"ab{tag}"
                    ap(f"        {tgt} = fma(to_f32(qi_{t}_{b}), xc{b}_{t}, {tgt})")
            ap(f"        let g16_{tag} = s_{tag} * 2")
            ap(f"        let t16a_{tag} = aa{tag} - 32.0 * bsh16[{bpad(f'g16_{tag}')}]")
            ap(f"        let t16b_{tag} = ab{tag} - 32.0 * bsh16[{bpad(f'(g16_{tag} + 1)')}]")
            ap(f"        yacc = fma(dsc0_{tag}, t16a_{tag}, yacc)")
            ap(f"        yacc = fma(dsc1_{tag}, t16b_{tag}, yacc)")
    ap(f"    red[tid] = yacc")
    ap(f"    barrier()")
    ap(f"    if tid < {R}:")
    ap(f"        let mut sr = 0.0")
    ap(f"        for qq in range({lpr}):")
    ap(f"            sr += red[qq * {R} + tid]")
    ap(f"        if row < n_rows:")
    ap(f"            if add_res != 0:")
    ap(f"                sr += resid[row]")
    ap(f"            y[row] = sr")
    return name, w(name + ".Ghisprog", A)


# ---------------- F16 GEMV ----------------
# Layout per group of R rows: word(gbase + p*64 + l) = f16x2 pair p of lane l = q*R + r
def gen_f16_gemv(lpr, K):
    R = 64 // lpr
    SL = K // lpr
    PAIRS = K // 2 // lpr
    XSH = lpr * (SL + 4)
    U = 8 if PAIRS % 8 == 0 else 4
    name = f"f16_gemv_l{lpr}_k{K}"
    A = []
    ap = A.append
    ap(f"# GHiSDTMP LLM: F16 GEMV, {lpr} lanes per row, K={K}, R={R} rows/wave, {U}-way unrolled loads.")
    ap(f"#[workgroup(64, 1, 1)]")
    ap(f"fn {name}(w: ptr<u32>, x: ptr<f32>, y: ptr<f32>, resid: ptr<f32>, n_rows: u32, wbase: u32, add_res: u32):")
    ap(f"    shared xsh: [f32; {XSH}]")
    ap(f"    shared red: [f32; 64]")
    ap(f"    let tid = lid.x")
    ap(f"    let q = tid >> {R.bit_length()-1}")
    ap(f"    let r = tid & {R-1}")
    ap(f"    let row = wid.x * {R} + r")
    ap(f"    for i in range({K // 64}):")
    ap(f"        let idx = i * 64 + tid")
    ap(f"        let qq = idx >> {SL.bit_length()-1}")
    ap(f"        let off = idx & {SL-1}")
    ap(f"        xsh[qq * {SL + 4} + off] = x[idx]")
    ap(f"    barrier()")
    ap(f"    let gbase = wbase + wid.x * {64 * PAIRS}")
    ap(f"    let xb = q * {SL + 4}")
    ap(f"    let mut yacc = 0.0")
    ap(f"    for po in range({PAIRS // U}):")
    ap(f"        let p0 = po * {U}")
    for u in range(U):
        ap(f"        let wv{u} = w[gbase + (p0 + {u}) * 64 + tid]")
    for u in range(U):
        ap(f"        let (xa{u}, xb{u}) = ld2(xsh, xb + (p0 + {u}) * 2)")
    for u in range(U):
        ap(f"        yacc = fma(lo_f16(wv{u}), xa{u}, yacc)")
        ap(f"        yacc = fma(hi_f16(wv{u}), xb{u}, yacc)")
    ap(f"    red[tid] = yacc")
    ap(f"    barrier()")
    ap(f"    if tid < {R}:")
    ap(f"        let mut s = 0.0")
    ap(f"        for qq in range({lpr}):")
    ap(f"            s += red[qq * {R} + tid]")
    ap(f"        if row < n_rows:")
    ap(f"            if add_res != 0:")
    ap(f"                s += resid[row]")
    ap(f"            y[row] = s")
    return name, w(name + ".Ghisprog", A)


# ---------------- Embedding dequant (one Q4_K row, natural layout) ----------------
def gen_embed_q4k(K):
    NBLK = K // 256
    A = []
    ap = A.append
    ap("# GHiSDTMP LLM: dequantize one Q4_K embedding row (natural GGUF block layout) to f32.")
    ap("#[workgroup(64, 1, 1)]")
    ap("fn embed_q4k(w: ptr<u32>, out: ptr<f32>, wbase: u32):")
    ap("    let tid = lid.x")
    ap(f"    if tid < {NBLK}:")
    ap("        let bbase = wbase + tid * 36")
    ap("        let h0 = w[bbase]")
    ap("        let d = lo_f16(h0)")
    ap("        let dmin = hi_f16(h0)")
    ap("        let sc0 = w[bbase + 1]")
    ap("        let sc1 = w[bbase + 2]")
    ap("        let sc2 = w[bbase + 3]")
    ap("        let ob = tid * 256")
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
            t = f"{i}_{j}"
            ap(f"        let mut qv_{t} = w[bbase + {4 + i * 8 + j}]")
            for b in range(4):
                ap(f"        out[ob + {u0*32 + 4*j + b}] = fma(dsb0_{i}, to_f32(qv_{t} & 15), msb0_{i})")
                ap(f"        qv_{t} = qv_{t} >> 4")
                ap(f"        out[ob + {u1*32 + 4*j + b}] = fma(dsb1_{i}, to_f32(qv_{t} & 15), msb1_{i})")
                ap(f"        qv_{t} = qv_{t} >> 4")
    return "embed_q4k", w("embed_q4k.Ghisprog", A)


# ---------------- RMSNorm rows ----------------
def gen_rmsnorm():
    # 256 threads per row (4 waves), 8-way unrolled global loads (2048 elements per pass),
    # tree reduction over shared memory.
    T = 256
    U = 8
    BLK = T * U
    A = []
    ap = A.append
    ap("# GHiSDTMP LLM: RMSNorm over rows of a [n_rows, dim] f32 buffer (bases are float offsets).")
    ap(f"# workgroup {T} threads per row, {U}-way unrolled loads, tree reduction.")
    ap(f"#[workgroup({T}, 1, 1)]")
    ap("fn rmsnorm_rows(x: ptr<f32>, w: ptr<f32>, y: ptr<f32>, dim: u32, eps: f32, xbase: u32, wbase: u32, ybase: u32):")
    ap(f"    shared red: [f32; {T}]")
    ap("    shared rsh: [f32; 2]")
    ap("    let row = wid.x")
    ap("    let tid = lid.x")
    ap("    let base = xbase + row * dim")
    ap("    let wb = wbase")
    ap("    let yb = ybase + row * dim")
    ap(f"    let iters = (dim + {BLK - 1}) >> {BLK.bit_length() - 1}")
    ap("    let mut sq = 0.0")
    ap("    for i in range(iters):")
    ap(f"        let ib = i * {BLK} + tid")
    ap(f"        if ib + {(U-1)*T} < dim:")
    for u in range(U):
        ap(f"            let v{u} = x[base + ib + {u*T}]")
    for u in range(U):
        ap(f"            sq = fma(v{u}, v{u}, sq)")
    ap(f"        if ib + {(U-1)*T} >= dim:")
    ap(f"            for k in range({U}):")
    ap(f"                let idx = ib + k * {T}")
    ap("                if idx < dim:")
    ap("                    let v = x[base + idx]")
    ap("                    sq = fma(v, v, sq)")
    ap("    red[tid] = sq")
    ap("    barrier()")
    step = T // 2
    while step >= 1:
        ap(f"    if tid < {step}:")
        ap(f"        red[tid] = red[tid] + red[tid + {step}]")
        ap("    barrier()")
        step //= 2
    ap("    if tid == 0:")
    ap("        let m = red[0] / to_f32(dim)")
    ap("        rsh[0] = 1.0 / sqrt(m + eps)")
    ap("    barrier()")
    ap("    let scale = rsh[0]")
    ap("    for i in range(iters):")
    ap(f"        let ib = i * {BLK} + tid")
    ap(f"        if ib + {(U-1)*T} < dim:")
    for u in range(U):
        ap(f"            let v{u} = x[base + ib + {u*T}]")
    for u in range(U):
        ap(f"            let w{u} = w[wb + ib + {u*T}]")
    for u in range(U):
        ap(f"            y[yb + ib + {u*T}] = v{u} * scale * w{u}")
    ap(f"        if ib + {(U-1)*T} >= dim:")
    ap(f"            for k in range({U}):")
    ap(f"                let idx = ib + k * {T}")
    ap("                if idx < dim:")
    ap("                    y[yb + idx] = x[base + idx] * scale * w[wb + idx]")
    return "rmsnorm_rows", w("rmsnorm_rows.Ghisprog", A)


# ---------------- RoPE (NeoX / rotate_half, head_dim 128) ----------------
def gen_rope():
    A = []
    ap = A.append
    ap("# GHiSDTMP LLM: RoPE NeoX-style (pairs i, i+64), head_dim=128, cos/sin tables [ctx][64].")
    ap("#[workgroup(64, 1, 1)]")
    ap("fn rope128(x: ptr<f32>, cos_t: ptr<f32>, sin_t: ptr<f32>, pp: ptr<u32>):")
    ap("    let pos = pp[0]")
    ap("    let h = wid.x")
    ap("    let t = lid.x")
    ap("    let base = h * 128")
    ap("    let c = cos_t[pos * 64 + t]")
    ap("    let s = sin_t[pos * 64 + t]")
    ap("    let a = x[base + t]")
    ap("    let b = x[base + t + 64]")
    ap("    x[base + t] = a * c - b * s")
    ap("    x[base + t + 64] = a * s + b * c")
    return "rope128", w("rope128.Ghisprog", A)


# ---------------- fused rope(q) + rope(k) + kv_store ----------------
def gen_rope_qkv():
    A = []
    ap = A.append
    ap("# GHiSDTMP LLM: fused RoPE(q) + RoPE(k) + f16 kv-cache store, workgroup per head.")
    ap("# RoPE pairs (i, i+64). For q every lane t handles pair (t, t+64). For k only lanes")
    ap("# t < 32 run: lane t owns TWO pairs (2t, 2t+64) and (2t+1, 2t+65) and writes all four")
    ap("# rotated values plus the two kv-cache f16x2 words (t and t+32). No cross-lane reuse -> race-free.")
    ap("#[workgroup(64, 1, 1)]")
    ap("fn rope_qkv(q: ptr<f32>, k: ptr<f32>, v: ptr<f32>, cache: ptr<u32>, cos_t: ptr<f32>, sin_t: ptr<f32>, kbase: u32, vbase: u32, ctx: u32, pp: ptr<u32>):")
    ap("    let pos = pp[0]")
    ap("    let h = wid.x")
    ap("    let t = lid.x")
    ap("    let qb = h * 128")
    ap("    let c = cos_t[pos * 64 + t]")
    ap("    let s = sin_t[pos * 64 + t]")
    ap("    let a = q[qb + t]")
    ap("    let b = q[qb + t + 64]")
    ap("    q[qb + t] = a * c - b * s")
    ap("    q[qb + t + 64] = a * s + b * c")
    ap("    if h < 8:")
    ap("        if t < 32:")
    ap("            let kb2 = h * 128")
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
    return "rope_qkv", w("rope_qkv.Ghisprog", A)


# ---------------- KV cache store ----------------
def gen_kv_store():
    A = []
    ap = A.append
    ap("# GHiSDTMP LLM: pack f32 K/V rows into f16x2 KV cache [head][ctx][64 words].")
    ap("#[workgroup(64, 1, 1)]")
    ap("fn kv_store(k: ptr<f32>, v: ptr<f32>, cache: ptr<u32>, kbase: u32, vbase: u32, ctx: u32, pp: ptr<u32>):")
    ap("    let pos = pp[0]")
    ap("    let h = wid.x")
    ap("    let t = lid.x")
    ap("    let src = h * 128 + t * 2")
    ap("    let dst = h * ctx * 64 + pos * 64 + t")
    ap("    cache[kbase + dst] = pack_f16(k[src], k[src + 1])")
    ap("    cache[vbase + dst] = pack_f16(v[src], v[src + 1])")
    return "kv_store", w("kv_store.Ghisprog", A)


# ---------------- Attention decode (causal, GQA 34:8, head_dim 128) ----------------
def gen_attn(max_ctx):
    A = []
    ap = A.append
    ap(f"# GHiSDTMP LLM: causal GQA attention decode (32 q heads, 8 kv heads, head_dim 128, ctx <= {max_ctx}).")
    ap("#[workgroup(64, 1, 1)]")
    ap("fn attn_decode(q: ptr<f32>, cache: ptr<u32>, out: ptr<f32>, kbase: u32, vbase: u32, ctx: u32, pp: ptr<u32>):")
    ap("    let n_pos = pp[0] + 1")
    ap("    shared qpk: [u32; 64]")
    ap("    shared ksh: [u32; 4160]")
    ap(f"    shared scores: [f32; {max_ctx}]")
    ap("    shared red: [f32; 64]")
    ap("    shared rsh: [f32; 4]")
    ap("    let h = wid.x")
    ap("    let t = lid.x")
    ap("    let kvh = h >> 2")
    ap("    qpk[t] = pack_f16(q[h * 128 + 2 * t], q[h * 128 + 2 * t + 1])")
    ap("    let ntiles = (n_pos + 63) >> 6")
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
    ap("    out[h * 128 + 2 * t] = acc0")
    ap("    out[h * 128 + 2 * t + 1] = acc1")
    return "attn_decode", w("attn_decode.Ghisprog", A)


# ---------------- SiLU * up ----------------
def gen_silu_mul():
    A = []
    ap = A.append
    ap("# GHiSDTMP LLM: out = silu(gate) * up; gate and up may share one buffer (up at upoff).")
    ap("#[workgroup(64, 1, 1)]")
    ap("fn silu_mul(gate: ptr<f32>, up: ptr<f32>, out: ptr<f32>, n: u32, upoff: u32):")
    ap("    let i = wid.x * 64 + lid.x")
    ap("    if i < n:")
    ap("        let g = gate[i]")
    ap("        let e = exp2((0.0 - g) * 1.4426950408889634)")
    ap("        out[i] = g / (1.0 + e) * up[upoff + i]")
    return "silu_mul", w("silu_mul.Ghisprog", A)


# ---------------- Q8 quantization of activations (groups of 32) ----------------
def gen_quant_q8():
    A = []
    ap = A.append
    ap("# GHiSDTMP LLM: quantize f32 vector to Q8 (32-element groups: f32 scale, i8x4 words, i32 sums).")
    ap("#[workgroup(64, 1, 1)]")
    ap("fn quant_q8(x: ptr<f32>, xq: ptr<u32>, xs: ptr<f32>, xb: ptr<u32>, ng: u32):")
    ap("    let g = wid.x * 64 + lid.x")
    ap("    if g < ng:")
    ap("        let base = g * 32")
    ap("        let mut am = 0.0")
    ap("        for j in range(32):")
    ap("            let v = abs(x[base + j])")
    ap("            am = max(am, v)")
    ap("        let den = max(am, 0.000000000000000000000000000001)")
    ap("        let r = rcp(den)")
    ap("        let e = fma(0.0 - den, r, 1.0)")
    ap("        let r2 = fma(r, e, r)")
    ap("        let e2 = fma(0.0 - den, r2, 1.0)")
    ap("        let r3 = fma(r2, e2, r2)")
    ap("        let inv = 127.0 * r3")
    ap("        let q1 = rcp(127.0)")
    ap("        let qe = fma(0.0 - 127.0, q1, 1.0)")
    ap("        let q2 = fma(q1, qe, q1)")
    ap("        xs[g] = den * q2")
    ap("        let mut sum = 0")
    ap("        for k in range(8):")
    ap("            let mut wv = 0")
    ap("            for b in range(4):")
    ap("                let t = x[base + k * 4 + b] * inv")
    ap("                let mut qv = 0")
    ap("                if t >= 0.0:")
    ap("                    qv = to_i32(trunc(t + 0.5))")
    ap("                else:")
    ap("                    qv = to_i32(trunc(t - 0.5))")
    ap("                sum = sum + qv")
    ap("                wv = wv | ((qv & 255) << (8 * b))")
    ap("            xq[g * 8 + k] = wv")
    ap("        xb[g] = sum")
    return "quant_q8", w("quant_q8.Ghisprog", A)


# ---------------- Q4_K GEMV with Q8 activations and dot4 (v_dot4_i32_i8) ----------------
def gen_q4k_gemv_q8(lpr, K):
    R = 64 // lpr
    NBLK = K // 256
    BB = NBLK // lpr
    NG = K // 32          # number of 32-element groups
    XQW = K // 4          # number of u32 words of packed int8
    name = f"q4k_q8_gemv_l{lpr}_k{K}"
    A = []
    ap = A.append
    ap(f"# GHiSDTMP LLM: Q4_K GEMV (int8 dot4), {lpr} lanes/row, K={K}, R={R}, lpr-blocking={BB}.")
    ap("#[workgroup(64, 1, 1)]")
    ap(f"fn {name}(w: ptr<u32>, xq: ptr<u32>, xs: ptr<f32>, xb: ptr<u32>, y: ptr<f32>, resid: ptr<f32>, n_rows: u32, wbase: u32, add_res: u32):")
    ap(f"    shared xqsh: [u32; {XQW}]")
    ap(f"    shared xssh: [f32; {NG}]")
    ap(f"    shared xbsh: [u32; {NG}]")
    ap("    shared red: [f32; 64]")
    ap("    let tid = lid.x")
    ap(f"    let q = tid >> {(R-1).bit_length()}")
    ap(f"    let r = tid & {R-1}")
    ap(f"    let row = wid.x * {R} + r")
    ap(f"    for i in range({XQW // 64}):")
    ap("        xqsh[i * 64 + tid] = xq[i * 64 + tid]")
    ap(f"    for i in range({max(1, NG // 64)}):")
    ap(f"        if i * 64 + tid < {NG}:")
    ap("            xssh[i * 64 + tid] = xs[i * 64 + tid]")
    ap("            xbsh[i * 64 + tid] = xb[i * 64 + tid]")
    ap("    barrier()")
    ap(f"    let gbase = wbase + wid.x * {NBLK * 36 * R}")
    ap("    let mut yacc = 0.0")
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
        # load phase: 4 x ld4 of the activation words + 8 weight words (issued back to back)
        ap(f"        let (xl0_{i}, xl1_{i}, xl2_{i}, xl3_{i}) = ld4(xqsh, bown * 64 + {i * 16})")
        ap(f"        let (xl4_{i}, xl5_{i}, xl6_{i}, xl7_{i}) = ld4(xqsh, bown * 64 + {i * 16 + 4})")
        ap(f"        let (xh0_{i}, xh1_{i}, xh2_{i}, xh3_{i}) = ld4(xqsh, bown * 64 + {i * 16 + 8})")
        ap(f"        let (xh4_{i}, xh5_{i}, xh6_{i}, xh7_{i}) = ld4(xqsh, bown * 64 + {i * 16 + 12})")
        for j in range(8):
            wd = 4 + i * 8 + j
            ap(f"        let qv{j}_{i} = w[bbase + {wd * 64}]")
        ap(f"        let mut a0_{i} = 0")
        ap(f"        let mut a1_{i} = 0")
        for j in range(8):
            ap(f"        a0_{i} = dot4(qv{j}_{i} & 252645135, xl{j}_{i}, a0_{i})")
            ap(f"        a1_{i} = dot4((qv{j}_{i} >> 4) & 252645135, xh{j}_{i}, a1_{i})")
        ap(f"        let f0_{i} = to_f32_i32(a0_{i})")
        ap(f"        let f1_{i} = to_f32_i32(a1_{i})")
        ap(f"        let xsc0_{i} = xssh[bown * 8 + {u0}]")
        ap(f"        let xsc1_{i} = xssh[bown * 8 + {u1}]")
        ap(f"        let bsum0_{i} = to_f32_i32(xbsh[bown * 8 + {u0}])")
        ap(f"        let bsum1_{i} = to_f32_i32(xbsh[bown * 8 + {u1}])")
        ap(f"        let ds0_{i} = dd * to_f32({d6a}) * xsc0_{i}")
        ap(f"        let ds1_{i} = dd * to_f32({d6b}) * xsc1_{i}")
        ap(f"        let dm0_{i} = dmn * to_f32({m6a}) * xsc0_{i}")
        ap(f"        let dm1_{i} = dmn * to_f32({m6b}) * xsc1_{i}")
        ap(f"        yacc = fma(ds0_{i}, f0_{i}, yacc)")
        ap(f"        yacc = fma(0.0 - dm0_{i}, bsum0_{i}, yacc)")
        ap(f"        yacc = fma(ds1_{i}, f1_{i}, yacc)")
        ap(f"        yacc = fma(0.0 - dm1_{i}, bsum1_{i}, yacc)")
    ap("    red[tid] = yacc")
    ap("    barrier()")
    ap(f"    if tid < {R}:")
    ap("        let mut s = 0.0")
    ap(f"        for qq in range({lpr}):")
    ap(f"            s += red[qq * {R} + tid]")
    ap("        if row < n_rows:")
    ap("            if add_res != 0:")
    ap("                s += resid[row]")
    ap("            y[row] = s")
    return name, w(name + ".Ghisprog", A)


# ---------------- Q6_K GEMV with int8 activations and dot4 (v_dot4_i32_i8) ----------------
# Packed block = 69 u32 words: 0 d(f16), 1..4 scales, 5..68 int8 weights (q-32).
# Layout: base(g) + bb*69*64 + w*64 + q*r + ri  (coalesced reads across the wave).
def gen_q6k_i8_gemv(lpr, K):
    R = 64 // lpr
    NBLK = K // 256
    BB = NBLK // lpr
    NG = K // 32
    XQW = K // 4
    WORDS = 69
    name = f"q6k_i8_gemv_l{lpr}_k{K}"
    A = []
    ap = A.append
    ap(f"# GHiSDTMP LLM: Q6_K GEMV (int8 dot4), {lpr} lanes/row, K={K}, R={R}, BB={BB}.")
    ap("#[workgroup(64, 1, 1)]")
    ap(f"fn {name}(w: ptr<u32>, xq: ptr<u32>, xs: ptr<f32>, xb: ptr<u32>, y: ptr<f32>, resid: ptr<f32>, n_rows: u32, wbase: u32, add_res: u32):")
    ap(f"    shared xqsh: [u32; {XQW}]")
    ap(f"    shared xssh: [f32; {NG}]")
    ap(f"    shared xbsh: [u32; {NG}]")
    ap("    shared red: [f32; 64]")
    ap("    let tid = lid.x")
    ap(f"    let q = tid >> {(R-1).bit_length()}")
    ap(f"    let r = tid & {R-1}")
    ap(f"    let row = wid.x * {R} + r")
    ap(f"    for i in range({XQW // 64}):")
    ap("        xqsh[i * 64 + tid] = xq[i * 64 + tid]")
    ap(f"    for i in range({NG // 64}):")
    ap("        if i * 64 + tid < " + str(NG) + ":")
    ap("            xssh[i * 64 + tid] = xs[i * 64 + tid]")
    ap("            xbsh[i * 64 + tid] = xb[i * 64 + tid]")
    ap("    barrier()")
    ap(f"    let gbase = wbase + wid.x * {BB * WORDS * 64}")
    ap("    let mut yacc = 0.0")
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
        ap(f"        let mut t0_{u} = 0")
        ap(f"        let mut t1_{u} = 0")
        for k in range(8):
            wd = 5 + u * 8 + k
            ap(f"        let wv_{u}_{k} = w[bbase + {wd * 64}]")
        ap(f"        let (xq0_{u}, xq1_{u}, xq2_{u}, xq3_{u}) = ld4(xqsh, bown * 64 + {u * 8})")
        ap(f"        let (xq4_{u}, xq5_{u}, xq6_{u}, xq7_{u}) = ld4(xqsh, bown * 64 + {u * 8 + 4})")
        for k in range(8):
            tgt = f"t0_{u}" if k < 4 else f"t1_{u}"
            ap(f"        {tgt} = dot4(wv_{u}_{k}, xq{k}_{u}, {tgt})")
        ap(f"        let xg_{u} = xssh[bown * 8 + {u}]")
        ap(f"        yacc = fma(dd * sf0_{u} * xg_{u}, to_f32_i32(t0_{u}), yacc)")
        ap(f"        yacc = fma(dd * sf1_{u} * xg_{u}, to_f32_i32(t1_{u}), yacc)")
    ap("    red[tid] = yacc")
    ap("    barrier()")
    ap(f"    if tid < {R}:")
    ap("        let mut sr = 0.0")
    ap(f"        for qq in range({lpr}):")
    ap(f"            sr += red[qq * {R} + tid]")
    ap("        if row < n_rows:")
    ap("            if add_res != 0:")
    ap("                sr += resid[row]")
    ap("            y[row] = sr")
    return name, w(name + ".Ghisprog", A)


def main():
    made = []
    made.append(gen_quant_q8()[0])
    for lpr, K in [(4, 4096), (8, 4096), (4, 12288)]:
        made.append(gen_q4k_gemv(lpr, K)[0])
        made.append(gen_q4k_gemv_q8(lpr, K)[0])
    for lpr, K in [(4, 4096), (4, 12288)]:
        made.append(gen_q6k_i8_gemv(lpr, K)[0])
    made.append(gen_f16_gemv(8, 4096)[0])
    made.append(gen_embed_q4k(4096)[0])
    made.append(gen_rmsnorm()[0])
    made.append(gen_rope()[0])
    made.append(gen_rope_qkv()[0])
    made.append(gen_kv_store()[0])
    made.append(gen_attn(4096)[0])
    made.append(gen_silu_mul()[0])
    print('generated:', ' '.join(made))


if __name__ == '__main__':
    main()
