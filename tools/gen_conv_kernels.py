# Offline generator for the GHiSDTMP 3x3 convolution kernels (not used at runtime).
#
# v5: 16 pixels x 4 output channels per thread (64 accumulators), workgroup 4x4x8,
#     ld4 (ds_read_b128) shared loads, row-level software pipelining (load row ky+1
#     before the FMAs of row ky, precise s_waitcnt keeps them in flight),
#     branchless / uniform-branch channel fill, zero-padded weight tile so the
#     channel count can be rounded up for pipelining.
#
#   fp32 : kernels/conv3x3*.Ghisprog   (fma)
#   fp16 : kernels/conv3x3h*.Ghisprog  (v_dot2_f32_f16 on packed f16x2 pairs,
#          fp32 accumulate; global weights are pre-packed u32[pack][9][cout])
#
# Layouts:
#   fp32 weights: weights[(co*cin + ci)*9 + e]
#   fp16 weights: wpack[(pair*9 + e)*cout + co], pair = ci/2
#   shared tile : word index = ch_plane * TILE_CH + row * S + col
#   shared wsh  : (ci_plane*9 + e)*32 + co_local
import io
import sys

PX = 16
S = 68                 # tile row stride (words); CW = 66 used columns
CW = 66
TROWS = 6
NPIX = CW * TROWS      # 396 tile pixels per channel plane
WG = 128


def row_addr():
    return "tb"


MODE = "full"


def gen(nbuf, kind, px=PX):
    L = []
    A = L.append
    tile_ch = TROWS * S
    is16 = kind == "f16"
    A(f"# GHiSDTMP v5 — 3x3 convolution ({kind}, {nbuf} input buffer(s)).")
    A(f"# Register-blocked: {px} pixels x 4 output channels = {px*4} accumulators per thread.")
    A("# Workgroup 4x4x8 = 128 threads; grid = (ceil(w/64), ceil(h/4), ceil(cout/32)).")
    A("# LDS: ld4 vectors, tile stride 68 (16B aligned), row-level software pipelining.")
    if is16:
        A("# fp16: weights wpack[(pair*9+e)*cout+co] (u32 f16x2), tile packed f16x2 channels;")
        A("#       dot2 accumulates in f32 (v_dot2_f32_f16, 2 MACs / instruction).")
    A("")
    A("#[workgroup(4, 4, 8)]")
    A("fn conv3x3(")
    A("    in0: ptr<f32>, in1: ptr<f32>, in2: ptr<f32>, in3: ptr<f32>, in4: ptr<f32>,")
    A("    out: ptr<f32>, weights: ptr<u32>, bias: ptr<f32>," if is16 else
      "    out: ptr<f32>, weights: ptr<f32>, bias: ptr<f32>,")
    A("    height: u32, width: u32, cout: u32,")
    A("    cin0: u32, cin1: u32, cin2: u32, cin3: u32, cin4: u32, act: u32,")
    A("):")
    if is16:
        A(f"    shared tile: [u32; {8 * tile_ch}]")
        A("    shared wsh: [u32; 2304]")
    else:
        A(f"    shared tile: [f32; {16 * tile_ch}]")
        A("    shared wsh: [f32; 4608]")
    A("")
    A("    let lx = lid.x")
    A("    let ly = lid.y")
    A("    let lz = lid.z")
    A(f"    let gx = wid.x * {4 * px}")
    A("    let gy = wid.y * 4")
    A("    let tid = lx + ly * 4 + lz * 16")
    A(f"    let ox = gx + lx * {px}")
    A("    let oy = gy + ly")
    A("    let co = wid.z * 32 + lz * 4")
    A("    let last = cout - 1")
    A("    let c0 = min(co, last)")
    A("    let c1 = min(co + 1, last)")
    A("    let c2 = min(co + 2, last)")
    A("    let c3 = min(co + 3, last)")
    A("    let plane = height * width")
    A("    let ncin = cin0 + cin1 + cin2 + cin3 + cin4")
    A("    let valid = (oy < height) and (ox < width)")
    A("    let b0 = bias[c0]")
    A("    let b1 = bias[c1]")
    A("    let b2 = bias[c2]")
    A("    let b3 = bias[c3]")
    for p in range(px):
        for j in range(4):
            A(f"    let mut acc{p}{j} = b{j}")
    A("")
    A("    for ch0 in range((cin0 + cin1 + cin2 + cin3 + cin4 + 15) >> 4):")
    A("        let ci_base = ch0 * 16")
    A("        let nci = min(16, ncin - ci_base)")
    if not is16:
        # round odd channel counts up (padded plane + zero weights)
        A("        let nci_p = (nci + 1) >> 1 << 1")
    else:
        A("        let npair = (nci + 1) >> 1")
    A("")
    # ---------------- input tile fill ----------------
    # Unroll the 4 pixel-slot passes and issue ALL 64 global loads before any
    # store, so the whole block pays one global-latency round trip instead of four.
    planes = 8 if is16 else 16
    for ps in range(4):
        A(f"        let pp{ps} = tid + {ps * 128}")
        A(f"        let rw{ps} = (pp{ps} * 993) >> 16")
        A(f"        let clm{ps} = pp{ps} - rw{ps} * {CW}")
        A(f"        let sxi{ps} = gx + clm{ps}")
        A(f"        let syi{ps} = gy + rw{ps}")
        A(f"        let tbi{ps} = rw{ps} * {S} + clm{ps}")
        A(f"        let ok{ps} = (pp{ps} < {NPIX}) and (sxi{ps} >= 1) and (sxi{ps} - 1 < width) and (syi{ps} >= 1) and (syi{ps} - 1 < height)")
        A(f"        let cxx{ps} = min(max(sxi{ps}, 1), width)")
        A(f"        let cyy{ps} = min(max(syi{ps}, 1), height)")
        A(f"        let off{ps} = (cyy{ps} - 1) * width + (cxx{ps} - 1)")
        for c in range(16):
            A(f"        let mut v{ps}_{c} = 0.0")
    for ps in range(4):
        A(f"        if ok{ps}:")
        if nbuf == 1:
            A("            let m = cin0 - 1")
            for c in range(16):
                A(f"            let i{ps}_{c} = min(ci_base + {c}, m)")
                A(f"            v{ps}_{c} = in0[i{ps}_{c} * plane + off{ps}]")
        else:
            for c in range(16):
                A(f"            let ci{ps}_{c} = ci_base + {c}")
            for c in range(16):
                A(f"            if ci{ps}_{c} < cin0:")
                A(f"                v{ps}_{c} = in0[ci{ps}_{c} * plane + off{ps}]")
                for bi in range(1, nbuf):
                    pre = " - ".join(f"cin{k}" for k in range(bi))
                    A(f"            elif ci{ps}_{c} - {pre} < cin{bi}:")
                    A(f"                v{ps}_{c} = in{bi}[(ci{ps}_{c} - {pre}) * plane + off{ps}]")
    for ps in range(4):
        A(f"        if pp{ps} < {NPIX}:")
        A(f"            if ok{ps}:")
        if is16:
            for pp in range(8):
                A(f"                tile[tbi{ps} + {pp * tile_ch}] = pack_f16(v{ps}_{pp*2}, v{ps}_{pp*2+1})")
        else:
            for c in range(16):
                A(f"                tile[tbi{ps} + {c * tile_ch}] = v{ps}_{c}")
        A("            else:")
        A("                for k in range(%d):" % planes)
        A(f"                    tile[tbi{ps} + k * {tile_ch}] = {'0' if is16 else '0.0'}")
    A("")
    # ---------------- weight tile fill ----------------
    if is16:
        A("        let pair0 = ci_base >> 1")
        A("        let npair_tot = (ncin + 1) >> 1")
        for it in range(18):
            A(f"        let mut q{it} = 0")
            A(f"        let L{it} = tid + {it * 128}")
            A(f"        let r{it} = L{it} >> 5")
            A(f"        let c{it} = L{it} & 31")
            A(f"        let rq{it} = (r{it} * 7282) >> 16")
            A(f"        let gp{it} = pair0 + rq{it}")
            A(f"        if gp{it} < npair_tot:")
            A(f"            q{it} = weights[((gp{it} * 9) + (r{it} - rq{it} * 9)) * cout + wid.z * 32 + c{it}]")
        for it in range(18):
            A(f"        wsh[L{it}] = q{it}")
    else:
        A("        let wcl = tid & 31")
        A("        let wg = tid >> 5")
        A("        let wco = min(wid.z * 32 + wcl, last)")
        A("        let wh = wco * ncin")
        for t in range(4):
            A(f"        let cl{t} = wg + {t * 4}")
            A(f"        let wci{t} = ci_base + cl{t}")
            for e in range(9):
                A(f"        let mut q{t}_{e} = 0.0")
        for t in range(4):
            A(f"        if wci{t} < ncin:")
            A(f"            let wb{t} = (wh + wci{t}) * 9")
            for e in range(9):
                A(f"            q{t}_{e} = weights[wb{t} + {e}]")
        for t in range(4):
            A(f"        let wt{t} = cl{t} * 288 + wcl")
            for e in range(9):
                A(f"        wsh[wt{t} + {e * 32}] = q{t}_{e}")
    A("")
    A("        barrier()")
    # ---------------- compute ----------------
    acc = [(p, j) for p in range(px) for j in range(4)]
    wname = lambda ky, kx, j: f"w{ky}{kx}_{j}"
    sname = lambda ky, i: f"s{ky}_{i}"
    nld_tile = (px + 2 + 3) // 4

    def emit_load_row(ky):
        for g in range(nld_tile):
            base = g * 4
            names = ", ".join(sname(ky, base + k) for k in range(4))
            A(f"                let ({names}) = ld4(tile, tb + {ky * S + base})")
        for kx in range(3):
            off = ky * 3 + kx
            names = ", ".join(wname(ky, kx, j) for j in range(4))
            A(f"                let ({names}) = ld4(wsh, wb + {off * 32})")

    def emit_fma_row(ky):
        if MODE == "fill":
            return
        op = "dot2" if is16 else "fma"
        for kx in range(3):
            for p in range(px):
                s = sname(ky, p + kx)
                for j in range(4):
                    A(f"                acc{p}{j} = {op}({s}, {wname(ky, kx, j)}, acc{p}{j})")

    A("        if valid:")
    A("            let mut tb = ly * %d + lx * %d" % (S, px))
    A("            let mut wb = lz * 4")
    cnt = "npair" if is16 else "nci_p"
    A(f"            for ci in range({cnt}):")
    emit_load_row(0)
    emit_load_row(1)
    emit_fma_row(0)
    emit_load_row(2)
    emit_fma_row(1)
    emit_fma_row(2)
    A(f"                tb = tb + {tile_ch}")
    A("                wb = wb + 288")
    A("        barrier()")
    A("")
    # ---------------- epilogue ----------------
    A("    if valid:")
    A("        if act != 0:")
    for p in range(px):
        for j in range(4):
            A(f"            acc{p}{j} = max(acc{p}{j}, acc{p}{j} * 0.2)")
    for p in range(px):
        A(f"        if ox + {p} < width:")
        for j in range(4):
            A(f"            if co + {j} < cout:")
            A(f"                out[((co + {j}) * height + oy) * width + (ox + {p})] = acc{p}{j}")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    import os
    root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    px = int(sys.argv[2]) if len(sys.argv) > 2 else PX
    outdir = sys.argv[3] if len(sys.argv) > 3 else root + "/kernels"
    suffix = sys.argv[4] if len(sys.argv) > 4 else ""
    for nb in range(1, 6):
        base = "conv3x3" if nb == 5 else f"conv3x3_{nb}"
        text = gen(nb, "f32", px).replace("fn conv3x3(", f"fn {base}{suffix}(")
        path = outdir + "/" + base + suffix + ".Ghisprog"
        io.open(path, "w", encoding="utf-8", newline="").write(text)
        print("wrote", path, len(text.splitlines()), "lines")
    for nb in range(1, 6):
        base = "conv3x3h" if nb == 5 else f"conv3x3h_{nb}"
        text = gen(nb, "f16", px).replace("fn conv3x3(", f"fn {base}{suffix}(")
        path = outdir + "/" + base + suffix + ".Ghisprog"
        io.open(path, "w", encoding="utf-8", newline="").write(text)
        print("wrote", path, len(text.splitlines()), "lines")
