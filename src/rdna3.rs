//! L5（验证层）— RDNA3 / gfx1100 WMMA 离线验证。
//!
//! gfx1100 的 `v_wmma_f32_16x16x16_f16` 在本机（gfx1031）不可执行，本模块提供
//! 无硬件也能跑的参考验证，是 `tools/sim_wmma_gemm.py` 的 Rust 移植（同一套
//! staging 公式、ld8 fragment 布局、WMMA 语义与累加器 store 映射）：
//!
//! - [`WMMA_KERNELS`]：5 个候选 WMMA GEMM 内核的参数表（BM/BN/BK/threads/NT）；
//! - [`simulate`]：按 RDNA3 fragment 布局逐索引模拟内核的数学语义：
//!   全局 staging → 双缓冲 LDS → ld8 fragment（lane 0-15 与 16-31 各复制一份）
//!   → 16×16×16 WMMA（f16 输入、f32 累加）→ 累加器 store；
//! - [`check`]：确定性 f16 输入（均匀分布 [-2, 2)），对 f32 累加参考求
//!   最大绝对误差与相对误差。
//!
//! 本模块只依赖 `std`（纯数学，无 GPU、无编译器、无文件 I/O），属于叶子验证层。

/// 一个 WMMA GEMM 候选内核的参数（与 `tools/gen_gemm_wmma.py` / 内核名一致）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WmmaKernel {
    /// 内核名（`hgemm_wmma_<BM>x<BN>x<BK>`）。
    pub name: &'static str,
    /// 源文件，相对工作区根。
    pub file: &'static str,
    pub bm: usize,
    pub bn: usize,
    pub bk: usize,
    pub threads: usize,
    /// 每个 wave 沿 N 方向的 WMMA tile 数。
    pub nt: usize,
}

/// 5 个候选内核（与 `kernels/gemm/hgemm_wmma_*.Ghisprog` 一一对应）。
pub const WMMA_KERNELS: [WmmaKernel; 5] = [
    WmmaKernel {
        name: "hgemm_wmma_64x64x32",
        file: "kernels/gemm/hgemm_wmma_64x64x32.Ghisprog",
        bm: 64, bn: 64, bk: 32, threads: 128, nt: 2,
    },
    WmmaKernel {
        name: "hgemm_wmma_128x64x32",
        file: "kernels/gemm/hgemm_wmma_128x64x32.Ghisprog",
        bm: 128, bn: 64, bk: 32, threads: 256, nt: 2,
    },
    WmmaKernel {
        name: "hgemm_wmma_128x64x64",
        file: "kernels/gemm/hgemm_wmma_128x64x64.Ghisprog",
        bm: 128, bn: 64, bk: 64, threads: 256, nt: 2,
    },
    WmmaKernel {
        name: "hgemm_wmma_128x128x32",
        file: "kernels/gemm/hgemm_wmma_128x128x32.Ghisprog",
        bm: 128, bn: 128, bk: 32, threads: 256, nt: 4,
    },
    WmmaKernel {
        name: "hgemm_wmma_64x128x32",
        file: "kernels/gemm/hgemm_wmma_64x128x32.Ghisprog",
        bm: 64, bn: 128, bk: 32, threads: 256, nt: 2,
    },
];

/// IEEE binary16 位模式 → f32（含次正规数、Inf、NaN）。
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign << 31
        } else {
            // 次正规数：规格化
            let mut e: u32 = 127 - 15 + 1;
            let mut m = man;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            (sign << 31) | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        (sign << 31) | 0x7f80_0000 | (man << 13)
    } else {
        (sign << 31) | ((exp + 127 - 15) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

/// f32 → IEEE binary16 位模式（round-to-nearest-even，溢出 → Inf，下溢 → 0/次正规）。
pub fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let man = bits & 0x007f_ffff;
    if exp == 0xff {
        // Inf / NaN
        return sign | 0x7c00 | if man != 0 { 0x0200 } else { 0 };
    }
    if exp == 0 {
        // f32 次正规数在 f16 中下溢为 0
        return sign;
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x0080_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        let mut res = m >> shift;
        let rem = m & ((1u32 << shift) - 1);
        if rem > half || (rem == half && (res & 1) == 1) {
            res += 1;
        }
        return sign | res as u16;
    }
    let mut m = man >> 13;
    let rem = man & 0x1fff;
    let half = 0x1000;
    if rem > half || (rem == half && (m & 1) == 1) {
        m += 1;
        if m == 0x400 {
            if e + 1 >= 31 {
                return sign | 0x7c00;
            }
            return sign | (((e + 1) as u16) << 10);
        }
    }
    sign | ((e as u16) << 10) | m as u16
}

/// 按 RDNA3 fragment 布局逐索引模拟一个 WMMA GEMM 内核。
///
/// - `a`：`m * k` 个 f16 位模式，行主序 `A[row][kk]`；
/// - `b`：`k * n` 个 f16 位模式，行主序 `B[kk][col]`（与 `ghisgemm --f16in 1` 的打包一致）；
/// - 返回 `c`：`m * n` 个 f32，行主序，`C = A × B`（f16 输入、f32 累加）。
pub fn simulate(cfg: &WmmaKernel, a: &[u16], b: &[u16], m: usize, n: usize, k: usize) -> Vec<f32> {
    assert!(k % cfg.bk == 0, "k 必须是 BK 的整数倍");
    let (bm, bn, bk, threads, nt) = (cfg.bm, cfg.bn, cfg.bk, cfg.threads, cfg.nt);
    let waves = threads / 32;
    let wm = bm / 32;
    let wn = waves / wm;
    let mt = 2usize;
    let wk = bk / 2;
    let ksteps = bk / 16;
    let aw = bm * wk;
    let bw = bn * wk;
    let qchunks = wk / 4;
    let bchunks = bn / 4;
    let a_per = aw / 4 / threads;
    let b_per = bw / 4 / threads;
    let nb = (m + bm - 1) / bm;
    let mb = (n + bn - 1) / bn;
    let k2 = k / 2;
    let ntiles = k / bk;
    let qshift = qchunks.trailing_zeros() as usize;
    let bshift = bchunks.trailing_zeros() as usize;
    let wmshift = wm.trailing_zeros() as usize;

    // 与内核相同的 f16x2 打包：a[row,q] = (A[row,2q], A[row,2q+1]); b[p,col] = (B[2p,col], B[2p+1,col])
    let mut awords = vec![0u32; m * k2];
    for r in 0..m {
        for q in 0..k2 {
            awords[r * k2 + q] = (a[r * k + 2 * q] as u32) | ((a[r * k + 2 * q + 1] as u32) << 16);
        }
    }
    let mut bwords = vec![0u32; k2 * n];
    for p in 0..k2 {
        for c in 0..n {
            bwords[p * n + c] =
                (b[(2 * p) * n + c] as u32) | ((b[(2 * p + 1) * n + c] as u32) << 16);
        }
    }
    let f16_lo = |w: u32| f16_bits_to_f32((w & 0xffff) as u16) as f64;
    let f16_hi = |w: u32| f16_bits_to_f32((w >> 16) as u16) as f64;

    let mut c = vec![0f32; m * n];
    for by in 0..nb {
        for bx in 0..mb {
            let tile_m = by * bm;
            let tile_n = bx * bn;
            let mut lds_a = vec![0u32; 2 * aw];
            let mut lds_b = vec![0u32; 2 * bw];
            let mut d = vec![0f32; waves * mt * nt * 256];

            let stage = |buf: usize, kt: usize, lds_a: &mut [u32], lds_b: &mut [u32]| {
                for tid in 0..threads {
                    for i in 0..a_per {
                        let ca = tid + i * threads;
                        let row_a = ca >> qshift;
                        let qa = ca & (qchunks - 1);
                        for j in 0..4 {
                            let idx = kt * wk + qa * 4 + j;
                            let r = tile_m + row_a;
                            if r < m && idx < k2 {
                                lds_a[buf * aw + row_a * wk + qa * 4 + j] = awords[r * k2 + idx];
                            }
                        }
                    }
                    for i in 0..b_per {
                        let cb = tid + i * threads;
                        let pb = cb >> bshift;
                        let cqb = cb & (bchunks - 1);
                        for j in 0..4 {
                            let col = cqb * 4 + j;
                            let cc = tile_n + col;
                            if cc < n && kt * wk + pb < k2 {
                                lds_b[buf * bw + col * wk + pb] = bwords[(kt * wk + pb) * n + cc];
                            }
                        }
                    }
                }
            };

            stage(0, 0, &mut lds_a, &mut lds_b);
            for kt in 0..ntiles {
                let buf = kt & 1;
                for w in 0..waves {
                    let wm_i = w & (wm - 1);
                    let wn_i = w >> wmshift;
                    for kk in 0..ksteps {
                        // A fragment：lane L → 行 (L & 15)，8 个 f16x2 word = k 0..15
                        for mt_i in 0..mt {
                            let mut aval = [[0f64; 16]; 16];
                            for lr in 0..16 {
                                let arow = wm_i * 32 + mt_i * 16 + lr;
                                for q in 0..8 {
                                    let w16 = lds_a[buf * aw + arow * wk + kk * 8 + q];
                                    aval[lr][2 * q] = f16_lo(w16);
                                    aval[lr][2 * q + 1] = f16_hi(w16);
                                }
                            }
                            for nt_i in 0..nt {
                                // B fragment：lane L → 列 (L & 15)
                                let mut bval = [[0f64; 16]; 16];
                                for lr in 0..16 {
                                    let bcol = wn_i * 16 * nt + nt_i * 16 + lr;
                                    for q in 0..8 {
                                        let w16 = lds_b[buf * bw + bcol * wk + kk * 8 + q];
                                        bval[2 * q][lr] = f16_lo(w16);
                                        bval[2 * q + 1][lr] = f16_hi(w16);
                                    }
                                }
                                let base = ((w * mt + mt_i) * nt + nt_i) * 256;
                                for r in 0..16 {
                                    for cc in 0..16 {
                                        let mut s = 0f64;
                                        for t in 0..16 {
                                            s += aval[r][t] * bval[t][cc];
                                        }
                                        d[base + r * 16 + cc] += s as f32;
                                    }
                                }
                            }
                        }
                    }
                }
                if kt + 1 < ntiles {
                    stage(buf ^ 1, kt + 1, &mut lds_a, &mut lds_b);
                }
            }
            // 累加器 store：lane L, word g → 行 g*2 + (L/16), 列 L mod 16
            for w in 0..waves {
                let wm_i = w & (wm - 1);
                let wn_i = w >> wmshift;
                for mt_i in 0..mt {
                    for nt_i in 0..nt {
                        let base = ((w * mt + mt_i) * nt + nt_i) * 256;
                        for g in 0..8 {
                            for lane in 0..32 {
                                let lr = lane & 15;
                                let half = lane >> 4;
                                let row = g * 2 + half;
                                let gr = tile_m + wm_i * 32 + mt_i * 16 + row;
                                let gc = tile_n + wn_i * 16 * nt + nt_i * 16 + lr;
                                if gr < m && gc < n {
                                    c[gr * n + gc] = d[base + row * 16 + lr];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    let _ = wn;
    c
}

fn next_u64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545_f491_4f6c_dd1d)
}

/// 生成确定性 f16 输入并对 f32 累加参考求误差。
///
/// 返回 `(max_abs_diff, rel)`，`rel = max_abs_diff / max|ref|`。
pub fn check(cfg: &WmmaKernel, m: usize, n: usize, k: usize, seed: u64) -> (f64, f64) {
    let mut st = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut gen = || -> u16 {
        // 均匀分布 [-2, 2)，量化到 f16
        let u = (next_u64(&mut st) >> 11) as f64 / (1u64 << 53) as f64;
        f32_to_f16_bits((u * 4.0 - 2.0) as f32)
    };
    let a: Vec<u16> = (0..m * k).map(|_| gen()).collect();
    let b: Vec<u16> = (0..k * n).map(|_| gen()).collect();
    let af: Vec<f32> = a.iter().map(|&h| f16_bits_to_f32(h)).collect();
    let bf: Vec<f32> = b.iter().map(|&h| f16_bits_to_f32(h)).collect();
    let mut reference = vec![0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut s = 0f32;
            for t in 0..k {
                s += af[i * k + t] * bf[t * n + j];
            }
            reference[i * n + j] = s;
        }
    }
    let c = simulate(cfg, &a, &b, m, n, k);
    let mut max_abs = 0f64;
    let mut max_ref = 0f64;
    for i in 0..m * n {
        let d = (c[i] as f64 - reference[i] as f64).abs();
        if d > max_abs {
            max_abs = d;
        }
        let r = (reference[i] as f64).abs();
        if r > max_ref {
            max_ref = r;
        }
    }
    let rel = if max_ref > 0.0 { max_abs / max_ref } else { max_abs };
    (max_abs, rel)
}
