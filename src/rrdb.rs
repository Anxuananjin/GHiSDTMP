// GHiSDTMP implementation of the RealESRGAN RRDBNet (the only inference backend).
//
//   conv_first → 6 × RRDB (3 × RDB, each RDB = 5 convs + ×0.2 residual,
//   RRDB = rdb3 result ×0.2 + input) → conv_body → + x0 shortcut →
//   2 × (2× nearest upsample + conv_upN w/ LeakyReLU) → conv_hr → conv_last.
//
// Every layer is a `.Ghisprog` kernel compiled by the in-tree Rust compiler into
// AMDGPU ISA and executed through HIP on the highest-priority stream.

use std::collections::HashMap;
use std::path::Path;

use crate::compile::build_cached;
use crate::host::{find_root, find_tools};
use crate::pth::Checkpoint;
use crate::runtime::{gpu, Arg, Gpu, GpuBuffer, GpuProgram};

pub struct GhisNet {
    gpu: &'static Gpu,
    /// conv3x3 variants by number of input buffers minus one (1..=5 buffers).
    conv_kernels: [GpuProgram; 5],
    /// fp16 (v_dot2_f32_f16) variants of the same kernels.
    conv_kernels_h: [GpuProgram; 5],
    up_kernel: GpuProgram,
    add_kernel: GpuProgram,
    weights: HashMap<String, GpuBuffer>,
    /// weights pre-packed as f16x2 words: wpack[(pair*9+e)*cout + co].
    weights_h: HashMap<String, GpuBuffer>,
    bias: HashMap<String, GpuBuffer>,
    dummy: GpuBuffer,
    /// Use the fp16 dot2 kernels (on by default; GHIS_FP16=0 forces fp32).
    use_h: bool,
}

/// f32 -> f16 bits, round to nearest even (matches v_cvt_f16_f32).
fn f16_rtz(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let mant = b & 0x7fffff;
    if exp == 0xff {
        return sign | if mant != 0 { 0x0200 } else { 0x7c00 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -14 {
            return sign;
        }
        let m = mant | 0x800000;
        let shift = 14 - e; // >= 14
        let sub = m >> shift;
        let rem = m & ((1 << shift) - 1);
        let half = 1 << (shift - 1);
        let round_up = rem > half || (rem == half && (sub & 1) == 1);
        return sign | ((sub + if round_up { 1 } else { 0 }) as u16);
    }
    let m = mant >> 13;
    let rem = mant & 0x1fff;
    let round_up = rem > 0x1000 || (rem == 0x1000 && (m & 1) == 1);
    let mut out_m = m + if round_up { 1 } else { 0 };
    let mut out_e = e as u16;
    if out_m == 0x400 {
        out_m = 0;
        out_e += 1;
        if out_e >= 0x1f {
            return sign | 0x7c00;
        }
    }
    sign | (out_e << 10) | (out_m as u16)
}

fn load_kernel(
    gpu: &'static Gpu,
    root: &Path,
    tools: &Path,
    cache: &Path,
    work: &Path,
    file: &str,
) -> Result<GpuProgram, String> {
    let src = std::fs::read_to_string(root.join("kernels").join(file))
        .map_err(|e| format!("读取 GHiSDTMP 内核 {file} 失败: {e}"))?;
    let (path, infos) = build_cached(&src, tools, work, cache)?;
    let bytes = std::fs::read(&path).map_err(|e| format!("读取 {} 失败: {e}", path.display()))?;
    gpu.load_program(&bytes, infos)
}

impl GhisNet {
    pub fn new(ckpt: &Checkpoint) -> Result<GhisNet, String> {
        let root = find_root();
        let tools = find_tools(&root).ok_or_else(|| {
            format!(
                "未找到 GHiSDTMP 后端工具（应位于 {}）",
                root.join("tools").join("ghis").display()
            )
        })?;
        let gpu = gpu(&root)?;
        let cache = root.join("data").join("ghis_cache");
        let work = root.join("tmp").join("ghis");
        let conv_kernels = [
            load_kernel(gpu, &root, &tools, &cache, &work, "conv3x3_1.Ghisprog")?,
            load_kernel(gpu, &root, &tools, &cache, &work, "conv3x3_2.Ghisprog")?,
            load_kernel(gpu, &root, &tools, &cache, &work, "conv3x3_3.Ghisprog")?,
            load_kernel(gpu, &root, &tools, &cache, &work, "conv3x3_4.Ghisprog")?,
            load_kernel(gpu, &root, &tools, &cache, &work, "conv3x3.Ghisprog")?,
        ];
        let conv_kernels_h = [
            load_kernel(gpu, &root, &tools, &cache, &work, "conv3x3h_1.Ghisprog")?,
            load_kernel(gpu, &root, &tools, &cache, &work, "conv3x3h_2.Ghisprog")?,
            load_kernel(gpu, &root, &tools, &cache, &work, "conv3x3h_3.Ghisprog")?,
            load_kernel(gpu, &root, &tools, &cache, &work, "conv3x3h_4.Ghisprog")?,
            load_kernel(gpu, &root, &tools, &cache, &work, "conv3x3h.Ghisprog")?,
        ];
        let up_kernel = load_kernel(gpu, &root, &tools, &cache, &work, "upsample2x_planes.Ghisprog")?;
        let add_kernel = load_kernel(gpu, &root, &tools, &cache, &work, "scale_add.Ghisprog")?;

        let mut weights = HashMap::new();
        let mut weights_h = HashMap::new();
        let mut bias = HashMap::new();
        let use_h = std::env::var("GHIS_FP16").map(|v| v != "0").unwrap_or(true);
        for (name, vals) in &ckpt.weights {
            let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            let buf = Gpu::alloc(gpu, bytes.len().max(16))?;
            buf.upload(&bytes)?;
            if name.ends_with(".bias") {
                bias.insert(name.clone(), buf);
            } else {
                if use_h {
                    // [cout][cin][3][3] -> packed f16x2 words [(pair*9 + e)*cout + co]
                    let shape = ckpt.shapes.get(name);
                    if let Some((cout, cin)) = shape.and_then(|d| {
                        if d.len() == 4 && d[2] == 3 && d[3] == 3 {
                            Some((d[0], d[1]))
                        } else {
                            None
                        }
                    }) {
                        let npair = (cin + 1) / 2;
                        let mut packed = vec![0u32; npair * 9 * cout];
                        for co in 0..cout {
                            for p in 0..npair {
                                for e in 0..9 {
                                    let ca = p * 2;
                                    let cb = p * 2 + 1;
                                    let wa = vals[((co * cin + ca) * 3 + e / 3) * 3 + e % 3];
                                    let wb = if cb < cin {
                                        vals[((co * cin + cb) * 3 + e / 3) * 3 + e % 3]
                                    } else {
                                        0.0
                                    };
                                    let lo = f16_rtz(wa) as u32;
                                    let hi = f16_rtz(wb) as u32;
                                    packed[(p * 9 + e) * cout + co] = lo | (hi << 16);
                                }
                            }
                        }
                        let pb: Vec<u8> = packed.iter().flat_map(|v| v.to_le_bytes()).collect();
                        let hb = Gpu::alloc(gpu, pb.len().max(16))?;
                        hb.upload(&pb)?;
                        weights_h.insert(name.clone(), hb);
                    }
                }
                weights.insert(name.clone(), buf);
            }
        }
        let dummy = Gpu::alloc(gpu, 16)?;
        dummy.upload(&[0u8; 16])?;

        Ok(GhisNet {
            gpu,
            conv_kernels,
            conv_kernels_h,
            up_kernel,
            add_kernel,
            weights,
            weights_h,
            bias,
            dummy,
            use_h,
        })
    }

    fn conv(
        &self,
        ins: &[&GpuBuffer],
        h: u32,
        w: u32,
        cout: u32,
        cins: &[u32],
        name: &str,
        act: bool,
    ) -> Result<GpuBuffer, String> {
        let out = Gpu::alloc(self.gpu, cout as usize * h as usize * w as usize * 4)?;
        let nb = ins.len().clamp(1, 5);
        let kname_f = if nb == 5 {
            "conv3x3".to_string()
        } else {
            format!("conv3x3_{nb}")
        };
        let kname_h = if nb == 5 {
            "conv3x3h".to_string()
        } else {
            format!("conv3x3h_{nb}")
        };
        let wname = format!("{name}.weight");
        let hbuf = if self.use_h { self.weights_h.get(&wname) } else { None };
        let skip = std::env::var("GHIS_FP16_SKIP").unwrap_or_default();
        let skipped = !skip.is_empty() && skip.split(',').any(|t| !t.is_empty() && name.contains(t));
        let use_h = hbuf.is_some() && !skipped;
        let kname = if use_h { kname_h } else { kname_f };
        let k = if use_h {
            self.conv_kernels_h[nb - 1].kernel(&kname)?
        } else {
            self.conv_kernels[nb - 1].kernel(&kname)?
        };
        let wbuf = if use_h {
            hbuf
        } else {
            self.weights.get(&wname)
        }
        .ok_or_else(|| format!("缺少权重 {name}.weight"))?;
        let bbuf = self
            .bias
            .get(&format!("{name}.bias"))
            .ok_or_else(|| format!("缺少偏置 {name}.bias"))?;
        let mut cs = [0u32; 5];
        for (i, c) in cins.iter().enumerate().take(5) {
            cs[i] = *c;
        }
        let d = &self.dummy;
        let b0 = ins.get(0).copied().unwrap_or(d);
        let b1 = ins.get(1).copied().unwrap_or(d);
        let b2 = ins.get(2).copied().unwrap_or(d);
        let b3 = ins.get(3).copied().unwrap_or(d);
        let b4 = ins.get(4).copied().unwrap_or(d);
        let grid = ((w + 63) / 64, (h + 3) / 4, (cout + 31) / 32);
        self.gpu.launch(
            k,
            grid,
            &[
                Arg::Buffer(b0),
                Arg::Buffer(b1),
                Arg::Buffer(b2),
                Arg::Buffer(b3),
                Arg::Buffer(b4),
                Arg::Buffer(&out),
                Arg::Buffer(wbuf),
                Arg::Buffer(bbuf),
                Arg::U32(h),
                Arg::U32(w),
                Arg::U32(cout),
                Arg::U32(cs[0]),
                Arg::U32(cs[1]),
                Arg::U32(cs[2]),
                Arg::U32(cs[3]),
                Arg::U32(cs[4]),
                Arg::U32(if act { 1 } else { 0 }),
            ],
        )?;
        Ok(out)
    }

    fn scale_add(&self, a: &GpuBuffer, b: &GpuBuffer, n: u32, alpha: f32) -> Result<GpuBuffer, String> {
        let out = Gpu::alloc(self.gpu, n as usize * 4)?;
        let k = self.add_kernel.kernel("scale_add")?;
        let grid = ((n + 63) / 64, 1, 1);
        self.gpu.launch(
            k,
            grid,
            &[
                Arg::Buffer(a),
                Arg::Buffer(b),
                Arg::Buffer(&out),
                Arg::U32(n),
                Arg::F32(alpha),
            ],
        )?;
        Ok(out)
    }

    fn up2x(&self, src: &GpuBuffer, h: u32, w: u32, planes: u32) -> Result<GpuBuffer, String> {
        let oh = h * 2;
        let ow = w * 2;
        let out = Gpu::alloc(self.gpu, planes as usize * oh as usize * ow as usize * 4)?;
        let k = self.up_kernel.kernel("upsample2x_planes")?;
        let grid = ((ow + 63) / 64, oh, planes);
        self.gpu.launch(
            k,
            grid,
            &[
                Arg::Buffer(src),
                Arg::Buffer(&out),
                Arg::U32(w),
                Arg::U32(h),
                Arg::U32(ow),
                Arg::U32(oh),
            ],
        )?;
        Ok(out)
    }

    fn rdb(&self, x: &GpuBuffer, h: u32, w: u32, prefix: &str) -> Result<GpuBuffer, String> {
        let x1 = self.conv(&[x], h, w, 32, &[64], &format!("{prefix}.conv1"), true)?;
        let x2 = self.conv(&[x, &x1], h, w, 32, &[64, 32], &format!("{prefix}.conv2"), true)?;
        let x3 = self.conv(&[x, &x1, &x2], h, w, 32, &[64, 32, 32], &format!("{prefix}.conv3"), true)?;
        let x4 = self.conv(
            &[x, &x1, &x2, &x3],
            h,
            w,
            32,
            &[64, 32, 32, 32],
            &format!("{prefix}.conv4"),
            true,
        )?;
        let x5 = self.conv(
            &[x, &x1, &x2, &x3, &x4],
            h,
            w,
            64,
            &[64, 32, 32, 32, 32],
            &format!("{prefix}.conv5"),
            false,
        )?;
        self.scale_add(&x5, x, 64 * h * w, 0.2)
    }

    fn rrdb(&self, x: &GpuBuffer, h: u32, w: u32, prefix: &str) -> Result<GpuBuffer, String> {
        let t = self.rdb(x, h, w, &format!("{prefix}.rdb1"))?;
        let t = self.rdb(&t, h, w, &format!("{prefix}.rdb2"))?;
        let t = self.rdb(&t, h, w, &format!("{prefix}.rdb3"))?;
        self.scale_add(&t, x, 64 * h * w, 0.2)
    }

    /// Run the RRDB network on an RGB planar CHW tile (values 0..1), returning
    /// the 4x upscaled RGB planar CHW result.
    pub fn forward(&self, input: &[f32], h: u32, w: u32) -> Result<Vec<f32>, String> {
        let timing = std::env::var("GHIS_TIMING").is_ok();
        let t0 = std::time::Instant::now();
        let ibuf = Gpu::alloc(self.gpu, input.len() * 4)?;
        ibuf.upload_f32(input)?;

        let x0 = self.conv(&[&ibuf], h, w, 64, &[3], "conv_first", false)?;
        drop(ibuf);
        let t_first = t0.elapsed().as_secs_f64();
        let t_body = std::time::Instant::now();
        let mut cur = {
            let mut c = self.rrdb(&x0, h, w, "body.0")?;
            for i in 1..6 {
                c = self.rrdb(&c, h, w, &format!("body.{i}"))?;
            }
            self.conv(&[&c], h, w, 64, &[64], "conv_body", false)?
        };
        // ShortcutBlock: x + sub(x)
        cur = self.scale_add(&cur, &x0, 64 * h * w, 1.0)?;
        drop(x0);
        let t_blocks = t_body.elapsed().as_secs_f64();

        let mut hh = h;
        let mut ww = w;
        let t_up = std::time::Instant::now();
        for i in 1..=2 {
            let up = self.up2x(&cur, hh, ww, 64)?;
            hh *= 2;
            ww *= 2;
            cur = self.conv(&[&up], hh, ww, 64, &[64], &format!("conv_up{i}"), true)?;
        }
        let t_ups = t_up.elapsed().as_secs_f64();
        let t_hr = std::time::Instant::now();
        let hr = self.conv(&[&cur], hh, ww, 64, &[64], "conv_hr", true)?;
        let last = self.conv(&[&hr], hh, ww, 3, &[64], "conv_last", false)?;
        let mut out = vec![0f32; 3 * hh as usize * ww as usize];
        last.download_f32(&mut out)?;
        if timing {
            eprintln!(
                "[ghis] first={:.3}s blocks={:.3}s ups={:.3}s hr+last={:.3}s total={:.3}s",
                t_first,
                t_blocks,
                t_ups,
                t_hr.elapsed().as_secs_f64(),
                t0.elapsed().as_secs_f64()
            );
        }
        Ok(out)
    }
}
