// ghisc — GHiSDTMP compiler / self-test driver.
use ghisdtmp::compile::{build_cached, compile_source};
use ghisdtmp::host::{find_root, find_tools};
use ghisdtmp::pth;
use ghisdtmp::rrdb;
use ghisdtmp::runtime::{gpu, Arg, Gpu, GpuBuffer, GpuProgram, Kernel};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

fn usage() -> i32 {
    eprintln!("用法:");
    eprintln!("  ghisc build <file.Ghisprog> [-o out.hsaco]   编译为 ROCm HSA 机器码");
    eprintln!("  ghisc info <file.Ghisprog>                   显示生成的 AMDGPU 汇编");
    eprintln!("  ghisc selftest                               在 GPU 上运行全部内核测试");
    eprintln!("  ghisc bench                                  测量 conv3x3 吞吐");
    eprintln!("  ghisc rrcheck                                对比 GHiSDTMP 与 CPU 参考的 RRDB 输出");
  eprintln!("  ghisc peak [fma_peak|dot_peak|pkfma_peak|dotloop]  硬件指令峰值 / 计算循环微基准");
    eprintln!("  ghisc wmma-selftest                          离线 RDNA3(gfx1100) WMMA 验证：fragment 模拟 + 编译检查 + 门控");
    eprintln!("  ghisc sched                                  调度 API 演示：权重分类 + 按权重发射 vector_add");
    2
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let code = match args.get(1).map(|s| s.as_str()) {
        Some("build") => cmd_build(&args[2..]),
        Some("info") => cmd_info(&args[2..]),
        Some("selftest") => cmd_selftest(),
        Some("bench") => cmd_bench(args.get(2).map(|s| s.as_str())),
        Some("rrcheck") => cmd_rrcheck(),
        Some("peak") => cmd_peak(args.get(2).map(|s| s.as_str())),
        Some("wmma-selftest") => cmd_wmma_selftest(),
        Some("sched") => cmd_sched(),
        _ => usage(),
    };
    std::process::exit(code);
}

fn find_tools_or_err(root: &Path) -> Result<PathBuf, String> {
    find_tools(root).ok_or_else(|| {
        format!(
            "未找到 GHiSDTMP 后端工具（应位于 {}）",
            root.join("tools").join("ghis").display()
        )
    })
}

fn cmd_build(args: &[String]) -> i32 {
    let src = match args.first() {
        Some(s) => s.clone(),
        None => return usage(),
    };
    let out = if args.len() >= 3 && args[1] == "-o" {
        PathBuf::from(&args[2])
    } else {
        PathBuf::from(&src).with_extension("hsaco")
    };
    let root = find_root();
    let tools = match find_tools_or_err(&root) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };
    let source = match std::fs::read_to_string(&src) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("读取 {src} 失败: {e}");
            return 1;
        }
    };
    let work = root.join("tmp").join("ghis");
    match compile_source(&source, &tools, &work) {
        Ok(c) => {
            if let Err(e) = std::fs::write(&out, &c.hsaco) {
                eprintln!("写入 {} 失败: {e}", out.display());
                return 1;
            }
            for k in &c.kernels {
                println!(
                    "kernel {}  workgroup={}x{}x{}  kernarg={}B  shared={}B",
                    k.name, k.workgroup.0, k.workgroup.1, k.workgroup.2, k.kernarg_size, k.group_bytes
                );
            }
            println!(
                "已生成 {}（{} 字节，{} 行 AMDGPU 汇编）",
                out.display(),
                c.hsaco.len(),
                c.assembly.lines().count()
            );
            0
        }
        Err(e) => {
            eprintln!("编译失败: {e}");
            1
        }
    }
}

fn cmd_info(args: &[String]) -> i32 {
    let src = match args.first() {
        Some(s) => s.clone(),
        None => return usage(),
    };
    let root = find_root();
    let tools = match find_tools_or_err(&root) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };
    let source = match std::fs::read_to_string(&src) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("读取 {src} 失败: {e}");
            return 1;
        }
    };
    match compile_source(&source, &tools, &root.join("tmp").join("ghis")) {
        Ok(c) => {
            for k in &c.kernels {
                println!(
                    "; kernel {}  workgroup={}x{}x{}  kernarg={}  shared={}",
                    k.name, k.workgroup.0, k.workgroup.1, k.workgroup.2, k.kernarg_size, k.group_bytes
                );
            }
            // Resource summary parsed from the kernel descriptor (informational).
            let mut vgpr = 0u32;
            let mut sgpr = 0u32;
            for line in c.assembly.lines() {
                let t = line.trim();
                if let Some(v) = t.strip_prefix(".amdhsa_next_free_vgpr ") {
                    if let Ok(n) = v.trim().parse::<u32>() { vgpr = vgpr.max(n); }
                }
                if let Some(v) = t.strip_prefix(".amdhsa_next_free_sgpr ") {
                    if let Ok(n) = v.trim().parse::<u32>() { sgpr = sgpr.max(n); }
                }
            }
            let shared = c.kernels.iter().map(|k| k.group_bytes).max().unwrap_or(0);
            // gfx1100 occupancy estimate: 512 VGPR per SIMD, 16 waves/SIMD max; LDS 128 KB per WGP.
            let waves_vgpr = if vgpr > 0 { (512 / vgpr).min(16) } else { 16 };
            let (wx, wy, wz) = c.kernels.first().map(|k| k.workgroup).unwrap_or((1, 1, 1));
            let wg = (wx * wy * wz).max(32);
            let waves = wg / 32;
            let wgs_lds = if shared > 0 { (131072 / shared).max(0) } else { 64 };
            let waves_lds = (wgs_lds * waves) / 4;
            let occ = waves_vgpr.min(waves_lds).min(16);
            println!(
                "; resources: vgpr={vgpr} sgpr={sgpr} shared={shared}B (LDS/workgroup) waves/wg={waves} gfx1100_est: waves/SIMD={occ} (vgpr-limit={waves_vgpr}, lds-limit={waves_lds}, of 16)"
            );
            print!("{}", c.assembly);
            0
        }
        Err(e) => {
            eprintln!("编译失败: {e}");
            1
        }
    }
}

fn load_prog(
    gpu: &'static Gpu,
    root: &Path,
    tools: &Path,
    work: &Path,
    cache: &Path,
    file: &str,
) -> Result<GpuProgram, String> {
    let src = std::fs::read_to_string(root.join("kernels").join(file))
        .map_err(|e| format!("读取 {file} 失败: {e}"))?;
    let (path, infos) = build_cached(&src, tools, work, cache)?;
    let bytes = std::fs::read(&path).map_err(|e| format!("读取 {} 失败: {e}", path.display()))?;
    gpu.load_program(&bytes, infos)
}

fn load_prog_any(
    gpu: &'static Gpu,
    root: &Path,
    tools: &Path,
    work: &Path,
    cache: &Path,
    file: &str,
) -> Result<GpuProgram, String> {
    let path = Path::new(file);
    let src_path = if path.is_absolute() || path.exists() {
        path.to_path_buf()
    } else {
        root.join("kernels").join(file)
    };
    let src = std::fs::read_to_string(&src_path)
        .map_err(|e| format!("读取 {} 失败: {e}", src_path.display()))?;
    let (path, infos) = build_cached(&src, tools, work, cache)?;
    let bytes = std::fs::read(&path).map_err(|e| format!("读取 {} 失败: {e}", path.display()))?;
    gpu.load_program(&bytes, infos)
}

fn report(name: &str, max_diff: f32, tol: f32, ms: f64, ok: bool) -> bool {
    println!(
        "  {} {:<28} max_diff={:.6} tol={:.6} {} ms",
        if ok { "[PASS]" } else { "[FAIL]" },
        name,
        max_diff,
        tol,
        ms
    );
    ok
}

/// CPU reference implementation of the RRDBNet (same math as ghis_rrdb.rs),
/// used only by `ghisc rrcheck` to verify the GPU output numerically.
struct CpuRef<'a> {
    w: &'a HashMap<String, Vec<f32>>,
    b: &'a HashMap<String, Vec<f32>>,
}

impl<'a> CpuRef<'a> {
    fn conv(
        &self,
        ins: &[&[f32]],
        cin: &[usize],
        h: usize,
        w: usize,
        cout: usize,
        name: &str,
        act: bool,
    ) -> Vec<f32> {
        let wkey = name.to_string();
        let bkey = name.to_string();
        let ww = match self.w.get(&wkey) {
            Some(v) => v,
            None => panic!("missing weight key {wkey}"),
        };
        let bb = match self.b.get(&bkey) {
            Some(v) => v,
            None => panic!("missing bias key {bkey}"),
        };
        let hw = h * w;
        let total_cin: usize = cin.iter().sum();
        // map flat input channel -> (plane slice, local channel)
        let mut planes: Vec<(&[f32], usize)> = Vec::with_capacity(total_cin);
        for (i, &n) in cin.iter().enumerate() {
            for lc in 0..n {
                planes.push((ins[i], lc));
            }
        }
        // Bit-exact reference: same accumulation order as the GPU kernel
        // (bias, then ci -> ky -> kx) and the same single-rounding FMA
        // (v_fma_f32 == f32::mul_add). Per (ci, ky, kx) the weight is a scalar,
        // so the row loop below stays vectorizable while matching the kernel's
        // rounding exactly.
        let mut out = vec![0f32; cout * hw];
        for co in 0..cout {
            let boff = co * hw;
            for i in 0..hw {
                out[boff + i] = bb[co];
            }
            let base_w = co * total_cin * 9;
            for ci in 0..total_cin {
                let (plane, lc) = planes[ci];
                let wb = base_w + ci * 9;
                let chan = &plane[lc * hw..(lc + 1) * hw];
                for ky in 0..3usize {
                    for kx in 0..3usize {
                        let wt = ww[wb + ky * 3 + kx];
                        for y in 0..h {
                            let iy = y as i32 + ky as i32 - 1;
                            if iy < 0 || iy >= h as i32 {
                                continue;
                            }
                            let row_src = &chan[iy as usize * w..];
                            let row_dst = &mut out[boff + y * w..boff + (y + 1) * w];
                            for x in 0..w {
                                let ix = x as i32 + kx as i32 - 1;
                                if ix < 0 || ix >= w as i32 {
                                    continue;
                                }
                                row_dst[x] = row_src[ix as usize].mul_add(wt, row_dst[x]);
                            }
                        }
                    }
                }
            }
            if act {
                for i in 0..hw {
                    let v = out[boff + i];
                    if v < 0.0 {
                        out[boff + i] = v * 0.2;
                    }
                }
            }
        }
        out
    }

    fn scale_add(&self, a: &[f32], b: &[f32], alpha: f32) -> Vec<f32> {
        // matches kernels/scale_add.Ghisprog: fma(a[i], alpha, b[i])
        a.iter().zip(b.iter()).map(|(x, y)| x.mul_add(alpha, *y)).collect()
    }

    fn rdb(&self, x: &[f32], h: usize, w: usize, prefix: &str) -> Vec<f32> {
        let x1 = self.conv(&[x], &[64], h, w, 32, &format!("{prefix}.conv1"), true);
        let x2 = self.conv(
            &[x, &x1],
            &[64, 32],
            h,
            w,
            32,
            &format!("{prefix}.conv2"),
            true,
        );
        let x3 = self.conv(
            &[x, &x1, &x2],
            &[64, 32, 32],
            h,
            w,
            32,
            &format!("{prefix}.conv3"),
            true,
        );
        let x4 = self.conv(
            &[x, &x1, &x2, &x3],
            &[64, 32, 32, 32],
            h,
            w,
            32,
            &format!("{prefix}.conv4"),
            true,
        );
        let x5 = self.conv(
            &[x, &x1, &x2, &x3, &x4],
            &[64, 32, 32, 32, 32],
            h,
            w,
            64,
            &format!("{prefix}.conv5"),
            false,
        );
        self.scale_add(&x5, x, 0.2)
    }

    fn rrdb(&self, x: &[f32], h: usize, w: usize, prefix: &str) -> Vec<f32> {
        let t = self.rdb(x, h, w, &format!("{prefix}.rdb1"));
        let t = self.rdb(&t, h, w, &format!("{prefix}.rdb2"));
        let t = self.rdb(&t, h, w, &format!("{prefix}.rdb3"));
        self.scale_add(&t, x, 0.2)
    }

    fn up2x(&self, x: &[f32], h: usize, w: usize, c: usize) -> Vec<f32> {
        let (h2, w2) = (h * 2, w * 2);
        let mut out = vec![0f32; c * h2 * w2];
        for ch in 0..c {
            for y in 0..h2 {
                for xx in 0..w2 {
                    out[(ch * h2 + y) * w2 + xx] = x[(ch * h + y / 2) * w + xx / 2];
                }
            }
        }
        out
    }

    fn forward(&self, input: &[f32], h: usize, w: usize) -> Vec<f32> {
        let x0 = self.conv(&[input], &[3], h, w, 64, "conv_first", false);
        let mut cur = x0.clone();
        for i in 0..6 {
            cur = self.rrdb(&cur, h, w, &format!("body.{i}"));
        }
        let body = self.conv(&[&cur], &[64], h, w, 64, "conv_body", false);
        let mut cur = self.scale_add(&body, &x0, 1.0);
        let mut hh = h;
        let mut ww = w;
        for i in 1..=2 {
            let up = self.up2x(&cur, hh, ww, 64);
            hh *= 2;
            ww *= 2;
            cur = self.conv(&[&up], &[64], hh, ww, 64, &format!("conv_up{i}"), true);
        }
        let hr = self.conv(&[&cur], &[64], hh, ww, 64, "conv_hr", true);
        self.conv(&[&hr], &[64], hh, ww, 3, "conv_last", false)
    }
}

fn cmd_rrcheck() -> i32 {
    let root = find_root();
    let ckpt_path = root.join("models").join("esrgan_x4_anime.pth");
    let ckpt = match pth::Checkpoint::load_pth(&ckpt_path) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("读取权重失败: {e}");
            return 1;
        }
    };
    println!("权重: {} 个张量", ckpt.weights.len());
    let mut wmap: HashMap<String, Vec<f32>> = HashMap::new();
    let mut bmap: HashMap<String, Vec<f32>> = HashMap::new();
    for (name, vals) in &ckpt.weights {
        if let Some(stem) = name.strip_suffix(".bias") {
            bmap.insert(stem.to_string(), vals.clone());
        } else if let Some(stem) = name.strip_suffix(".weight") {
            wmap.insert(stem.to_string(), vals.clone());
        }
    }
    let cpu = CpuRef { w: &wmap, b: &bmap };
    let ghis = match rrdb::GhisNet::new(&ckpt) {
        Ok(n) => n,
        Err(e) => {
            eprintln!("GHiSDTMP 后端初始化失败: {e}");
            return 1;
        }
    };
    for &(h, w) in &[(12u32, 12u32), (16u32, 20u32)] {
        let n = 3 * h as usize * w as usize;
        let input: Vec<f32> = (0..n)
            .map(|i| (((i * 37 + 11) % 251) as f32 / 251.0) - 0.5)
            .collect();
        let t0 = Instant::now();
        let a = cpu.forward(&input, h as usize, w as usize);
        let t1 = Instant::now();
        let b = match ghis.forward(&input, h, w) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("GHiSDTMP forward 失败: {e}");
                return 1;
            }
        };
        let t2 = Instant::now();
        if a.len() != b.len() {
            println!("[FAIL] {w}x{h}: 输出长度不同 {} vs {}", a.len(), b.len());
            return 1;
        }
        // fp16 (v_dot2_f32_f16) rounds inputs/weights to 11-bit mantissa; over the
        // 90-layer RRDB the error accumulates to ~6e-3 (≈1.5/255 gray level), so the
        // fp16 path is checked against a 1e-2 bound while fp32 keeps the 1e-3 one.
        let fp16_on = std::env::var("GHIS_FP16").map(|v| v != "0").unwrap_or(true);
        let tol = if fp16_on { 1e-2 } else { 0.0 };
        let mut maxd = 0f32;
        let mut bad = 0usize;
        for i in 0..a.len() {
            let d = (a[i] - b[i]).abs();
            if d > maxd {
                maxd = d;
            }
            if d > tol {
                bad += 1;
            }
        }
        let ok = maxd <= tol;
        println!(
            "{} {w}x{h} -> {}x{}: max_diff={:.6} tol={:.4} ({}超差 {bad}/{}), CPU {:.0} ms, GHiSDTMP {:.0} ms",
            if ok { "[PASS]" } else { "[FAIL]" },
            w * 4,
            h * 4,
            maxd,
            tol,
            if fp16_on { "fp16 " } else { "" },
            a.len(),
            (t1 - t0).as_secs_f64() * 1000.0,
            (t2 - t1).as_secs_f64() * 1000.0
        );
        if !ok {
            return 1;
        }
    }
    0
}

fn cmd_bench(which: Option<&str>) -> i32 {
    let root = find_root();
    let tools = match find_tools_or_err(&root) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };
    let gpu = match gpu(&root) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("初始化 GHiSDTMP 运行时失败: {e}");
            return 1;
        }
    };
    let work = root.join("tmp").join("ghis");
    let cache = root.join("data").join("ghis_cache");
    let file = which.unwrap_or("conv3x3_1.Ghisprog");
    let kname = Path::new(file)
        .file_stem()
        .and_then(|x| x.to_str())
        .unwrap_or("conv3x3");
    let prog = match load_prog_any(gpu, &root, &tools, &work, &cache, file) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("加载 {file} 失败: {e}");
            return 1;
        }
    };
    let k = match prog.kernel(kname) {
        Ok(k) => k,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };
    // (h, w, cin, cout) — representative RRDB layer shapes at 512×341 input.
    let shapes = [
        (512u32, 512u32, 64usize, 64usize),  // baseline
        (341, 512, 64, 32),                  // RDB conv1
        (341, 512, 96, 32),                  // RDB conv2
        (341, 512, 128, 32),                 // RDB conv3
        (341, 512, 160, 32),                 // RDB conv4
        (341, 512, 192, 64),                 // RDB conv5
        (682, 1024, 64, 64),                 // conv_up1
        (1364, 2048, 64, 64),                // conv_up2 / conv_hr
        (1364, 2048, 64, 3),                 // conv_last
    ];
    let mut total_flops = 0f64;
    let mut total_ms = 0f64;
    for (h, w, cin, cout) in shapes {
        let hw = (h * w) as usize;
        let inp = vec![0.01f32; cin * hw];
        let zero = vec![0f32; 4];
        let bi = Gpu::alloc(gpu, cin * hw * 4).unwrap();
        bi.upload_f32(&inp).unwrap();
        let b1 = Gpu::alloc(gpu, 16).unwrap();
        b1.upload_f32(&zero).unwrap();
        let fname = Path::new(file).file_name().and_then(|x| x.to_str()).unwrap_or(file);
        let is_h = fname.starts_with("conv3x3h");
        let wts = vec![0.001f32; cout * cin * 9];
        let bias = vec![0.0f32; cout];
        let bw = if is_h {
            let np = (cin + 1) / 2;
            let packed: Vec<u32> = vec![0x10011001u32; np * 9 * cout];
            let b = Gpu::alloc(gpu, packed.len() * 4).unwrap();
            let bytes: Vec<u8> = packed.iter().flat_map(|v| v.to_le_bytes()).collect();
            b.upload(&bytes).unwrap();
            b
        } else {
            let b = Gpu::alloc(gpu, wts.len() * 4).unwrap();
            b.upload_f32(&wts).unwrap();
            b
        };
        let bb = Gpu::alloc(gpu, bias.len() * 4).unwrap();
        bb.upload_f32(&bias).unwrap();
        let bo = Gpu::alloc(gpu, cout * hw * 4).unwrap();
        let wide = if fname.contains("_p8") { 32 } else if fname.contains("_p4") { 16 } else { 64 };
        let grid = ((w + wide - 1) / wide, (h + 3) / 4, (cout as u32 + 31) / 32);
        let args = [
            Arg::Buffer(&bi), Arg::Buffer(&b1), Arg::Buffer(&b1), Arg::Buffer(&b1), Arg::Buffer(&b1),
            Arg::Buffer(&bo), Arg::Buffer(&bw), Arg::Buffer(&bb),
            Arg::U32(h), Arg::U32(w), Arg::U32(cout as u32),
            Arg::U32(cin as u32), Arg::U32(0), Arg::U32(0), Arg::U32(0), Arg::U32(0), Arg::U32(1),
        ];
        gpu.launch(k, grid, &args).unwrap();
        gpu.sync().unwrap();
        let reps = if h >= 1364 { 3 } else { 5 };
        let t = Instant::now();
        for _ in 0..reps {
            gpu.launch(k, grid, &args).unwrap();
        }
        gpu.sync().unwrap();
        let ms = t.elapsed().as_secs_f64() * 1000.0 / reps as f64;
        let flops = 2.0 * cout as f64 * cin as f64 * 9.0 * hw as f64;
        let gflops = flops / (ms * 1e6);
        println!(
            "conv3x3 {w}x{h} cin{cin} cout{cout}: {:.2} ms/launch ({:.1} GFLOP/s)",
            ms, gflops
        );
        total_flops += flops;
        total_ms += ms;
    }
    println!(
        "weighted throughput: {:.1} GFLOP/s",
        total_flops / (total_ms * 1e6)
    );
    0
}

fn cmd_peak(which: Option<&str>) -> i32 {
    let root = find_root();
    let tools = match find_tools_or_err(&root) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };
    let gpu = match gpu(&root) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("初始化 GHiSDTMP 运行时失败: {e}");
            return 1;
        }
    };
    let work = root.join("tmp").join("ghis");
    let cache = root.join("data").join("ghis_cache");
    let kname = which.unwrap_or("fma_peak");
    let file = format!("{kname}.Ghisprog");
    let prog = match load_prog_any(gpu, &root, &tools, &work, &cache, &file) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("加载 {file} 失败: {e}");
            return 1;
        }
    };
    let k = match prog.kernel(kname) {
        Ok(k) => k,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };
    let iters: u32 = 4000;
    let gxs: u32 = if kname == "fma_peak" { 1280 } else { 1280 };
    let bo = Gpu::alloc(gpu, (gxs as usize) * 128 * 4).unwrap();
    let zero = vec![0f32; (gxs as usize) * 128];
    bo.upload_f32(&zero).unwrap();
    let grid = (gxs, 1, 1);
    let args = [Arg::Buffer(&bo), Arg::U32(iters)];
    gpu.launch(k, grid, &args).unwrap();
    gpu.sync().unwrap();
    let reps = 5;
    let t = Instant::now();
    for _ in 0..reps {
        gpu.launch(k, grid, &args).unwrap();
    }
    gpu.sync().unwrap();
    let ms = t.elapsed().as_secs_f64() * 1000.0 / reps as f64;
    // 32 FMA-equivalents per iteration per thread; fma_peak = 2 flops, dot2/pk_fma = 4 flops.
    let flops_per_fma = if kname == "fma_peak" { 2.0 } else { 4.0 };
    let per_iter = if kname == "dotloop" { 576.0 } else { 32.0 };
    let flops = (gxs as f64) * 128.0 * (iters as f64) * per_iter * flops_per_fma;
    println!(
        "{}: {:.2} ms/launch, {:.1} GFLOP/s ({:.2} TFLOP/s), iters={iters} grid={gxs}",
        kname,
        ms,
        flops / (ms * 1e6),
        flops / (ms * 1e9)
    );
    0
}

fn cmd_selftest() -> i32 {
    let root = find_root();
    let tools = match find_tools_or_err(&root) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };
    let gpu = match gpu(&root) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("初始化 GHiSDTMP 运行时失败: {e}");
            return 1;
        }
    };
    println!("GHiSDTMP selftest — {}", gpu.device_name());
    let work = root.join("tmp").join("ghis");
    let cache = root.join("data").join("ghis_cache");
    let mut failed = 0;

    // ---- buffer upload/download sanity ----
    match (|| -> Result<(), String> {
        let probe: Vec<f32> = vec![1.5, -2.25, 3.0, 4.25];
        let b = Gpu::alloc(gpu, 64)?;
        b.upload_f32(&probe)?;
        let mut back = vec![0f32; 4];
        b.download_f32(&mut back)?;
        if back != probe {
            return Err(format!("buffer roundtrip mismatch: {:?}", back));
        }
        println!("  [PASS] buffer upload/download roundtrip");
        Ok(())
    })() {
        Ok(()) => {}
        Err(e) => {
            println!("  [FAIL] buffer roundtrip: {e}");
            failed += 1;
        }
    }

    // ---- store / mask probes ----
    for kname in ["fill", "condfill"] {
        let file = format!("{kname}.Ghisprog");
        match (|| -> Result<bool, String> {
            let prog = load_prog(gpu, &root, &tools, &work, &cache, &file)?;
            let k = prog.kernel(kname)?;
            let total = 1024usize;
            let n = if kname == "fill" { total } else { 1000 };
            let bo = Gpu::alloc(gpu, total * 4)?;
            let zero = vec![0f32; total];
            bo.upload_f32(&zero)?;
            let grid = ((total as u32) / 64, 1, 1);
            gpu.launch(k, grid, &[Arg::Buffer(&bo), Arg::U32(n as u32)])?;
            gpu.sync()?;
            let mut out = vec![0f32; total];
            bo.download_f32(&mut out)?;
            let ones = out.iter().filter(|v| **v == 1.0).count();
            println!("         probe {kname}: ones={ones}/{total} first={:?} last={:?}", &out[..4], &out[total-4..]);
            Ok(ones == n)
        })() {
            Ok(true) => {}
            Ok(false) => failed += 1,
            Err(e) => {
                println!("  [FAIL] {kname}: {e}");
                failed += 1;
            }
        }
    }

    // ---- vector_add ----
    match (|| -> Result<bool, String> {
        let prog = load_prog(gpu, &root, &tools, &work, &cache, "vector_add.Ghisprog")?;
        let k = prog.kernel("vector_add")?;
        let n = 100_000usize;
        let a: Vec<f32> = (0..n).map(|i| (i as f32 * 0.001).sin()).collect();
        let b: Vec<f32> = (0..n).map(|i| (i as f32 * 0.0023).cos()).collect();
        let ba = Gpu::alloc(gpu, n * 4)?;
        let bb = Gpu::alloc(gpu, n * 4)?;
        let bo = Gpu::alloc(gpu, n * 4)?;
        ba.upload_f32(&a)?;
        bb.upload_f32(&b)?;
        let grid = (((n as u32) + 63) / 64, 1, 1);
        let t = Instant::now();
        gpu.launch(
            k,
            grid,
            &[Arg::Buffer(&ba), Arg::Buffer(&bb), Arg::Buffer(&bo), Arg::U32(n as u32)],
        )?;
        gpu.sync()?;
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        let mut out = vec![0f32; n];
        bo.download_f32(&mut out)?;
        let mut maxd = 0f32;
        for i in 0..n {
            maxd = maxd.max((out[i] - (a[i] + b[i])).abs());
        }
        println!("         out[0..4]={:?} want={:?}", &out[..4], &[a[0]+b[0], a[1]+b[1], a[2]+b[2], a[3]+b[3]]);
        Ok(report("vector_add (100k)", maxd, 1e-5, ms, maxd <= 1e-5))
    })() {
        Ok(true) => {}
        Ok(false) => failed += 1,
        Err(e) => {
            println!("  [FAIL] vector_add: {e}");
            failed += 1;
        }
    }

    // ---- scale_add (FMA) ----
    match (|| -> Result<bool, String> {
        let prog = load_prog(gpu, &root, &tools, &work, &cache, "scale_add.Ghisprog")?;
        let k = prog.kernel("scale_add")?;
        let n = 100_000usize;
        let alpha = 1.7f32;
        let a: Vec<f32> = (0..n).map(|i| (i as f32 * 0.0013).sin()).collect();
        let b: Vec<f32> = (0..n).map(|i| (i as f32 * 0.0021).cos()).collect();
        let ba = Gpu::alloc(gpu, n * 4)?;
        let bb = Gpu::alloc(gpu, n * 4)?;
        let bo = Gpu::alloc(gpu, n * 4)?;
        ba.upload_f32(&a)?;
        bb.upload_f32(&b)?;
        let grid = (((n as u32) + 63) / 64, 1, 1);
        let t = Instant::now();
        gpu.launch(
            k,
            grid,
            &[
                Arg::Buffer(&ba),
                Arg::Buffer(&bb),
                Arg::Buffer(&bo),
                Arg::U32(n as u32),
                Arg::F32(alpha),
            ],
        )?;
        gpu.sync()?;
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        let mut out = vec![0f32; n];
        bo.download_f32(&mut out)?;
        let mut maxd = 0f32;
        for i in 0..n {
            maxd = maxd.max((out[i] - (a[i] * alpha + b[i])).abs());
        }
        Ok(report("scale_add (100k)", maxd, 1e-5, ms, maxd <= 1e-5))
    })() {
        Ok(true) => {}
        Ok(false) => failed += 1,
        Err(e) => {
            println!("  [FAIL] scale_add: {e}");
            failed += 1;
        }
    }

    // ---- lrelu ----
    match (|| -> Result<bool, String> {
        let prog = load_prog(gpu, &root, &tools, &work, &cache, "lrelu.Ghisprog")?;
        let k = prog.kernel("lrelu")?;
        let n = 50_000usize;
        let a: Vec<f32> = (0..n)
            .map(|i| ((i as f32 * 0.37).sin()) * 2.0)
            .collect();
        let ba = Gpu::alloc(gpu, n * 4)?;
        let bo = Gpu::alloc(gpu, n * 4)?;
        ba.upload_f32(&a)?;
        let grid = (((n as u32) + 63) / 64, 1, 1);
        let t = Instant::now();
        gpu.launch(k, grid, &[Arg::Buffer(&ba), Arg::Buffer(&bo), Arg::U32(n as u32)])?;
        gpu.sync()?;
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        let mut out = vec![0f32; n];
        bo.download_f32(&mut out)?;
        let mut maxd = 0f32;
        for i in 0..n {
            let want = if a[i] < 0.0 { a[i] * 0.2 } else { a[i] };
            maxd = maxd.max((out[i] - want).abs());
        }
        Ok(report("lrelu (50k)", maxd, 1e-5, ms, maxd <= 1e-5))
    })() {
        Ok(true) => {}
        Ok(false) => failed += 1,
        Err(e) => {
            println!("  [FAIL] lrelu: {e}");
            failed += 1;
        }
    }

    // ---- upsample2x ----
    match (|| -> Result<bool, String> {
        let prog = load_prog(gpu, &root, &tools, &work, &cache, "upsample2x.Ghisprog")?;
        let k = prog.kernel("upsample2x")?;
        let (w, h) = (123u32, 77u32);
        let (ow, oh) = (w * 2, h * 2);
        let src: Vec<f32> = (0..(w * h) as usize).map(|i| i as f32 * 0.5).collect();
        let bs = Gpu::alloc(gpu, src.len() * 4)?;
        let bo = Gpu::alloc(gpu, (ow * oh) as usize * 4)?;
        bs.upload_f32(&src)?;
        let grid = ((ow + 63) / 64, oh, 1);
        let t = Instant::now();
        gpu.launch(
            k,
            grid,
            &[
                Arg::Buffer(&bs),
                Arg::Buffer(&bo),
                Arg::U32(w),
                Arg::U32(h),
                Arg::U32(ow),
                Arg::U32(oh),
            ],
        )?;
        gpu.sync()?;
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        let mut out = vec![0f32; (ow * oh) as usize];
        bo.download_f32(&mut out)?;
        let mut maxd = 0f32;
        for y in 0..oh {
            for x in 0..ow {
                let want = src[((y >> 1) * w + (x >> 1)) as usize];
                maxd = maxd.max((out[(y * ow + x) as usize] - want).abs());
            }
        }
        Ok(report("upsample2x 123x77->246x154", maxd, 0.0, ms, maxd == 0.0))
    })() {
        Ok(true) => {}
        Ok(false) => failed += 1,
        Err(e) => {
            println!("  [FAIL] upsample2x: {e}");
            failed += 1;
        }
    }

    // ---- syntax_test (Rust + Python mixed syntax) ----
    match (|| -> Result<bool, String> {
        let prog = load_prog(gpu, &root, &tools, &work, &cache, "syntax_test.Ghisprog")?;
        let k = prog.kernel("syntax_test")?;
        let n = 40u32;
        let total = 64usize;
        let bo = Gpu::alloc(gpu, total * 4)?;
        let zero = vec![0f32; total];
        bo.upload_f32(&zero)?;
        let grid = ((total as u32) / 64, 1, 1);
        let t = Instant::now();
        gpu.launch(k, grid, &[Arg::Buffer(&bo), Arg::U32(n)])?;
        gpu.sync()?;
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        let mut out = vec![0f32; total];
        bo.download_f32(&mut out)?;
        let mut maxd = 0f32;
        for i in 0..total {
            let expect = if (i as u32) < n {
                let k = i as f32 / 4.0;
                let flag = (k > 1.0) && !(k > 3.0);
                let mut v: f32;
                if !flag {
                    v = 0.0;
                } else if k <= 1.0 || i == 0 {
                    v = 1.5;
                } else {
                    v = 4.0;
                }
                if i < 8 {
                    v += ((i as u32) * 2) as f32;
                    v -= 1.0;
                }
                v
            } else {
                0.0
            };
            maxd = maxd.max((out[i] - expect).abs());
        }
        Ok(report("syntax_test (Rust+Python)", maxd, 1e-5, ms, maxd <= 1e-5))
    })() {
        Ok(true) => {}
        Ok(false) => failed += 1,
        Err(e) => {
            println!("  [FAIL] syntax_test: {e}");
            failed += 1;
        }
    }

    // ---- conv3x3 cases (one kernel variant per input-buffer count) ----
    let mut conv_progs: Vec<GpuProgram> = Vec::new();
    for nb in 1..=5 {
        let file = if nb == 5 {
            "conv3x3.Ghisprog".to_string()
        } else {
            format!("conv3x3_{nb}.Ghisprog")
        };
        match load_prog(gpu, &root, &tools, &work, &cache, &file) {
            Ok(p) => conv_progs.push(p),
            Err(e) => {
                println!("  [FAIL] {file} load: {e}");
                return 1;
            }
        }
    }
    let cases: Vec<(&str, u32, u32, u32, [usize; 5], u32)> = vec![
        ("conv3x3 A cin3 cout32 relu", 17, 23, 32, [3, 0, 0, 0, 0], 1),
        ("conv3x3 B concat25 5-buf", 17, 23, 32, [8, 7, 5, 3, 2], 0),
        ("conv3x3 C cout3 tail", 9, 11, 3, [16, 0, 0, 0, 0], 0),
        ("conv3x3 D cin64 cout64", 33, 41, 64, [64, 0, 0, 0, 0], 1),
        ("diag E cin16 cout64", 9, 11, 64, [16, 0, 0, 0, 0], 0),
        ("diag F cin32 cout32", 9, 11, 32, [32, 0, 0, 0, 0], 0),
        ("diag G cin17 cout32", 9, 11, 32, [17, 0, 0, 0, 0], 0),
        ("diag H cin31 cout32", 9, 11, 32, [31, 0, 0, 0, 0], 0),
        ("diag I cin64 cout32", 9, 11, 32, [64, 0, 0, 0, 0], 0),
        ("diag J 5buf [32,0,0,0,0]", 9, 11, 32, [32, 0, 0, 0, 0], 0),
        ("diag K 5buf [8,7,0,0,0]", 9, 11, 32, [8, 7, 0, 0, 0], 0),
        ("diag L 5buf [8,7,1,0,0]", 9, 11, 32, [8, 7,1, 0, 0], 0),
        ("diag M 5buf [16,16,0,0,0]", 9, 11, 32, [16, 16, 0, 0, 0], 0),
        ("diag N 5buf [16,8,1,0,0]", 9, 11, 32, [16, 8, 1, 0, 0], 0),
        ("diag O 5buf [8,7,5,0,0]", 9, 11, 32, [8, 7, 5, 0, 0], 0),
        ("diag P 5buf [8,7,5,3,0]", 9, 11, 32, [8, 7, 5, 3, 0], 0),
    ];
    for (label, h, w, cout, cins, act) in cases {
        let nb = cins.iter().filter(|&&c| c > 0).count().clamp(1, 5);
        let kname = if nb == 5 {
            "conv3x3".to_string()
        } else {
            format!("conv3x3_{nb}")
        };
        let conv_prog = &conv_progs[nb - 1];
        let k = match conv_prog.kernel(&kname) {
            Ok(k) => k,
            Err(e) => {
                println!("  [FAIL] {kname}: {e}");
                return 1;
            }
        };
        match run_conv_case(gpu, conv_prog, k, label, h, w, cout, cins, act) {
            Ok(true) => {}
            Ok(false) => failed += 1,
            Err(e) => {
                println!("  [FAIL] {label}: {e}");
                failed += 1;
            }
        }
    }

    println!(
        "GHiSDTMP selftest: {}",
        if failed == 0 {
            "ALL PASS".to_string()
        } else {
            format!("{failed} FAILED")
        }
    );
    if failed == 0 {
        0
    } else {
        1
    }
}

fn run_conv_case(
    gpu: &'static Gpu,
    _prog: &GpuProgram,
    k: &Kernel,
    label: &str,
    h: u32,
    w: u32,
    cout: u32,
    cins: [usize; 5],
    act: u32,
) -> Result<bool, String> {
    let total_cin: usize = cins.iter().sum();
    let hw = (h * w) as usize;
    let mut inputs: Vec<Vec<f32>> = Vec::new();
    let mut bufs: Vec<GpuBuffer> = Vec::new();
    for (slot, &c) in cins.iter().enumerate() {
        let v: Vec<f32> = (0..c * hw)
            .map(|i| {
                let x = ((i + slot * 977) * 37 % 1009) as f32 / 1009.0;
                x - 0.5
            })
            .collect();
        let b = if c > 0 {
            let b = Gpu::alloc(gpu, c * hw * 4)?;
            b.upload_f32(&v)?;
            b
        } else {
            let tiny = vec![0u8; 16];
            let b = Gpu::alloc(gpu, 16)?;
            b.upload(&tiny)?;
            b
        };
        inputs.push(v);
        bufs.push(b);
    }
    let weights: Vec<f32> = (0..(cout as usize) * total_cin * 9)
        .map(|i| (((i * 13 + 5) % 251) as f32 / 251.0 - 0.5) * 0.4)
        .collect();
    let bias: Vec<f32> = (0..cout as usize)
        .map(|i| ((i * 7) % 19) as f32 / 19.0 - 0.5)
        .collect();
    let bw = Gpu::alloc(gpu, weights.len() * 4)?;
    bw.upload_f32(&weights)?;
    let bb = Gpu::alloc(gpu, bias.len() * 4)?;
    bb.upload_f32(&bias)?;
    let out_len = (cout * h * w) as usize;
    let bo = Gpu::alloc(gpu, out_len * 4)?;

    let grid = ((w + 63) / 64, (h + 3) / 4, (cout + 31) / 32);
    let t = Instant::now();
    gpu.launch(
        k,
        grid,
        &[
            Arg::Buffer(&bufs[0]),
            Arg::Buffer(&bufs[1]),
            Arg::Buffer(&bufs[2]),
            Arg::Buffer(&bufs[3]),
            Arg::Buffer(&bufs[4]),
            Arg::Buffer(&bo),
            Arg::Buffer(&bw),
            Arg::Buffer(&bb),
            Arg::U32(h),
            Arg::U32(w),
            Arg::U32(cout),
            Arg::U32(cins[0] as u32),
            Arg::U32(cins[1] as u32),
            Arg::U32(cins[2] as u32),
            Arg::U32(cins[3] as u32),
            Arg::U32(cins[4] as u32),
            Arg::U32(act),
        ],
    )?;
    gpu.sync()?;
    let ms = t.elapsed().as_secs_f64() * 1000.0;
    let mut out = vec![0f32; out_len];
    bo.download_f32(&mut out)?;

    // CPU reference (same accumulation order: ci, ky, kx).
    let mut cpu = vec![0f32; out_len];
    let starts: Vec<usize> = {
        let mut v = Vec::with_capacity(5);
        let mut acc = 0usize;
        for c in cins {
            v.push(acc);
            acc += c;
        }
        v
    };
    let mut maxd = 0f32;
    let mut first_bad: Option<(usize, f32, f32)> = None;
    for co in 0..cout as usize {
        for y in 0..h as usize {
            for x in 0..w as usize {
                let mut acc = bias[co];
                for (slot, &c) in cins.iter().enumerate() {
                    for ch in 0..c {
                        let ci = starts[slot] + ch;
                        for ky in 0..3usize {
                            let iy = y as i32 + ky as i32 - 1;
                            if iy < 0 || iy >= h as i32 {
                                continue;
                            }
                            for kx in 0..3usize {
                                let ix = x as i32 + kx as i32 - 1;
                                if ix < 0 || ix >= w as i32 {
                                    continue;
                                }
                                let sv = inputs[slot][ch * hw + (iy as usize) * (w as usize) + ix as usize];
                                let wi = ((co * total_cin + ci) * 3 + ky) * 3 + kx;
                                acc = sv.mul_add(weights[wi], acc);
                            }
                        }
                    }
                }
                if act != 0 && acc < 0.0 {
                    acc *= 0.2;
                }
                let idx = (co * h as usize + y) * w as usize + x;
                cpu[idx] = acc;
                let d = (out[idx] - acc).abs();
                if d > maxd {
                    maxd = d;
                }
                if d > 0.0 && first_bad.is_none() {
                    first_bad = Some((idx, out[idx], acc));
                }
            }
        }
    }
    let ok = maxd == 0.0;
    let mut okline = report(label, maxd, 0.0, ms, ok);
    if let Some((idx, got, want)) = first_bad {
        println!("         first mismatch at {idx}: gpu={got} cpu={want}");
        okline = false;
    }
    // Print grid shape for perf reference.
    println!("         grid={:?} workgroup={:?}", grid, k.workgroup());
    Ok(okline)
}

// ---------------------------------------------------------------------------
// wmma-selftest — 离线 RDNA3 (gfx1100) WMMA 验证（无 gfx1100 硬件也能跑）
// ---------------------------------------------------------------------------

fn cmd_wmma_selftest() -> i32 {
    use ghisdtmp::rdna3::{self, WMMA_KERNELS};
    let root = find_root();
    let tools = match find_tools_or_err(&root) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };
    let work = root.join("tmp").join("ghis");
    println!("GHiSDTMP RDNA3 (gfx1100) WMMA selftest — 离线：编译静态检查 + fragment 模拟 + 门控");
    let mut pass = 0u32;
    let mut fail = 0u32;

    // ---- 1. 静态编译检查：5 个候选内核必须能编到 gfx1100，汇编含 v_wmma ----
    let mut first_src: Option<(String, String)> = None;
    for cfg in &WMMA_KERNELS {
        let path = root.join(cfg.file);
        let src = match std::fs::read_to_string(&path) {
            Ok(s) => s,
            Err(e) => {
                println!("  [FAIL] {}: 读取 {} 失败: {e}", cfg.name, cfg.file);
                fail += 1;
                continue;
            }
        };
        match compile_source(&src, &tools, &work) {
            Ok(c) => {
                let n_wmma = c.assembly.matches("v_wmma_f32_16x16x16_f16").count();
                let gfx1100 = c.assembly.contains("amdgcn-amd-amdhsa--gfx1100");
                let mut vgpr = 0u32;
                let mut sgpr = 0u32;
                for line in c.assembly.lines() {
                    let t = line.trim();
                    if let Some(v) = t.strip_prefix(".amdhsa_next_free_vgpr ") {
                        vgpr = vgpr.max(v.trim().parse::<u32>().unwrap_or(0));
                    }
                    if let Some(v) = t.strip_prefix(".amdhsa_next_free_sgpr ") {
                        sgpr = sgpr.max(v.trim().parse::<u32>().unwrap_or(0));
                    }
                }
                let shared = c.kernels.iter().map(|k| k.group_bytes).max().unwrap_or(0);
                let ok = gfx1100 && n_wmma > 0 && !c.hsaco.is_empty();
                println!(
                    "  {} compile {}: target=gfx1100:{} v_wmma={} hsaco={}B vgpr={} sgpr={} shared={}B",
                    if ok { "[PASS]" } else { "[FAIL]" },
                    cfg.name,
                    if gfx1100 { "yes" } else { "no" },
                    n_wmma,
                    c.hsaco.len(),
                    vgpr,
                    sgpr,
                    shared
                );
                if ok {
                    pass += 1;
                } else {
                    fail += 1;
                }
                if first_src.is_none() {
                    first_src = Some((cfg.name.to_string(), src));
                }
            }
            Err(e) => {
                println!("  [FAIL] compile {}: {e}", cfg.name);
                fail += 1;
            }
        }
    }

    // ---- 2. 负向检查：把 target 改成 gfx1031 后必须被编译器拒绝 ----
    if let Some((name, src)) = &first_src {
        if src.contains("#[target(gfx1100)]") {
            let bad = src.replacen("#[target(gfx1100)]", "#[target(gfx1031)]", 1);
            match compile_source(&bad, &tools, &work) {
                Err(e) if e.contains("gfx1100") => {
                    println!("  [PASS] negative {name} @gfx1031 rejected: {}", e.lines().next().unwrap_or(""));
                    pass += 1;
                }
                Err(e) => {
                    println!("  [FAIL] negative {name} @gfx1031: unexpected error: {}", e.lines().next().unwrap_or(""));
                    fail += 1;
                }
                Ok(_) => {
                    println!("  [FAIL] negative {name} @gfx1031: compiled, but wmma is gfx1100-only");
                    fail += 1;
                }
            }
        } else {
            println!("  [FAIL] negative {name}: source has no #[target(gfx1100)] attribute");
            fail += 1;
        }
    }

    // ---- 3. fragment-layout 模拟器：每个候选 2 种形状（边界块 + 整块） ----
    for cfg in &WMMA_KERNELS {
        let shapes = [
            ("edge", cfg.bm + 13, cfg.bn + 5, 2 * cfg.bk),
            ("full", cfg.bm, cfg.bn, cfg.bk),
        ];
        for (label, m, n, k) in shapes {
            let (diff, rel) = rdna3::check(cfg, m, n, k, 7);
            let ok = rel <= 1e-5;
            println!(
                "  {} sim {} [{}] {}x{}x{}: max|C-ref|={:.3e} rel={:.3e} (tol rel 1e-5)",
                if ok { "[PASS]" } else { "[FAIL]" },
                cfg.name,
                label,
                m,
                n,
                k,
                diff,
                rel
            );
            if ok {
                pass += 1;
            } else {
                fail += 1;
            }
        }
    }

    // ---- 4. 门控：架构判断 + GHIS_WMMA_TILES 默认关 ----
    match gpu(&root) {
        Ok(g) => {
            let arch = g.device_arch();
            let is1100 = g.is_gfx1100();
            let env_raw = std::env::var("GHIS_WMMA_TILES").ok();
            let env_on = env_raw.as_deref() == Some("1");
            let enabled = is1100 && env_on;
            let ok = is1100 == (arch == "gfx1100");
            println!(
                "  {} gate: arch={} is_gfx1100={} GHIS_WMMA_TILES={} -> wmma_tiles={}",
                if ok { "[PASS]" } else { "[FAIL]" },
                arch,
                is1100,
                env_raw.as_deref().unwrap_or("<unset>=off"),
                enabled
            );
            if ok {
                pass += 1;
            } else {
                fail += 1;
            }
        }
        Err(e) => println!("  [SKIP] gate: 运行时不可用 ({e})"),
    }

    println!("RDNA3 selftest: {pass} PASS, {fail} FAIL");
    if fail == 0 {
        println!("RDNA3 selftest: ALL PASS");
        0
    } else {
        1
    }
}

// ---------------------------------------------------------------------------
// sched — 调度 API 演示：权重分类 + 按权重顺序发射 vector_add
// ---------------------------------------------------------------------------

fn cmd_sched() -> i32 {
    use ghisdtmp::sched::{Scheduler, Task, Weight, WeightClass};
    let root = find_root();
    let tools = match find_tools_or_err(&root) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };
    let gpu = match gpu(&root) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("初始化 GHiSDTMP 运行时失败: {e}");
            return 1;
        }
    };
    let work = root.join("tmp").join("ghis");
    let cache = root.join("data").join("ghis_cache");
    let prog = match load_prog(gpu, &root, &tools, &work, &cache, "vector_add.Ghisprog") {
        Ok(p) => p,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };
    let k = match prog.kernel("vector_add") {
        Ok(k) => k,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };

    println!("调度权重分类（weight ∈ {}..={}）：", ghisdtmp::sched::WEIGHT_MIN, ghisdtmp::sched::WEIGHT_MAX);
    for c in WeightClass::ALL {
        let (lo, hi) = c.range();
        println!(
            "  {:<10} rank={} range={:>3}..={:<4} default={}",
            c.name(),
            c.rank(),
            lo,
            hi,
            c.default_weight()
        );
    }

    // 4 个任务：故意按 低→高 的类别顺序提交，验证调度器按权重重新排序
    let n = 4096usize;
    let grid = (((n as u32) + 63) / 64, 1, 1);
    let jobs: [(WeightClass, &str); 4] = [
        (WeightClass::Background, "warmup-copy"),
        (WeightClass::Normal, "batch-job"),
        (WeightClass::Critical, "decode-token"),
        (WeightClass::High, "prefill-chunk"),
    ];
    let mut buffers = Vec::new();
    for (i, _) in jobs.iter().enumerate() {
        let a: Vec<f32> = (0..n).map(|x| (x as f32 * 0.01 + i as f32)).collect();
        let b: Vec<f32> = (0..n).map(|x| (x as f32 * 0.02 + 2.0 * i as f32)).collect();
        let out = vec![0f32; n];
        let ba = match Gpu::alloc(gpu, n * 4) { Ok(b) => b, Err(e) => { eprintln!("{e}"); return 1; } };
        let bb = match Gpu::alloc(gpu, n * 4) { Ok(b) => b, Err(e) => { eprintln!("{e}"); return 1; } };
        let bo = match Gpu::alloc(gpu, n * 4) { Ok(b) => b, Err(e) => { eprintln!("{e}"); return 1; } };
        if let Err(e) = ba.upload_f32(&a).and_then(|_| bb.upload_f32(&b)).and_then(|_| bo.upload_f32(&out)) {
            eprintln!("{e}");
            return 1;
        }
        buffers.push((ba, bb, bo, a, b, n));
    }

    let mut sched: Scheduler = Scheduler::new();
    for (i, (class, name)) in jobs.iter().enumerate() {
        let (ref ba, ref bb, ref bo, _, _, _) = buffers[i];
        let args = vec![Arg::Buffer(ba), Arg::Buffer(bb), Arg::Buffer(bo), Arg::U32(n as u32)];
        let t = Task::with_class(*name, *class, k, grid, args);
        let seq = sched.submit(t);
        println!("  submit #{seq} {name:<13} class={:<10} weight={}", class.name(), class.default_weight());
    }
    // 顺带演示 Weight::new 校验
    match Weight::new(0) {
        Err(e) => println!("  weight-check: Weight::new(0) -> Err({e})"),
        Ok(_) => println!("  [FAIL] Weight::new(0) accepted"),
    }
    let plan: Vec<String> = sched.plan().iter().map(|t| t.name.clone()).collect();
    println!("  plan order: {}", plan.join(" -> "));

    let records = match sched.execute(gpu) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("调度发射失败: {e}");
            return 1;
        }
    };
    println!("  dispatch order:");
    let mut ok = true;
    for r in &records {
        println!("    seq={} {:<13} class={:<10} weight={} grid={:?}", r.seq, r.name, r.class.name(), r.weight, r.grid);
    }
    let want = ["decode-token", "prefill-chunk", "batch-job", "warmup-copy"];
    let got: Vec<&str> = records.iter().map(|r| r.name.as_str()).collect();
    if got != want {
        println!("  [FAIL] dispatch order {got:?} != {want:?}");
        ok = false;
    }

    // 数值校验：每个任务的输出必须等于 a + b
    for (i, (_, _, bo, a, b, n)) in buffers.iter().enumerate() {
        let mut out = vec![0f32; *n];
        if let Err(e) = bo.download_f32(&mut out) {
            eprintln!("{e}");
            return 1;
        }
        let mut maxd = 0f32;
        for j in 0..*n {
            maxd = maxd.max((out[j] - (a[j] + b[j])).abs());
        }
        let pass = maxd == 0.0;
        if !pass {
            ok = false;
        }
        println!("  {} job {} ({}): max_diff={:.6}", if pass { "[PASS]" } else { "[FAIL]" }, jobs[i].1, jobs[i].0.name(), maxd);
    }
    if ok {
        println!("sched: ALL PASS");
        0
    } else {
        println!("sched: FAIL");
        1
    }
}
