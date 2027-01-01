// ghisgemm — GEMM kernel bench / correctness driver for GHiSDTMP.
//
// Usage: ghisgemm <kernel.Ghisprog> [--m 4096] [--n 4096] [--k 4096] [--check 1]

use ghisdtmp::compile::build_cached;
use ghisdtmp::host::{find_root, find_tools};
use ghisdtmp::runtime::{gpu, Arg, Gpu, GpuBuffer};
use std::time::Instant;

fn opt(args: &[String], name: &str, def: usize) -> usize {
    let mut i = 0;
    while i < args.len() {
        if args[i] == name {
            return args.get(i + 1).and_then(|v| v.parse().ok()).unwrap_or(def);
        }
        i += 1;
    }
    def
}

fn f32buf(gpu: &'static Gpu, n: usize) -> Result<GpuBuffer, String> {
    Gpu::alloc(gpu, n.max(4) * 4)
}

/// f32 -> f16 (round to nearest even), returns bits.
fn f32_to_f16(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let man = b & 0x7fffff;
    if exp == 0xff {
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (man | 0x800000) >> (1 - e);
        let mut h = (m >> 13) as u16;
        let rem = m & 0x1fff;
        if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) {
            h = h.wrapping_add(1);
        }
        return sign | h;
    }
    let mut h = ((e as u32) << 10 | (man >> 13)) as u16;
    let rem = man & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) {
        h = h.wrapping_add(1);
    }
    sign | h
}
fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) & 1) as u32;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let bits = if e == 0 {
        if m == 0 { s << 31 } else {
            let mut e2 = 127 - 15 + 1;
            let mut mm = m;
            while (mm & 0x400) == 0 { mm <<= 1; e2 -= 1; }
            (s << 31) | ((e2 as u32) << 23) | ((mm & 0x3ff) << 13)
        }
    } else if e == 31 {
        (s << 31) | 0x7f800000 | (m << 13)
    } else {
        (s << 31) | ((e + 127 - 15) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("用法: ghisgemm <kernel.Ghisprog> [--m 4096] [--n 4096] [--k 4096] [--check 1] [--f16in 0]");
        std::process::exit(1);
    }
    let src_path = &args[1];
    let m = opt(&args[2..], "--m", 4096);
    let n = opt(&args[2..], "--n", 4096);
    let k = opt(&args[2..], "--k", 4096);
    let check = opt(&args[2..], "--check", 1) != 0;
    let rep = opt(&args[2..], "--rep", 5);
    let f16in = opt(&args[2..], "--f16in", 0) != 0;
    let bm_opt = opt(&args[2..], "--bm", 0);
    let bn_opt = opt(&args[2..], "--bn", 0);
    let ones = opt(&args[2..], "--ones", 0) != 0;

    let root = find_root();
    let tools = find_tools(&root).expect("未找到 GHiSDTMP 工具 (tools/ghis)");
    let gpu = gpu(&root).expect("GPU 初始化失败");
    let cache = root.join("data").join("ghis_cache");
    let work = root.join("tmp").join("ghis");
    let src = std::fs::read_to_string(src_path).expect("读取内核源码失败");
    let (path, infos) = build_cached(&src, &tools, &work, &cache).expect("编译内核失败");
    let bytes = std::fs::read(&path).expect("读取 hsaco 失败");
    let prog = gpu.load_program(&bytes, infos).expect("加载内核失败");
    let name = src
        .lines()
        .find_map(|l| l.strip_prefix("fn "))
        .map(|r| r.split(['(', ':']).next().unwrap_or("").trim().to_string())
        .unwrap_or_default();
    let kern = prog.kernel(&name).expect("找不到 kernel 函数");
    let wg = kern.info().workgroup;
    let (wgx, wgy) = (wg.0 as usize, wg.1 as usize);

    // kernel name encodes BM x BN (thread tile is 8x8 or per kernel); derive block tile from name sgemm_BMxBNxBK
    let stem = std::path::Path::new(src_path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    // name form: <prefix>_<BM>x<BN>x<BK>[_t..]; X grid indexes columns (BN), Y grid rows (BM)
    let mut bm = wgy * 8;
    let mut bn = wgx * 8;
    // Parse the block tile from a "<prefix>_BMxBN[xBK]..." name segment; take the first
    // underscore-separated token that looks like BMxBN (all numeric parts).
    let mut found = false;
    for tok in stem.split('_') {
        let parts: Vec<&str> = tok.split('x').collect();
        if parts.len() >= 2 {
            let nums: Vec<Option<usize>> = parts.iter().map(|q| q.parse::<usize>().ok()).collect();
            if nums.len() != parts.len() || nums.iter().any(|q| q.is_none()) {
                continue;
            }
            let vals: Vec<usize> = nums.into_iter().map(|q| q.unwrap()).collect();
            if vals[0] >= 16 && vals[1] >= 16 && vals[0] % 8 == 0 && vals[1] % 4 == 0 {
                bm = vals[0];
                bn = vals[1];
                found = true;
                break;
            }
        }
    }
    let _ = found;

    let mut bm = bm;
    let mut bn = bn;
    if bm_opt != 0 { bm = bm_opt; }
    if bn_opt != 0 { bn = bn_opt; }

    println!(
        "[gemm] kernel={name} m={m} n={n} k={k} workgroup={wgx}x{wgy} block={bm}x{bn}",
    );

    let abuf = f32buf(gpu, if f16in { m * k / 2 } else { m * k }).unwrap();
    let bbuf = f32buf(gpu, if f16in { k * n / 2 } else { k * n }).unwrap();
    let cbuf = f32buf(gpu, m * n).unwrap();
    // deterministic pseudo-random inputs in [-1, 1]
    let mut seed: u64 = 0x1234567;
    let mut rnd = || -> f32 {
        if ones {
            return 1.0;
        }
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let v = ((seed >> 33) as u32) as f32 / (u32::MAX / 2) as f32 - 1.0;
        v
    };
    let a: Vec<f32> = (0..m * k).map(|_| rnd()).collect();
    let b: Vec<f32> = (0..k * n).map(|_| rnd()).collect();
    if f16in {
        // a: [m, k/2] u32 f16x2 pairs along k; b: [k/2, n] u32 pairs along k
        let mut a16 = vec![0u32; m * k / 2];
        for row in 0..m {
            for q in 0..k / 2 {
                let lo = f32_to_f16(a[row * k + 2 * q]) as u32;
                let hi = f32_to_f16(a[row * k + 2 * q + 1]) as u32;
                a16[row * (k / 2) + q] = lo | (hi << 16);
            }
        }
        let mut b16 = vec![0u32; k / 2 * n];
        for p in 0..k / 2 {
            for col in 0..n {
                let lo = f32_to_f16(b[(2 * p) * n + col]) as u32;
                let hi = f32_to_f16(b[(2 * p + 1) * n + col]) as u32;
                b16[p * n + col] = lo | (hi << 16);
            }
        }
        let ab = unsafe { std::slice::from_raw_parts(a16.as_ptr() as *const u8, a16.len() * 4) };
        abuf.upload(ab).unwrap();
        let bb = unsafe { std::slice::from_raw_parts(b16.as_ptr() as *const u8, b16.len() * 4) };
        bbuf.upload(bb).unwrap();
    } else {
        abuf.upload_f32(&a).unwrap();
        bbuf.upload_f32(&b).unwrap();
    }
    cbuf.upload_f32(&vec![0f32; m * n]).unwrap();
    gpu.sync().unwrap();

    let gx = (n / bn) as u32;
    let gy = (m / bm) as u32;
    let launch = || -> Result<(), String> {
        gpu.launch(
            kern,
            (gx, gy, 1),
            &[
                Arg::Buffer(&abuf),
                Arg::Buffer(&bbuf),
                Arg::Buffer(&cbuf),
                Arg::U32(m as u32),
                Arg::U32(n as u32),
                Arg::U32(k as u32),
            ],
        )
    };
    launch().expect("launch 失败");
    gpu.sync().unwrap();

    let mut c = vec![0f32; m * n];
    cbuf.download_f32(&mut c).unwrap();

    if check && opt(&args[2..], "--fullcheck", 0) != 0 {
        let mut shown = 0usize;
        let mut bad = 0usize;
        for ri in 0..m {
            for ci in 0..n {
                let mut s = 0f64;
                for t in 0..k {
                    let av = if f16in { f16_to_f32(f32_to_f16(a[ri * k + t])) as f64 } else { a[ri * k + t] as f64 };
                    let bv = if f16in { f16_to_f32(f32_to_f16(b[t * n + ci])) as f64 } else { b[t * n + ci] as f64 };
                    s += av * bv;
                }
                let e = (s as f32 - c[ri * n + ci]).abs();
                if e > 0.01 {
                    bad += 1;
                    if shown < 24 {
                        println!("[full] r={ri} c={ci} ref={:.4} got={:.4} diff={:.3}", s, c[ri * n + ci], e);
                        shown += 1;
                    }
                }
            }
        }
        println!("[full] bad cells = {bad} / {}", m * n);
    }
    if check {
        let mut worst = 0f32;
        let mut wi = 0usize;
        // check a few rows/cols spread over the matrix
        let rows = [0usize, 1, m / 3, m / 2, m - 1];
        let cols = [0usize, 1, n / 3, n / 2, n - 1];
        for &ri in &rows {
            for &ci in &cols {
                let mut s = 0f64;
                if f16in {
                    for t in 0..k {
                        let av = f16_to_f32(f32_to_f16(a[ri * k + t])) as f64;
                        let bv = f16_to_f32(f32_to_f16(b[t * n + ci])) as f64;
                        s += av * bv;
                    }
                } else {
                    for t in 0..k {
                        s += a[ri * k + t] as f64 * b[t * n + ci] as f64;
                    }
                }
                let e = (s as f32 - c[ri * n + ci]).abs();
                if std::env::var("GHIS_GEMM_DBG").is_ok() {
                    println!("[dbg] r={ri} c={ci} ref={:.6} got={:.6} diff={:.3e}", s, c[ri * n + ci], e);
                }
                if e > worst {
                    worst = e;
                    wi = ri * n + ci;
                }
            }
        }
        println!("[gemm] check worst abs diff (f64 ref) = {worst:.3e} at {wi}");
        if ones {
            println!("[gemm] ones c[0]={} c[m*n/2+1]={} c[last]={} (expect {})", c[0], c[m * n / 2 + 1], c[m * n - 1], k);
        }
    }

    // timing: repeat launches, sync once
    gpu.sync().unwrap();
    let t0 = Instant::now();
    for _ in 0..rep {
        launch().unwrap();
    }
    gpu.sync().unwrap();
    let secs = t0.elapsed().as_secs_f64() / rep as f64;
    let flops = 2.0 * m as f64 * n as f64 * k as f64;
    println!(
        "[gemm] {:.3} ms/call  {:.2} TFLOP/s",
        secs * 1e3,
        flops / secs / 1e12
    );
}
