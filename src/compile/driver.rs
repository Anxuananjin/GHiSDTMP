//! L2 — GHiSDTMP compile driver: source → assembly → llvm-mc / ld.lld → `.hsaco` (+ cache).

use std::path::{Path, PathBuf};
use std::process::Command;

use crate::kernel::KernelInfo;
use crate::lang::ast::{Program, Stmt, Ty};
use crate::lang::parser::parse_program;
use super::codegen::compile_kernel;

pub struct Compiled {
    pub assembly: String,
    pub hsaco: Vec<u8>,
    pub kernels: Vec<KernelInfo>,
}

fn kernel_infos_from_program(prog: &Program) -> Result<Vec<KernelInfo>, String> {
    let mut out = Vec::new();
    for k in &prog.kernels {
        let mut offset = 0u32;
        for p in &k.params {
            let size = match p.ty {
                Ty::Ptr(_) => 8u32,
                Ty::U32 | Ty::F32 => 4u32,
                _ => return Err("不支持的参数类型".into()),
            };
            let align = size.min(8);
            offset = (offset + align - 1) / align * align + size;
        }
        let kernarg_size = (offset + 7) / 8 * 8;
        let mut group_bytes = 0u32;
        for st in &k.body {
            if let Stmt::Shared { count, .. } = st {
                group_bytes += count * 4;
            }
        }
        out.push(KernelInfo {
            name: k.name.clone(),
            workgroup: k.attrs.workgroup,
            kernarg_size,
            group_bytes,
        });
    }
    Ok(out)
}

pub fn parse_kernel_infos(source: &str) -> Result<Vec<KernelInfo>, String> {
    let prog = parse_program(source)?;
    kernel_infos_from_program(&prog)
}

/// Compile GHiSDTMP source to an HSA code object. `build` is the directory that
/// holds the ROCm LLVM tools (llvm-mc.exe, ld.lld.exe).
pub fn compile_source(source: &str, tools: &Path, work_dir: &Path) -> Result<Compiled, String> {
    let prog = parse_program(source)?;
    let infos = kernel_infos_from_program(&prog)?;
    // The code object targets one GPU: every kernel in a file must name the same
    // `#[target(...)]` (default gfx1031; gfx1100 enables the WMMA path).
    let target = prog
        .kernels
        .first()
        .map(|k| k.attrs.target.trim_start_matches("amdgcn-amd-amdhsa--").to_string())
        .unwrap_or_else(|| "gfx1031".to_string());
    for k in &prog.kernels {
        let t = k.attrs.target.trim_start_matches("amdgcn-amd-amdhsa--");
        if t != target {
            return Err(format!(
                "同一源文件内的 kernel 必须使用相同的 target（{target} 与 {t}）"
            ));
        }
    }
    let mut texts = String::new();
    let mut descs = String::new();
    let mut yamls = String::new();
    for k in &prog.kernels {
        let ck = compile_kernel(k)?;
        texts.push_str(&ck.text);
        descs.push_str(&ck.kernel_desc);
        yamls.push_str(&ck.yaml);
    }
    let assembly = format!(
        "\t.amdgcn_target \"amdgcn-amd-amdhsa--{target}\"\n\t.amdhsa_code_object_version 6\n{}{}{}\n\t.section\t.AMDGPU.gpr_maximums,\"\",@progbits\n\t.set amdgpu.max_num_vgpr, 0\n\t.set amdgpu.max_num_agpr, 0\n\t.set amdgpu.max_num_sgpr, 0\n\t.set amdgpu.max_num_named_barrier, 0\n\t.text\n\t.amdgpu_metadata\n---\namdhsa.kernels:\n{}amdhsa.target:   amdgcn-amd-amdhsa--{target}\namdhsa.version:\n  - 1\n  - 2\n...\n\t.end_amdgpu_metadata\n",
        texts, descs, "", yamls
    );

    let mc = tools.join("llvm-mc.exe");
    let lld = tools.join("ld.lld.exe");
    if !mc.is_file() || !lld.is_file() {
        return Err(format!(
            "缺少 GHiSDTMP 后端工具（llvm-mc.exe / ld.lld.exe）：{}",
            tools.display()
        ));
    }
    std::fs::create_dir_all(work_dir).map_err(|e| format!("创建编译临时目录失败: {e}"))?;
    let stamp = format!(
        "{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    );
    let asm_path = work_dir.join(format!("k_{stamp}.s"));
    let obj_path = work_dir.join(format!("k_{stamp}.o"));
    let hsaco_path = work_dir.join(format!("k_{stamp}.hsaco"));
    std::fs::write(&asm_path, assembly.as_bytes()).map_err(|e| format!("写入汇编失败: {e}"))?;

    let out = Command::new(&mc)
        .arg("-triple=amdgcn-amd-amdhsa")
        .arg(format!("-mcpu={target}"))
        .arg("-filetype=obj")
        .arg(&asm_path)
        .arg("-o")
        .arg(&obj_path)
        .output()
        .map_err(|e| format!("启动 llvm-mc 失败: {e}"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        let _ = std::fs::remove_file(&asm_path);
        return Err(format!("llvm-mc 汇编失败:\n{}", err.chars().take(2000).collect::<String>()));
    }
    let out = Command::new(&lld)
        .arg("-shared")
        .arg("-o")
        .arg(&hsaco_path)
        .arg(&obj_path)
        .output()
        .map_err(|e| format!("启动 ld.lld 失败: {e}"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        let _ = std::fs::remove_file(&asm_path);
        let _ = std::fs::remove_file(&obj_path);
        return Err(format!("ld.lld 链接失败:\n{}", err.chars().take(2000).collect::<String>()));
    }
    let hsaco = std::fs::read(&hsaco_path).map_err(|e| format!("读取 .hsaco 失败: {e}"))?;
    let _ = std::fs::remove_file(&asm_path);
    let _ = std::fs::remove_file(&obj_path);
    let _ = std::fs::remove_file(&hsaco_path);
    Ok(Compiled {
        assembly,
        hsaco,
        kernels: infos,
    })
}

pub fn fnv1a64(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in data {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Build with an on-disk cache keyed by source content, return hsaco path + kernels.
pub fn build_cached(
    source: &str,
    tools: &Path,
    work_dir: &Path,
    cache_dir: &Path,
) -> Result<(PathBuf, Vec<KernelInfo>), String> {
    let infos = parse_kernel_infos(source)?;
    let mut key = Vec::new();
    key.extend_from_slice(source.as_bytes());
    key.extend_from_slice(b"\nGHISDTMP_COMPILER_V23\n");
    let hash = fnv1a64(&key);
    let path = cache_dir.join(format!("{hash:016x}.hsaco"));
    if path.is_file() {
        if let Ok(meta) = std::fs::metadata(&path) {
            if meta.len() > 0 {
                return Ok((path, infos));
            }
        }
    }
    let compiled = compile_source(source, tools, work_dir)?;
    std::fs::create_dir_all(cache_dir).map_err(|e| format!("创建编译缓存目录失败: {e}"))?;
    let tmp = cache_dir.join(format!("{hash:016x}.tmp"));
    std::fs::write(&tmp, &compiled.hsaco).map_err(|e| format!("写入缓存失败: {e}"))?;
    std::fs::rename(&tmp, &path).map_err(|e| format!("提交缓存失败: {e}"))?;
    Ok((path, compiled.kernels))
}
