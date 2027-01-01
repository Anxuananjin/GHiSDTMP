//! L0 — workspace discovery.
//!
//! Locates the project root (`Cargo.toml` or `kernels/`) and the bundled
//! ROCm LLVM tools (`tools/ghis/llvm-mc.exe`, `ld.lld.exe`). Pure `std`.

use std::path::{Path, PathBuf};

/// Find project root: nearest ancestor of the running exe with `Cargo.toml` or `.Ghisprog` tool dir.
pub fn find_root() -> PathBuf {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|x| x.to_path_buf()))
        .unwrap_or_else(|| PathBuf::from("."));
    let mut cur = Some(exe_dir.as_path());
    while let Some(d) = cur {
        if d.join("Cargo.toml").is_file() || d.join("kernels").is_dir() {
            return d.to_path_buf();
        }
        cur = d.parent();
    }
    exe_dir
}

/// Locate the GHiSDTMP LLVM backend tools: `<root>/tools/ghis/` (bundled).
pub fn find_tools(root: &Path) -> Option<PathBuf> {
    let c = root.join("tools").join("ghis");
    if c.join("llvm-mc.exe").is_file() && c.join("ld.lld.exe").is_file() {
        return Some(c);
    }
    None
}
