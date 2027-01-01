//! L3 — the GHiSDTMP GPU runtime (HIP).
//!
//! Loads `.hsaco` modules through `native/hip/amdhip64_7.dll`, allocates device
//! buffers, launches kernels on a highest-priority stream and captures HIP Graphs.
//!
//! Depends on: `kernel::KernelInfo` only (no compiler / parser dependency).

pub mod buffer;
pub mod hip;
pub mod program;

pub use buffer::GpuBuffer;
pub use hip::{GraphExec, Gpu};
pub use program::{Arg, GpuProgram, Kernel};

use std::path::Path;

// ---- process-global runtime ----

static GPU: std::sync::OnceLock<Result<&'static Gpu, String>> = std::sync::OnceLock::new();

/// Get the process-wide GHiSDTMP runtime (initialised from `root/native/hip`).
pub fn gpu(root: &Path) -> Result<&'static Gpu, String> {
    match GPU.get_or_init(|| {
        let g = Gpu::load(root)?;
        Ok(Box::leak(Box::new(g)) as &'static Gpu)
    }) {
        Ok(g) => Ok(*g),
        Err(e) => Err(e.clone()),
    }
}
