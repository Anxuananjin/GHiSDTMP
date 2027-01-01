//! L2 — the GHiSDTMP compiler.
//!
//! `codegen` turns the AST into AMDGPU gfx1031 assembly + kernel descriptors;
//! `driver` runs the bundled `llvm-mc` / `ld.lld`, produces the `.hsaco` and
//! caches it by source hash.
//!
//! Depends on: `lang` (parser + AST), `kernel::KernelInfo`, `host`.

pub mod codegen;
pub mod driver;

pub use driver::{build_cached, compile_source, fnv1a64, parse_kernel_infos, Compiled};
