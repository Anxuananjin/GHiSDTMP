//! GHiSDTMP — GPU High-Speed Direct Translation Machine Programming.
//!
//! A local-AI compute stack for AMD RDNA2 (gfx1031): `.Ghisprog` source is
//! compiled to AMDGPU (gfx1031) assembly + kernel descriptors, assembled and
//! linked by the bundled ROCm `llvm-mc` / `ld.lld` into an HSA code object
//! (`.hsaco`), and loaded directly through HIP on a highest-priority stream.
//!
//! # Layered layout
//!
//! ```text
//!   bin/ghisc  bin/ghisllm  bin/ghisgemm  bin/ghisbuild    (drivers / apps)
//!        │
//!        ├── rrdb / pth        application backends (RRDBNet, .pth reader)
//!        ├── compile           L2  codegen + llvm-mc/ld.lld + .hsaco cache
//!        │      └── lang       L1  lexer → AST → parser        (pure)
//!        ├── runtime           L3  HIP loading, buffers, launch, HIP Graph
//!        │      └── kernel     L0  KernelInfo contract
//!        └── host              L0  workspace discovery (find_root / find_tools)
//! ```
//!
//! Each layer only depends on the layers below it:
//! - [`lang`]: source text → AST, no I/O, no GPU.
//! - [`compile`]: AST/source → AMDGPU assembly → `.hsaco` (uses `lang` + [`kernel`] + [`host`]).
//! - [`runtime`]: loads `.hsaco`, allocates buffers, launches kernels; depends only on [`kernel::KernelInfo`].
//! - [`host`] and [`kernel`]: dependency-free leaves.
//!
//! The root re-exports the common entry points; binaries import the specific
//! layer they use (`ghisdtmp::runtime::Gpu`, `ghisdtmp::compile::build_cached`, ...).

pub mod compile;
pub mod host;
pub mod kernel;
pub mod lang;
pub mod pth;
pub mod rrdb;
pub mod runtime;

pub use compile::{build_cached, compile_source, parse_kernel_infos, Compiled};
pub use host::{find_root, find_tools};
pub use kernel::KernelInfo;
pub use runtime::{gpu, Arg, Gpu, GpuBuffer, GpuProgram, GraphExec, Kernel};
