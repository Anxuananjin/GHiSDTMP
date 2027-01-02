//! GHiSDTMP — GPU High-Speed Direct Translation Machine Programming.
//!
//! A local-AI compute stack for AMD RDNA2 (gfx1031): `.Ghisprog` source is
//! compiled to AMDGPU (gfx1031) assembly + kernel descriptors, assembled and
//! linked by the bundled ROCm `llvm-mc` / `ld.lld` into an HSA code object
//! (`.hsaco`), and loaded directly through HIP on a highest-priority stream.
//!
//! # Layered layout (v0.0.4)
//!
//! ```text
//!   bin/ghisc  bin/ghisllm  bin/ghisgemm  bin/ghisbuild    (drivers / CLI)
//!        │
//!        ├── llm               L5  本地 LLM 引擎（GGUF → GEMV/GEMM/attn，ghisllm CLI）
//!        ├── rrdb / pth        L5  RRDBNet 超分后端 / .pth 权重读取器
//!        ├── rdna3             L5  RDNA3 WMMA 离线验证（fragment 模拟器，纯数学）
//!        ├── sched             L4  语言调度 API：权重分类 + 队列 + 发射
//!        ├── compile           L2  codegen + llvm-mc/ld.lld + .hsaco 缓存
//!        │      └── lang       L1  lexer → AST → parser        (pure)
//!        ├── runtime           L3  HIP loading, buffers, launch, HIP Graph
//!        │      └── kernel     L0  KernelInfo contract
//!        └── host              L0  workspace discovery (find_root / find_tools)
//! ```
//!
//! 依赖方向（每一层只依赖下面的层，详见 `docs/GHiSDTMP-分层架构.md`）：
//! - [`lang`]：源码文本 → AST，无 I/O、无 GPU。
//! - [`compile`]：AST → AMDGPU 汇编 → `.hsaco`；依赖 `lang::ast` + [`kernel`]（不依赖 `runtime`）。
//! - [`runtime`]：加载 `.hsaco`、分配缓冲、发射 kernel、HIP Graph；只依赖 [`kernel::KernelInfo`]。
//! - [`sched`]：调度层，只依赖 `runtime`（`Gpu` / `Kernel` / `Arg`），不依赖 `lang` / `compile` / `host`。
//! - [`llm`]、[`rrdb`]、[`pth`]、[`rdna3`]：应用 / 验证层，位于最上层。
//! - [`host`] 与 [`kernel`]：无依赖的叶子。
//!
//! The root re-exports the common entry points; binaries import the specific
//! layer they use (`ghisdtmp::runtime::Gpu`, `ghisdtmp::compile::build_cached`, ...).

pub mod compile;
pub mod host;
pub mod kernel;
pub mod lang;
pub mod llm;
pub mod pth;
pub mod rdna3;
pub mod rrdb;
pub mod runtime;
pub mod sched;

pub use compile::{build_cached, compile_source, parse_kernel_infos, Compiled};
pub use host::{find_root, find_tools};
pub use kernel::KernelInfo;
pub use runtime::{gpu, Arg, Gpu, GpuBuffer, GpuProgram, GraphExec, Kernel};
pub use sched::{DispatchRecord, Scheduler, Task, Weight, WeightClass};
