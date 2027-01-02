# GHiSDTMP 分层架构与依赖关系

版本：V0.0.4 · crate `ghisdtmp`（`src/lib.rs`）

GHiSDTMP 的 Rust 代码按「语言前端 → 编译器 → 运行时 → 调度 → 应用」分层，**每一层只依赖它下面的层**。
整份实现是一个零第三方 crate 的库 + 四个薄驱动二进制；层与层之间的边界由模块系统（`use` 路径）显式声明。

---

## 1. 分层总览

```
                 ┌──────────────────────────────────────────────────────────────┐
                 │  驱动 / CLI 层   src/bin/*.rs                                  │
                 │    ghisc      编译器驱动 · selftest · bench · rrcheck · peak    │
                 │               · wmma-selftest · sched                          │
                 │    ghisllm    5 行薄壳 → ghisdtmp::llm::cli_main()             │
                 │    ghisgemm   GEMM 数值校验 / 基准（SGEMM · HGEMM）              │
                 │    ghisbuild  构建前端（纯 std，不依赖本库）                      │
                 └──────────────┬───────────────────────────────────────────────┘
                                │  use ghisdtmp::…
     ┌──────────────┬───────────┼──────────────┬───────────────┬──────────────┐
     ▼              ▼           ▼              ▼               ▼              ▼
┌──────────┐ ┌───────────┐ ┌──────────┐ ┌────────────┐ ┌──────────┐ ┌──────────────┐
│ llm (L5) │ │ rrdb/pth  │ │rdna3 (L5)│ │ sched (L4) │ │compile   │ │ runtime (L3) │
│ LLM 引擎  │ │ 应用后端   │ │ WMMA 模拟 │ │ 调度 API    │ │  (L2)    │ │ HIP 运行时    │
└────┬─────┘ └─────┬─────┘ └──────────┘ └─────┬──────┘ └────┬─────┘ └──────┬───────┘
     │             │                          │             │              │
     │             ├──────────────┐           │             ▼              ▼
     │             ▼              ▼           │        ┌──────────┐  ┌────────────┐
     │        ┌──────────┐   ┌──────────┐     │        │ lang (L1)│  │ kernel (L0)│
     │        │ host (L0)│   │compile   │◄────┼────────┤ lexer    │  │ KernelInfo │
     │        └──────────┘   └──────────┘     │        │ ast      │  │  契约       │
     │                          ▲             │        │ parser   │  └────────────┘
     │                          │             └────────┘└──────────┘
     └──────────────────────────┴──────────────────────────┐
                                                           ▼
                                                   ┌──────────────┐
                                                   │ host / kernel│  L0 叶子
                                                   └──────────────┘
```

**依赖方向（编译期由 `use` 可见）：**

| 层 | 模块 | 依赖（仅此） |
|---|---|---|
| L0 | `kernel`（`KernelInfo`） | 无 |
| L0 | `host`（`find_root` / `find_tools`） | 无（纯 `std`） |
| L1 | `lang`（`lexer` / `ast` / `parser`） | 仅 `lang` 内部；无 I/O、无 GPU |
| L2 | `compile`（`codegen` / `driver`） | `lang::ast`、`kernel`（**不再依赖 `lang::parser`**） |
| L3 | `runtime`（`hip` / `buffer` / `program`） | 仅 `kernel`（不依赖 `lang` / `compile`） |
| L4 | `sched`（调度 API + 权重分类） | 仅 `runtime`（`Gpu` / `Kernel` / `Arg`） |
| L5 | `rdna3`（WMMA 离线验证） | 无（纯数学，只用 `std`） |
| L5 | `llm`（本地 LLM 引擎） | `compile`、`host`、`runtime` |
| L5 | `rrdb` / `pth` | `rrdb` → `compile`、`runtime`、`host`、`pth`；`pth` 无内部依赖 |
| 驱动 | `bin/ghisc` | `compile`、`host`、`runtime`、`rrdb`、`pth`、`sched`、`rdna3` |
| 驱动 | `bin/ghisllm` | 仅 `llm`（5 行薄壳） |
| 驱动 | `bin/ghisgemm` | `compile`、`host`、`runtime` |
| 驱动 | `bin/ghisbuild` | 无（纯 `std` 的构建前端） |

---

## 2. 模块清单

| 文件 | 行数 | 层 | 职责 |
|---|---:|---|---|
| `src/lib.rs` | 50 | — | crate 根：声明层模块 + 常用的门面 re-export（`ghisdtmp::{compile, lang, runtime, sched, host, kernel, rrdb, pth, llm, rdna3}`） |
| `src/kernel.rs` | 15 | L0 | **契约**：`KernelInfo { name, workgroup, kernarg_size, group_bytes }`，编译器产出 / 运行时消费 |
| `src/host.rs` | 31 | L0 | 工作区定位：`find_root()`（向上找 `Cargo.toml` / `kernels/`）、`find_tools(root)`（`tools/ghis/llvm-mc.exe` + `ld.lld.exe`） |
| `src/lang/mod.rs` | 11 | L1 | 前端门面：`pub use ast::*; pub use parser::parse_program;` |
| `src/lang/lexer.rs` | 196 | L1 | 词法：缩进 / `#[...]` 属性 / 注释 → `Tok` 流（`tokenize`） |
| `src/lang/ast.rs` | 179 | L1 | AST：`Elem`、`Ty`、`Expr`、`Stmt`、`KernelDef`、`Program`；`lit_of` 字面量折叠辅助 |
| `src/lang/parser.rs` | 811 | L1 | 语法：`Tok` 流 → AST（`parse_program`） |
| `src/compile/mod.rs` | 12 | L2 | 编译器门面 |
| `src/compile/codegen.rs` | 3111 | L2 | 代码生成：类型检查 + AMDGPU(gfx1031/gfx1100) 汇编 + kernel 描述符 + YAML 元数据（`Cg`、`compile_kernel`） |
| `src/compile/driver.rs` | 181 | L2 | 编译驱动：`compile_source`（调 `llvm-mc` / `ld.lld` 出 `.hsaco`）、`build_cached`（FNV-1a64 缓存）、`parse_kernel_infos`、`Compiled` |
| `src/runtime/mod.rs` | 31 | L3 | 运行时门面：`gpu(root)` 进程级单例 + re-export |
| `src/runtime/hip.rs` | 407 | L3 | HIP 动态加载（`win` / `Hip`）、`Gpu`（设备、最高优先级流、`alloc` / `load_program` / `launch` / `sync` / Graph 捕获）、`GraphExec` |
| `src/runtime/buffer.rs` | 149 | L3 | `GpuBuffer`：`upload` / `upload_at` / `upload_async` / `download` / `download_at` / `upload_f32` / `download_f32`，`Drop` 归还缓冲池 |
| `src/runtime/program.rs` | 61 | L3 | `GpuProgram`（模块 + kernel 表）、`Kernel`、`Arg`（`Buffer` / `U32` / `F32`） |
| `src/sched/mod.rs` | 336 | L4 | **调度 API**：`WeightClass` / `Weight` 权重分类、`Task`、`Scheduler`（`submit` / `plan` / `execute`）、`DispatchRecord` |
| `src/rdna3.rs` | 340 | L5 | RDNA3 WMMA 离线验证：`WMMA_KERNELS` 参数表、f16 转换、fragment 布局模拟器（`simulate` / `check`） |
| `src/llm/mod.rs` | 3033 | L5 | 本地 LLM 引擎：GGUF 读取、Q4_K/Q6_K/F16 权重、GEMV/GEMM/attention 内核编排、`cli_main` |
| `src/rrdb.rs` | 387 | L5 | 应用后端：RealESRGAN RRDBNet 的 GHiSDTMP 实现（`GhisNet`） |
| `src/pth.rs` | 533 | L5 | 应用后端：纯 Rust 的 `.pth`（zip + pickle）权重读取器（`Checkpoint`） |
| `src/bin/ghisc.rs` | 1434 | 驱动 | 编译器驱动：`build` / `info` / `selftest` / `bench` / `rrcheck` / `peak` / `wmma-selftest` / `sched` |
| `src/bin/llm.rs` | 5 | 驱动 | `ghisllm` 薄壳：`main()` → `ghisdtmp::llm::cli_main()` |
| `src/bin/gemm.rs` | 288 | 驱动 | `ghisgemm`：SGEMM / HGEMM 数值校验与基准 |
| `src/bin/ghisbuild.rs` | 388 | 驱动 | `ghisbuild`：Rust 构建前端（定位 cargo、注入 `vcvars64.bat` 环境、`cargo build --release`） |

---

## 3. 依赖规则（分层契约）

1. **`lang` 是纯的**：`lang` 内不出现 `std::fs`、`std::process`、`Command`、`Gpu`；输入是源码字符串，输出是 AST。
2. **`compile` 只依赖 `lang::ast`**：编译器需要的字面量辅助 `lit_of` 放在 `lang::ast`（v0.0.4 从
   `lang::parser` 移入），编译器不再把整个 parser 拉进自己的依赖面；语法层改动（parser 内部）不影响编译器接口。
3. **`compile` 不依赖 `runtime`**：编译只产出 `.hsaco` 字节与 `KernelInfo` 列表；是否加载、何时发射由调用方决定。
4. **`runtime` 不依赖 `lang` / `compile`**：运行时只认识 `KernelInfo`、`.hsaco` 字节与地址/整数/浮点参数。
   这条边界使「编译器改语法」不会波及运行时，也允许运行时单独被其他宿主复用。
5. **`sched` 只依赖 `runtime`**：调度层不认识源码、`.hsaco`、文件系统；它只对已加载的 `Kernel` + `Arg` 排序并
   调 `Gpu::launch`。编译器、语法、权重打包的任何变化都不会波及调度层（反之亦然）。
6. **`rdna3` 是纯数学叶子**：只用 `std`，不依赖 `runtime` / `compile` / `host`，可在任何宿主（包括无 GPU 机器）里跑。
7. **`llm` 是库层而不是二进制**：v0.0.4 起 LLM 引擎位于 `src/llm/`（`ghisdtmp::llm`），`bin/llm.rs` 只是 CLI 薄壳；
   外部宿主可以直接 `use ghisdtmp::llm::cli_main` 或以库方式调用引擎。
8. **`kernel::KernelInfo` 是编译器↔运行时的唯一跨层数据契约**：字段（`name` / `workgroup` / `kernarg_size` / `group_bytes`）
   变更时必须同时检查 `compile::codegen`（产出）与 `runtime::hip`（消费）。
9. **`host`、`kernel` 不依赖任何其它模块**：它们是叶子，可被任意层引用。
10. **驱动层只声明自己使用的层**：每个 `src/bin/*.rs` 用 `use ghisdtmp::<层>::…` 明确写出依赖，
    不使用 `#[path = "../ghis.rs"] mod ghis;` 把整份编译器「塞」进每个二进制。
11. **同一层内部可以自由组合**（如 `runtime::hip` 用 `runtime::buffer` 的 `GpuBuffer`），但不允许反向依赖上层。

---

## 4. v0.0.4 的分层解耦改动

| 改动 | 之前 | 现在 |
|---|---|---|
| 编译器→语法层依赖 | `compile/codegen.rs` 引用 `crate::lang::parser::lit_of` | `lit_of` 移到 `src/lang/ast.rs`，`compile` 只 `use crate::lang::ast::*` |
| 调度能力 | 无：各驱动直接 `gpu.launch(...)`，没有权重/优先级概念 | 新增 L4 `sched`：`WeightClass` 四类权重分类 + `Scheduler`（只依赖 `runtime`） |
| LLM 引擎 | 3033 行全在 `src/bin/llm.rs`（只能在 `ghisllm` 二进制里用） | 移到库层 `src/llm/mod.rs`（`ghisdtmp::llm`），`bin/llm.rs` 5 行薄壳 |
| RDNA3 验证 | 只有 `tools/*.py`（需要 Python） | 新增库层 `src/rdna3.rs` + `ghisc wmma-selftest`（纯 Rust，离线可跑） |
| 依赖可视化 | 文档为手工整理 | 本文件按 `use` 重新梳理，模块清单带行数与层号 |

---

## 5. 驱动对层的依赖（逐文件）

| 二进制 | `use ghisdtmp::…` |
|---|---|
| `ghisc` | `compile::{build_cached, compile_source}`、`host::{find_root, find_tools}`、`runtime::{gpu, Arg, Gpu, GpuBuffer, GpuProgram, Kernel}`、`pth`、`rrdb`、`sched::*`、`rdna3::*` |
| `ghisllm` | 仅 `llm::cli_main`（引擎在 `ghisdtmp::llm` 内，见 `src/llm/mod.rs` 顶部 `use crate::{compile, host, runtime}`） |
| `ghisgemm` | `compile::build_cached`、`host::{find_root, find_tools}`、`runtime::{gpu, Arg, Gpu, GpuBuffer}` |
| `ghisbuild` | （无：只用 `std`） |

外部宿主的最小用法：

```rust
use ghisdtmp::compile::build_cached;
use ghisdtmp::host::{find_root, find_tools};
use ghisdtmp::runtime::{gpu, Arg, Gpu};

let root = find_root();
let tools = find_tools(&root).ok_or("缺少 tools/ghis")?;
let gpu = gpu(&root)?;
let src = std::fs::read_to_string("kernels/vector_add.Ghisprog")?;
let (path, infos) = build_cached(&src, &tools, &root.join("tmp").join("ghis"),
                                 &root.join("data").join("ghis_cache"))?;
let program = gpu.load_program(&std::fs::read(path)?, infos)?;
let k = program.kernel("vector_add")?;
// …alloc + submit（sched） + sync…
```

调度 API 的最小用法（详见 `docs/GHiSDTMP-调度API.md`）：

```rust
use ghisdtmp::sched::{Scheduler, Task, WeightClass};

let mut sched = Scheduler::new();
sched.submit(Task::with_class("decode-token", WeightClass::Critical, k, grid, args));
let records = sched.execute(gpu)?;   // 按 critical → high → normal → background 发射
```

---

## 6. 编译期校验

把 `src/` 作为库编入，`cargo check --all-targets` 零错误即说明分层边界成立（类型/路径都在编译期检查）。
`ghisbuild.exe` 会构建 4 个二进制；`ghisbuild check` 只做检查。

快速回归（RX 6700 XT，gfx1031）：

```bat
ghisbuild.exe
ghisc info examples\vector_add.Ghisprog
ghisc selftest              :: ALL PASS，全部内核 max_diff=0.000000
ghisc wmma-selftest         :: RDNA3 selftest: ALL PASS（离线，17 项）
ghisc sched                 :: 调度 API 演示：sched: ALL PASS
ghisgemm kernels\gemm\hgemm_f16_128x128x32_t16x8.Ghisprog --m 512 --n 512 --k 512 --f16in 1
ghisllm selftest <model.gguf>
```
