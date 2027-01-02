# GHiSDTMP 分层架构与依赖关系

版本：V0.0.3-beta · crate `ghisdtmp`（`src/lib.rs`）

GHiSDTMP 的 Rust 代码按「语言前端 → 编译器 → 运行时 → 驱动」分层，**每一层只依赖它下面的层**。
整份实现仍是一个零第三方 crate 的库 + 四个二进制；层与层之间的边界由模块系统（`use` 路径）显式声明。

---

## 1. 分层总览

```
                 ┌──────────────────────────────────────────────────────────────┐
                 │  驱动 / 应用层   src/bin/*.rs                                  │
                 │    ghisc      编译器驱动 · selftest · bench · rrcheck · peak    │
                 │    ghisllm    GGUF 本地 LLM 推理引擎（Qwen3 8B Q4_K_M）          │
                 │    ghisgemm   GEMM 数值校验 / 基准（SGEMM · HGEMM）              │
                 │    ghisbuild  构建前端（纯 std，不依赖本库）                      │
                 └──────────────┬───────────────────────────────────────────────┘
                                │  use ghisdtmp::…
        ┌───────────────────────┼───────────────────────┬──────────────────────┐
        ▼                       ▼                       ▼                      ▼
 ┌──────────────┐      ┌────────────────┐      ┌─────────────────┐     ┌───────────────┐
 │ rrbd / pth   │      │ compile  (L2)  │      │ runtime   (L3)  │     │ host    (L0)  │
 │ 应用后端      │      │ codegen        │      │ hip             │     │ find_root     │
 │              │      │ driver         │      │ buffer          │     │ find_tools    │
 └──────┬───────┘      └───────┬────────┘      │ program         │     └───────────────┘
        │                      │               └────────┬────────┘             ▲
        ▼                      ▼                        ▼                      │
 ┌──────────────┐      ┌────────────────┐      ┌─────────────────┐            │
 │ pth  (L0*)   │      │ lang    (L1)   │      │ kernel   (L0)   │            │
 │ .pth 读取器   │      │ lexer → ast →  │      │ KernelInfo      │            │
 └──────────────┘      │ parser         │      │ 编译器↔运行时契约 │            │
                       └────────────────┘      └─────────────────┘            │
```

（`compile` 与 `host` 之间有细线：编译驱动只把 `tools/ghis` 路径作为参数接收，由调用方用
`host::find_tools` 求出，`compile` 本身不依赖 `host`。）

**依赖方向（编译期由 `use` 可见）：**

| 层 | 模块 | 依赖 |
|---|---|---|
| L0 | `kernel`（`KernelInfo`） | 无 |
| L0 | `host`（`find_root` / `find_tools`） | 无（纯 `std`） |
| L1 | `lang`（`lexer` / `ast` / `parser`） | 仅 `lang` 内部；无 I/O、无 GPU |
| L2 | `compile`（`codegen` / `driver`） | `lang`、`kernel` |
| L3 | `runtime`（`hip` / `buffer` / `program`） | 仅 `kernel`（不依赖 `lang` / `compile`） |
| L4 | `rrdb` / `pth` | `rrdb` → `compile`、`runtime`、`host`、`pth`；`pth` 无内部依赖 |
| 应用 | `bin/ghisc` | `compile`、`host`、`runtime`、`rrdb`、`pth` |
| 应用 | `bin/ghisllm` | `compile`、`host`、`runtime` |
| 应用 | `bin/ghisgemm` | `compile`、`host`、`runtime` |
| 应用 | `bin/ghisbuild` | 无（纯 `std` 的构建前端） |

---

## 2. 模块清单

| 文件 | 行数 | 职责 |
|---|---:|---|
| `src/lib.rs` | 41 | crate 根：声明层模块 + 常用的门面 re-export（`ghisdtmp::{compile, lang, runtime, host, kernel, rrdb, pth}`） |
| `src/kernel.rs` | 15 | **契约**：`KernelInfo { name, workgroup, kernarg_size, group_bytes }`，编译器产出 / 运行时消费 |
| `src/host.rs` | 31 | 工作区定位：`find_root()`（向上找 `Cargo.toml` / `kernels/`）、`find_tools(root)`（`tools/ghis/llvm-mc.exe` + `ld.lld.exe`） |
| `src/lang/mod.rs` | 11 | 前端门面：`pub use ast::*; pub use parser::parse_program;` |
| `src/lang/lexer.rs` | 196 | 词法：缩进 / `#[...]` 属性 / 注释 → `Tok` 流（`tokenize`） |
| `src/lang/ast.rs` | 149 | AST：`Elem`、`Ty`、`Expr`、`Stmt`、`KernelDef`、`Program` 等 |
| `src/lang/parser.rs` | 754 | 语法：`Tok` 流 → AST（`parse_program`、`lit_of`） |
| `src/compile/mod.rs` | 12 | 编译器门面 |
| `src/compile/codegen.rs` | 2785 | 代码生成：类型检查 + AMDGPU(gfx1031) 汇编 + kernel 描述符 + YAML 元数据（`Cg`、`compile_kernel`） |
| `src/compile/driver.rs` | 166 | 编译驱动：`compile_source`（调 `llvm-mc` / `ld.lld` 出 `.hsaco`）、`build_cached`（FNV-1a64 缓存）、`parse_kernel_infos`、`Compiled` |
| `src/runtime/mod.rs` | 31 | 运行时门面：`gpu(root)` 进程级单例 + re-export |
| `src/runtime/hip.rs` | 374 | HIP 动态加载（`win` / `Hip`）、`Gpu`（设备、最高优先级流、`alloc` / `load_program` / `launch` / `sync` / Graph 捕获）、`GraphExec` |
| `src/runtime/buffer.rs` | 149 | `GpuBuffer`：`upload` / `upload_at` / `upload_async` / `download` / `download_at` / `upload_f32` / `download_f32`，`Drop` 归还缓冲池 |
| `src/runtime/program.rs` | 61 | `GpuProgram`（模块 + kernel 表）、`Kernel`、`Arg`（`Buffer` / `U32` / `F32`） |
| `src/rrdb.rs` | 387 | 应用后端：RealESRGAN RRDBNet 的 GHiSDTMP 实现（`GhisNet`） |
| `src/pth.rs` | 533 | 应用后端：纯 Rust 的 `.pth`（zip + pickle）权重读取器（`Checkpoint`） |
| `src/bin/ghisc.rs` | 1108 | 编译器驱动：`build` / `info` / `selftest` / `bench` / `rrcheck` / `peak` |
| `src/bin/llm.rs` | 2877 | `ghisllm`：GGUF（Qwen3 8B Q4_K_M）本地推理引擎 |
| `src/bin/gemm.rs` | 288 | `ghisgemm`：SGEMM / HGEMM 数值校验与基准 |
| `src/bin/ghisbuild.rs` | 388 | `ghisbuild`：Rust 构建前端（定位 cargo、注入 `vcvars64.bat` 环境、`cargo build --release`） |

---

## 3. 依赖规则（分层契约）

1. **`lang` 是纯的**：`lang` 内不出现 `std::fs`、`std::process`、`Command`、`Gpu`；输入是源码字符串，输出是 AST。
2. **`compile` 不依赖 `runtime`**：编译只产出 `.hsaco` 字节与 `KernelInfo` 列表；是否加载、何时发射由调用方决定。
3. **`runtime` 不依赖 `lang` / `compile`**：运行时只认识 `KernelInfo`、`.hsaco` 字节与地址/整数/浮点参数。
   这条边界使「编译器改语法」不会波及运行时，也允许运行时单独被其他宿主复用。
4. **`kernel::KernelInfo` 是唯一的跨层数据契约**：字段（`name` / `workgroup` / `kernarg_size` / `group_bytes`）
   变更时必须同时检查 `compile::codegen`（产出）与 `runtime::hip`（消费）。
5. **`host`、`kernel` 不依赖任何其它模块**：它们是叶子，可被任意层引用。
6. **驱动层只声明自己使用的层**：每个 `src/bin/*.rs` 用 `use ghisdtmp::<层>::…` 明确写出依赖，
   不再用 `#[path = "../ghis.rs"] mod ghis;` 把整份编译器「塞」进每个二进制。
7. **同一层内部可以自由组合**（如 `runtime::hip` 用 `runtime::buffer` 的 `GpuBuffer`），但不允许反向依赖上层。

---

## 4. 与旧结构对照（为什么这么切）

| 之前（单文件平铺） | 现在（分层库） |
|---|---|
| 一个 `src/ghis.rs`（4691 行）里同时放着词法、AST、parser、codegen、编译驱动、HIP 运行时 | 拆成 `lang/`（3 文件）、`compile/`（2 文件）、`runtime/`（3 文件）与 `kernel.rs`、`host.rs` |
| 三个 bin 各自 `#[path = "../ghis.rs"] mod ghis;`：每个二进制都重新编译整套编译器 + 运行时 | `Cargo.toml` 声明一个 `ghisdtmp` 库；四个 bin 通过 `use ghisdtmp::…` 只取需要的层（同一份库只编一次） |
| `ghis_rrdb.rs`、`pth.rs` 放在 `src/bin/` 但并不是二进制（只是被 `ghisc.rs` `mod` 进来的模块） | 归到库的 `rrdb` / `pth` 模块，`src/bin/` 只有真正的 4 个 `main` |
| 运行时（`Gpu`、`GpuBuffer`、`GpuProgram`）与编译器共享同一词法作用域；改语法可能连带动运行时 | 运行时只通过 `kernel::KernelInfo` 与编译器衔接——跨层契约就 4 个字段 |
| 外部宿主想用 GHiSDTMP 只能复制 `ghis.rs` 或 `#[path]` 包含 | 直接依赖 `ghisdtmp` crate：`use ghisdtmp::compile::build_cached; use ghisdtmp::runtime::{Gpu, Arg};` |

---

## 5. 驱动对层的依赖（逐文件）

| 二进制 | `use ghisdtmp::…` |
|---|---|
| `ghisc` | `compile::{build_cached, compile_source}`、`host::{find_root, find_tools}`、`runtime::{gpu, Arg, Gpu, GpuBuffer, GpuProgram, Kernel}`、`pth`、`rrdb` |
| `ghisllm` | `compile::build_cached`、`host::{find_root, find_tools}`、`runtime::{gpu, Arg, Gpu, GpuBuffer, GpuProgram, GraphExec, Kernel}` |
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
// …alloc + launch + sync…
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
ghisgemm kernels\gemm\hgemm_f16_128x128x32_t16x8.Ghisprog --m 512 --n 512 --k 512 --f16in 1
ghisllm selftest <model.gguf>
```
