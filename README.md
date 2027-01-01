<p align="center"><img src="assets/ghisdtmp_1024.png" width="120" alt="GHiSDTMP"></p>

# GHiSDTMP

**English** | [中文](#中文)

**GHiSDTMP** (GPU High-Speed Direct Translation Machine Programming) is a local AI compute language
for AMD RDNA2 GPUs (gfx1031, e.g. RX 6700 XT). The compiler turns `.Ghisprog` source directly into
AMDGPU gfx1031 assembly and kernel descriptors; the bundled `llvm-mc` / `ld.lld` assemble and link it
into a `.hsaco` (HSA code object), which the HIP runtime loads and dispatches on a highest-priority
stream — no interpreter, no JIT, no intermediate translation layer.

This folder (`Ghisprog/`) is a **self-contained development workspace**: compiler sources, kernel
library, backend tools, HIP runtimes, docs, examples and weights live here with no external dependency.

| Item | Value |
|---|---|
| Name | GHiSDTMP |
| Version | **V0.0.1** |
| Author | **Linanxuanjin** |
| Architect | **Turlstaller** |
| Compiler engineer | **qingyu** |
| License | **MITNC-1.0** (MIT + NO CLAUDE License, see `LICENSE`) |

---

## Layout

| Path | Description |
|---|---|
| `src/ghis.rs` | **Compiler + HIP runtime** (pure Rust, zero third-party crates): lexer, parser, type check, AMDGPU (gfx1031) codegen, kernel descriptor, LLVM tool invocation and `.hsaco` cache, HIP dynamic loading, GPU buffer pool, HIP Graph |
| `src/bin/ghisc.rs` | Compiler driver: `build` / `info` / `selftest` / `bench` / `rrcheck` / `peak` |
| `src/bin/llm.rs` | `ghisllm` local LLM inference engine (GGUF: Qwen3 8B Q4_K_M) |
| `src/bin/gemm.rs` | `ghisgemm` GEMM correctness check and benchmark (SGEMM / HGEMM) |
| `src/bin/ghis_rrdb.rs` | RRDBNet super-resolution backend in GHiSDTMP (`GhisNet`) |
| `src/bin/pth.rs` | Pure-Rust `.pth` (zip + pickle) weight reader |
| `Cargo.toml` / `ghisbuild.exe` | Standalone crate manifest and the Rust build front-end `ghisbuild` (bins: `ghisc` / `ghisllm` / `ghisgemm` / `ghisbuild`) |
| `src/bin/ghisbuild.rs` | Build front-end source: finds the Rust toolchain, sets up the MSVC environment (vcvars64.bat) if needed, runs `cargo build --release` |
| `kernels/` | Kernel library (128 `.Ghisprog` files): 22 standard, 27 in `llm/`, 79 in `gemm/` |
| `examples/` | `vector_add.Ghisprog`, `syntax_test.Ghisprog` |
| `tools/ghis/` | Backend tools: `llvm-mc.exe` (AMDGPU assembler), `ld.lld.exe` (HSA linker) |
| `tools/gen_*.py` | Optional kernel source generators (development only; not used at build or run time) |
| `native/hip/` | HIP runtime (`amdhip64_7.dll` and ROCm dependency DLLs) |
| `models/` | RRDB super-resolution weights (`esrgan_x4_anime.pth`, used by `ghisc rrcheck`) |
| `docs/` | `GHiSDTMP-使用手册.md`, `GHiSDTMP-编译器架构.md` (Chinese) |
| `assets/` | Icons |
| `CHANGELOG.md` / `LICENSE` / `VERSION` | Changelog / license / version |

`target/` (Rust build output), `data/ghis_cache/` (`.hsaco` cache) and `tmp/ghis/` (temporary assembly)
are created automatically when building or running.

---

## Build (requires the Rust toolchain)

```bat
ghisbuild.exe
```

is the build front-end (written in Rust, `src/bin/ghisbuild.rs`, no batch script). It locates
`cargo`, sets up the MSVC linker environment from `vcvars64.bat` when `link.exe` is not already
on `PATH`, and runs `cargo build --release` in this folder. Outputs go to `target\release\`:
`ghisc.exe`, `ghisllm.exe`, `ghisgemm.exe`, `ghisbuild.exe`.

Options: `ghisbuild --debug`, `ghisbuild check`, `ghisbuild clean`, `ghisbuild -- <cargo args>`,
`ghisbuild --help`. Set `GHIS_VCVARS` to a `vcvars64.bat` path to override MSVC detection.

`find_root()` walks up from the executable directory looking for `kernels\` (or `Cargo.toml`), so the
binaries can run straight from `target\release\`. Alternatively copy the three exes to `<any>\bin\`
alongside `kernels\`, `tools\ghis\` and `native\hip\`.

## Quick start

```bat
:: 1. Inspect the AMDGPU assembly of a kernel (no GPU required)
ghisc info examples\vector_add.Ghisprog

:: 2. Compile to a ROCm HSA code object
ghisc build examples\vector_add.Ghisprog -o out.hsaco

:: 3. Run the GPU self-test (requires a gfx1031 GPU)
ghisc selftest

:: 4. RRDB super-resolution numerical check (uses models\esrgan_x4_anime.pth)
ghisc rrcheck

:: 5. Local LLM inference (needs the Qwen3 8B Q4_K_M GGUF path)
ghisllm gen <model.gguf> --prompt "Hello" --max-new 64

:: 6. GEMM benchmark
ghisgemm kernels\gemm\sgemm_128x128x16_t16x8_v4.Ghisprog --m 4096 --n 4096 --k 4096
```

## Compilation pipeline

```
file.Ghisprog
  → tokenize()            lexer: indentation / #[workgroup(...)] attributes / comments
  → parse_program()       AST (let mut / if-elif-else / for-range / shared)
  → compile_kernel()      type check + AMDGPU gfx1031 assembly + kernel descriptor + YAML metadata
  → llvm-mc.exe           .s → .o
  → ld.lld.exe            .o → .hsaco (HSA code object)
  → Gpu::load_program()   hipModuleLoadData
  → Gpu::launch()         hipModuleLaunchKernel (highest-priority HIP stream)
```

`build_cached()` names each `.hsaco` by an FNV-1a 64-bit hash of the source bytes plus a compiler
version key and stores it in `data/ghis_cache`.

See `docs/GHiSDTMP-使用手册.md` (language reference, host API, kernel catalog) and
`docs/GHiSDTMP-编译器架构.md` (compiler and runtime internals) — both currently in Chinese.

## Measured performance (RX 6700 XT, gfx1031)

| Workload | Measured |
|---|---|
| LLM decode (Qwen3 8B Q4_K_M, HIP Graph) | ~50.5 tok/s (19.8 ms/token) |
| FP32 SGEMM (`sgemm_128x128x16_t16x8_v4`, 4096³) | 9.64 TFLOP/s |
| FP16 HGEMM (`hgemm_f16_128x128x32_t16x8`, 4096³) | 18.57 TFLOP/s |
| FP32 / FP16 peak microbenchmarks | 12.55 / 25.1 TFLOP/s |

## License

MITNC-1.0 (MIT + NO CLAUDE License); see `LICENSE` for the full text.
Third-party components: `tools/ghis/llvm-mc.exe` and `ld.lld.exe` come from ROCm LLVM
(Apache-2.0 WITH LLVM-exception); `native/hip/` is the AMD HIP runtime (MIT); each follows its
original license.

---

<a id="中文"></a>

## 中文

**GHiSDTMP**（GPU High-Speed Direct Translation Machine Programming）是面向 AMD RDNA2（gfx1031，如 RX 6700 XT）
的本地 AI 计算语言。`.Ghisprog` 源码由 GHiSDTMP 编译器**直接生成 AMDGPU gfx1031 汇编与 kernel 描述符**，经随包的
`llvm-mc` / `ld.lld` 产出 `.hsaco`，由 HIP 以最高优先级流加载执行——没有解释器、没有 JIT、没有中间翻译通道。

本目录（`Ghisprog/`）是 GHiSDTMP 的**独立开发工作区**，不依赖任何外部工作目录：
编译器源码、内核库、后端工具、HIP 运行时、文档、示例、权重全部在这里自包含。

| 项目 | 内容 |
|---|---|
| 名称 | GHiSDTMP |
| 版本 | **V0.0.1** |
| 作者 | **Linanxuanjin** |
| 架构师 | **Turlstaller** |
| 编译师 | **qingyu** |
| 开源协议 | **MITNC-1.0**（MIT + NO CLAUDE License，全文见 `LICENSE`） |

### 目录结构

| 路径 | 说明 |
|---|---|
| `src/ghis.rs` | **编译器 + HIP 运行时**（纯 Rust，零第三方 crate）：词法、语法、类型检查、AMDGPU(gfx1031) 代码生成、kernel 描述符、LLVM 工具调用与 `.hsaco` 缓存、HIP 动态加载、GPU 缓冲池、HIP Graph |
| `src/bin/ghisc.rs` | 编译器驱动：`build` / `info` / `selftest` / `bench` / `rrcheck` / `peak` |
| `src/bin/llm.rs` | `ghisllm` 本地 LLM 推理引擎（GGUF：Qwen3 8B Q4_K_M） |
| `src/bin/gemm.rs` | `ghisgemm` GEMM 数值校验与基准（SGEMM / HGEMM） |
| `src/bin/ghis_rrdb.rs` | GHiSDTMP 版 RRDBNet 超分推理后端（`GhisNet`） |
| `src/bin/pth.rs` | 纯 Rust 的 `.pth`（zip + pickle）权重读取器 |
| `Cargo.toml` / `ghisbuild.exe` | 独立 crate 清单与 Rust 构建前端 `ghisbuild`（四个 bin：`ghisc` / `ghisllm` / `ghisgemm` / `ghisbuild`） |
| `src/bin/ghisbuild.rs` | 构建前端源码：定位 Rust 工具链、必要时从 vcvars64.bat 取 MSVC 环境、执行 `cargo build --release` |
| `kernels/` | 内核库（128 个 `.Ghisprog`）：标准 22、`llm/` 27、`gemm/` 79 |
| `examples/` | 示例：`vector_add.Ghisprog`、`syntax_test.Ghisprog` |
| `tools/ghis/` | 后端工具：`llvm-mc.exe`（AMDGPU 汇编器）、`ld.lld.exe`（HSA 链接器） |
| `tools/gen_*.py` | 可选的内核源码生成脚本（开发期用，不参与编译和运行） |
| `native/hip/` | HIP 运行时（`amdhip64_7.dll` 及 ROCm 依赖 DLL） |
| `models/` | RRDB 超分权重（`esrgan_x4_anime.pth`，供 `ghisc rrcheck` 使用） |
| `docs/` | `GHiSDTMP-使用手册.md`、`GHiSDTMP-编译器架构.md`（中文） |
| `assets/` | 图标 |
| `CHANGELOG.md` / `LICENSE` / `VERSION` | 更新日志 / 许可证 / 版本 |

构建或运行时会自动生成 `target/`（Rust 构建产物）、`data/ghis_cache/`（`.hsaco` 缓存）、`tmp/ghis/`（临时汇编）。

### 构建（需要 Rust 工具链）

```bat
ghisbuild.exe
```

构建前端（Rust 写成，`src/bin/ghisbuild.rs`，没有批处理脚本）：定位 `cargo`，若 `link.exe` 不在 `PATH`
上则从 `vcvars64.bat` 取 MSVC 链接器环境，然后在本目录执行 `cargo build --release`。产物在
`target\release\`：`ghisc.exe`、`ghisllm.exe`、`ghisgemm.exe`、`ghisbuild.exe`。

选项：`ghisbuild --debug`、`ghisbuild check`、`ghisbuild clean`、`ghisbuild -- <cargo 参数>`、
`ghisbuild --help`。设 `GHIS_VCVARS` 可指定 `vcvars64.bat` 路径覆盖自动探测。

`find_root()` 从 exe 所在目录向上查找 `kernels\`（或 `Cargo.toml`）来确定项目根目录，
所以可直接从 `target\release\ghisc.exe` 运行；也可把三个 exe 复制到 `<任意目录>\bin\`，且该目录下需有
`kernels\`、`tools\ghis\`、`native\hip\`。

### 快速开始

```bat
:: 1. 查看一个内核编译出的 AMDGPU 汇编（不需要显卡）
ghisc info examples\vector_add.Ghisprog

:: 2. 编译为 ROCm HSA 机器码
ghisc build examples\vector_add.Ghisprog -o out.hsaco

:: 3. 在 GPU 上运行自检（需要 gfx1031 显卡）
ghisc selftest

:: 4. RRDB 超分数值对照（使用 models\esrgan_x4_anime.pth）
ghisc rrcheck

:: 5. 本地 LLM 推理（需要 Qwen3 8B Q4_K_M GGUF 路径）
ghisllm gen <model.gguf> --prompt "你好" --max-new 64

:: 6. GEMM 基准
ghisgemm kernels\gemm\sgemm_128x128x16_t16x8_v4.Ghisprog --m 4096 --n 4096 --k 4096
```

### 编译管线

```
file.Ghisprog
  → tokenize()            词法：缩进 / #[workgroup(...)] 属性 / 注释
  → parse_program()       AST（支持 let mut / if-elif-else / for-range / shared）
  → compile_kernel()      类型检查 + AMDGPU gfx1031 汇编 + kernel 描述符 + YAML 元数据
  → llvm-mc.exe           .s → .o
  → ld.lld.exe            .o → .hsaco（HSA 代码对象）
  → Gpu::load_program()   hipModuleLoadData
  → Gpu::launch()         hipModuleLaunchKernel（最高优先级 HIP 流）
```

`build_cached()` 以「源码字节 + 编译器版本键」的 FNV-1a 64 位哈希为文件名，把 `.hsaco` 缓存到 `data/ghis_cache`。

详见 `docs/GHiSDTMP-使用手册.md`（语言参考、宿主 API、内核清单）与 `docs/GHiSDTMP-编译器架构.md`（编译器与运行时内部结构）。

### 性能实测（RX 6700 XT，gfx1031）

| 项目 | 实测 |
|---|---|
| LLM decode（Qwen3 8B Q4_K_M，HIP Graph） | ~50.5 tok/s（19.8 ms/token） |
| FP32 SGEMM（`sgemm_128x128x16_t16x8_v4`，4096³） | 9.64 TFLOP/s |
| FP16 HGEMM（`hgemm_f16_128x128x32_t16x8`，4096³） | 18.57 TFLOP/s |
| FP32 / FP16 峰值微基准 | 12.55 / 25.1 TFLOP/s |

### 许可

MITNC-1.0（MIT + NO CLAUDE License），全文见 `LICENSE`。
第三方组件：`tools/ghis/llvm-mc.exe`、`ld.lld.exe` 来自 ROCm LLVM（Apache-2.0 WITH LLVM-exception）；
`native/hip/` 为 AMD HIP 运行时（MIT），各自遵循其原始许可证。
