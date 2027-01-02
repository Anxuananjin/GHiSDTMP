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
| Version | **V0.0.4** |
| Author | **Linanxuanjin** |
| Architect | **Turlstaller** |
| Compiler engineer | **qingyu** |
| License | **MITNC-1.0** (MIT + NO CLAUDE License, see `LICENSE`) |

---

## Layout

| Path | Description |
|---|---|
| `src/lib.rs` | Crate root `ghisdtmp` (pure Rust, zero third-party crates): layer modules + facade re-exports (see `docs/GHiSDTMP-分层架构.md`) |
| `src/lang/` (lexer / ast / parser) | **L1 language front end**: tokens → AST → typed AST (pure; no I/O, no GPU) |
| `src/compile/` (codegen / driver) | **L2 compiler**: AMDGPU (gfx1031) codegen + kernel descriptor; `llvm-mc` / `ld.lld` → `.hsaco`; `.hsaco` cache |
| `src/runtime/` (hip / buffer / program) | **L3 HIP runtime**: dynamic `amdhip64` loading, highest-priority stream, GPU buffer pool, kernel launch, HIP Graph |
| `src/sched/mod.rs` | **L4 scheduling API**: weight classification (`WeightClass` / `Weight`), `Task`, `Scheduler`, `DispatchRecord` (see `docs/GHiSDTMP-调度API.md`) |
| `src/rdna3.rs` | **L5 RDNA3 verification**: WMMA fragment-layout simulator (f16 → f32 reference, no GPU) |
| `src/kernel.rs` | L0 contract: `KernelInfo` produced by the compiler and consumed by the runtime |
| `src/host.rs` | L0: workspace discovery (`find_root` / `find_tools`) |
| `src/rrdb.rs` / `src/pth.rs` | Application backends: RRDBNet (`GhisNet`) and the pure-Rust `.pth` weight reader |
| `src/bin/ghisc.rs` | Compiler driver: `build` / `info` / `selftest` / `bench` / `rrcheck` / `peak` / `wmma-selftest` / `sched` |
| `src/llm/mod.rs` | `ghisllm` local LLM inference engine (GGUF: Qwen3 8B Q4_K_M); `src/bin/llm.rs` is a 5-line CLI shell |
| `src/bin/gemm.rs` | `ghisgemm` GEMM correctness check and benchmark (SGEMM / HGEMM) |
| `Cargo.toml` / `ghisbuild.exe` | Standalone crate manifest and the Rust build front-end `ghisbuild` (bins: `ghisc` / `ghisllm` / `ghisgemm` / `ghisbuild`) |
| `src/bin/ghisbuild.rs` | Build front-end source: finds the Rust toolchain, sets up the MSVC environment (vcvars64.bat) if needed, runs `cargo build --release` |
| `kernels/` | Kernel library (128 `.Ghisprog` files): 22 standard, 27 in `llm/`, 79 in `gemm/` |
| `examples/` | `vector_add.Ghisprog`, `syntax_test.Ghisprog` |
| `tools/ghis/` | Backend tools: `llvm-mc.exe` (AMDGPU assembler), `ld.lld.exe` (HSA linker) |
| `tools/gen_*.py` | Optional kernel source generators (development only; not used at build or run time) |
| `native/hip/` | HIP runtime (`amdhip64_7.dll` and ROCm dependency DLLs) |
| `models/` | RRDB super-resolution weights (`esrgan_x4_anime.pth`, used by `ghisc rrcheck`) |
| `docs/` | `GHiSDTMP-使用手册.md`, `GHiSDTMP-编译器架构.md`, `GHiSDTMP-分层架构.md`, `GHiSDTMP-调度API.md` (Chinese), `GHiSDTMP-性能报告.md` (bilingual) |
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

:: 7. Offline RDNA3 (gfx1100) WMMA verification (no gfx1100 hardware needed)
ghisc wmma-selftest

:: 8. Scheduling API demo (weight classification + weighted dispatch)
ghisc sched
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
| LLM decode (DeepSeek R1 0528 Qwen3 8B Q4_K_M, HIP Graph) | **48.1 tok/s** pure forward (20.78 ms/token); 45.4 tok/s end-to-end (`gen`, 64 token) |
| LLM batch prefill (86-token prompt, 8-token batch) | **123.6 tok/s** (46.9 tok/s with batch off) |
| LLM prefill (881-token prompt, v0.0.4) | **92.9 tok/s** (9.49 s) |
| FP32 SGEMM (`sgemm_128x128x16_t16x8_v5`, 4096³) | **11.29 TFLOP/s** |
| FP16 HGEMM (`hgemm_f16_128x128x32_t16x8_v4 --f16in 1`, 4096³) | **21.35 TFLOP/s** |
| FP32 / FP16 peak microbenchmarks (v0.0.4) | 12.55 / 24.66 TFLOP/s |

Backend comparison (same GGUF, greedy, 2027-01-02; see `docs/GHiSDTMP-性能报告.md` §2.5–2.6):

| Backend | Decode (tok/s) | Prefill (tok/s) |
|---|---|---|
| Ollama 0.40.23 — Vulkan | 54.6 | 487.9 (883-token prompt) |
| Native ROCm (Ollama `rocm_v7_1` / HIP SDK 7.2.1) | unavailable on gfx1031 | unavailable on gfx1031 |
| **GhiSDTMP v0.0.4** | 45.4 end-to-end / 48.1 pure forward | 92.9 (881-token prompt) |

![v0.0.4 runtime comparison: Vulkan vs ROCm vs Ghi](docs/charts/perf_v0.0.4_runtime.png)

![v0.0.4 Ghi GEMM vs peak](docs/charts/perf_v0.0.4_gemm.png)

![v0.0.4 RDNA3 WMMA modeled comparison](docs/charts/perf_v0.0.4_rdna3_wmma.png)

Native ROCm could not be loaded on this gfx1031 card (`no ROCm-capable device is detected`; HIP SDK
`hipInfo.exe` and the ROCm `llama-server.exe` both exit `0xC0000005`), so it is drawn as unavailable.
RDNA3 (gfx1100) WMMA numbers are analytic roofline-model predictions (`tools/sim_wmma_perf.py`) — this
gfx1031 card has no WMMA instruction. Charts: `tools/make_perf_chart_v004.py`. Details: `docs/GHiSDTMP-性能报告.md` (English + 中文).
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
| 版本 | **V0.0.4** |
| 作者 | **Linanxuanjin** |
| 架构师 | **Turlstaller** |
| 编译师 | **qingyu** |
| 开源协议 | **MITNC-1.0**（MIT + NO CLAUDE License，全文见 `LICENSE`） |

### 目录结构

| 路径 | 说明 |
|---|---|
| `src/lib.rs` | crate 根 `ghisdtmp`（纯 Rust，零第三方 crate）：层模块 + 门面 re-export（详见 `docs/GHiSDTMP-分层架构.md`） |
| `src/lang/`（lexer / ast / parser） | **L1 语言前端**：词法 → AST → 类型化 AST（纯函数，无 I/O、无 GPU） |
| `src/compile/`（codegen / driver） | **L2 编译器**：AMDGPU(gfx1031) 代码生成 + kernel 描述符；`llvm-mc` / `ld.lld` → `.hsaco`；`.hsaco` 缓存 |
| `src/runtime/`（hip / buffer / program） | **L3 HIP 运行时**：动态加载 `amdhip64`、最高优先级流、GPU 缓冲池、kernel 启动、HIP Graph |
| `src/sched/mod.rs` | **L4 语言调度 API**：权重分类（`WeightClass` / `Weight`）、`Task`、`Scheduler`、`DispatchRecord`（详见 `docs/GHiSDTMP-调度API.md`） |
| `src/rdna3.rs` | **L5 RDNA3 验证**：WMMA fragment 布局模拟器（f16 → f32 参考，无 GPU） |
| `src/kernel.rs` | L0 契约：`KernelInfo`（编译器产出、运行时消费） |
| `src/host.rs` | L0：工作区定位（`find_root` / `find_tools`） |
| `src/rrdb.rs` / `src/pth.rs` | 应用后端：RRDBNet（`GhisNet`）与纯 Rust 的 `.pth` 权重读取器 |
| `src/bin/ghisc.rs` | 编译器驱动：`build` / `info` / `selftest` / `bench` / `rrcheck` / `peak` / `wmma-selftest` / `sched` |
| `src/llm/mod.rs` | `ghisllm` 本地 LLM 推理引擎（GGUF：Qwen3 8B Q4_K_M）；`src/bin/llm.rs` 只剩 5 行 CLI 壳 |
| `src/bin/gemm.rs` | `ghisgemm` GEMM 数值校验与基准（SGEMM / HGEMM） |
| `Cargo.toml` / `ghisbuild.exe` | 独立 crate 清单与 Rust 构建前端 `ghisbuild`（四个 bin：`ghisc` / `ghisllm` / `ghisgemm` / `ghisbuild`） |
| `src/bin/ghisbuild.rs` | 构建前端源码：定位 Rust 工具链、必要时从 vcvars64.bat 取 MSVC 环境、执行 `cargo build --release` |
| `kernels/` | 内核库（128 个 `.Ghisprog`）：标准 22、`llm/` 27、`gemm/` 79 |
| `examples/` | 示例：`vector_add.Ghisprog`、`syntax_test.Ghisprog` |
| `tools/ghis/` | 后端工具：`llvm-mc.exe`（AMDGPU 汇编器）、`ld.lld.exe`（HSA 链接器） |
| `tools/gen_*.py` | 可选的内核源码生成脚本（开发期用，不参与编译和运行） |
| `native/hip/` | HIP 运行时（`amdhip64_7.dll` 及 ROCm 依赖 DLL） |
| `models/` | RRDB 超分权重（`esrgan_x4_anime.pth`，供 `ghisc rrcheck` 使用） |
| `docs/` | `GHiSDTMP-使用手册.md`、`GHiSDTMP-编译器架构.md`、`GHiSDTMP-分层架构.md`、`GHiSDTMP-调度API.md`（中文）、`GHiSDTMP-性能报告.md`（中英） |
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

:: 7. 离线 RDNA3（gfx1100）WMMA 验证（不需要 gfx1100 硬件）
ghisc wmma-selftest

:: 8. 调度 API 演示（权重分类 + 按权重发射）
ghisc sched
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
| LLM decode（DeepSeek R1 0528 Qwen3 8B Q4_K_M，HIP Graph） | **48.1 tok/s** 纯前向（20.78 ms/token）；45.4 tok/s 端到端（`gen`，64 token） |
| LLM 批量 prefill（86 token prompt，8 token 一批） | **123.6 tok/s**（关闭批处理 46.9 tok/s） |
| LLM prefill（881 token 提示，v0.0.4） | **92.9 tok/s**（9.49 s） |
| FP32 SGEMM（`sgemm_128x128x16_t16x8_v5`，4096³） | **11.29 TFLOP/s** |
| FP16 HGEMM（`hgemm_f16_128x128x32_t16x8_v4 --f16in 1`，4096³） | **21.35 TFLOP/s** |
| FP32 / FP16 峰值微基准（v0.0.4） | 12.55 / 24.66 TFLOP/s |

后端对比（同一 GGUF，贪心，2027-01-02；详见 `docs/GHiSDTMP-性能报告.md` §2.5–2.6）：

| 后端 | Decode（tok/s） | Prefill（tok/s） |
|---|---|---|
| Ollama 0.40.23 — Vulkan | 54.6 | 487.9（883 token 提示） |
| 原生 ROCm（Ollama `rocm_v7_1` / HIP SDK 7.2.1） | gfx1031 上不可用 | gfx1031 上不可用 |
| **GhiSDTMP v0.0.4** | 45.4 端到端 / 48.1 纯前向 | 92.9（881 token 提示） |

![v0.0.4 运行时对比：Vulkan / ROCm / Ghi](docs/charts/perf_v0.0.4_runtime.png)

![v0.0.4 Ghi GEMM 对比峰值](docs/charts/perf_v0.0.4_gemm.png)

![v0.0.4 RDNA3 WMMA 对比测试](docs/charts/perf_v0.0.4_rdna3_wmma.png)

原生 ROCm 在本机 gfx1031 上无法加载设备（`no ROCm-capable device is detected`；HIP SDK `hipInfo.exe`
与 ROCm `llama-server.exe` 均以 `0xC0000005` 退出），因此图中标为不可用而非 0。RDNA3（gfx1100）WMMA
数值为解析屋顶线模型预测（`tools/sim_wmma_perf.py`），本机 gfx1031 无 WMMA 指令。图表由 `tools/make_perf_chart_v004.py` 生成。
详见 `docs/GHiSDTMP-性能报告.md`（英文 + 中文）。
### 许可

MITNC-1.0（MIT + NO CLAUDE License），全文见 `LICENSE`。
第三方组件：`tools/ghis/llvm-mc.exe`、`ld.lld.exe` 来自 ROCm LLVM（Apache-2.0 WITH LLVM-exception）；
`native/hip/` 为 AMD HIP 运行时（MIT），各自遵循其原始许可证。
