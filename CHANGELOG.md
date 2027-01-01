# 更新日志

## V0.0.1

首个公开版本：面向 AMD RDNA2（gfx1031）的本地 AI 计算语言 GHiSDTMP。

### 语言与编译器
- `.Ghisprog` 源语言：类型化内核函数（`u32` / `f32` / `bool` / `ptr<T>`）、`shared` 共享内存数组、
  `let` / `let mut`、`if` / `elif` / `else`、`for i in range(...)`、`barrier()`、`and/or/not`、`as` 转换。
- 编译器（`src/ghis.rs`，纯 Rust，零第三方 crate）直接把源码编译成 AMDGPU gfx1031 汇编与 kernel
  描述符；经随包的 `llvm-mc` / `ld.lld` 生成 `.hsaco`，由 HIP 加载执行，无解释器 / JIT 中间层。
- 代码生成：uniform 标量分析（标量分支、循环边界）、惰性精确 `s_waitcnt` 等待、共享/全局访存立即数
  偏移折叠、`ld2`/`ld4` 向量访存（LDS 与全局）、最后使用即回收寄存器。
- 内置函数：`abs min max sqrt rcp floor ceil trunc rndne fma pack_f16 dot2 dot4 pk_fma bits_f32 bits_u32
  exp2 to_i32 to_f32_i32 len` 等。
- 编译结果按「源码 + 编译器版本键」哈希缓存到 `data/ghis_cache/`。

### 运行时
- 动态加载 `native/hip/amdhip64_7.dll`，全部 GPU 内核在**最高优先级 HIP 流**上执行。
- GPU 缓冲池（按大小分桶复用，上限 `GHISDTMP_POOL_BYTES`，默认 4 GiB）。
- HIP Graph 捕获 / 实例化 / 回放（`begin_capture` / `end_capture` / `graph_launch`）。

### 内核库（共 128 个 `.Ghisprog`）
- 标准内核 22 个：`conv3x3`（fp32）与 `conv3x3h`（fp16）各 5 个变体、`upsample2x*`、`scale_add`、
  `lrelu`、`vector_add`、`fill` / `condfill`、`syntax_test`、峰值微基准 `fma_peak` / `dot_peak` /
  `pkfma_peak` / `dotloop`。
- LLM 内核 27 个（`kernels/llm/`）：Q4_K / Q6_K / F16 GEMV（int8 `dot4` / f16 `dot2`）、Q8 量化、
  融合 RoPE+KV 写入、解码注意力、RMSNorm、SiLU·mul、embedding 反量化，以及批处理（prefill）内核。
- GEMM 内核 79 个（`kernels/gemm/`）：SGEMM（`v_fma_f32`，含 v4 全局双缓冲）与 HGEMM（f32 与
  native f16 输入，`v_dot2_f32_f16`）。

### 工具
- `ghisc`：`build` / `info` / `selftest` / `bench` / `rrcheck` / `peak`。
- `ghisllm`：GGUF 本地推理（Qwen3 8B Q4_K_M）；RX 6700 XT 上解码约 50 tok/s（19.8 ms/token，HIP Graph）。
- `ghisgemm`：GEMM 数值校验与 4096³ 基准——SGEMM 9.64 TFLOP/s、HGEMM native f16 18.57 TFLOP/s。
- `ghisbuild`：Rust 构建前端（`src/bin/ghisbuild.rs`，取代批处理）：`ghisbuild [--debug] [check|clean] [-- cargo 参数]`，
  自动定位 cargo，Windows 下 `link.exe` 不在 PATH 时自动从 `vcvars64.bat`（vswhere / 标准安装目录 / `GHIS_VCVARS`）注入 MSVC 环境。

### 数值验证
- `ghisc selftest` 全部内核 `max_diff = 0.000000`（ALL PASS）。
- `ghisgemm` 对照 f64 参考：SGEMM worst 2.075e-3（f32 累加误差量级），HGEMM f16 worst 1.16e-3。
- `ghisllm` 对照 CPU 参考：embed 0.000000e0、Q4_K worst 1.0e-6、RMSNorm 2.2e-8；首 token top-1 与
  Ollama 一致。

### 文档
- `docs/GHiSDTMP-使用手册.md`（语言参考、内存模型、宿主 API、内核清单、LLM / GEMM 章节）。
- `docs/GHiSDTMP-编译器架构.md`（编译器与运行时内部结构）。
- `src/` 完整 Rust 源码与构建前端 `ghisbuild`（`ghisbuild.exe` 重建 `ghisc` / `ghisllm` / `ghisgemm` / `ghisbuild`）。
