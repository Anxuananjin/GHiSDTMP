# 更新日志

## V0.0.2

### Batch prefill（M1，唯一 P0）
- 修复 `rope_qkv` / `rope_qkv_b` 的 RoPE(K) 配对错误：旧实现 64 个 lane 全做 pair `(2t,2t+64)`，
  t≥32 时 `k[kb2+64+2t]` 越界写到下一个 head，且 KV 缓存 word 32..63（dim 64..127）从未写入；
  改为仅 `t < 32` 运行，lane t 负责 pair `(2t,2t+64)` + `(2t+1,2t+65)`，写入 4 个旋转值与
  `cache[..+t]` / `cache[..+t+32]` 两个 f16x2 word；批处理与单 token 内核同布局。
- `ghisllm pcheck` 新增逐元素 CPU 参考（rotate_half 配对 i,i+64，含 f16 KV 校验）。
  修复后全部 worst = 0.000e0：q / v / down / embed_b / rope q,k,kv_f16 / rmsnorm / attn_batch /
  q6k down / o(add_res)；端到端 logits batch-vs-decode worst 0.000e0，top1 一致（2977）。
- prefill 实测（DeepSeek R1 0528 Qwen3 8B Q4_K_M，RX 6700 XT）：86 token prompt **123.6 tok/s**
  （关批处理 46.9）；22 token prompt 78.9 vs 40.9 tok/s；decode ~48–49 tok/s 不退化。

### GEMM（M2，限时冲刺；仅改内核 + autotune 脚本）
- 新生成器 `tools/gen_gemm_sprint.py`：SGEMM v5（`ld4` 16B 全局 staging + 下一 k-tile 预取 +
  单 B 基址寄存器）与 HGEMM f16 v4（native f16x2 输入 + 同款预取流水线）。
- 新 `tools/autotune_gemm.py`：按 tile 形状批量生成 / 编译 / 计时排序。
- 4096³：**SGEMM 10.76 TFLOP/s**（`sgemm_128x128x16_t16x8_v5`，此前 9.64/9.76）、
  **HGEMM native f16 20.28 TFLOP/s**（`hgemm_f16_128x128x32_t16x8_v4`，此前 18.57）。
  实测峰值 12.36 / 24.89 TFLOP/s，指令发射上界 10.95 T，已到 98%。
- 内核库清理：移除不能编译的残留内核；gemm 85 个、llm 27 个、标准 24 个（共 136 个 `.Ghisprog`）。

### GGUF 模型抽象（M3）
- `ghisllm` 新增 `ModelSpec`：从 GGUF 元数据读取架构超参（block_count / embedding_length /
  feed_forward_length / head_count / key_length / rope 等）与张量名映射（`blk.{l}.…`），
  `has_qk_norm` 按张量存在性判断；入口横幅显示 `general.name`。
- 验证模型 `general.name = DeepSeek R1 0528 Qwen3 8B`（Qwen3 架构，Q4_K_M）加载 / 前向 / 生成通过。

### 文档
- 新增 `docs/GHiSDTMP-性能报告.md`（中英）：实测数据 + 指令构成 + 复现命令。
- README 英/中更新到 V0.0.2 数据；CHANGELOG 本条目。

## V0.0.1

首个公开版本：面向 AMD RDNA2（gfx1031）的本地 AI 计算语言 GHiSDTMP。

### 架构（分层解耦）
- 单文件 `src/ghis.rs`（4691 行，被 3 个 bin `#[path]` 各包含一遍）拆成 `ghisdtmp` 库的分层模块：
  `src/lang/`（L1：lexer / ast / parser）、`src/compile/`（L2：codegen / driver）、
  `src/runtime/`（L3：hip / buffer / program）、`src/kernel.rs` + `src/host.rs`（L0 契约与路径）；
  `ghis_rrdb.rs` / `pth.rs` 从 `src/bin/` 移到库的 `rrdb`、`pth` 模块。
- 各 bin 通过 `use ghisdtmp::<层>::…` 显式依赖所需层（不再 `#[path = "../ghis.rs"] mod ghis;`）。
- 依赖方向：`lang` 纯函数；`compile → lang + kernel`；`runtime → kernel`（不依赖编译器）；
  `host` / `kernel` 无内部依赖。详见 `docs/GHiSDTMP-分层架构.md`。

### 修复（batch prefill）
- `rope_qkv` / `rope_qkv_b` 的 RoPE(K) 配对错误：旧实现令全部 64 个 lane 处理 pair `(2t, 2t+64)`，
  导致 t≥32 时 `k[kb2+64+2t]` 越界写到下一个 head，且 KV 缓存 K/V 的 word 32..63（dim 64..127）从未写入；
  现在只让 `t < 32` 运行，lane `t` 负责 pair `(2t,2t+64)` 与 `(2t+1,2t+65)` 两对，写满 4 个旋转后的值以及
  `cache[..+t]`、`cache[..+t+32]` 两个 f16x2 word。批量内核与单 token 内核共用同一布局：
  KV word `t` = dims (2t, 2t+1)，word `32+t` = dims (64+2t, 64+2t+1)。
- `ghisllm pcheck` 增加 CPU 参考（rotate_half 配对 i,i+64）逐元素校验；修复后全部 worst = 0.000e0：
  q/k/kv_f16、e2e logits（batch vs decode）top1 一致（2977）、attn_batch、rmsnorm、embed_b、o、down。
- prefill 实测（Qwen3 8B Q4_K_M，RX 6700 XT）：86 token prompt 走 batch 内核 **123.6 tok/s**
  （关闭批处理 46.9 tok/s，2.6×）；22 token prompt 78.9 vs 40.9 tok/s；decode 约 48–49 tok/s（未退化）。

### 语言与编译器
- `.Ghisprog` 源语言：类型化内核函数（`u32` / `f32` / `bool` / `ptr<T>`）、`shared` 共享内存数组、
  `let` / `let mut`、`if` / `elif` / `else`、`for i in range(...)`、`barrier()`、`and/or/not`、`as` 转换。
- 编译器（`src/compile/`，纯 Rust，零第三方 crate）直接把源码编译成 AMDGPU gfx1031 汇编与 kernel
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
- `docs/GHiSDTMP-分层架构.md`（分层总览、依赖矩阵、模块清单与依赖规则）。
- `src/` 完整 Rust 源码与构建前端 `ghisbuild`（`ghisbuild.exe` 重建 `ghisc` / `ghisllm` / `ghisgemm` / `ghisbuild`）。
