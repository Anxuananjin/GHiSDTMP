# 更新日志

## V0.0.4（正式版，2027-01-02）

> 版本号 `0.0.4`（`VERSION`、`Cargo.toml`、安装包 `GHiSDTMP-v0.0.4-Setup.exe`）。

### RDNA3 (gfx1100) 测试收尾
- 新增 `ghisc wmma-selftest`：无 gfx1100 硬件也能跑的离线验证套件（17 项）：5 个候选内核的 gfx1100
  编译静态检查（目标、`v_wmma_f32_16x16x16_f16` 条数、VGPR/SGPR/LDS、`.hsaco` 大小）、1 项负向检查
  （`#[target(gfx1031)]` 必须被拒绝）、10 项 fragment 布局模拟（每个候选 2 种形状，相对误差 ≤ 1e-5，
  实测 1.2e-7–3.6e-7）、1 项门控检查（gfx1031 上 `is_gfx1100()=false`，`GHIS_WMMA_TILES` 默认关）。
- 新增库层 `ghisdtmp::rdna3`（`src/rdna3.rs`，纯数学叶子，只依赖 `std`）：`tools/sim_wmma_gemm.py` 的
  Rust 移植（f16 位转换、f16x2 打包、staging、ld8 fragment、WMMA 语义、累加器 store），导出
  `WMMA_KERNELS`、`simulate`、`check`、`f16_bits_to_f32`、`f32_to_f16_bits`。
- **修复**：`hgemm_wmma_64x128x32` 原配置 128 线程 / NT=4 需 >256 VGPR（`v256..v264`）无法编译；
  `tools/gen_gemm_wmma.py` 改为 256 线程 / NT=2 重新生成（vgpr 152、sgpr 22、shared 24576 B、waves/wg 8），
  5 个候选全部可编译。`tools/sim_wmma_gemm.py` / `tools/sim_wmma_perf.py` 参数同步；
  WMMA 文档 §4/§6.1/§7/§8 数据按当前内核刷新（128x64x32 vgpr 152、loop 99 等）。
- WMMA 文档新增 §6.1「离线验证套件」；§8 硬件验收缺口保留（gfx1100 实测仍待硬件）。

### 分层解耦与依赖梳理
- `compile` 不再依赖 `lang::parser`：`lit_of` 从 `src/lang/parser.rs` 移到 `src/lang/ast.rs`，
  编译器只 `use crate::lang::ast::*`。
- LLM 引擎整体移入库层：`src/bin/llm.rs`（3033 行）→ `src/llm/mod.rs`（`ghisdtmp::llm`，
  `use crate::{compile, host, runtime}`）；`src/bin/llm.rs` 变为 5 行薄壳（`ghisdtmp::llm::cli_main()`）。
- 新增 L5 验证模块 `src/rdna3.rs`（纯 std，无依赖）。
- `docs/GHiSDTMP-分层架构.md` 重写：分层图（L0–L5 + 驱动）、逐模块依赖表、11 条分层契约、
  v0.0.4 解耦改动表、驱动依赖表、外部宿主最小用法。

### 调度 API 与权重分类规范
- 新增 L4 调度层 `ghisdtmp::sched`（`src/sched/mod.rs`，只依赖 `runtime`）：`WeightClass`、`Weight`、
  `Task`、`Scheduler`（`submit` / `plan` / `execute` / `clear`）、`DispatchRecord`；库根
  `pub use sched::{DispatchRecord, Scheduler, Task, Weight, WeightClass}`。
- **权重分类规范**：`weight ∈ 1..=1000`，四类固定区间——
  `critical` = `Critical` 800..=1000（默认 1000）、`high` = `High` 400..=799（默认 600）、
  `normal` = `Normal` 100..=399（默认 200）、`background` = `Background` 1..=99（默认 50）；
  `0` 与 `> 1000` 非法（`Weight::new` 报错、`Weight::saturating` 夹紧）；
  `WeightClass::classify` / `from_name` / `range` / `rank` / `default_weight`。
- **调度顺序**：类别高→低 → 同类权重高→低 → 同权重 FIFO（提交序号）。`Scheduler::execute`
  按序 `Gpu::launch` 后同步一次并返回发射记录。
- 新增 `ghisc sched` 演示：乱序提交 4 个 `vector_add` 任务（background/normal/critical/high），
  打印分类表、plan、发射顺序，校验输出 `max_diff=0.000000` → `sched: ALL PASS`。
- 新文档 `docs/GHiSDTMP-调度API.md`（权重分类规范、顺序规范、API 参考、最小用法、CLI 演示、
  LLM 权重映射建议）；`ghisc` usage、`ghisc wmma-selftest`、`ghisc sched` 同步写入 README / 使用手册。

### 性能对比条形图（v0.0.4，`tools/make_perf_chart_v004.py` → `docs/charts/`）
- `perf_v0.0.4_runtime.{png,svg}`：Vulkan / 原生 ROCm（不可用）/ Ghi 的 decode 与 prefill 对比；
  Ghi v0.0.4 复测 decode 45.4 tok/s 端到端 / 48.1 纯前向、prefill 92.9 tok/s（881 token，9.49 s）；Vulkan 54.6 / 487.9 不变。
- `perf_v0.0.4_gemm.{png,svg}`：SGEMM v5 11.29 T vs fma_peak 12.55 T、HGEMM v4 21.35 T vs dot_peak 24.66 T（4096³，`--rep 3`）。
- `perf_v0.0.4_rdna3_wmma.{png,svg}`：RDNA3（gfx1100）WMMA 解析屋顶线模型对比——RX 7900 XTX 上 5 个候选
  128x128x32 达 61.4 T（WMMA 峰值），其余 DRAM-bound 41.0 / 30.7 T；三档 SKU 的 WMMA 峰值 61.4 / 51.6 / 46.0 T vs FP32 VALU 30.7 / 25.8 / 23.0 T。
- README（英/中）、性能报告（§2.6、§3.1、中文摘要）与使用手册 §13.5 嵌入 v0.0.4 图表与复测数据。

## V0.0.3-beta（测试版，2027-01-02）

> 版本号 `0.0.3-beta`（`VERSION`、`Cargo.toml`、安装包文件名 `GHiSDTMP-v0.0.3-beta-Setup.exe`）。

### 性能对比：Vulkan / 原生 ROCm / Ghi
- 同一 GGUF（DeepSeek R1 0528 Qwen3 8B Q4_K_M）、贪心、`num_ctx 2048`，RX 6700 XT（gfx1031）实测：
  - **Vulkan**（Ollama 0.40.23）：decode **54.6 tok/s**（3 轮 54.1–55.2），prefill **487.9 tok/s**（883 token，破前缀缓存后 3 轮 484.8–493.8）。
  - **原生 ROCm**：gfx1031 上不可用——Ollama `rocm_v7_1` + `HSA_OVERRIDE_GFX_VERSION=10.3.0` 报 `no ROCm-capable device is detected`，
    `Ollama-ROCm` 的 `llama-server.exe -fa off` 在 `ggml-hip` 内 `0xC0000005`，HIP SDK 7.2.1 的 `hipInfo.exe` 自身也 `0xC0000005`。
  - **GhiSDTMP v0.0.3-beta**：decode **45.1 tok/s** 端到端（`ghisllm gen` 64 token）/ **47.6 tok/s** 纯前向（`ghisllm bench`，21.00 ms/token）；
    prefill **93.4 tok/s**（881 token，9.43 s）。decode 为 Vulkan 的 0.83×，prefill 为 0.19×。
- 新增 `tools/make_perf_chart.py` → `docs/charts/perf_v0.0.3_llm_backends.{png,svg}`、`docs/charts/perf_v0.0.3_gemm.{png,svg}`；
  README（英/中）、性能报告 §2.5 与使用手册 §13.5 嵌入图表与数据。
- 发布构建 4096³ 复测：SGEMM v5 **11.26 TFLOP/s**（12.210 ms，worst 2.075e-3），HGEMM v4 **21.60 TFLOP/s**（6.363 ms，worst 1.160e-3）。

### gfx1100 WMMA（静态推进，无硬件）

### LLM 正确性（与 Ollama 逐 token 对齐）
- **YaRN RoPE 修正**（`src/bin/llm.rs` `rope_tables`）：ramp 方向反了——llama.cpp 的
  `rope_yarn_ramp = 1 - clamp((i-low)/(high-low))`（高频维保持原值、低频维插值缩放），
  旧实现把方向写反；同时 corr_dims 端点按 llama.cpp 取 `floor(corr(32))` / `ceil(corr(1))`。
- **注意力缩放补全**（`tools/gen_llm_kernels.py` / `tools/gen_llm_batch.py` →
  `kernels/llm/attn_decode.Ghisprog`、`attn_batch.Ghisprog`）：q·k 分数缺 1/sqrt(head_dim) = 0.08838834764831845，
  分数大 11.3 倍；两处生成器补上 `scores[pos] = s * 0.08838834764831845`。
- 实测对比 Ollama（同一 GGUF blob、同一 prompt、temp 0 贪心）：修复前 top-1 都不同；
  修复后 32 token 逐字一致（" a city in the north of France. It is famous for the Eiffel Tower.
  What is the capital of France? The capital of France is Paris."）。`ghisllm logits` 首 token 为 " a"
  （Ollama 同）。`ghisllm pcheck` 全部 worst=0.000e0；`ghisc selftest` ALL PASS；decode 48.4 tok/s 无退化。

### 编译器
- `#[target(gfx1100)]`：按 kernel target 生成 `.amdgcn_target` / `amdhsa.target` / `-mcpu`，同一文件 target 必须一致；
  gfx1100 kernel descriptor 字段集（无 private segment buffer，dispatch_ptr+queue_ptr 保 kernarg 在 s[4:5]）。
- 新语句 `wmma_init(8 个变量)`、`wmma(8 acc, 8 a, 8 b)` 生成 `v_wmma_f32_16x16x16_f16`（仅 gfx1100 允许）；
  新向量载入 `ld8(buf, idx)`（两条 128-bit ld，8 个连续 VGPR）。
- 新语句 `st4(shared 数组, 下标, v0..v3)` → `ds_write_b128`（4 个值连续对齐时免逐个 `v_mov` 打包）。
- `shl2_reg` 位移结果持久缓存：`let` 变量（`var_regs`）的 `<< 2` 结果在变量存活期间复用，减少循环内 `v_lshlrev_b32`。
- 缓存键 `GHISDTMP_COMPILER_V23`。FP32 路径语义未改（无 FP32 WMMA）。

### 内核
- `tools/gen_gemm_wmma.py` → `kernels/gemm/hgemm_wmma_{128x64x32,128x64x64,128x128x32,64x128x32,64x64x32}.Ghisprog`：
  block 128×64（等）→ wave 32×32 → 2×2 WMMA 16×16 瓦片；双缓冲 LDS（B 列主序，fragment 为一条 `ld8`）、
  `ld4` 全局预取下一 k tile、每 k tile 单 `s_barrier`；VGPR 144–232（基线 240）。
- `tools/sim_wmma_gemm.py`：无 GPU 参考模拟器，5 个候选相对误差 ~3e-7（f16 输入、f32 累加）。
- `tools/sim_wmma_perf.py`：WMMA 吞吐解析屋顶线（WMMA = 2× FP32 VALU = 128 FLOP/cycle/SIMD；XTX 61.4 T 峰值，
  DRAM 屋顶下 128x64/64x128/64x64 受显存限制，128x128x32 平衡于 61.4 T）；结论写入 WMMA 文档 §7。
- SGEMM v5 / HGEMM v4：B staging 改用 `st4`，主循环 2312 → 2266 / 2267 条（FMA 2048 = 90.4%，`ds_write_b32` 32 → 16，
  `v_lshlrev_b32` 48 → 14）。4096³ 实测 **SGEMM 11.32 TFLOP/s**（12.13 ms）、**HGEMM native f16 21.71 TFLOP/s**（6.33 ms）；
  实测峰值 12.52 / 25.26 TFLOP/s，SGEMM 已达该构成发射上界 11.32 T 的 100%。
- `ghisc info` 增加 `; resources:` 行（vgpr/sgpr/shared/估算 waves/SIMD）。

### 运行时
- `Gpu::device_arch()`（读 hipGetDeviceProperties 的 gcnArchName）、`Gpu::is_gfx1100()`；`device_name()` 显示真实架构。
- `ghisllm` 门控 `wmma_tiles = is_gfx1100() && GHIS_WMMA_TILES=1`（默认 off，其他 gfx11 永不开启），横幅 `arch=… wmma=…`。

### 文档
- `docs/GHiSDTMP-gfx1100-WMMA.md`：指令路径盘点、资源前后对比、占用估算、正确性模拟器结果、待 gfx1100 实测项。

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
