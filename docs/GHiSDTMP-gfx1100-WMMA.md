# GHiSDTMP gfx1100 WMMA 报告（静态推进）

基线：v0.0.2（`src/` 分层库，`ghisgemm` / `ghisllm`）。v0.0.4 起离线验证并入 `ghisc wmma-selftest`（见 §6.1）。

## 0. 硬件前提与本机限制

- 目标架构 **gfx1100（RDNA3）**：只有 `v_wmma_*`（16×16×16，wave32），无 MFMA、无 AGPR；
  没有 FP32 WMMA —— FP32 GEMM 继续走 VALU，**未被 FP16 WMMA 静默替换**。
- **本机只有 RX 6700 XT（gfx1031）**：HIP 设备查询 `AMD Radeon RX 6700 XT`，没有 gfx1100 设备，
  也没有 `kernel-resource-usage` / `rocprofv3`（ROCm Linux 工具）。因此本轮为**静态推进**：
  编译器、内核、门控已实现并可编译出 gfx1100 `.hsaco`，正确性用 Python 参考模拟器与 Rust 移植（`ghisc wmma-selftest`）逐索引验证；
  **gfx1100 上的 TFLOP/s、prefill tok/s、硬件 occupancy 需要 gfx1100 机器实测**（见 §8）。
- 可用工具：随包 `tools/ghis/llvm-mc.exe`（AMD LLVM 23，支持 `-mcpu=gfx1100` 与 `v_wmma_f32_16x16x16_f16`）、
  `ld.lld.exe`、ROCm 7.2.1 的 `lib/llvm/bin/llvm-objdump.exe`（反汇编 `.hsaco` 核对编码）。

## 1. 指令路径盘点（v0.0.2 的 FP16 GEMM 与 prefill）

| 内核 | 循环内计算指令 | VALU / WMMA 可走 |
|---|---|---|
| `hgemm_f16_128x128x32_t16x8_v4`（FP16 GEMM，4096³ 21.71 T） | 2048 × `v_dot2_f32_f16`（`dot2`，FP16×FP16→FP32 累加）；循环共 2267 条，dot2 占 **90.3%** | **100% 的乘加可走 WMMA**（输入本来就是 f16x2） |
| `f16_gemv_b8_l8_k4096`（prefill 中 attn_v 投影，F16 权重） | 64 × `v_fma_f32` + 64 × `v_cvt_f32_f16`（先转 f32 再 FMA，纯 VALU） | 权重是 f16，可走 WMMA（N=token 维仅 8，16 列会浪费一半） |
| `q4k_q8_gemv_b8_l4_k4096`（prefill Q4_K 投影） | 512 × `v_dot4_i32_i8`（int8 dot4，Q8 激活），VALU | 权重是 Q4_K（4-bit），WMMA 需要 f16 → **不能直接走**（需先反量化成 f16，收益未知） |
| `q6k_i8_gemv_b8_l4_k4096`（prefill Q6_K 投影） | 512 × `v_dot4_i32_i8`，VALU | 同上，Q6_K 不能直接 WMMA |
| `q4k_q8_gemv_l4_k4096`（decode GEMV） | 64 × `v_dot4_i32_i8` | decode 是 GEMV（M=1），WMMA 16×16 tile 不适用，保持 VALU |

结论：FP16 GEMM（`hgemm_f16_*`）的乘加 100% 可改 WMMA；prefill 只有 F16 权重的那一路（attn_v）理论上可走，
Q4_K / Q6_K 的 int8 `dot4` 路径保持 VALU，本次未改；decode 与 RoPE/prefill 正确性逻辑、R1 路径、权重打包均未触碰。

## 2. WMMA 16×16×16 路径（`tools/gen_gemm_wmma.py` → `kernels/gemm/hgemm_wmma_*.Ghisprog`）

tile 层次：**block → wave → WMMA**

- block tile `BM×BN`（候选 128×64 / 128×128 / 64×128 / 64×64），`BK = 32` 或 `64` f16；
- workgroup = 256 线程（8 个 wave，wave32 原生）或 128 线程；
- 每个 wave 负责 `32 × (16·NT)` 的子块 → `2 × NT` 个 16×16×16 WMMA tile；
- 累加器：每个 WMMA tile 8 个 f32 VGPR（`wmma_init` 一次性分配一组连续 8 个、8 对齐的 VGPR；
  `wmma(...)` 生成 `v_wmma_f32_16x16x16_f16 v[acc:acc+7], v[a:a+7], v[b:b+7], v[acc:acc+7]`）。
  128×64×32（NT=2）：4 个 tile × 8 = 32 个累加器 VGPR，总 VGPR **144**（< 256 可驻留）。
- fragment 布局用 RDNA3 规范（ROCm 优化指南 "RDNA3 dense WMMA builtins"）：
  A/B：lane L 覆盖 row/col `L mod 16`，8 个 VGPR 放 k=0..15（f16x2）；**lane 0-15 与 16-31 读同一行/列**
  （矩阵复制内建，加载代码给两半波相同数据，不存在"只写半波"）；
  D：lane L、word g → row `g*2 + (L/16)`、col `L mod 16`。
  反汇编确认：`v_wmma_f32_16x16x16_f16 v[24:31], v[80:87], v[96:103], v[24:31]`（8 VGPR 操作数）。

编译器改动（GHiSDTMP 语言）：
- `#[target(gfx1100)]` 属性（`parser.rs` / `codegen.rs` / `driver.rs`：按 kernel target 生成 `.amdgcn_target`、
  `amdhsa.target`、`-mcpu=`；同一文件内 target 必须一致）；
- 新语句 `wmma_init(8 个变量)`、`wmma(24 个变量 = 8 acc + 8 a + 8 b)`，新向量载入 `ld8(buf, idx)`（两条 `ds_read_b128` /
  两条 `global_load_dwordx4`，8 连续 VGPR，8 对齐）；
- gfx1100 kernel descriptor 字段集（无 `amdhsa_user_sgpr_private_segment_buffer`；用 dispatch_ptr/queue_ptr
  把 kernarg 指针放在 s[4:5]，与前导代码兼容；`amdhsa_enable_private_segment 0` 等）。
- 缓存键升级 `GHISDTMP_COMPILER_V21`。

## 3. 双缓冲 LDS + 交错预取 + 单 barrier

- LDS 双缓冲：`as_`（A 行主序 `[row][WK]`）与 `bs_`（**B 列主序** `[col][WK]`，在 staged 时转置写入，
  这样每个 WMMA 的 B fragment 恰好是一条 `ld8`）。两份缓冲按 `buf = kt & 1` 交替。
- 交错预取：每个 k tile 开头先用 `ld4`（`global_load_dwordx4`）把**下一个** k tile 的 A/B 预取进寄存器，
  计算当前 tile（从 LDS `ld8` 取 fragment，跨 k 步双缓冲：先发射 kk+1 的 `ld8` 再做 kk 的 `wmma`），
  然后把预取到的寄存器写入另一个 LDS 缓冲，`s_barrier` 一次。**每 k tile 只有 1 个 `s_barrier`**
  （VALU 版是 2 个，一个在结尾再一个在写 LDS 后）。
- LDS 只在复用 >4× 且能消除 scatter 时启用：每个 A 字被 `BN/16` 个 WMMA tile 复用（BN=64 → 4×，BN=128 → 8×），
  每个 B 字被 `BM/16` 复用（BM=128 → 8×），且把 B 转置后 fragment 是连续 `ld8`（无 scatter）→ 启用 LDS。

## 4. 资源与占用（WMMA 前后）

平台工具缺失：本机无 `kernel-resource-usage` / `rocprofv3`，改用
（a）我们自己生成的 `.amdhsa_next_free_vgpr / _sgpr / shared` 描述符元数据；
（b）`ghisc info` 新增的 `; resources:` 行（由描述符解析 + gfx1100 估算）；
（c）ROCm `llvm-objdump -d` 对 `.hsaco` 反汇编逐条核对 `v_wmma` 编码。
估算公式（gfx1100）：VALU 峰值 512 VGPR/SIMD、最多 16 waves/SIMD；LDS 128 KB/WGP；`waves/SIMD = min(512/vgpr, LDS 限制, 16)`。

| 内核 | VGPR | SGPR | LDS / workgroup | 线程(waves) | 估算 waves/SIMD | 循环指令数 | 其中 WMMA/dot2 | barrier/循环 | 地址+杂项占比 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `hgemm_f16_128x128x32_t16x8_v4`（VALU 基线） | 240 | 22 | 16 896 B | 128 (4) | 2 (vgpr 限制) | 2267 | 2048 dot2 (90.3%) | 2 | 4.6% |
| `hgemm_wmma_128x64x32` | 152 | 22 | 24 576 B | 256 (8) | 3 (vgpr 限制) | 99 | 8 wmma (8.1%) | 1 | 44.4% |
| `hgemm_wmma_128x64x64` | 168 | 22 | 49 152 B | 256 (8) | 3 (vgpr 限制) | 171 | 16 wmma (9.4%) | 1 | 39.8% |
| `hgemm_wmma_128x128x32` | 256 | 22 | 32 768 B | 256 (8) | 2 (vgpr 限制) | 139 | 16 wmma (11.5%) | 1 | 41.7% |
| `hgemm_wmma_64x128x32` | 152 | 22 | 24 576 B | 256 (8) | 3 (vgpr 限制) | 102 | 8 wmma (7.8%) | 1 | 46.1% |
| `hgemm_wmma_64x64x32` | 160 | 22 | 16 384 B | 128 (4) | 3 (vgpr 限制) | 115 | 8 wmma (7.0%) | 1 | 47.0% |

- **VGPR 大幅下降**：基线 240 → WMMA 152（128×64×32）。基线是"每线程 16×8 累加器 + 双缓冲 fragment"
  吃满 VGPR；WMMA 把 M×N 的乘法交给指令，accumulator 只有 4×8=32 个 VGPR，fragment 双缓冲 32 个。
- **occupancy 估算提升**：基线 2 waves/SIMD → WMMA 3 waves/SIMD（128×64×32 与 128×64×64）。
- **barrier**：每 k tile 2 → 1。
- **指令占比变了**：WMMA 版本每条循环只做 8-16 条 `v_wmma`（每条 8192 FLOP/wave），
  `ds_read_b128`（16 条）与地址指令（~45 条）成了主要成本 —— 这正是"非矩阵指令成为瓶颈"的预期，
  后续可用 `v_dual_*`/减少 `v_lshlrev` 重复（地址提升已做了一轮：99 条循环，其中地址+杂项 44.4%）优化。

`ghisc info` 输出示例：
```
; kernel hgemm_wmma_128x64x32  workgroup=256x1x1  kernarg=40  shared=24576
; resources: vgpr=152 sgpr=22 shared=24576B (LDS/workgroup) waves/wg=8 gfx1100_est: waves/SIMD=3 (vgpr-limit=3, lds-limit=10, of 16)
```

## 5. prefill 门控（只对 gfx1100 启用）

- 运行时新增 `Gpu::device_arch()`（读 `hipGetDevicePropertiesR0600` 的 `gcnArchName`，扫描 "gfx..." 字符串，
  不硬编码结构体偏移）与 `Gpu::is_gfx1100()`（**只匹配 gfx1100**，不含 1101/1102/1103/1150）；
  `device_name()` 现在显示实际架构（本机 `arch=gfx1031`）。
- `ghisllm` 新增 `wmma_tiles: bool = gpu.is_gfx1100() && GHIS_WMMA_TILES=1`，横幅打印 `arch=… wmma=on/off`。
  默认 **off** —— 需要在 gfx1100 机器上实测通过后才开启；其他 gfx11 永不开启。
- 未改 prefill 的数学/RoPE/权重打包；Q4_K/Q6_K 的 `dot4` GEMV 路径不动。

## 6. 正确性验证（无 gfx1100 硬件时）

`tools/sim_wmma_gemm.py`：按 RDNA3 fragment 布局逐索引模拟 `gen_gemm_wmma.py` 的输出
（staging 公式、ld8 fragment、`v_wmma` 语义、累加器 store 映射），与 `float32` 累加参考比：

```
hgemm_wmma_64x64x32:   max|C-ref|=7.629e-06 rel=2.490e-07 (OK)
hgemm_wmma_128x64x32:  max|C-ref|=9.537e-06 rel=2.841e-07 (OK)
hgemm_wmma_128x64x64:  max|C-ref|=1.526e-05 rel=3.165e-07 (OK)
hgemm_wmma_128x128x32: max|C-ref|=9.537e-06 rel=2.355e-07 (OK)
hgemm_wmma_64x128x32:  max|C-ref|=9.537e-06 rel=3.019e-07 (OK)
```
样例尺寸 m=BM+13、n=BN+5（非 block 整数倍，触发边界判断）、k=2·BK（两个 k tile，覆盖双缓冲交替）。
容差：相对误差 ≤ 1e-5（f16 输入、f32 累加；实际 ~3e-7）。

已生成 gfx1100 `.hsaco`（`ghisc build kernels/gemm/hgemm_wmma_128x64x32.Ghisprog -o out.hsaco` 成功，
9624 字节，1158 行汇编），`llvm-objdump -d` 可反汇编出 `v_wmma_f32_16x16x16_f16` 指令。

回归（gfx1031 本机）：`ghisc selftest` ALL PASS；`ghisllm selftest` embed 0.0、Q4_K 1.0e-6、rmsnorm 2.2e-8；
`ghisllm` 横幅 `arch=gfx1031 wmma=off`。

### 6.1 离线验证套件：`ghisc wmma-selftest`（v0.0.4）

`ghisc wmma-selftest` 把无 gfx1100 硬件时能做的验证一次跑完（17 项，退出码 0 = ALL PASS）：

1. **编译静态检查 ×5**：5 个候选逐个 `compile_source` 到 `#[target(gfx1100)]`，要求成功、汇编含
   `amdgcn-amd-amdhsa--gfx1100` 且 `v_wmma_f32_16x16x16_f16` 至少 1 条（实际 8–16 条）、`.hsaco` 非空；
   同时打印 `vgpr / sgpr / shared`。
2. **负向检查 ×1**：把 `hgemm_wmma_64x64x32` 的 `#[target(gfx1100)]` 改成 `#[target(gfx1031)]`，
   编译器必须以 `wmma_init 只在 gfx1100 目标可用（当前 gfx1031)` 拒绝。
3. **fragment 布局模拟器 ×10**：Rust 移植的 `ghisdtmp::rdna3`（与 `tools/sim_wmma_gemm.py` 同语义）
   对每个候选跑两种形状：边界块 `m=BM+13, n=BN+5, k=2·BK`（跨两个 k tile、边界判断）与整块
   `m=BM, n=BN, k=BK`；判据相对误差 ≤ 1e-5（实测 1.2e-7 – 3.6e-7）。
4. **门控 ×1**：当前设备 `arch=gfx1031 → is_gfx1100()=false`，`GHIS_WMMA_TILES` 未设时
   `wmma_tiles=false`（门控公式 `is_gfx1100() && GHIS_WMMA_TILES=="1"`，默认关）。

本轮发现并修复：**`hgemm_wmma_64x128x32` 原配置 128 线程 / NT=4 需要 >256 VGPR（`v256..v264`）无法编译**；
`tools/gen_gemm_wmma.py` 改为 256 线程 / NT=2（wave 网格 2×4，wave tile 32×32）重新生成，
新资源 `vgpr=152 sgpr=22 shared=24576B waves/wg=8`，5 个候选现在全部可编译。

## 7. 吞吐模拟（解析屋顶线，无 gfx1100 硬件）

`tools/sim_wmma_perf.py`：从 `ghisc info` 的汇编里数出循环体指令（wmma / LDS / 全局 load / 标量 / barrier），
按 RDNA3 参数推吞吐，**只是解析模型，不是实测**：

| 参数 | 取值 |
|---|---|
| FP32 VALU | 64 FLOP/cycle/SIMD（32 lane × 2） |
| WMMA | 2× FP32 VALU = 128 FLOP/cycle/SIMD → 一条 `v_wmma_f32_16x16x16_f16`（8192 FLOP）占 64 cycle |
| 发射 | 1 instr/cycle/SIMD（忽略 VOPD 双发射，保守）；循环体总指令数取自 `ghisc info` |
| LDS | `ds_read_b128` = 4 cycle（512 B/wave @128 B/cycle），`ds_write_b32` = 1 cycle |
| 占用 | 512 VGPR/SIMD、64 KB LDS/SIMD、≤16 waves/SIMD；`util = min(1, occ/2)` |
| 显存 | 每 workgroup 每 k-tile 字节 = (BM+BN)·BK·2；DRAM 960 GB/s（7900 XTX），L2/Infinity Cache 5.3 TB/s 96 MB；两种情形：全 miss、L2 命中 |
| 时钟 | XTX 96 CU @2.5 GHz（WMMA 峰值 61.4 T，2×FP32 VALU 30.7 T）、XT 84 CU @2.4 GHz（51.6 T）、GRE 80 CU @2.245 GHz（46.0 T） |

RX 7900 XTX（算术强度 AI = BM·BN/(BM+BN)，`bound` = min(算力, DRAM 屋顶)）：

| kernel | wmma/wave | 循环指令 | VGPR | LDS | occ | 算力 T | DRAM 屋顶 T | L2 屋顶 T | bound T | addr% | bar% | mem% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `hgemm_wmma_128x64x32` | 8 | 99 | 152 | 24576 | 3 | 61.4 | 41.0 | 226.1 | **41.0** | 44.4 | 1.0 | 31.3 |
| `hgemm_wmma_128x64x64` | 16 | 171 | 168 | 49152 | 3 | 61.4 | 41.0 | 226.1 | **41.0** | 39.8 | 0.6 | 36.3 |
| `hgemm_wmma_128x128x32` | 16 | 139 | 256 | 32768 | 2 | 61.4 | 61.4 | 339.2 | **61.4** | 41.7 | 0.7 | 31.7 |
| `hgemm_wmma_64x128x32` | 8 | 102 | 152 | 24576 | 3 | 61.4 | 41.0 | 226.1 | **41.0** | 46.1 | 1.0 | 30.4 |
| `hgemm_wmma_64x64x32` | 8 | 115 | 160 | 16384 | 3 | 61.4 | 30.7 | 169.6 | **30.7** | 47.0 | 0.9 | 31.3 |

（全 miss 情形 AI=42.7 的候选 DRAM 屋顶 41.0 T；`128x128x32` AI=64 正好卡在平衡点 61.4 T；
L2 命中时全部是算力受限，模型给 61.4 T 是「指令与访存完美重叠」的上界。）

- 五个候选在模型里 **100% 算力受限**（wmma 占循环指令 8–12%，LDS 访问 30–36%，barrier 0.6–1.0%）；
  循环的地址计算指令（40–47%）在 WMMA 的时间内被遮蔽，不构成瓶颈。
- 模型给的是**上限**：假设 WMMA 管道与 LDS/全局 load 完美重叠、无延迟、无缓存抖动、无尾块浪费；
  真实值要用 §8 的 rocprofv3 / 计时在 gfx1100 上量。预计 4096³ 实跑落在 DRAM 屋顶 41 T 与算力 61.4 T 之间
  （L2 命中率越高越接近算力屋顶）。
- 复现：`python tools/sim_wmma_perf.py [kernel.Ghisprog ...]`（默认 5 个候选 × 3 块卡）。

## 8. 待 gfx1100 硬件完成（验收缺口）

离线可关闭的项已由 `ghisc wmma-selftest` 覆盖（§6.1，17 PASS / 0 FAIL）；以下只能在 gfx1100 机器上跑：

1. `ghisgemm kernels\gemm\hgemm_wmma_128x64x32.Ghisprog --m 4096 --n 4096 --k 4096 --f16in 1 --check 1`
   等 5 个候选 → 核对与 VALU 参考的误差（f16 输入，预期 ≤ 1e-2 abs）并选出最终候选，**4096³ 只跑一次**；
2. `rocprofv3` / `kernel-resource-usage` 实测 VGPR/LDS/occupancy（当前为描述符 + 估算）；
3. `ghisllm gen … --prompt "<86 token>"` 实测 prefill tok/s，对照 v0.0.2 的 **123.6 tok/s**；
   decode 对照 48–49 tok/s 不退化；
4. 通过后设 `GHIS_WMMA_TILES=1` 才接入 prefill 路径（当前默认 off，未接入任何非 gfx1100 设备）；
5. 回填 `ghisc wmma-selftest` 在 gfx1100 上的门控输出：`arch=gfx1100 is_gfx1100=true`，
   `GHIS_WMMA_TILES=1` 时 `wmma_tiles=true`、未设时为 false。

## 9. Reproduction / 文件

| 文件 | 说明 |
|---|---|
| `tools/gen_gemm_wmma.py` | WMMA GEMM 生成器（block→wave→WMMA，双缓冲 LDS，预取，单 barrier） |
| `tools/sim_wmma_gemm.py` | 无 GPU 参考模拟器（逐索引验证 fragment 布局） |
| `tools/sim_wmma_perf.py` | 无 GPU 吞吐解析模型（屋顶线：WMMA 算力 / DRAM / L2 / occupancy / 指令构成） |
| `kernels/gemm/hgemm_wmma_*.Ghisprog` | 5 个候选内核（gfx1100） |
| `src/lang/{ast,parser}.rs` | `wmma_init` / `wmma` / `ld8` 语法 |
| `src/compile/{codegen,driver}.rs` | gfx1100 target、WMMA 代码生成、gfx1100 kernel descriptor、`-mcpu` 按 target、缓存键 V21 |
| `src/runtime/hip.rs` | `device_arch()` / `is_gfx1100()`，`device_name()` 显示真实架构 |
| `src/bin/llm.rs` | `wmma_tiles` 门控 + 横幅 `arch=… wmma=…` |
| `src/bin/ghisc.rs` | `ghisc info` 末尾 `; resources:` 行；`ghisc wmma-selftest` 离线验证套件 |
| `src/rdna3.rs` | Rust 版 fragment 布局模拟器 + f16 转换 + 5 个候选参数表（`ghisdtmp::rdna3`） |
| `src/bin/llm.rs` → `src/llm/mod.rs` | v0.0.4 引擎移入库层 `ghisdtmp::llm`，`bin/llm.rs` 仅剩 CLI 壳 |
