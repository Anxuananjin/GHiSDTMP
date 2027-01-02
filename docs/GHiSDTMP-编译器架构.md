# GHiSDTMP 编译器与运行时架构

版本：V0.0.3-beta（编译器缓存键 `GHISDTMP_COMPILER_V23`）

GHiSDTMP 编译器与运行时写在 `ghisdtmp` 库（`src/lib.rs`，纯 Rust，只依赖 `std`），按层分为
`src/lang/`（前端）、`src/compile/`（编译器）、`src/runtime/`（HIP 运行时）与 `src/kernel.rs`、`src/host.rs`；
驱动在 `src/bin/`。分层与依赖规则见 [GHiSDTMP-分层架构.md](GHiSDTMP-分层架构.md)。
`.Ghisprog` 源码经编译器直接生成 AMDGPU（gfx1031）汇编与 kernel 描述符，再由随包的
`llvm-mc.exe` / `ld.lld.exe` 汇编链接成 HSA 代码对象（`.hsaco`），最后由 HIP 运行时加载到
最高优先级流上执行。没有解释器，没有 JIT 中间层，运行时不经过任何脚本语言。

```
file.Ghisprog
   │  tokenize()            词法（缩进 / 注释 / #[...] 属性）
   │  parse_program()       AST
   │  compile_kernel()      类型检查 + AMDGPU(gfx1031) 汇编 + kernel 描述符 + YAML 元数据
   │  compile_source()      拼装 .amdgpu_metadata 文本
   ├─► llvm-mc.exe          -triple=amdgcn-amd-amdhsa -mcpu=gfx1031 -filetype=obj  →  .o
   ├─► ld.lld.exe           -shared → .hsaco
   ├─► build_cached()       FNV-1a64(源码 + 编译器版本键) → data/ghis_cache/<hash>.hsaco
   ├─► Gpu::load_program()  hipModuleLoadData + hipModuleGetFunction
   └─► Gpu::launch()        hipModuleLaunchKernel（最高优先级 HIP 流）
```

## 1. 源码文件地图

| 文件 | 行数 | 说明 |
|---|---:|---|
| `src/lib.rs` | 41 | crate 根 `ghisdtmp`：声明层模块 + 门面 re-export |
| `src/lang/lexer.rs` | 196 | 词法：缩进 / `#[...]` 属性 / 注释 → `Tok` 流 |
| `src/lang/ast.rs` | 149 | AST 类型：`Elem` / `Ty` / `Expr` / `Stmt` / `KernelDef` / `Program` |
| `src/lang/parser.rs` | 754 | 语法：`Tok` 流 → AST（`parse_program`、`lit_of`） |
| `src/compile/codegen.rs` | 2785 | 代码生成：类型检查、AMDGPU(gfx1031) 汇编、kernel 描述符、YAML 元数据（`Cg`、`compile_kernel`） |
| `src/compile/driver.rs` | 166 | 编译驱动：`compile_source`（`llvm-mc` / `ld.lld` → `.hsaco`）、`build_cached`（哈希缓存） |
| `src/runtime/hip.rs` | 374 | HIP 动态加载（`win` / `Hip`）、`Gpu`、`GraphExec` |
| `src/runtime/buffer.rs` | 149 | `GpuBuffer`：上传/下载 + 缓冲池 |
| `src/runtime/program.rs` | 61 | `GpuProgram` / `Kernel` / `Arg` |
| `src/kernel.rs` | 15 | `KernelInfo` 契约（编译器产出、运行时消费） |
| `src/host.rs` | 31 | `find_root` / `find_tools` |
| `src/rrdb.rs` | 387 | GHiSDTMP 版 RRDBNet 推理后端（超分） |
| `src/pth.rs` | 533 | 纯 Rust 的 `.pth`（zip + pickle）权重读取器 |
| `src/bin/ghisc.rs` | 1108 | 编译器驱动：`build` / `info` / `selftest` / `bench` / `rrcheck` / `peak` |
| `src/bin/llm.rs` | 2877 | 本地 LLM 推理引擎 `ghisllm`（GGUF Qwen3 8B Q4_K_M） |
| `src/bin/gemm.rs` | 288 | GEMM 数值校验与基准 `ghisgemm` |

## 2. 前端

- 词法：`tokenize()` 处理缩进（Python 风格冒号块）与 `{}` 块、`#[workgroup(x,y,z)]` / `#[target("gfx1031")]`
  属性、`//` 与 `#` 注释、整数/浮点/布尔字面量。
- 语法：`parse_program()` / `Parser`（`parse_attributes`、`parse_stmt`、`parse_block`、`parse_if_tail`、
  `parse_for`、`parse_expr` 优先级链）。
- 类型：`u32` / `f32` / `bool` / `ptr<f32>` / `ptr<u32>`；`shared` 数组元素只能是 `f32` 或 `u32`。
  内核参数不能是 `bool`。
- 语句：`let` / `let mut` / 赋值（含 `+=` 等复合赋值）/ `if`-`elif`-`else` / `for i in range(..)` /
  `shared` / `barrier()` / `pass`。循环边界必须是统一标量表达式（参数、循环变量、常量或其算术组合）。
- 内置函数：`abs` `min` `max` `sqrt` `rcp` `floor` `ceil` `trunc` `rndne` `fma` `pack_f16` `dot2`
  `dot4` `pk_fma` `bits_f32` `bits_u32` `exp2` `to_i32` `to_f32_i32` `len`（`float()`/`int()` 为别名）；
  内置变量 `gid.x/y/z` `lid.x/y/z` `wid.x/y/z`。

## 3. 代码生成器（`Cg`）

输出文本形态的 AMDGPU 指令（`v_*` / `s_*` / `ds_*` / `global_*`），只针对 gfx1031。

- **寄存器分配**：VGPR / SGPR 各自维护空闲表；`alloc_v` / `alloc_v_run` 连续分配（给 `ld2/ld4`
  的向量寄存器组）、`alloc_v_pair` 分配 64 位地址对。`compute_last_use()` + `release_dead()`
  在每个 `let` 变量最后一次被使用后立即回收其 VGPR。
- **uniform（统一标量）分析**：`is_uniform()` / `is_uniform_cond()` 判定只依赖核函数标量参数、
  循环变量、常量与 `ptr[const]` 读取（`s_load_dword`）的表达式；`emit_branch()` 用
  `s_cmp_*` + `s_cbranch_scc*` 生成标量分支，`uniform()` 为循环边界物化 SGPR。
- **惰性 load 等待**：`pending_vm`（全局 load 的目标寄存器队列）与 `pending_lds`（共享读，编码
  `base | width<<16`）记录在飞访存；`settle_pending()` 在真正消费某寄存器前发出**精确**的
  `s_waitcnt vmcnt(n)` / `s_waitcnt lgkmcnt(n)`，只等待该 load 及其之前的 load，后续访存继续飞行；
  控制流分叉时用 `snapshot_pending()` / `restore_pending()` / `merge_pending()` 合并状态，
  不确定时退化为 `vmcnt(0)`。`barrier()` 先 `wait_all_loads()` 再 `s_waitcnt lgkmcnt(0)` + `s_barrier`。
- **立即数折叠**：
  - 共享内存：`arr[base + const]` → `ds_read_b32` / `ds_write_b32` 的 `offset:slot+const*4`
    （≤ 65532 字节）。
  - 全局内存：`buf[base + const]` → `global_load_dword` 的 `off offset:const*4`（12 位有符号，≤ 2044 字节）。
- **向量访存**：`let (a,b,c,d) = ld4(arr, idx)` / `ld2(...)` 按第一个参数的类型分派——
  `shared` 数组生成 `ds_read_b128` / `ds_read_b64`（LDS）；全局指针（`ptr<u32>` 等）生成
  `global_load_dwordx4` / `global_load_dwordx2`。4/2 个目标变量分配到连续 VGPR。
- **64 位地址**：`global_addr()` 以 32 位字下标构造地址（`idx*4`，携带进位 `idx>>30`），
  与参数基址 SGPR 对相加后作为 `global_load/store` 的地址对。
- **分支**：条件统一时走标量分支；否则用 `v_cmp` + `exec` 掩码实现线程分歧，
  并在分叉后恢复 `exec`。

## 4. Kernel 描述符与元数据

- 参数按 `kernarg` 布局排布：指针 8 字节（8 字节对齐）、`u32`/`f32` 4 字节；`compile_kernel()`
  生成 `.text` 函数体、kernel 描述符与 `amdhsa.kernels` YAML，汇总到
  `.amdgpu_metadata`；`amdhsa_code_object_version 6`，目标 `amdgcn-amd-amdhsa--gfx1031`。
- `KernelInfo`（名称、`workgroup`、`kernarg_size`、`group_bytes`）随编译结果返回，运行时用来
  填写 `hipModuleLaunchKernel` 的 grid/block 与参数指针数组。

## 5. 缓存

`build_cached(source, tools, work_dir, cache_dir)`：

```
key  = source_bytes + "\nGHISDTMP_COMPILER_V20\n"
hash = fnv1a64(key)                        // 16 位十六进制文件名
path = <root>/data/ghis_cache/<hash>.hsaco
```

命中且非空直接返回；否则调用 `compile_source()`（写临时 `.s` → `llvm-mc` → `ld.lld` →
读 `.hsaco`），原子 rename 进缓存。编译器版本键变化即整体失效。

## 6. HIP 运行时（`src/runtime/`）

- 动态加载：`LoadLibraryExW(native\hip\amdhip64_7.dll, LOAD_WITH_ALTERED_SEARCH_PATH)`，
  `GetProcAddress` 取全部入口（`hipInit`、`hipMalloc`、`hipMemcpyAsync`、`hipModuleLoadData`、
  `hipModuleGetFunction`、`hipModuleLaunchKernel`、`hipStreamCreateWithPriority`、
  `hipStreamSynchronize`、`hipDeviceGetStreamPriorityRange`、HIP Graph 系列等）。
- **最高优先级流**：`hipDeviceGetStreamPriorityRange(&least, &greatest)` 后
  `hipStreamCreateWithPriority(0, greatest)`。
- `GpuBuffer`：按字节数分桶复用（`Gpu.pool`，上限 `GHISDTMP_POOL_BYTES`，默认 4 GiB），
  `upload` / `upload_at` / `upload_async` / `download` / `download_f32` / `alloc`。
- `Gpu::load_program`：`hipModuleLoadData` + 逐 kernel `hipModuleGetFunction`，返回 `GpuProgram`。
- `Gpu::launch(kernel, grid, args)`：把 `Arg::Buffer/U32/F32` 打包为 kernarg 指针数组，
  按 `KernelInfo.workgroup` 作为 block 尺寸调用 `hipModuleLaunchKernel`。
- **HIP Graph**：`begin_capture()`（`hipStreamBeginCapture`）、`end_capture()` →
  `GraphExec`（`hipGraphInstantiateWithFlags`）、`graph_launch()`（`hipGraphLaunch`）。
  LLM 引擎用它在首个 token 捕获整段 36 层前向，之后每 token 一次 graph launch。

## 7. 驱动层

- **`ghisc`**：`build`（编译出 `.hsaco`）、`info`（打印生成的 AMDGPU 汇编与元数据）、`selftest`
  （GPU 上全部内核数值对照 `max_diff=0.000000`）、`bench`（conv3x3 吞吐）、`rrcheck`
  （GHiSDTMP vs CPU RRDB 数值对照）、`peak`（`fma_peak` / `dot_peak` / `pkfma_peak` / `dotloop` 微基准）。
- **`ghisllm`**：GGUF 读取（Q4_K / Q6_K / F16）→ 权重一次性打包上传显存 → `kernels/llm/` 内核
  完成 RMSNorm、Q8 量化、Q4_K/Q6_K/F16 GEMV（`v_dot4_i32_i8` / `v_dot2_f32_f16`）、RoPE+KV 写入、
  解码注意力、SiLU·up、输出投影；HIP Graph 捕获 36 层；`gen` 解码约 50 tok/s（RX 6700 XT）。
- **`ghisgemm`**：SGEMM（`v_fma_f32`）/ HGEMM（f32 输入或在 `--f16in 1` 下 native f16 输入）
  的数值校验与 4096³ 基准。
- **`ghis_rrdb` + `pth`**：RealESRGAN RRDBNet 的 GHiSDTMP 实现（所有层均为 `.Ghisprog` 内核）
  与纯 Rust 的 `.pth` 权重读取。

## 8. 目录布局与根路径查找

```
<安装目录>/
  bin/       ghisc.exe ghisllm.exe ghisgemm.exe
  tools/ghis/ llvm-mc.exe ld.lld.exe
  native/hip/ amdhip64_7.dll 等 ROCm 运行库
  kernels/   标准内核 + llm/ + gemm/
  docs/      使用手册、本架构文档
  examples/  vector_add.Ghisprog 等
  src/       Rust 源码（本工具链完整源码，可重新构建）
  data/ghis_cache/   编译缓存（运行时生成）
  tmp/ghis/          编译临时文件（运行时生成）
```

`find_root()` 从 exe 所在目录向上找含 `kernels/` 或 `Cargo.toml` 的目录；`find_tools(root)`
找 `tools/ghis/llvm-mc.exe` 与 `ld.lld.exe`。

## 9. 构建

`src/` 下的源码只用 `std`，无第三方 crate；在项目根目录执行 `ghisbuild.exe`（Rust 构建前端，
源码 `src/bin/ghisbuild.rs`：定位 cargo、必要时从 `vcvars64.bat` 取 MSVC 环境、执行
`cargo build --release`）即可生成 `ghisc.exe`、`ghisllm.exe`、`ghisgemm.exe`、`ghisbuild.exe`。
详见 `src/README.md`。
