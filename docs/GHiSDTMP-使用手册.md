# GHiSDTMP 使用手册

**GHiSDTMP**（GPU High-Speed Direct Translation Machine Programming）是 Image Upscaler Studio 自研的 GPU 内核语言。
源码文件扩展名为 `.Ghisprog`，由纯 Rust 编译器直接编译为 **AMDGPU（gfx1031 / RX 6700 XT）机器码**（HSA 代码对象 `.hsaco`），
运行时通过 HIP 驱动 API 加载到 **最高优先级流** 上执行。链路中没有解释器、没有 JIT、没有 Python、没有中间翻译层。

```
  foo.Ghisprog
      │  词法 / 语法 / 类型检查（src/lang/ + src/compile/，纯 Rust）
      ▼
  AMDGPU 汇编 + kernel descriptor + 元数据
      │  tools/ghis/llvm-mc.exe -triple=amdgcn-amd-amdhsa -mcpu=gfx1031
      ▼
  .o ──► tools/ghis/ld.lld.exe -shared ──► .hsaco
      │  hipModuleLoadData（amdhip64_7.dll）
      ▼
  最高优先级 HIP 流上的 hipModuleLaunchKernel（priority = 最高，如 -1）
```

语言设计参考 **Rust**（类型、`fn`、`let` / `let mut`、`#[...]` 属性、`as` 转换、`+=` 复合赋值）与 **Python**（缩进代码块、`and/or/not`、`elif`、`True/False`、`range(...)`、`len(...)`、`pass`），两种写法可在同一个文件里混用。

---

## 目录

1. [环境与文件布局](#1-环境与文件布局)
2. [快速开始](#2-快速开始)
3. [语言参考](#3-语言参考)
4. [内存模型与内核调用约定](#4-内存模型与内核调用约定)
5. [Rust 宿主 API](#5-rust-宿主-api)
6. [ghisc 命令行](#6-ghisc-命令行)
7. [在 Image Upscaler Studio 中使用](#7-在-image-upscaler-studio-中使用)
8. [现有内核清单](#8-现有内核清单)
9. [实战走读：conv3x3](#9-实战走读conv3x3)
10. [常见错误与排查](#10-常见错误与排查)
11. [性能建议](#11-性能建议)
12. [当前限制](#12-当前限制)
13. [本地 LLM 推理：ghisllm](#13-本地-llm-推理ghisllm)
14. [GEMM 内核：ghisgemm](#14-gemm-内核ghisgemm)
15. [调度 API 与 RDNA3 离线验证](#15-调度-api-与-rdna3-离线验证)

---

## 1. 环境与文件布局

| 路径 | 作用 |
|---|---|
| `src/lib.rs` | 库 `ghisdtmp` 的 crate 根：分层模块（`lang` / `compile` / `runtime` / `host` / `kernel`）与门面 re-export |
| `src/lang/` | L1 语言前端：`lexer.rs` 词法、`ast.rs` 语法树、`parser.rs` 语法（纯函数） |
| `src/compile/` | L2 编译器：`codegen.rs` AMDGPU(gfx1031) 代码生成、`driver.rs` 编译驱动与 `.hsaco` 缓存 |
| `src/runtime/` | L3 HIP 运行时：`hip.rs` 设备/流/发射/Graph、`buffer.rs` 显存缓冲、`program.rs` 内核模块 |
| `src/kernel.rs` / `src/host.rs` | L0：`KernelInfo` 契约；工作区定位 `find_root` / `find_tools` |
| `src/rrdb.rs` | 应用后端：用 GHiSDTMP 内核实现的 RealESRGAN RRDBNet（`GhisNet`） |
| `src/bin/ghisc.rs` | 命令行工具：`build` / `info` / `selftest` / `bench` / `rrcheck` / `peak` |
| `kernels/*.Ghisprog` | 内核源码（`vector_add`、`scale_add`、`lrelu`、`upsample2x`、`conv3x3` 等） |
| `tools/ghis/llvm-mc.exe` | ROCm LLVM 汇编器（AMDGPU 后端） |
| `tools/ghis/ld.lld.exe` | ROCm LLD 链接器（生成 HSA `.hsaco`） |
| `native/hip/` | 运行时：`amdhip64_7.dll`、`rocm_kpack.dll` 等 ROCm 依赖 DLL |
| `data/ghis_cache/` | 编译缓存：`<fnv1a64>.hsaco`（按源码内容 + 编译器版本哈希） |
| `tmp/ghis/` | 编译时临时目录（`.s` / `.o` / `.hsaco`，编译结束即清理） |

**前置条件**

- 显卡：gfx1031（RX 6700 XT 等 RDNA2），已经能通过 `native/hip/amdhip64_7.dll` 初始化 HIP。
- 不需要 Python、LibTorch、ROCm SDK 安装包；辅助工具和运行库已随项目放在 `tools/ghis/` 与 `native/hip/`。
- 编译 `ghisc` / `ghisllm` / `ghisgemm`（需要 Rust 工具链，Rust 构建前端 `ghisbuild.exe` 放在项目根目录）：

```bat
ghisbuild.exe                                :: 构建全部（release）
ghisbuild --debug                            :: debug 配置
ghisbuild check                              :: cargo check
ghisbuild clean                              :: cargo clean
```

`ghisbuild`（源码 `src/bin/ghisbuild.rs`）会定位 `cargo`；在 Windows 上若 `link.exe` 不在 `PATH` 中，
会自动查找 `vcvars64.bat`（vswhere / 标准安装目录，或用环境变量 `GHIS_VCVARS` 指定）并把 MSVC 环境注入
cargo 子进程。产物在 `target\release\`：`ghisc.exe`、`ghisllm.exe`、`ghisgemm.exe`、`ghisbuild.exe`。

---

## 2. 快速开始

### 2.1 写一个内核

创建 `kernels\saxpy.Ghisprog`：

```python
# GHiSDTMP — y[i] = a * x[i] + y[i]（原地更新）
// Rust 风格注释也可以

#[workgroup(64, 1, 1)]
fn saxpy(x: ptr<f32>, y: ptr<f32>, n: u32, a: f32):
    let i = gid.x
    if i < n:
        y[i] = fma(a, x[i], y[i])
```

### 2.2 编译并查看生成的 AMDGPU 汇编

```bat
target\release\ghisc.exe build kernels\saxpy.Ghisprog -o tmp\saxpy.hsaco
target\release\ghisc.exe info  kernels\saxpy.Ghisprog
```

`build` 会打印内核信息并生成 `.hsaco`：

```
kernel saxpy  workgroup=64x1x1  kernarg=24B  shared=0B
已生成 tmp\saxpy.hsaco（3480 字节，143 行 AMDGPU 汇编）
```

`info` 会把完整汇编（`.text` 指令 + `.amdhsa_kernel` 描述符 + 元数据）打印到标准输出，可以对照检查指令数、VGPR/SGPR 占用：

```
; kernel saxpy  workgroup=64x1x1  kernarg=24  shared=0
…
s_load_dwordx2 s[10:11], s[4:5], 0x0
v_mov_b32 v3, 0
v_mul_lo_u32 v10, v10, 64
…
```

### 2.3 在 Rust 宿主里调用

最简单的做法是照 `src/rrdb.rs` 或 `src/bin/ghisc.rs` 的写法（`ghisdtmp` 库按层导出）：

```rust
use ghisdtmp::compile::build_cached;
use ghisdtmp::host::{find_root, find_tools};
use ghisdtmp::runtime::{gpu, Arg, Gpu};

fn run() -> Result<(), String> {
    let root = find_root();
    let tools = find_tools(&root).ok_or("缺少 tools/ghis 工具")?;
    let gpu = gpu(&root)?;                            // 初始化 HIP + 最高优先级流

    let src = std::fs::read_to_string("kernels/saxpy.Ghisprog").map_err(|e| e.to_string())?;
    let (hsaco_path, infos) = build_cached(
        &src, &tools,
        &root.join("tmp").join("ghis"),
        &root.join("data").join("ghis_cache"),
    )?;
    let image = std::fs::read(&hsaco_path).map_err(|e| e.to_string())?;
    let program = gpu.load_program(&image, infos)?;    // hipModuleLoadData + 按名字取函数
    let k = program.kernel("saxpy")?;

    let n = 1024usize;
    let x: Vec<f32> = (0..n).map(|i| i as f32 * 0.01).collect();
    let y: Vec<f32> = vec![1.0; n];
    let bx = Gpu::alloc(gpu, n * 4)?; bx.upload_f32(&x)?;
    let by = Gpu::alloc(gpu, n * 4)?; by.upload_f32(&y)?;

    let grid = ((n as u32 + 63) / 64, 1, 1);           // grid = 工作组数量
    gpu.launch(k, grid, &[
        Arg::Buffer(&bx), Arg::Buffer(&by), Arg::U32(n as u32), Arg::F32(2.0),
    ])?;
    gpu.sync()?;                                        // 同步高优先级流

    let mut out = vec![0f32; n];
    by.download_f32(&mut out)?;
    println!("out[0] = {}", out[0]);
    Ok(())
}
```

### 2.4 运行内置自测 / 基准 / 数值对照

```bat
ghisc selftest   :: 全部内核在 GPU 上运行，与 CPU 参考实现对比，全部通过时打印 "ALL PASS"
ghisc bench      :: 用 RRDB 各层真实形状测量 conv3x3 吞吐（可加 file 参数，如 conv3x3h_1.Ghisprog）
ghisc peak       :: 硬件指令峰值 / 计算循环微基准（fma_peak / dot_peak / pkfma_peak / dotloop）
ghisc rrcheck    :: GHiSDTMP 后端与 CPU 参考实现的完整 RRDB 输出逐元素对比
```

---

## 3. 语言参考

### 3.1 词法

- 标识符：ASCII 字母或下划线开头，后跟字母、数字、下划线。
- 注释两种写法：
  - `#` 到行尾（Python 风格），`#[...]` 是属性，不是注释；
  - `//` 到行尾（Rust 风格）。
- 字面量：
  - 整数：十进制，`u32`，如 `0`、`64`、`4294967295`；
  - 浮点：必须带小数点，如 `0.0`、`0.2`、`1.5`；不支持 `1e-3`、十六进制、下划线分隔；
  - 布尔：`True`、`False`；
  - 字符串 `"..."` 只在属性（`#[target("gfx1031")]`）中使用。
- 换行：
  - 圆括号 `( )` 和方括号 `[ ]` 内部换行自动忽略，长参数列表可多行书写；
  - 花括号 `{ }` 内部保留换行，用来分隔语句。
- 缩进：每级缩进用空格，Tab 计 4 个空格；同一块的缩进必须一致。

### 3.2 代码块与缩进

支持两种代码块写法，且在同一个文件里可以混用：

```python
# 写法 A：冒号 + 缩进（Python 风格）
fn add(a: ptr<f32>, n: u32):
    let i = gid.x
    if i < n:
        a[i] = a[i] + 1.0
```

```rust
// 写法 B：花括号（Rust 风格）
fn add(a: ptr<f32>, n: u32) {
    let i = gid.x
    if i < n { a[i] = a[i] + 1.0 }
}
```

- 冒号后也可以写单行语句：`if i < n: a[i] = 1.0`。
- 花括号内每条语句以换行（或 `;`）分隔。
- 语句结尾可以省略分号；在缩进块里如果写了 `;` 也可以。
- 冒号块里若出现缩进不一致，编译报错：`第 N 行：缩进不一致（… 个空格对不齐任何上级缩进）`。
- 花括号没有闭合时报错：`源码结束：'{' 没有闭合`。

### 3.3 属性

写在 `fn` 之前，一行或多行均可；也可以使用旧式 `@` 写法（`@workgroup 8, 8, 4`）。

| 属性 | 默认值 | 说明 |
|---|---|---|
| `#[workgroup(x, y, z)]` | `256, 1, 1` | 每个工作组（workgroup）的线程数。三个分量均 ≥ 1，乘积 ≤ 1024 |
| `#[target("gfx1031")]` | `gfx1031` | 目标 GPU 架构。目前只支持 `gfx1031`（RX 6700 XT） |

```python
#[workgroup(8, 8, 4)]
fn conv3x3(...):
    ...
```

### 3.4 函数（kernel）声明

- 用 `fn 名字(参数...)` 声明，也兼容 `kernel 名字(...)`。
- 一个 `.Ghisprog` 文件可以包含多个 `fn`，会一起编译进同一个 `.hsaco`，运行时按名字取用。
- 参数：`名字: 类型`，逗号分隔，支持尾逗号；**不支持 bool 参数**；**不支持返回值**（写 `->` 会报错）。
- 参数名不能重复。
- kernel 名称只能包含字母、数字、下划线。

```python
fn scale_add(a: ptr<f32>, b: ptr<f32>, out: ptr<f32>, n: u32, alpha: f32):
    ...
```

### 3.5 类型

| 类型 | 说明 | 寄存器宽度 |
|---|---|---|
| `u32` | 32 位无符号整数 | 1 个 32 位寄存器 |
| `f32` | 32 位浮点数 | 1 个 32 位寄存器 |
| `bool` | 比较/逻辑结果（实际存 0 / 1） | 1 个 32 位寄存器 |
| `ptr<f32>` | 指向 f32 全局显存缓冲的指针 | 2 个 VGPR（64 位地址） |
| `ptr<u32>` | 指向 u32 全局显存缓冲的指针 | 2 个 VGPR |

- 参数只能是 `u32`、`f32`、`ptr<f32>`、`ptr<u32>`。
- 所有算术都是 32 位；没有 64 位整数、f16、向量类型。
- 不支持用户自定义结构体、数组类型（除 `shared` 数组）。

### 3.6 变量与可变性（Rust 风格）

```python
let i = gid.x                # 不可变：推导为 u32
let x: f32 = a[i]            # 可带类型标注
let mut acc = 0.0            # 可变：f32
acc = acc + x                # 重新赋值
acc += x                     # 复合赋值：+= -= *= /=
```

- `let` 声明的变量默认不可变。对不可变变量赋值会报错并提示：`变量 acc 不可变：按 Rust 习惯请写成 "let mut acc = ..."`。
- 支持 `let mut` 声明可变变量；循环变量只读，不能再赋值。
- 作用域按代码块：块内 `let` 的变量只在块内有效；同一作用域重复定义报错（嵌套块可以遮蔽外层同名变量）。
- 需要类型标注时，初始化表达式类型必须与标注一致。

### 3.7 运算符与优先级

从高到低（**注意：与 Rust/C 不同**，建议复杂表达式加括号）：

| 优先级 | 运算符 | 说明 |
|---|---|---|
| 1 | `e[i]`、`e as T` | 下标、类型转换（后缀） |
| 2 | `-x`、`!x`、`not x` | 一元负号、逻辑非 |
| 3 | `<<` `>>` | 移位（仅 u32，右操作数为 u32） |
| 4 | `*` `/` `%` `&` `|` | 乘、除、取余、按位与、按位或（同级） |
| 5 | `+` `-` | 加减 |
| 6 | `<` `<=` `>` `>=` | 比较（u32 / f32） |
| 7 | `==` `!=` | 相等（u32 / f32） |
| 8 | `and`、`&&` | 逻辑与（bool） |
| 9 | `or`、`\|\|` | 逻辑或（bool） |

支持的运算按类型：

| 类型 | 算术 | 位运算 | 比较 |
|---|---|---|---|
| `u32` | `+` `-` `*` | `<<` `>>` `&` `\|` | `<` `<=` `>` `>=` `==` `!=` |
| `f32` | `+` `-` `*` `/` | — | `<` `<=` `>` `>=` `==` `!=` |
| `bool` | — | `not`/`!`、`and`/`&&`、`or`/`\|\|` | — |

- 二元运算两侧类型必须一致，否则报错。
- `%` 能被解析，但代码生成阶段报错：`GHiSDTMP v0.1 不支持整数取余 %...`，请用移位/掩码（如 `x & 7`、`x >> 2`）代替。
- `u32` 的 `/` 不支持（f32 的 `/` 会编译成 `v_rcp_f32` + `v_mul_f32`）。
- `bool` 参与比较会报错：`不支持对 bool 做比较`；整数没有隐式布尔真值，条件必须写成比较表达式（如 `if act != 0:`，不能写 `if act:`）。
- `!` 和 `not` 等价；`&&`/`and`、`||`/`or` 等价。

### 3.8 类型转换 `as`

```python
let k = i as f32          # u32 -> f32
let j = x as u32          # f32 -> u32（截断）
let f = (i < n) as u32    # bool -> u32（0/1）
let b = i as bool         # u32 -> bool（非 0 为 True）
```

| 源 \ 目标 | `f32` | `u32` | `bool` |
|---|---|---|---|
| `f32` | 不变 | 支持 | 报错 |
| `u32` | 支持 | 不变 | 支持 |
| `bool` | 报错 | 支持 | 不变 |

其他转换一律报 `不支持的 as 转换：…`。

### 3.9 语句

#### let / 赋值

```python
let name = expr               # 不可变
let name: T = expr            # 带类型标注
let mut name = expr           # 可变
name = expr                   # 仅可变变量
name += expr                  # += -= *= /=
buf[idx] = expr               # 写入全局缓冲或 shared 数组
buf[idx] += expr              # 读-改-写（同样支持 += -= *= /=）
```

赋值目标只能是变量，或 `buf[index]`（`buf` 可以是 kernel 的 `ptr<...>` 参数，也可以是 `shared` 数组）。下标必须是 `u32`，写入值的类型必须与缓冲元素类型一致。

#### if / elif / else

```python
if i < n and i >= 0:
    out[i] = 1.0
elif x > 0.0:
    out[i] = 2.0
else:
    pass
```

- 条件必须是 `bool`（比较或逻辑表达式），不能写 `if i:`。
- `elif` 等价于嵌套的 `else if`，支持任意多条；
- `else if` 写法也支持。

#### for 循环

三种写法等价：

```python
for k in range(4):          # 0, 1, 2, 3
for k in range(1, 5):       # 1, 2, 3, 4
for k in 1..5:              # 1, 2, 3, 4（Rust 区间）
```

- 循环变量是只读的 `u32`，每次迭代自动 +1；没有步长参数，步长不为 1 时请手写下标（`k * step`）。
- **循环边界必须是统一标量表达式**：可由 kernel 的 `u32` 参数、循环变量、整数常量、`+ - * << >>`、`min/max`、`len(shared数组)` 组成；不能依赖 `gid`/`lid` 或线程私有计算。
- 循环可以被嵌套，内层边界可以依赖外层循环变量（如 `for kx in range(0, min(3, w - x)):`）。

#### shared（共享内存数组）

```python
shared tile: f32[4096]      # Python 下标写法
shared buf: [u32; 64]       # Rust 数组类型写法
```

- 只能声明在 kernel 顶层（不能写在 `if`/`for`/`{}` 内部块）；
- 元素类型只支持 `f32`、`u32`；长度必须大于 0；
- 所有 shared 数组总字节数 ≤ 65536（64 KB）；每个 `f32`/`u32` 占 4 字节；
- 按工作组分配，同一工作组内所有线程共享；不初始化，写入前读取得到未定义值；
- 用 `len(tile)` 取得元素个数（编译期常量，返回 `u32`）；
- 访问 `tile[idx]`，下标 `u32`，不做越界检查。

#### barrier()

```python
shared s: f32[256]
s[lid.x] = x
barrier()                 # 等所有线程写完 shared，再读（同时等待 LDS 读写完成）
let v = s[(lid.x + 1) & 255]
```

- 必须是语句（可写成 `barrier()` 或 `barrier();`）。
- 实际发射 `s_waitcnt lgkmcnt(0)` + `s_barrier`。
- 只应在所有线程都会执行到的控制流里调用（不可放在线程间有分歧的 `if` 里）。

#### pass

空语句，什么都不做，用于占位。

### 3.10 内置变量

| 变量 | 值 | 类型 |
|---|---|---|
| `gid.x` `gid.y` `gid.z` | 全局线程 ID，`wid.* * workgroup 尺寸 + lid.*` | u32 |
| `lid.x` `lid.y` `lid.z` | 工作组内线程 ID（local id） | u32 |
| `wid.x` `wid.y` `wid.z` | 工作组 ID（workgroup id） | u32 |

例：`#[workgroup(64, 1, 1)]`、grid = `(ceil(n/64), 1, 1)` 时，`gid.x` 覆盖 `0 .. grid.x*64-1`。

### 3.11 内置函数

| 函数 | 参数类型 | 结果 | 说明 |
|---|---|---|---|
| `abs(x)` | f32 / u32 | 同 x | f32 清符号位；u32 原样返回 |
| `min(a, b)` | 同类型 f32 / u32 | 同类型 | 取小 |
| `max(a, b)` | 同类型 f32 / u32 | 同类型 | 取大 |
| `sqrt(x)` | f32 | f32 | `v_sqrt_f32` |
| `rcp(x)` | f32 | f32 | `v_rcp_f32`（近似倒数） |
| `fma(a, b, c)` | f32 ×3 | f32 | 融合乘加：`a*b + c`（单次舍入） |
| `to_f32(x)` / `float(x)` | u32 | f32 | 整数转浮点 |
| `to_u32(x)` / `int(x)` | f32 | u32 | 浮点截断转整数 |
| `len(arr)` | shared 数组名 | u32 | 数组元素个数（编译期常量） |
| `pack_f16(a, b)` | f32 ×2 | u32 | 两个 f32 舍入到 f16（RNE）并打包成 f16x2 字：低 16 位 = a，高 16 位 = b |
| `dot2(x, w, acc)` | u32 ×2, f32 | f32 | `v_dot2_f32_f16`：f16x2 点积累加到 fp32（2 次乘加，FP16 吞吐双倍） |
| `pk_fma(a, b, c)` | u32 ×3 | u32 | `v_pk_fma_f16`：两个 f16 分量各自 `a*b+c`（f16 精度累加） |
| `lo_f16(x)` / `hi_f16(x)` | u32 | f32 | 取出 f16x2 的低 / 高分量并转成 f32 |
| `barrier()` | — | — | 同步语句，见上 |

向量共享内存载入（语句，不是表达式）：

```python
let (a, b, c, d) = ld4(tile, base + 4)   # ds_read_b128：一次读 4 个 f32/u32
let (x, y) = ld2(wsh, base)              # ds_read_b64：一次读 2 个
```

- `ld4` / `ld2` 的第一个参数必须是 shared 数组名，第二个是起始下标（u32）——
  编译成 `ds_read_b128` / `ds_read_b64`，要求起始下标 4 字（ld4）/ 2 字（ld2）对齐；
- 目标变量在语句作用域内有效（`let (...) = ld4(...)`），也可写 `let mut (...)`；
- 把大量 `shared[...]` 标量读合并成 `ld4` 能显著降低 LDS 指令数（卷积内核的输入 tile / 权重都用它）。

---

## 4. 内存模型与内核调用约定

### 4.1 全局缓冲（ptr<f32> / ptr<u32>）

- kernel 参数里的 `ptr<f32>` / `ptr<u32>` 对应宿主传入的 `GpuBuffer` 首地址；
- 只支持按 32 位元素寻址：`buf[i]` 的字节偏移是 `i * 4`，不做对齐检查（每元素 ≤ 4 字节对齐即可）；
- 没有越界检查：每个访问都必须由内核自己用 `if i < n:` 或等价条件保护；
- 指针不能做算术（`p + 1` 不合法），也不能在 kernel 里创建指针，只能通过 `buf[i]` 访问；
- 宿主侧用 `Arg::Buffer(&buf)` 传入，顺序必须与 kernel 参数列表一致。

### 4.2 共享内存（shared）

- 每个工作组私有，分配在 LDS 中，按 `ds_read_b32` / `ds_write_b32` 访问；
- 同一工作组内跨线程可见，但需要 `barrier()` 保证先后顺序（先写后读、换阶段前再同步）；
- 总字节数 ≤ 64 KB；越界（`idx >= len`）不报错但会读写到别的数据；
- `len(arr)` 返回元素数；声明必须位于 kernel 顶层。

### 4.3 内核参数打包（kernarg）

参数按声明顺序打包进一块连续内存：

| 参数类型 | 占用 | 对齐 |
|---|---|---|
| `ptr<f32>` / `ptr<u32>` | 8 字节 | 8 字节（前面补空到 8 的倍数） |
| `u32` / `f32` | 4 字节 | 4 字节 |

整块 kernarg 总大小向上取整到 8 的倍数。宿主 `gpu.launch` 的 `args` 数组按下标对应：

| kernel 参数类型 | 宿主 Arg |
|---|---|
| `ptr<f32>` / `ptr<u32>` | `Arg::Buffer(&gpu_buffer)` |
| `u32` | `Arg::U32(value)` |
| `f32` | `Arg::F32(value)` |

`ghisc build` / `ghisc info` 会打印 `kernarg=…B`，可用于核对参数表。

### 4.4 网格（grid）与工作组

- `#[workgroup(x, y, z)]` 指定每个工作组的线程数（默认 `256,1,1`，总线程数需在 1..=1024 之间）。
- `gpu.launch(k, grid, args)` 的 `grid = (gx, gy, gz)` 是 **工作组数量**（不是线程数）。
- 全局线程范围：`gx * x` × `gy * y` × `gz * z`，通过 `gid.x/y/z` 取得全局 ID。
- 常见网格计算：
  - 一维：`((n + 63) / 64, 1, 1)`，配合 workgroup 64；
  - 二维卷积层：`((w + 7) / 8, (h + 7) / 8, (cout + 15) / 16)`，配合 `#[workgroup(8, 8, 4)]`。

### 4.5 控制流语义

- `if` / `for` 用执行掩码 / 统一标量循环实现；分支内外都可读写缓冲与 shared；
- 循环边界必须是统一标量（所有线程相同），循环本身是统一循环；
- 目前没有 `break`、`continue`、`while`。

---

## 5. Rust 宿主 API

全部由 `ghisdtmp` 库导出（`src/lib.rs` 声明，按层组织：`ghisdtmp::lang` 前端、`ghisdtmp::compile` 编译、
`ghisdtmp::runtime` 运行时、`ghisdtmp::host` 路径、`ghisdtmp::kernel` 的 `KernelInfo` 契约；
详见 `docs/GHiSDTMP-分层架构.md`）。宿主把 `src/` 作为库依赖引入后 `use ghisdtmp::…`。

### 5.1 路径与工具

```rust
pub fn find_root() -> PathBuf;
pub fn find_tools(root: &Path) -> Option<PathBuf>;   // 找到含 llvm-mc.exe + ld.lld.exe 的目录
```

`find_tools` 检查 `<root>/tools/ghis/`（随包提供 `llvm-mc.exe` 与 `ld.lld.exe`）。

### 5.2 编译

```rust
pub struct KernelInfo {
    pub name: String,
    pub workgroup: (u32, u32, u32),
    pub kernarg_size: u32,
    pub group_bytes: u32,
}

pub struct Compiled {
    pub assembly: String,        // AMDGPU 汇编文本（可直接打印/保存）
    pub hsaco: Vec<u8>,          // HSA 代码对象
    pub kernels: Vec<KernelInfo>,
}

pub fn compile_source(source: &str, tools: &Path, work_dir: &Path)
    -> Result<Compiled, String>;

pub fn build_cached(source: &str, tools: &Path, work_dir: &Path, cache_dir: &Path)
    -> Result<(PathBuf, Vec<KernelInfo>), String>;

pub fn parse_kernel_infos(source: &str) -> Result<Vec<KernelInfo>, String>;
```

- `compile_source`：编译但不落盘缓存；`work_dir` 里生成临时 `.s` / `.o` 后立即删除。
- `build_cached`：按 `FNV-1a 64`（源码 + `GHISDTMP_COMPILER_V12`）算哈希，命中 `cache_dir/<hash>.hsaco` 直接返回，没有就编译并写入。返回 `(hsaco 路径, 内核信息列表)`。
- `parse_kernel_infos`：只做语法解析并提取内核信息（不调用 LLVM 工具）。

### 5.3 运行时

```rust
pub fn gpu(root: &Path) -> Result<&'static Gpu, String>;
```

进程级单例：加载 `native/hip/amdhip64_7.dll`（找不到再试 `native/amdhip64_7.dll`、`native/hip/amdhip64.dll`），初始化 HIP、选设备 0、创建最高优先级流（`hipStreamCreateWithPriority`，priority = 最小数值，如 -1）。

```rust
impl Gpu {
    pub fn alloc(self_arc: &'static Gpu, bytes: usize) -> Result<GpuBuffer, String>;
    pub fn sync(&self) -> Result<(), String>;
    pub fn load_program(&'static self, image: &[u8], infos: Vec<KernelInfo>)
        -> Result<GpuProgram, String>;
    pub fn launch(&self, kernel: &Kernel, grid: (u32, u32, u32), args: &[Arg])
        -> Result<(), String>;
    pub fn device_name(&self) -> String;
}
```

- **缓冲池**：`Gpu::alloc` 按“完全相同的字节数”复用已释放的缓冲，避免每层反复 `hipMalloc`/`hipFree`。池总上限由环境变量 `GHISDTMP_POOL_BYTES` 控制（默认 4 GiB）；超过上限的释放会真正 `hipFree`。缓冲最小分配 16 字节。
- `load_program`：`hipModuleLoadData` 加载 `.hsaco`，并对 `infos` 里每个内核调用 `hipModuleGetFunction`。
- `launch`：`hipModuleLaunchKernel(func, grid…, workgroup…, stream)`，任何 grid 为 0 的组合会直接返回成功（不发射）。

```rust
pub struct GpuProgram { /* … */ }
impl GpuProgram {
    pub fn kernel(&self, name: &str) -> Result<&Kernel, String>;
    pub fn kernel_names(&self) -> Vec<String>;
}

pub struct Kernel { /* … */ }
impl Kernel {
    pub fn name(&self) -> &str;
    pub fn workgroup(&self) -> (u32, u32, u32);
    pub fn kernarg_size(&self) -> u32;
}

pub struct GpuBuffer { /* … */ }
impl GpuBuffer {
    pub fn bytes(&self) -> usize;
    pub fn upload(&self, data: &[u8]) -> Result<(), String>;
    pub fn upload_f32(&self, data: &[f32]) -> Result<(), String>;
    pub fn download(&self, out: &mut [u8]) -> Result<(), String>;
    pub fn download_f32(&self, out: &mut [f32]) -> Result<(), String>;
}

pub enum Arg<'a> {
    Buffer(&'a GpuBuffer),
    U32(u32),
    F32(f32),
}
```

- `upload*` / `download*` 内部都是 `hipMemcpyAsync`（在最高优先级流上）+ `hipStreamSynchronize`，即调用返回时数据已就绪 / 结果已拷回；
- `GpuBuffer` 在 `Drop` 时归还缓冲池（受池上限约束）；
- `GpuProgram` 在 `Drop` 时 `hipModuleUnload`。

### 5.4 最小完整例子

见 [§2.3](#23-在-rust-宿主里调用)；也可直接看 `src/rrdb.rs`（完整推理网络）与 `src/bin/ghisc.rs`（`selftest` / `bench` / `rrcheck`）。

---

## 6. ghisc 命令行

编译器/自测驱动：`target\release\ghisc.exe`（源码 `src/bin/ghisc.rs`）。退出码：0 成功，1 失败，2 用法错误。

| 命令 | 说明 |
|---|---|
| `ghisc build <file.Ghisprog> [-o out.hsaco]` | 编译为 HSA 代码对象。不写 `-o` 时输出到同名 `.hsaco`。打印 `kernel 名字 workgroup=… kernarg=…B shared=…B` 与结果行 |
| `ghisc info <file.Ghisprog>` | 打印生成的完整 AMDGPU 汇编（含 kernel descriptor 与元数据），用于检查指令、VGPR/SGPR 数量 |
| `ghisc selftest` | 在 GPU 上运行全部内核测试并与 CPU 参考对比（含 `vector_add`、`scale_add`、`lrelu`、`upsample2x`、`syntax_test`、`conv3x3` 4 组用例 + buffer 往返测试）。全过打印 `GHiSDTMP selftest: ALL PASS` |
| `ghisc bench [file.Ghisprog]` | 用 RRDB 各层真实形状（`512x512 cin64 cout64` 基线、RDB conv1..5、conv_up1/2、conv_hr、conv_last）跑指定卷积内核（默认 `conv3x3_1.Ghisprog`，fp16 用 `conv3x3h_1.Ghisprog`），打印每次耗时与加权吞吐（GFLOP/s） |
| `ghisc peak [fma_peak\|dot_peak\|pkfma_peak\|dotloop]` | 硬件指令峰值 / 计算循环微基准：fma（FP32 FMA）、dot2（FP16 点积累加）、pk_fma（f16x2 FMA）、dotloop（卷积同款 576 dot2 循环） |
| `ghisc rrcheck` | 加载 `models/esrgan_x4_anime.pth`，用 CPU 参考实现与 GHiSDTMP 跑 12×12 与 16×20 两种输入，逐元素对比输出并打印 `max_diff` 与两侧耗时（fp32 阈值 1e-3，fp16 阈值 1e-2；`GHIS_FP16=0` 强制 fp32） |
| `ghisc wmma-selftest` | 离线 RDNA3（gfx1100）WMMA 验证（17 项）：5 个候选编译静态检查（target / `v_wmma` 条数 / VGPR / LDS）、1 项 `gfx1031` 负向检查、10 项 fragment 布局模拟（rel ≤ 1e-5）、1 项门控检查；无需 gfx1100 硬件 |
| `ghisc sched` | 调度 API 演示：打印权重分类表，乱序提交 4 个 `vector_add` 任务（background / normal / critical / high），按权重发射并校验输出 → `sched: ALL PASS` |

示例输出：

```
kernel conv3x3_1  workgroup=4x4x8  kernarg=104B  shared=44544B
已生成 kernels\conv3x3_1.hsaco（... 字节，... 行 AMDGPU 汇编）

GHiSDTMP selftest — AMD HIP (gfx1031, 最高优先级流 priority=-1)
  [PASS] vector_add (100k)            max_diff=0.000000 tol=0.000010 0.19 ms
  …
GHiSDTMP selftest: ALL PASS
```

`ghisc rrcheck` 示例：

```
[PASS] 12x12 -> 48x48: max_diff=0.000006 (超差 0/6912), CPU 1553 ms, GHiSDTMP 11 ms
[PASS] 20x16 -> 80x64: max_diff=0.000018 (超差 0/15360), CPU 3044 ms, GHiSDTMP 10 ms
```

---

## 7. 在 Image Upscaler Studio 中使用

`upscaler-worker` 的超分推理后端**只有 GHiSDTMP 一个**（wgpu / Vulkan 后备实现与
`UPSCALER_RRDB_BACKEND` 环境变量已在 2026-12 移除，`Cargo.toml` 也不再依赖 wgpu）：

- 网络与层实现：[rrdb.rs](<../src/rrdb.rs>)（`GhisNet`），全部层都是 `kernels/*.Ghisprog` 内核。
- 权重读取：[pth.rs](<../src/pth.rs>)（zip + pickle，纯 Rust）。
- 执行：`src/compile/`（codegen + driver）把内核编译成 AMDGPU（gfx1031）`.hsaco`，通过 `native/hip/amdhip64_7.dll`
  加载到最高优先级 HIP 流（priority = -1）上运行。

```bat
upscaler-worker.exe --model models\esrgan_x4_anime.pth
```

启动日志会出现：

```
超分模型已加载（GHiSDTMP (AMDGPU 机器码 + HIP 最高优先级流) 推理，RRDB 6 块）
```

其他相关环境变量：

| 变量 | 说明 |
|---|---|
| `GHIS_TIMING=1` | 设置后在 stderr 输出分阶段耗时：`[ghis] first=…s blocks=…s ups=…s hr+last=…s total=…s` |
| `GHIS_FP16=0` | 强制全部卷积走 fp32 内核（默认走 fp16 `v_dot2_f32_f16`） |
| `GHIS_FP16_SKIP=conv_first,conv_last` | 把层名包含任一子串的卷积退回 fp32（其余仍走 fp16） |
| `GHISDTMP_POOL_BYTES=<字节>` | GPU 缓冲池上限，默认 4 GiB（`4294967296`） |

前端 `/api/config` 会返回 `ghis_ok`（检查 `tools/ghis` 与 `native/hip` 是否存在），页面状态栏显示 `GHiS✓`。

---

## 8. 现有内核清单

| 文件 | kernel | workgroup | 参数 | 说明 |
|---|---|---|---|---|
| `vector_add.Ghisprog` | `vector_add` | 64×1×1 | `a, b, out: ptr<f32>, n: u32` | `out[i] = a[i] + b[i]` |
| `scale_add.Ghisprog` | `scale_add` | 64×1×1 | `a, b, out: ptr<f32>, n: u32, alpha: f32` | `out[i] = fma(a[i], alpha, b[i])`（残差加权） |
| `lrelu.Ghisprog` | `lrelu` | 64×1×1 | `src, out: ptr<f32>, n: u32` | `out[i] = max(x, 0.2x)`（RealESRGAN 的 LeakyReLU 0.2） |
| `upsample2x.Ghisprog` | `upsample2x` | 64×1×1 | `src, out: ptr<f32>, width, height, ow, oh: u32` | 单平面最近邻 2× 上采样（示例用） |
| `upsample2x_planes.Ghisprog` | `upsample2x_planes` | 64×1×1 | `src, out: ptr<f32>, width, height, ow, oh: u32` | 多平面批量 2× 上采样，`grid.z = 平面数`（RRDB 上采样层使用） |
| `conv3x3.Ghisprog` / `conv3x3_1..4` | `conv3x3` / `conv3x3_N` | 4×4×8 | 5 个输入缓冲 + out + weights(ptr<f32>) + bias，`height, width, cout, cin0..cin4, act` | fp32 3×3 卷积（N = 实际输入缓冲数，1..5），每线程 16 像素 × 4 输出通道 = 64 累加器，`ld4` 读 shared，`if/elif` 按通道选缓冲 |
| `conv3x3h.Ghisprog` / `conv3x3h_1..4` | `conv3x3h` / `conv3x3h_N` | 4×4×8 | 同上，但 `weights: ptr<u32>` 为预打包 f16x2 权重 | fp16 3×3 卷积（`pack_f16` 存 tile、`dot2` 累加），RRDB 默认路径 |
| `fma_peak` / `dot_peak` / `pkfma_peak` / `dotloop` | 同名 | 256×1×1 等 | `out: ptr<f32>, n: u32` | 硬件指令峰值与计算循环微基准（`ghisc peak`） |
| `fill.Ghisprog` | `fill` | 64×1×1 | `out: ptr<f32>, n: u32` | 测试用：不判断边界直接写 1.0 |
| `condfill.Ghisprog` | `condfill` | 64×1×1 | `out: ptr<f32>, n: u32` | 测试用：带边界判断写 1.0 |
| `syntax_test.Ghisprog` | `syntax_test` | 64×1×1 | `out: ptr<f32>, n: u32` | 语法自测：`elif` / `and` / `or` / `not` / `as` / `+=` / `let mut` / `range` / `len` / `shared` |

---

## 9. 实战走读：conv3x3

`kernels\conv3x3_*.Ghisprog`（fp32）与 `kernels\conv3x3h_*.Ghisprog`（fp16）是 RRDB 的主力卷积内核，
由 `tools/gen_conv_kernels.py` 离线生成（运行时不依赖该脚本）。两种精度共用同一套分块与线程映射，只差数据通路：

- **线程映射**：`#[workgroup(4, 4, 8)]` = 128 线程；`grid = (ceil(w/64), ceil(h/4), ceil(cout/32))`。
  `lx∈0..3` 负责 16 个相邻输出像素（`ox = wid.x*64 + lx*16`），`ly∈0..3` 负责 4 行（`oy = wid.y*4 + ly`），
  `lz∈0..7` 负责 4 个输出通道（`co = wid.z*32 + lz*4`）。每个线程 16 像素 × 4 通道 = 64 个累加器。
- **共享内存布局**：
  - `tile`：输入 tile 覆盖 4 个输出行 + 上下各 1 行 halo = 6 行、66 列（64 输出列 + 左右 halo），
    行距 `S = 68` 字（16 字节对齐）；fp32 每个输入通道一个平面 `tile[ci * 408 + row * 68 + col]`（16 通道 = 26 KB），
    fp16 每对通道打包成一个 f16x2 字（8 对 = 13 KB）。
  - `wsh`：当前 16 个输入通道 × 9 tap × 32 个输出通道（fp32：`wsh[ci*288 + e*32 + co_local]`，18 KB；
    fp16：`wsh[pair*288 + e*32 + co_local]`，权重由宿主预打包成 `wpack[(pair*9+e)*cout + co]`，9 KB）。
- **每个通道块（16 个输入通道 / 8 个 f16x2 对）的流程**：
  1. 填充 `tile`：4 轮（`tid + pass*128` 覆盖 396 个像素槽），每轮把 16 个通道的全局值先全部载入寄存器，
     坐标 clamp 到图像内保证不越界，`inb` 掩码决定写值还是写 0；4 轮的所有载入在写 shared 之前发出
     （每块只暴露一次全局延迟）。fp16 还用 `pack_f16` 把两个通道压成一个字。
  2. 填充 `wsh`：128 线程协作把 16×9×32 个权重搬进 shared（fp32 每线程 36 次载入，fp16 18 次）。
  3. `barrier()`。
  4. 计算：对块内每个通道（fp32）或通道对（fp16）循环，每个 `ky` 行用 5 条 `ld4(tile, ...)` 拿 18 个字
     （16 像素 + 2 个 kx 相邻），用 3 条 `ld4(wsh, ...)` 拿 12 个权重；随后做 3×16×4 = 192 次 `fma`
     （fp16 是 `dot2`，每条算两个乘加）→ 3 行共 576 次。行间做软件流水：先发后两行的 `ld4` 再算当前行。
  5. `barrier()`，进入下一个通道块。
- **写回**：`if valid` + 逐像素 `ox+p < width` + 逐通道 `co+j < cout` 保护；`act != 0` 时做 LeakyReLU 0.2。

```python
#[workgroup(4, 4, 8)]
fn conv3x3_1(
    in0: ptr<f32>, in1: ptr<f32>, in2: ptr<f32>, in3: ptr<f32>, in4: ptr<f32>,
    out: ptr<f32>, weights: ptr<f32>, bias: ptr<f32>,
    height: u32, width: u32, cout: u32,
    cin0: u32, cin1: u32, cin2: u32, cin3: u32, cin4: u32, act: u32,
):
    shared tile: [f32; 6528]      # 16 通道 × 6 行 × 68 字距
    shared wsh: [f32; 4608]       # 16 输入通道 × 9 tap × 32 输出通道
    ...
    for ch0 in range((cin0 + cin1 + cin2 + cin3 + cin4 + 15) >> 4):
        # 1) 4 轮像素槽：先把 16 个通道的全局载入全部发出 ...
        # 2) 权重载入 ...
        barrier()
        if valid:
            let mut tb = ly * 68 + lx * 16
            let mut wb = lz * 4
            for ci in range(nci_p):
                let (s0_0, s0_1, s0_2, s0_3) = ld4(tile, tb + 0)
                ...
                let (w00_0, w00_1, w00_2, w00_3) = ld4(wsh, wb + 0)
                acc00 = fma(s0_0, w00_0, acc00)
                ...
                tb = tb + 408
                wb = wb + 288
        barrier()
    if valid:
        if act != 0:
            acc00 = max(acc00, acc00 * 0.2)
        ...
        out[((co + 0) * height + oy) * width + (ox + 0)] = acc00
```

**性能实测**（RX 6700 XT 12GB，`ghisc bench`，加权 9 种 RRDB 层形状）：

| 精度 | 加权吞吐 | 512×512 cin64 cout64 | 512×341 cin192 cout64 | 2048×1364 cin64 cout64 |
|---|---|---|---|---|
| fp16（`conv3x3h_1`，默认） | 8.96 TFLOP/s | 2.2 ms（8.8 T） | 2.93 ms（13.2 T） | 20.3 ms（10.1 T） |
| fp32（`conv3x3_1`，`GHIS_FP16=0`） | 4.72 TFLOP/s | 3.4 ms（5.6 T） | 6.18 ms（6.2 T） | 35.8 ms（5.8 T） |

`ghisc peak` 微基准（同卡）：`fma_peak` 12.55 TFLOP/s、`dot_peak` 24.9–25.1 TFLOP/s、`pkfma_peak` 12.2 TFLOP/s；
去掉 tile 填充与 barrier 的纯计算版本可达 fp16 20.1 T / fp32 10.0 T，剩下的差距来自全局载入、shared 填充与
每通道块的两次 barrier（每线程的 FMA/LDS 比已约 24:1，LDS 指令数不再是瓶颈）。

关键写法提示：

- 用一个线程负责多个像素、多个输出通道（16×4），每个载入的 `s` / `w` 被复用 4 / 16 次，算术强度远高于 1 像素 1 通道。
- `ld4` 把 4 个连续的 shared 读合并成 `ds_read_b128`，行距取 68（16 字节对齐且避开 32 bank 冲突）。
- `if / elif` 链按通道号选择输入缓冲（RDB 拼接输出 5 路），条件是统一标量，编译成 `s_cmp` + `s_cbranch`。
- fp16 路径：输入在共享内存里以 f16x2 存放（`pack_f16`），权重由宿主预打包为 `u32`，计算用 `dot2`
  （`v_dot2_f32_f16`，fp32 累加）——一条指令完成 2 次乘加，吞吐翻倍。

---

## 10. 常见错误与排查

| 报错信息 | 原因与处理 |
|---|---|
| `第 N 行：缩进不一致（…）` | 缩进没对齐任何上级层级；检查是否混用了 Tab/空格（Tab 计 4 空格） |
| `语法错误：冒号后需要缩进代码块，遇到 …` | `:` 之后要换行并缩进（或写单行语句） |
| `语法错误：期望 ':' 或 '{' 开始代码块` | `if`/`for`/`fn` 后面缺少 `:` 或 `{` |
| `语法错误：kernel 不能声明返回值（-> …）` | 去掉 `-> 类型`；目前不支持带返回值的函数 |
| `变量 x 不可变：按 Rust 习惯请写成 "let mut x = ..."` | 对 `let` 变量赋值；改成 `let mut` |
| `未定义的变量 x` | 拼写错误、变量在块外声明、或漏声明；`True/False` 不是变量 |
| `缓冲区 x 必须用 x[index] 访问` | 对 `ptr` 参数或 `shared` 数组直接写了变量名，应写 `x[i]` |
| `缓冲区 x 的下标必须是 u32` | 下标是 f32/bool；用 `u32` 表达式（如 `i as u32`） |
| `写入 x 的类型不匹配：期望 f32，得到 u32` | `buf[i]` 的元素类型与赋值右侧不一致；用 `as` 转换 |
| `循环边界必须是统一标量表达式…` | `for` 的边界用了 `gid`/线程相关量或非常量；改为 kernel 的 u32 参数 / 常量 / 循环变量 / `min/max` / `len(shared)` 组合 |
| `if 条件必须是 bool（比较表达式）` | 写成 `if x != 0:` 或 `if flag:`（flag 必须是 bool 运算结果） |
| `不支持对 u32 使用该二元运算符` / `不支持对 bool 做比较` | 检查运算符是否适用于该类型（u32 没有 `/`、bool 不能比较） |
| `GHiSDTMP v0.1 不支持整数取余 %…` | 用 `&`（2 的幂取模）、移位或循环下标替代 |
| `不支持的 as 转换：f32 -> bool` 等 | 见 §3.8 转换表；先转 u32 再转 bool |
| `shared x 必须声明在 kernel 顶层` | 把 `shared` 声明移到 kernel 体最外层 |
| `shared x 重复声明` / `长度必须大于 0` | 检查声明 |
| `shared 内存超过 64KB 限制` | 所有 shared 数组总字节数需 ≤ 65536 |
| `workgroup 尺寸无效（需 1..1024 线程）` | `#[workgroup(x,y,z)]` 三个分量都要 ≥1，且乘积 ≤1024 |
| `GHiSDTMP 当前只支持 gfx1031（RX 6700 XT）` | 去掉 `#[target(...)]` 或写 `gfx1031`；本语言只针对本机 gfx1031 生成代码 |
| `kernel 参数 x 不能是 bool` | 改成 `u32`（0/1）传参 |
| `程序里没有 fn 定义` | 文件里至少要有一个 `fn 名字(...)` |
| `源码结束：'{' 没有闭合` / `括号没有闭合` | 检查括号配对 |
| `未找到 GHiSDTMP 后端工具（应位于 …tools\ghis）` | `tools/ghis/llvm-mc.exe`、`ld.lld.exe` 缺失 |
| `未找到 HIP 运行库 amdhip64_7.dll` | `native/hip/amdhip64_7.dll` 缺失（或 `native/hip/amdhip64.dll`） |
| `HIP 错误（hipInit，代码 100）: no ROCm-capable device is detected` | HIP 找不到显卡驱动/设备；确认显卡驱动正常且为 AMD gfx1031，必要时重启服务 |
| `hipModuleLoadData` / `hipModuleGetFunction` 出错 | `.hsaco` 与内核名不匹配，或 kernel 名不在 `info` 列表里；重跑 `ghisc build` 并清 `data/ghis_cache` |
| `llvm-mc 汇编失败` / `ld.lld 链接失败` | 编译器生成的汇编有问题：用 `ghisc info` 查看并上报最小复现 |

调试建议：

1. 用 `ghisc info file.Ghisprog` 查看生成的 AMDGPU 汇编，确认指令数与寄存器数（输出末尾 `.set .L<name>.num_vgpr` / `numbered_sgpr`）。
2. 用 `ghisc build` 确认 `kernarg` 大小与参数个数是否和宿主 `Arg` 列表一致。
3. 最小化内核做对照测试：`selftest` 里每个内核都有 CPU 参考实现，可仿照它写自己的验证。
4. 改动源码后清 `data/ghis_cache` 再试（缓存只按源码内容与编译器版本哈希，改编译器本身要连版本号一起改）。

---

## 11. 性能建议

- **访存合并**：让相邻线程访问相邻索引（`gid.x` 对应连续地址），避免每个线程跨大步长。
- **共享内存分块**：像 `conv3x3` 那样把小块输入搬进 shared，用 `barrier()` 同步，减少全局内存读取；shared 步长取 2 的幂可以用移位/掩码省掉除法。
- **整数运算**：用 `<<`、`>>`、`&` 代替 `*`、`/`、`%`；循环边界与索引尽量保持为 `u32` 的统一标量表达式。
- **循环**：循环边界和步长要简单（统一标量）；内层小循环可手动展开（如 `kx` 三次写开）以减少分支指令。
- **寄存器**：每个线程的 VGPR 超过 200 会编译报错；可通过减少同时存活的局部变量、把不变的值提前算出并复用，降低 VGPR 占用（`ghisc info` 查看 `num_vgpr`）。
- **单次 launch 的工作量**：尽量让每个 kernel 处理足够多元素（一次 `launch` 的调度开销远小于逐个元素多次 launch）。
- **缓冲池**：让每层分配的缓冲大小保持不变（`Gpu::alloc` 会按大小复用，避免每层反复 `hipMalloc`）；池上限可用 `GHISDTMP_POOL_BYTES` 调整。
- **测量**：改动前后跑 `ghisc bench` 与 `ghisc rrcheck`，确保数值一致（`max_diff` 不超阈值）再比较速度。

---

## 12. 当前限制

- 目标只支持 **gfx1031**（RX 6700 XT / RDNA2）；`#[target]` 写别的会报错。
- 不支持用户自定义函数调用、返回值、`while`、`break`/`continue`、结构体、数组（除 `shared`）、全局变量、常量表。
- 没有独立的 `f16` 标量类型：fp16 以打包成 `u32` 的 f16x2 字（`pack_f16` / `dot2` / `pk_fma` / `lo_f16` / `hi_f16`）使用；
  不支持 `i32`、`u64`、向量/swizzle、纹理、原子操作、内建三角函数。
- 不支持 `%` 与 `u32 /`；`f32 /` 是 `rcp` 近似后相乘。
- `bool` 不能作为 kernel 参数、不能比较；`bool` 转 `f32` 不支持（先转 `u32`）。
- 循环边界必须是统一标量表达式；没有动态循环 / 线程分歧循环。
- `shared` 数组只能声明在 kernel 顶层，总大小 ≤ 64 KB。
- 没有显式内存屏障/原子；跨工作组通信需要拆成多次 launch。
- `ghisc build` 的临时文件在 `tmp/ghis/`，编译缓存位于 `data/ghis_cache/`（可随时删除，重新生成）。
- `ghisc selftest` / `bench` / `rrcheck` 需要 GPU（gfx1031 + `amdhip64_7.dll`）；`build` / `info` 只依赖 `tools/ghis` 的 LLVM 工具，不需要显卡。

---

## 13. 本地 LLM 推理：ghisllm

`src/bin/llm.rs` 是纯 Rust 的 GGUF（Qwen3 家族）推理引擎（`ModelSpec` 抽象元数据与张量映射）：权重一次打包进入 **显存**（`hipMalloc` 的 `wbuf`），
前向全部由 `kernels/llm/*.Ghisprog`（由 `tools/gen_llm_kernels.py` 生成）在 GPU 上完成，CPU 只做加载与采样，
不含 Python / libtorch / llama.cpp 运行时。

### 13.1 命令

```
ghisllm info     <model.gguf>                                   # 打印模型结构与权重占用
ghisllm selftest <model.gguf>                                   # 逐算子对照 CPU 参考（embed / q4k / q6k / f16 / rmsnorm / quant）
ghisllm bench    <model.gguf> [--n 8] [--rep 10] [--ctx 4096]   # 整 token 前向 + 各算子微基准
ghisllm logits   <model.gguf> --ids 9707 [--top 8]              # 下一 token 的 top logprobs
ghisllm gen      <model.gguf> --prompt "..." | --ids 1,2,3
                 [--max-new 64] [--temp 0] [--top-k 0] [--top-p 1.0] [--seed 1] [--ctx 4096] [--chat]
```

### 13.2 内核与量化格式

| 内核 | 作用 |
|---|---|
| `q4k_gemv_l{4,8}_k4096` / `q4k_gemv_l4_k12288` | Q4_K 权重 GEMV（f32 激活、`v_dot2_f32_f16` 路径） |
| `q4k_q8_gemv_l{4,8}_k4096` / `q4k_q8_gemv_l4_k12288` | Q4_K × int8 激活（`quant_q8` + `v_dot4_i32_i8`，默认路径） |
| `q6k_i8_gemv_l4_k4096` / `l4_k12288` | Q6_K 权重（打包成 int8 × int8 dot4），用于 `ffn_down` 与 `output` |
| `f16_gemv_l8_k4096` | F16 权重（8 路展开），用于 `attn_v` |
| `embed_q4k` | 取一行 Q4_K 词嵌入并反量化到 `x` |
| `rmsnorm_rows` | 256 线程、8 路展开 + 树形归约的 RMSNorm（每行一个工作组） |
| `rope_qkv` | 融合：RoPE(query) + RoPE(key) + 写 f16 KV 缓存（一次 launch 替代三次） |
| `rope128` / `kv_store` | 单独的 RoPE 与 KV 写入（调试 / 基准用） |
| `attn_decode` | 因果 GQA 解码注意力（32 q / 8 kv 头，head_dim 128，f16 KV 缓存） |
| `quant_q8` | f32 激活按 32 元一组量化为 int8（scale + 打包字 + 和） |
| `silu_mul` | `act = silu(gate) * up`，`up` 可以位于同一缓冲区的 `upoff` 偏移处 |

**权重打包**：`pack_q4k` / `pack_q6k` / `pack_f16` 把 GGUF 的行主序布局重排为 lane 交织布局
（每个工作组 64 线程覆盖 64/lpr 行），打包后的字数组一次性上传显存，之后不再访问主机内存。

**共享量化**：`q`、`k` 连续打包且结构相同时合并为一次 GEMV（输出到 `qk` 缓冲），
`gate`、`up` 同理合并到 `gu`（`silu_mul` 用 `upoff = n_ff` 读取后半段）。

**图执行**：`forward_token` 首次调用时用 `hipStreamBeginCapture` 捕获整个前向（36 层 + 最终 norm + output），
`hipGraphInstantiateWithFlags` 实例化后每 token 只做一次 `hipGraphLaunch`。逐 token 变化的只有
`posbuf[0]`（位置，`upload_async` 写入）与词嵌入行号（`embed_q4k` 在捕获外单独发射）。

### 13.3 环境变量

| 变量 | 说明 |
|---|---|
| `GHIS_Q8=0` | 关闭 int8 激活路径，Q4_K 回到 f32 GEMV（数值对照用） |
| `GHIS_LLM_LPR=4|8` | Q4_K 每行 lane 数（默认 4） |
| `GHISLLM_GRAPH=0` | 关闭 HIP Graph，逐内核直接发射（排查用） |
| `GHISLLM_PROF=1` / `GHISLLM_PROF2=1` | 打印算子累计耗时（度量时自动关闭 graph） |
| `GHIS_ABLATE=<name,...>` | 消融：跳过指定算子（`out,down,gu,qk,v,o,attn,rope,silu,rms,quant,qnorm`）以差值计真实代价 |
| `GHISLLM_DBG=1` | 逐层打印张量统计（非有限值、最大值、均值、前 4 项） |
| `GHIS_YARN=0|1` | 强制关闭 / 打开 YaRN RoPE 缩放 |

### 13.4 实测（RX 6700 XT / gfx1031，Qwen3 8B Q4_K_M，36 层）

- 权重 5.61 GB 常驻显存；`ghisllm bench --n 16 --rep 4`：**forward 20.4–21.0 ms/token ≈ 48–49 tok/s**。
- **注意显存竞争**：Ollama 常驻同一张卡时（5.58 GB）会触发 WDDM 显存分页，output 层从 1.8 ms 膨胀到 33 ms。
  测速前先 `curl -s http://127.0.0.1:11434/api/generate -d '{"model":"<name>","keep_alive":0}'` 卸载 Ollama；
  常驻 Ollama 时 `ghisllm` 也会把显存分给 Ollama，性能不稳定。
- 消融（每 token，从 19.77 ms 起）：`gu` 6.1 ms、`down` 4.3 ms、`out` 1.7 ms、`qk` 1.5 ms、`o` 1.3 ms、`v` 1.2 ms；
  其余 `rms/quant/attn/rope/silu` 合计不到 1 ms。瓶颈在 DRAM 带宽（RDNA2 理论 384 GB/s），
  这些 GEMV 的有效带宽已达 500–600 GB/s（计及压缩权重实际字节数），属于带宽受限而非算力受限。
- 精度对照：`selftest` 中 Q4_K worst diff 1.6e-6、Q6_K（含 int8 激活量化）≤5e-3、F16 1e-6、RMSNorm 2.6e-8；
  与 Ollama 同 blob 同 prompt（"The capital of France is"）贪心对比：修复 YaRN ramp 方向与注意力 1/sqrt(head_dim) 缩放后，
  32 token 逐字一致；`logits` 首 token 为 `264 " a"`，logprob -1.184985（Ollama 同为 " a"）。
  注意：YaRN 必须开启（`GHIS_YARN=1`，默认开），关闭后首 token 仍是 " a" 但随后分叉。

---

### 13.5 与 Ollama（Vulkan）对比（v0.0.3-beta）

同一 GGUF、贪心、`num_ctx 2048`（2027-01-02，RX 6700 XT）：

| 后端 | Decode（tok/s） | Prefill（tok/s） |
|---|---|---|
| Ollama 0.40.23 — Vulkan | 54.6 | 487.9（883 token 提示） |
| 原生 ROCm（Ollama `rocm_v7_1` / HIP SDK 7.2.1） | 不可用 | 不可用 |
| **GhiSDTMP v0.0.4** | 45.4 端到端（`gen` 64 token）/ 48.1 纯前向（`bench`，20.78 ms/token） | 92.9（881 token 提示，9.49 s） |

![v0.0.4 运行时对比](charts/perf_v0.0.4_runtime.png)

![v0.0.4 GEMM 对比峰值](charts/perf_v0.0.4_gemm.png)

![v0.0.4 RDNA3 WMMA 对比测试](charts/perf_v0.0.4_rdna3_wmma.png)

- 测 Ollama 前先 `keep_alive: 0` 卸载模型；Vulkan 的 prefill 要走带唯一前缀的提示，否则第二次起是前缀缓存命中（42k tok/s 的假数字）。
- 原生 ROCm 在本机 gfx1031 上加载不了设备（`no ROCm-capable device is detected`；HIP SDK `hipInfo.exe` 以 `0xC0000005` 退出），图中标为不可用。
- RDNA3（gfx1100）WMMA 图为解析屋顶线模型预测（`tools/sim_wmma_perf.py`），本机 gfx1031 无 WMMA 指令，非硬件实测。
- 复现：`tools/make_perf_chart_v004.py` 生成 v0.0.4 图（v0.0.3 版为 `tools/make_perf_chart.py`）；
  `ghisllm gen <model> --ids 785,6722,315,9625,374 --max-new 64 --temp 0` 测端到端 decode；
  `ghisllm bench <model> --n 16 --rep 4` 测纯前向；`ghisllm gen <model> --prompt <881 token 文本> --max-new 2 --temp 0` 测 prefill；
  `ghisgemm kernels/gemm/sgemm_128x128x16_t16x8_v5.Ghisprog --m 4096 --n 4096 --k 4096 --rep 3`（HGEMM 用 `hgemm_f16_128x128x32_t16x8_v4 --f16in 1`）测 GEMM。

## 14. GEMM 内核：ghisgemm

`src/bin/gemm.rs` + `tools/gen_gemm_kernels.py` 提供通用矩阵乘（A 行主序 × B 转置）内核与基准驱动：

```
ghisgemm <kernel.Ghisprog> [--m 4096] [--n 4096] [--k 4096] [--check 1] [--rep 5]
```

- `kernels/gemm/sgemm_*.Ghisprog`：fp32 分块 SGEMM（`v_fma_f32`），`_v4` 为 global 双缓冲 + `tx*4` 两段列块（消除 bank 冲突）。
- `kernels/gemm/hgemm_f16_*.Ghisprog`：native f16 输入（u32 f16x2 打包）的 HGEMM，用 `dot2` 累加（`--f16in 1`）。
- `kernels/gemm/hgemm_*.Ghisprog`：fp16 打包权重（`dot2` 累加），分块尺寸多档，带线程 tile 参数。
- 驱动会与 f64 参考逐元素比较（打印 `worst abs diff`），并报告每次调用耗时与 TFLOP/s。
- 实测（4096³）：**SGEMM 11.32 TFLOP/s**（`sgemm_128x128x16_t16x8_v5`，ld4 全局 staging + 下一 k-tile 预取 + st4 staging），
  **HGEMM native f16 21.71 TFLOP/s**（`hgemm_f16_128x128x32_t16x8_v4 --f16in 1`）；
  实测峰值 12.52 / 25.26 TFLOP/s（fma_peak / dot_peak）；SGEMM 已达该指令构成发射上界的 100%，HGEMM 95%。
  12 / 25 T 需要非 FMA ≤ 88 条，而 16×8 线程块的 LDS 读取下限就是 96 条 `ds_read_b128`（gfx1031 无 `ds_read_b256`），
  属于硬件指令集层面的约束（详见 `docs/GHiSDTMP-性能报告.md` §3）。
  - 说明：默认输入是 f32；`--f16in 1` 时 A 按 f16 行主序、B 按 f16 成对打包（[m,k/2] 与 [k/2,n] 的 u32 f16x2）。
  - 生成器：`tools/gen_gemm_sprint.py`（v5/v4 候选）、`tools/autotune_gemm.py`（tile 形状扫描排序）。

---

## 15. 调度 API 与 RDNA3 离线验证

### 15.1 调度 API（`ghisdtmp::sched`）

调度层（L4）只依赖 `runtime`（`Gpu` / `Kernel` / `Arg`），不依赖 `lang` / `compile` / `host`。
完整规范见 `docs/GHiSDTMP-调度API.md`。权重 `weight ∈ 1..=1000`，四类：

| 类别 | 规范名 | 权重区间 | 默认权重 | 典型用途 |
|---|---|---:|---:|---|
| `WeightClass::Critical` | `critical` | 800..=1000 | 1000 | 交互式 decode 的当前 token |
| `WeightClass::High` | `high` | 400..=799 | 600 | prefill、交互式后续步骤 |
| `WeightClass::Normal` | `normal` | 100..=399 | 200 | 批处理、基准 |
| `WeightClass::Background` | `background` | 1..=99 | 50 | 预热、预取、后台清理 |

核心调用：

```rust
use ghisdtmp::sched::{Scheduler, Task, WeightClass};

let mut sched = Scheduler::new();
sched.submit(Task::with_class("decode-token", WeightClass::Critical, k, grid, args));
let records = sched.execute(gpu)?;   // critical → high → normal → background，同权重 FIFO
```

- 排序：类别高→低 → 同类权重高→低 → 同权重按提交序号 FIFO（`Scheduler::plan` 可先看顺序）。
- `Weight::new(0)` 返回错误（非法权重）；`WeightClass::classify(w)` 给类别；`WeightClass::range()` 给区间。
- 回归：`ghisc sched` → `sched: ALL PASS`（4 个 `vector_add` 任务，输出 `max_diff=0.000000`）。

### 15.2 RDNA3（gfx1100）离线验证

- `ghisc wmma-selftest`：17 项离线检查 `ALL PASS`（本机 gfx1031）。
  - 5 个候选内核编译静态检查：target = gfx1100、`v_wmma_f32_16x16x16_f16` 8–16 条、打印 VGPR/SGPR/LDS；
  - 负向：把 `#[target(gfx1100)]` 改为 `#[target(gfx1031)]` 必须以「wmma_init 只在 gfx1100 目标可用」拒绝；
  - 10 项 fragment 布局模拟：Rust 版 `ghisdtmp::rdna3`（与 `tools/sim_wmma_gemm.py` 同语义），
    每候选两种形状（边界块 `BM+13 × BN+5 × 2·BK`、整块 `BM × BN × BK`），相对误差 ≤ 1e-5；
  - 门控：`arch=gfx1031 is_gfx1100=false`，`GHIS_WMMA_TILES` 未设时 `wmma_tiles=false`（默认关）。
- 硬件实测（gfx1100 上的 TFLOP/s、prefill tok/s、rocprofv3 occupancy）见 `docs/GHiSDTMP-gfx1100-WMMA.md` §8，仍需 gfx1100 机器。
- v0.0.4 修复：`hgemm_wmma_64x128x32` 原 128 线程配置超 256 VGPR 无法编译，已改为 256 线程 / NT=2 重新生成。

---

*本手册对应 GHiSDTMP v0.0.4（`src/compile/` 编译器，缓存键 `GHISDTMP_COMPILER_V23`；分层模块见 `docs/GHiSDTMP-分层架构.md`；调度 API 见 `docs/GHiSDTMP-调度API.md`；`ghisllm` 本地 LLM 引擎；`ghisgemm` GEMM 基准）。*
