# GHiSDTMP 调度 API 与权重分类规范

版本：V0.0.4 · 模块 `ghisdtmp::sched`（`src/sched/mod.rs`）

调度层（L4）负责「一组已加载的内核任务，按权重分类决定发射顺序」。它只依赖运行时层
`runtime`（`Gpu` / `Kernel` / `Arg`），不依赖 `lang` / `compile` / `host`：不认识源码、
不认识 `.hsaco`、不做文件 I/O。

---

## 1. 权重分类（Weight Classification）

每个任务携带一个整数权重 `weight ∈ [1, 1000]`（`WEIGHT_MIN = 1`，`WEIGHT_MAX = 1000`）。
权重按**固定、互不重叠、连续覆盖 `1..=1000`** 的区间归入四个类别：

| 类别 | 规范名 | rank | 权重区间 | 默认权重 | 语义 / 典型用途 |
|---|---|---:|---:|---:|---|
| `WeightClass::Critical` | `critical` | 0 | 800..=1000 | 1000 | 当前关键路径：交互式 decode 的当前 token |
| `WeightClass::High` | `high` | 1 | 400..=799 | 600 | 交互式任务的后续步骤：prefill、注意力 |
| `WeightClass::Normal` | `normal` | 2 | 100..=399 | 200 | 批处理、基准测试 |
| `WeightClass::Background` | `background` | 3 | 1..=99 | 50 | 预热、权重预取、后台清理 |

规则：

- **值域**：`0` 与 `> 1000` 为非法权重。`Weight::new(0)` 返回 `Err(非法调度权重 0：合法范围是 1..=1000)`；
  `Weight::saturating(w)` 把 `0` 夹到 `1`、把 `> 1000` 夹到 `1000`。
- **分类**：`WeightClass::classify(weight)` 对 `1..=1000` 必然给出四个类别之一，对非法权重返回 `None`。
  `Weight::class()` 是它的便捷封装。
- **默认权重**：用类别构造任务（`Task::with_class` / `Weight::from(class)`）时取该类别默认权重
  （1000 / 600 / 200 / 50）。默认权重都落在各自区间内（Critical 的 1000 落在 800..=1000）。
- **解析**：`WeightClass::from_name("Critical")` 忽略大小写与首尾空白，只接受四个规范名。
- **显示**：`WeightClass` 的 `Display` 输出规范名；`Weight` 的 `Display` 输出 `"<权重> (<类别>)"`。

不变式（`ghisc sched` 与文档校验用）：

```
∀ w ∈ [1,1000]:  classify(w) = c  ⇒  c.range().0 ≤ w ≤ c.range().1
∀ c ∈ ALL:       classify(c.default_weight()) = c
∀ c ∈ ALL:       c.rank() 严格递增：Critical < High < Normal < Background
```

---

## 2. 调度顺序规范

`Scheduler::plan()` 给出的顺序是**确定的**（无随机、无抢占、无饥饿修正）：

1. **类别高者先发**：`Critical`（rank 0）→ `High`（1）→ `Normal`（2）→ `Background`（3）；
2. **同类别内权重高者先发**（数值大的在前）；
3. **同权重按提交序号 FIFO**（`seq` 小者先发，`seq` 从 0 单调递增）。

`Scheduler::execute(gpu)` 按 `plan` 的顺序在同一 `Gpu`（最高优先级流）上依次调用 `Gpu::launch`，
**全部发完后同步一次**，清空队列，并返回按实际发射顺序排列的 `DispatchRecord`。
`plan()` 不修改队列；`execute` 不修改任务的权重。

---

## 3. API 参考

### 3.1 常量

| 项 | 值 | 说明 |
|---|---|---|
| `sched::WEIGHT_MIN` | `1` | 合法权重下界（含） |
| `sched::WEIGHT_MAX` | `1000` | 合法权重上界（含） |

### 3.2 `WeightClass`

```rust
pub enum WeightClass { Critical, High, Normal, Background }

impl WeightClass {
    pub const ALL: [WeightClass; 4];              // [Critical, High, Normal, Background]
    pub const fn name(self) -> &'static str;      // "critical" | "high" | "normal" | "background"
    pub const fn rank(self) -> u8;                // 0..=3
    pub const fn range(self) -> (u32, u32);       // 闭区间 (lo, hi)
    pub const fn default_weight(self) -> u32;     // 1000 | 600 | 200 | 50
    pub const fn classify(weight: u32) -> Option<WeightClass>;
    pub fn from_name(name: &str) -> Option<WeightClass>;
}
```

`WeightClass` 可排序（`Ord`）：派生顺序与 `rank` 一致（`Critical < High < Normal < Background`）。

### 3.3 `Weight`

```rust
pub struct Weight(u16);                           // 构造保证 1..=1000

impl Weight {
    pub fn new(weight: u32) -> Result<Weight, String>;   // 非法值返回 Err
    pub fn saturating(weight: u32) -> Weight;            // 夹紧到 [1, 1000]
    pub const fn get(self) -> u32;                       // 1..=1000
    pub const fn class(self) -> WeightClass;             // 类别
}
impl From<WeightClass> for Weight;                // 取类别默认权重
impl std::fmt::Display for Weight;                // "<权重> (<类别>)"
```

### 3.4 `Task<'a>`

```rust
pub struct Task<'a> {
    pub name: String,
    pub weight: Weight,
    pub kernel: &'a Kernel,          // 已加载的内核（来自 GpuProgram）
    pub grid: (u32, u32, u32),
    pub args: Vec<Arg<'a>>,          // Buffer / U32 / F32
}

impl<'a> Task<'a> {
    pub fn new(name: impl Into<String>, weight: u32,
               kernel: &'a Kernel, grid: (u32, u32, u32),
               args: Vec<Arg<'a>>) -> Result<Task<'a>, String>;
    pub fn with_class(name: impl Into<String>, class: WeightClass,
                      kernel: &'a Kernel, grid: (u32, u32, u32),
                      args: Vec<Arg<'a>>) -> Task<'a>;
    pub fn class(&self) -> WeightClass;
}
```

### 3.5 `Scheduler<'a>`

```rust
pub struct Scheduler<'a> { /* queue: Vec<Queued<'a>>, next_seq: u64 */ }

impl<'a> Scheduler<'a> {
    pub fn new() -> Scheduler<'a>;
    pub fn submit(&mut self, task: Task<'a>) -> u64;      // 返回提交序号 seq
    pub fn len(&self) -> usize;
    pub fn is_empty(&self) -> bool;
    pub fn plan(&self) -> Vec<&Task<'a>>;                 // 确定性顺序，不执行
    pub fn execute(&mut self, gpu: &Gpu) -> Result<Vec<DispatchRecord>, String>;
    pub fn clear(&mut self);                              // 丢弃队列
}
impl Default for Scheduler<'_>;
```

### 3.6 `DispatchRecord`

```rust
pub struct DispatchRecord {
    pub seq: u64,                 // 提交序号
    pub name: String,             // 任务名
    pub weight: u32,              // 数值权重
    pub class: WeightClass,       // 权重类别
    pub grid: (u32, u32, u32),    // 启动网格
}
```

---

## 4. 最小用法

```rust
use ghisdtmp::sched::{Scheduler, Task, WeightClass};

// kernel: &Kernel（已由 GpuProgram 加载），args 借用 GpuBuffer
let mut sched = Scheduler::new();

// 按类别默认权重（1000 / 600 / 200 / 50）
sched.submit(Task::with_class("decode-token",  WeightClass::Critical,   k, grid, args0));
sched.submit(Task::with_class("prefill-chunk", WeightClass::High,       k, grid, args1));
sched.submit(Task::with_class("batch-job",     WeightClass::Normal,     k, grid, args2));
sched.submit(Task::with_class("warmup-copy",   WeightClass::Background, k, grid, args3));

// 或者显式权重（Task::new 校验 1..=1000）
let t = Task::new("custom", 750, k, grid, args4)?;   // 750 → High
sched.submit(t);

for r in sched.execute(gpu)? {
    println!("{} {} {} {:?}", r.seq, r.name, r.class, r.weight);
}
```

---

## 5. CLI 演示：`ghisc sched`

`ghisc sched` 编译并加载 `kernels/vector_add.Ghisprog`，按 `background → normal → critical → high`
的**乱序**提交 4 个任务，打印权重分类表、`plan` 顺序、实际发射顺序，并逐个校验输出
（`vector_add` 的 `max_diff = 0.000000`）。实测输出（RX 6700 XT，gfx1031）：

```
调度权重分类（weight ∈ 1..=1000）：
  critical   rank=0 range=800..=1000 default=1000
  high       rank=1 range=400..=799  default=600
  normal     rank=2 range=100..=399  default=200
  background rank=3 range=  1..=99   default=50
  submit #0 warmup-copy   class=background weight=50
  submit #1 batch-job     class=normal     weight=200
  submit #2 decode-token  class=critical   weight=1000
  submit #3 prefill-chunk class=high       weight=600
  weight-check: Weight::new(0) -> Err(非法调度权重 0：合法范围是 1..=1000)
  plan order: decode-token -> prefill-chunk -> batch-job -> warmup-copy
  dispatch order:
    seq=2 decode-token  class=critical   weight=1000 grid=(64, 1, 1)
    seq=3 prefill-chunk class=high       weight=600 grid=(64, 1, 1)
    seq=1 batch-job     class=normal     weight=200 grid=(64, 1, 1)
    seq=0 warmup-copy   class=background weight=50 grid=(64, 1, 1)
  [PASS] job warmup-copy (background): max_diff=0.000000
  [PASS] job batch-job (normal): max_diff=0.000000
  [PASS] job decode-token (critical): max_diff=0.000000
  [PASS] job prefill-chunk (high): max_diff=0.000000
sched: ALL PASS
```

---

## 6. 与 LLM 推理的权重映射建议

`ghisllm` 的现有 kernel（GEMV / attention / RMSNorm / RoPE 等）仍直接 `gpu.launch`；
把任务改走 `Scheduler` 时，建议按下表取权重（同类别内再按「越靠前越先发」微调）：

| 推理阶段 | 类别 | 建议权重 |
|---|---|---:|
| decode 单 token 的关键路径（qkv / attn / down / out） | Critical | 1000（或 800–1000 内按顺序递减） |
| prefill 批量 token（`attn_batch` / 大 GEMM） | High | 600（或 400–799） |
| `pcheck` / `bench` 的对照与基准 | Normal | 200 |
| 预热、权重预取、清理 | Background | 50 |

优先级语义是**同流内的发射顺序**，不是跨流抢占：进入 `Scheduler` 的任务共享 `Gpu` 的最高优先级流，
按上述顺序依次发射、最后同步一次。真正的抢占需要多流 + HIP `hipStreamCreateWithPriority` 的流优先级，
不在本 API 的职责内。

---

## 7. 校验

`ghisc sched` 是调度 API 的运行时回归（提交乱序 → 发射有序 + 数值正确 → `sched: ALL PASS`）。
库层不变式由 `Weight::new` / `WeightClass::classify` / `WeightClass::ALL` 的常量表保证，
编译期类型检查由 `cargo check` 覆盖（`docs/GHiSDTMP-分层架构.md` §6）。
