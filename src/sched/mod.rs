//! L4 — GHiSDTMP 语言调度 API（调度层）。
//!
//! 调度层夹在运行时（L3 `runtime`）与应用（L5 `llm` / `rrdb` / `rdna3`）之间：
//! 只依赖 `runtime` 的 [`Gpu`] / [`Kernel`] / [`Arg`]，**不依赖** `lang` / `compile` /
//! `host`。它不认识源码、不认识 `.hsaco`、不做文件 I/O —— 只负责「拿到一组已加载的
//! 内核任务，按权重分类决定发射顺序」。
//!
//! # 权重分类规范（Weight Classification）
//!
//! 每个任务携带一个整数权重 `weight ∈ [1, 1000]`（[`WEIGHT_MIN`] / [`WEIGHT_MAX`]）。
//! 权重按固定区间归入四个类别（[`WeightClass`]）：
//!
//! | 类别 | 名称 | 权重区间 | 默认权重 | 语义 / 典型用途 |
//! |---|---|---:|---:|---|
//! | [`WeightClass::Critical`] | `critical` | 800..=1000 | 1000 | 当前关键路径：交互式 decode 的当前 token |
//! | [`WeightClass::High`] | `high` | 400..=799 | 600 | 交互式任务的后续步骤：prefill、注意力 |
//! | [`WeightClass::Normal`] | `normal` | 100..=399 | 200 | 批处理、基准测试 |
//! | [`WeightClass::Background`] | `background` | 1..=99 | 50 | 预热、权重预取、后台清理 |
//!
//! 区间互不重叠且连续覆盖 `1..=1000`；`0` 与 `> 1000` 为非法权重（[`Weight::new`]
//! 返回错误，[`Weight::saturating`] 夹紧到合法区间）。
//!
//! # 调度顺序规范
//!
//! [`Scheduler::plan`] 给出的顺序是确定的（无随机、无抢占）：
//! 1. 类别高者先发：`Critical` → `High` → `Normal` → `Background`；
//! 2. 同类别内权重高者先发；
//! 3. 同权重按提交序号（FIFO）先来先发。
//!
//! [`Scheduler::execute`] 按该顺序在调用方给的 [`Gpu`] 上依次发射，全部发完后同步一次，
//! 返回每条任务的 [`DispatchRecord`]（提交序号、名称、权重、类别、grid）。

use std::fmt;

use crate::runtime::{Arg, Gpu, Kernel};

/// 合法权重下界（含）。
pub const WEIGHT_MIN: u32 = 1;
/// 合法权重上界（含）。
pub const WEIGHT_MAX: u32 = 1000;

/// 权重类别（四个互不重叠的权重区间）。
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WeightClass {
    /// 800..=1000：当前关键路径（交互式 decode 的当前 token）。
    Critical,
    /// 400..=799：交互式任务的后续步骤（prefill、注意力）。
    High,
    /// 100..=399：批处理、基准测试。
    Normal,
    /// 1..=99：预热、权重预取、后台清理。
    Background,
}

impl WeightClass {
    /// 按调度优先级从高到低排列的全部类别。
    pub const ALL: [WeightClass; 4] = [
        WeightClass::Critical,
        WeightClass::High,
        WeightClass::Normal,
        WeightClass::Background,
    ];

    /// 小写规范名（`critical` / `high` / `normal` / `background`）。
    pub const fn name(self) -> &'static str {
        match self {
            WeightClass::Critical => "critical",
            WeightClass::High => "high",
            WeightClass::Normal => "normal",
            WeightClass::Background => "background",
        }
    }

    /// 优先级序号：0 = Critical（最高）… 3 = Background（最低）。
    pub const fn rank(self) -> u8 {
        match self {
            WeightClass::Critical => 0,
            WeightClass::High => 1,
            WeightClass::Normal => 2,
            WeightClass::Background => 3,
        }
    }

    /// 该类别的权重区间 `(下界, 上界)`，闭区间。
    pub const fn range(self) -> (u32, u32) {
        match self {
            WeightClass::Critical => (800, 1000),
            WeightClass::High => (400, 799),
            WeightClass::Normal => (100, 399),
            WeightClass::Background => (1, 99),
        }
    }

    /// 该类别的默认权重（[`Weight::from`] 使用）。
    pub const fn default_weight(self) -> u32 {
        match self {
            WeightClass::Critical => 1000,
            WeightClass::High => 600,
            WeightClass::Normal => 200,
            WeightClass::Background => 50,
        }
    }

    /// 把合法权重（1..=1000）归入类别；`0` 或 `> 1000` 返回 `None`。
    pub const fn classify(weight: u32) -> Option<WeightClass> {
        if weight >= 800 && weight <= 1000 {
            Some(WeightClass::Critical)
        } else if weight >= 400 && weight < 800 {
            Some(WeightClass::High)
        } else if weight >= 100 && weight < 400 {
            Some(WeightClass::Normal)
        } else if weight >= 1 && weight < 100 {
            Some(WeightClass::Background)
        } else {
            None
        }
    }

    /// 由规范名解析类别（忽略大小写）。
    pub fn from_name(name: &str) -> Option<WeightClass> {
        let n = name.trim().to_ascii_lowercase();
        WeightClass::ALL.iter().copied().find(|c| c.name() == n)
    }
}

impl fmt::Display for WeightClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// 合法调度权重（1..=1000）。构造后其类别由 [`Weight::class`] 给出。
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Weight(u16);

impl Weight {
    /// 校验构造：`weight ∈ [1, 1000]`，否则返回错误。
    pub fn new(weight: u32) -> Result<Weight, String> {
        if weight < WEIGHT_MIN || weight > WEIGHT_MAX {
            return Err(format!(
                "非法调度权重 {weight}：合法范围是 {WEIGHT_MIN}..={WEIGHT_MAX}"
            ));
        }
        Ok(Weight(weight as u16))
    }

    /// 夹紧构造：`0` → 1，`> 1000` → 1000。
    pub fn saturating(weight: u32) -> Weight {
        Weight(weight.clamp(WEIGHT_MIN, WEIGHT_MAX) as u16)
    }

    /// 数值权重（1..=1000）。
    pub const fn get(self) -> u32 {
        self.0 as u32
    }

    /// 所属类别。
    pub const fn class(self) -> WeightClass {
        match WeightClass::classify(self.0 as u32) {
            Some(c) => c,
            // 不可能发生：Weight 的构造保证 1..=1000
            None => WeightClass::Background,
        }
    }
}

impl From<WeightClass> for Weight {
    fn from(c: WeightClass) -> Weight {
        Weight(c.default_weight() as u16)
    }
}

impl fmt::Display for Weight {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} ({})", self.0, self.class())
    }
}

/// 一条待调度的内核任务。
pub struct Task<'a> {
    /// 供日志/统计使用的任务名。
    pub name: String,
    /// 调度权重（决定类别与顺序）。
    pub weight: Weight,
    /// 已加载的内核（来自某个 [`crate::runtime::GpuProgram`]）。
    pub kernel: &'a Kernel,
    /// 启动网格 `(x, y, z)`。
    pub grid: (u32, u32, u32),
    /// 内核参数（借用缓冲区）。
    pub args: Vec<Arg<'a>>,
}

impl<'a> Task<'a> {
    /// 用显式权重构造任务。
    pub fn new(
        name: impl Into<String>,
        weight: u32,
        kernel: &'a Kernel,
        grid: (u32, u32, u32),
        args: Vec<Arg<'a>>,
    ) -> Result<Task<'a>, String> {
        Ok(Task {
            name: name.into(),
            weight: Weight::new(weight)?,
            kernel,
            grid,
            args,
        })
    }

    /// 用类别默认权重构造任务。
    pub fn with_class(
        name: impl Into<String>,
        class: WeightClass,
        kernel: &'a Kernel,
        grid: (u32, u32, u32),
        args: Vec<Arg<'a>>,
    ) -> Task<'a> {
        Task {
            name: name.into(),
            weight: Weight::from(class),
            kernel,
            grid,
            args,
        }
    }

    /// 任务类别（由权重导出）。
    pub fn class(&self) -> WeightClass {
        self.weight.class()
    }
}

/// 一次 [`Scheduler::execute`] 的发射记录。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DispatchRecord {
    /// 提交序号（FIFO 依据）。
    pub seq: u64,
    /// 任务名。
    pub name: String,
    /// 数值权重。
    pub weight: u32,
    /// 权重类别。
    pub class: WeightClass,
    /// 启动网格。
    pub grid: (u32, u32, u32),
}

struct Queued<'a> {
    seq: u64,
    task: Task<'a>,
}

impl<'a> Queued<'a> {
    /// 排序键：类别升序（高优先级在前）→ 权重降序 → 提交序号升序。
    fn order_key(&self) -> (u8, std::cmp::Reverse<u32>, u64) {
        (
            self.task.class().rank(),
            std::cmp::Reverse(self.task.weight.get()),
            self.seq,
        )
    }
}

/// 调度器：任务入队 → 确定性排序 → 在 GPU 上发射。
///
/// 调度器本身不创建流、不做拷贝、不做编译；它只在调用方给定的 [`Gpu`] 上按
/// 权重分类顺序调用 [`Gpu::launch`]。
#[derive(Default)]
pub struct Scheduler<'a> {
    queue: Vec<Queued<'a>>,
    next_seq: u64,
}

impl<'a> Scheduler<'a> {
    /// 新建空调度器。
    pub fn new() -> Scheduler<'a> {
        Scheduler {
            queue: Vec::new(),
            next_seq: 0,
        }
    }

    /// 入队一条任务，返回它的提交序号（从 0 开始，单调递增）。
    pub fn submit(&mut self, task: Task<'a>) -> u64 {
        let seq = self.next_seq;
        self.next_seq += 1;
        self.queue.push(Queued { seq, task });
        seq
    }

    /// 当前排队任务数。
    pub fn len(&self) -> usize {
        self.queue.len()
    }

    /// 队列为空。
    pub fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }

    /// 按调度规范排出执行顺序（不执行、不修改队列）。
    pub fn plan(&self) -> Vec<&Task<'a>> {
        let mut order: Vec<&Queued<'a>> = self.queue.iter().collect();
        order.sort_by_key(|q| q.order_key());
        order.into_iter().map(|q| &q.task).collect()
    }

    /// 按调度顺序发射全部排队任务，全部发完后同步一次，并清空队列。
    ///
    /// 返回按实际发射顺序排列的 [`DispatchRecord`]。
    pub fn execute(&mut self, gpu: &Gpu) -> Result<Vec<DispatchRecord>, String> {
        let mut order: Vec<usize> = (0..self.queue.len()).collect();
        order.sort_by_key(|&i| self.queue[i].order_key());
        let mut records = Vec::with_capacity(order.len());
        for &i in &order {
            let q = &self.queue[i];
            gpu.launch(q.task.kernel, q.task.grid, &q.task.args)?;
            records.push(DispatchRecord {
                seq: q.seq,
                name: q.task.name.clone(),
                weight: q.task.weight.get(),
                class: q.task.weight.class(),
                grid: q.task.grid,
            });
        }
        self.queue.clear();
        gpu.sync()?;
        Ok(records)
    }

    /// 清空队列（不执行）。
    pub fn clear(&mut self) {
        self.queue.clear();
    }
}
