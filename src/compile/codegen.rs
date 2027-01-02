//! L2 — GHiSDTMP code generator: AST → AMDGPU (gfx1031) assembly + kernel descriptor.

use std::collections::HashMap;

use crate::kernel::KernelInfo;
use crate::lang::ast::*;
use crate::lang::parser::lit_of;

const ZERO_V: u32 = 3; // v3 is permanently zero



#[derive(Clone)]
struct ParamInfo {
    name: String,
    ty: Ty,
    offset: u32,
    size: u32,
}

#[derive(Clone)]
struct Var {
    reg: u32,
    ty: Ty,
    mutable: bool,
}

#[derive(Clone)]
struct SharedSlot {
    offset: u32,
    count: u32,
    elem: Elem,
}

struct EVal {
    reg: u32,
    ty: Ty,
}

enum UOp {
    Const(u32),
    Sgpr { idx: u32, owned: bool },
}

struct Cg {
    out: String,
    vg_next: u32,
    vg_max: u32,
    vg_free: Vec<u32>,
    sg_next: u32,
    sg_max: u32,
    sg_free: Vec<u32>,
    scopes: Vec<HashMap<String, Var>>,
    loop_vars: Vec<(String, u32)>,
    scalar_params: HashMap<String, (u32, Ty)>,
    buffers: HashMap<String, (u32, u32, Elem)>,
    shared: HashMap<String, SharedSlot>,
    group_bytes: u32,
    labels: u32,
    wg: (u32, u32, u32),
    param_infos: Vec<ParamInfo>,
    kernarg_size: u32,
    in_kernel_body: bool,
    /// Registers holding outstanding global loads (vmcnt) / LDS reads (lgkmcnt).
    pending_vm: Vec<u32>,
    pending_lds: Vec<u32>,
    /// Set when a control-flow merge produced a pending LDS set whose entries may
    /// not all have been issued dynamically (phantom entries); forces full waits.
    lds_uncertain: bool,
    vm_uncertain: bool,
    /// Registers owned by named `let` variables (not in the temp free list).
    var_regs: Vec<u32>,
    /// Peephole state: (dst_reg, src_reg) pairs whose `v_lshlrev_b32 vD, 2, vS`
    /// result is still live (invalidated whenever a participating register is written).
    shift_cache: Vec<(u32, u32)>,
    /// Persistent `value << 2` cache for shared-memory addressing: (src reg, dst reg).
    /// `shift_cache` is keyed by the destination temp, so it thrashes when a loop
    /// alternates between two base registers (e.g. A row base and B col base);
    /// this keeps the byte offset in a dedicated, never-freed register for as long
    /// as the source register is not rewritten.
    shift2_live: Vec<(u32, u32)>,
    /// Immutable `let` bindings proven loop-invariant (uniform scalar), keyed by
    /// scope; lets `for i in range(min(16, ncin - ci_base))` use them as bounds.
    uniform_scopes: Vec<HashMap<String, Expr>>,
    /// Target GPU of the kernel being compiled, normalised (e.g. "gfx1031", "gfx1100").
    target: String,
}

fn vreg_num(tok: &str) -> Option<u32> {
    let t = tok.trim();
    let rest = t.strip_prefix('v')?;
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() {
        return None;
    }
    digits.parse::<u32>().ok()
}

/// VGPRs written by an emitted AMDGPU instruction line (first operand, plus
/// both halves for `v[a:b]` pairs).
fn written_vregs(s: &str) -> Vec<u32> {
    let mut out = Vec::new();
    let mut toks = s.splitn(2, ' ');
    let op = toks.next().unwrap_or("");
    let rest = toks.next().unwrap_or("");
    let writes_dest = op.starts_with("v_")
        || op.starts_with("ds_read")
        || op.starts_with("global_load");
    if !writes_dest {
        return out;
    }
    let first = rest.split(',').next().unwrap_or("").trim();
    if let Some(open) = first.find('[') {
        if let Some(close) = first.find(']') {
            let inner = &first[open + 1..close];
            let mut parts = inner.split(':');
            if let Some(a) = parts.next().and_then(vreg_num) {
                let b = parts.next().and_then(vreg_num).unwrap_or(a);
                if b >= a && b - a <= 15 {
                    for rr in a..=b {
                        out.push(rr);
                    }
                } else {
                    out.push(a);
                }
                return out;
            }
        }
    }
    if let Some(n) = vreg_num(first) {
        out.push(n);
    }
    out
}

fn expr_mentions(e: &Expr, name: &str) -> bool {
    match e {
        Expr::Int(_) | Expr::Float(_) | Expr::Bool(_) => false,
        Expr::Var(n) => n == name,
        Expr::Bin(_, l, r) | Expr::Cmp(_, l, r) | Expr::Log(_, l, r) => {
            expr_mentions(l, name) || expr_mentions(r, name)
        }
        Expr::Un(_, x) => expr_mentions(x, name),
        Expr::Load(_, idx) => expr_mentions(idx, name),
        Expr::Member(_, _) => false,
        Expr::Call(_, args) => args.iter().any(|a| expr_mentions(a, name)),
        Expr::Cast(x, _) => expr_mentions(x, name),
    }
}

fn stmt_mentions(st: &Stmt, name: &str) -> bool {
    match st {
        Stmt::Let { name: n, expr, .. } => n == name || expr_mentions(expr, name),
        Stmt::AssignVar { name: n, expr } => n == name || expr_mentions(expr, name),
        Stmt::Store { index, value, .. } => {
            expr_mentions(index, name) || expr_mentions(value, name)
        }
        Stmt::If {
            cond,
            then_body,
            else_body,
        } => {
            expr_mentions(cond, name)
                || then_body.iter().any(|s| stmt_mentions(s, name))
                || else_body
                    .as_ref()
                    .map(|b| b.iter().any(|s| stmt_mentions(s, name)))
                    .unwrap_or(false)
        }
        Stmt::For {
            var,
            start,
            end,
            body,
        } => {
            var == name
                || expr_mentions(start, name)
                || expr_mentions(end, name)
                || body.iter().any(|s| stmt_mentions(s, name))
        }
        Stmt::VLet { index, names: vars, .. } => {
            expr_mentions(index, name) || vars.iter().any(|v| v == name)
        }
        Stmt::WmmaInit { names } => names.iter().any(|v| v == name),
        Stmt::Wmma { acc, a, b } => acc
            .iter()
            .chain(a.iter())
            .chain(b.iter())
            .any(|v| v == name),
        Stmt::St4 { index, vals, .. } => {
            expr_mentions(index, name) || vals.iter().any(|v| expr_mentions(v, name))
        }
        Stmt::Shared { .. } | Stmt::Barrier | Stmt::Nop => false,
    }
}

/// For each `let` variable declared directly in this block, the index of the last
/// statement in this block that mentions it (register recycling / last-use release).
fn compute_last_use(stmts: &[Stmt]) -> HashMap<String, usize> {
    let mut last: HashMap<String, usize> = HashMap::new();
    for (i, st) in stmts.iter().enumerate() {
        if let Stmt::Let { name, .. } = st {
            last.insert(name.clone(), i);
        }
        if let Stmt::VLet { names, .. } = st {
            for n in names {
                last.insert(n.clone(), i);
            }
        }
        if let Stmt::WmmaInit { names } = st {
            for n in names {
                last.insert(n.clone(), i);
            }
        }
    }
    for (i, st) in stmts.iter().enumerate() {
        for (name, l) in last.iter_mut() {
            if *l < i && stmt_mentions(st, name) {
                *l = i;
            }
        }
    }
    last
}

impl Cg {
    fn new(
        wg: (u32, u32, u32),
        param_infos: Vec<ParamInfo>,
        kernarg_size: u32,
        shared: HashMap<String, SharedSlot>,
        group_bytes: u32,
        target: &str,
    ) -> Cg {
        Cg {
            out: String::new(),
            vg_next: 4,
            vg_max: 4,
            vg_free: Vec::new(),
            sg_next: 9,
            sg_max: 9,
            sg_free: Vec::new(),
            scopes: Vec::new(),
            loop_vars: Vec::new(),
            scalar_params: HashMap::new(),
            buffers: HashMap::new(),
            shared,
            group_bytes,
            labels: 0,
            wg,
            param_infos,
            kernarg_size,
            in_kernel_body: false,
            pending_vm: Vec::new(),
            pending_lds: Vec::new(),
            lds_uncertain: false,
            vm_uncertain: false,
            var_regs: Vec::new(),
            shift_cache: Vec::new(),
            shift2_live: Vec::new(),
            uniform_scopes: Vec::new(),
            target: target.to_string(),
        }
    }

    /// True when `e` is a uniform (workgroup-wide) u32 scalar expression.
    fn is_uniform(&self, e: &Expr) -> bool {
        match e {
            Expr::Int(_) => true,
            Expr::Var(name) => {
                if self
                    .uniform_scopes
                    .iter()
                    .rev()
                    .any(|m| m.contains_key(name))
                {
                    return true;
                }
                if self.lookup_loop_var(name).is_some() {
                    return true;
                }
                matches!(self.scalar_params.get(name), Some((_, Ty::U32)))
            }
            Expr::Bin(op, l, r) => {
                matches!(
                    op,
                    BinOp::Add
                        | BinOp::Sub
                        | BinOp::Mul
                        | BinOp::Shl
                        | BinOp::Shr
                        | BinOp::BitAnd
                        | BinOp::BitOr
                ) && self.is_uniform(l)
                    && self.is_uniform(r)
            }
            Expr::Call(name, args) if (name == "min" || name == "max") && args.len() == 2 => {
                self.is_uniform(&args[0]) && self.is_uniform(&args[1])
            }
            Expr::Call(name, args) if name == "len" && args.len() == 1 => match &args[0] {
                Expr::Var(n) => self.shared.contains_key(n),
                _ => false,
            },
            // A constant-index load from a pointer kernel parameter is a uniform scalar
            // (read with s_load_dword from the global buffer).
            Expr::Load(buf, idx) => {
                self.buffers.contains_key(buf) && matches!(**idx, Expr::Int(_))
            }
            _ => false,
        }
    }

    /// True when the boolean condition `e` depends only on uniform (workgroup-wide)
    /// scalar values, so an `if` can compile to a scalar compare + branch.
    fn is_uniform_cond(&self, e: &Expr) -> bool {
        match e {
            Expr::Cmp(_, l, r) => self.is_uniform(l) && self.is_uniform(r),
            Expr::Log(_, l, r) => self.is_uniform_cond(l) && self.is_uniform_cond(r),
            Expr::Un(UnOp::Not, x) => self.is_uniform_cond(x),
            _ => false,
        }
    }

    /// Emit a scalar branch to `target` when `cond == want_true` (uniform conditions only).
    fn emit_branch(&mut self, cond: &Expr, target: &str, want_true: bool) -> Result<(), String> {
        match cond {
            Expr::Cmp(op, l, r) => {
                let ins = match op {
                    CmpOp::Lt => "s_cmp_lt_u32",
                    CmpOp::Le => "s_cmp_le_u32",
                    CmpOp::Gt => "s_cmp_gt_u32",
                    CmpOp::Ge => "s_cmp_ge_u32",
                    CmpOp::Eq => "s_cmp_eq_u32",
                    CmpOp::Ne => "s_cmp_lg_u32",
                };
                let a = self.uniform(l)?;
                let b = self.uniform(r)?;
                let sa = self.uop_sgpr(a)?;
                let sb = self.uop_sgpr(b)?;
                self.line(&format!("{ins} s{sa}, s{sb}"));
                self.free_s(sa);
                self.free_s(sb);
                self.line(&format!(
                    "s_cbranch_{} {target}",
                    if want_true { "scc1" } else { "scc0" }
                ));
                Ok(())
            }
            Expr::Un(UnOp::Not, x) => self.emit_branch(x, target, !want_true),
            Expr::Log(LogOp::And, l, r) => {
                if want_true {
                    let skip = self.label("and_skip");
                    self.emit_branch(l, &skip, false)?;
                    self.emit_branch(r, &skip, false)?;
                    self.line(&format!("s_branch {target}"));
                    self.raw(&format!("{skip}:"));
                } else {
                    self.emit_branch(l, target, false)?;
                    self.emit_branch(r, target, false)?;
                }
                Ok(())
            }
            Expr::Log(LogOp::Or, l, r) => {
                if want_true {
                    self.emit_branch(l, target, true)?;
                    self.emit_branch(r, target, true)?;
                } else {
                    let skip = self.label("or_skip");
                    self.emit_branch(l, &skip, true)?;
                    self.emit_branch(r, &skip, true)?;
                    self.line(&format!("s_branch {target}"));
                    self.raw(&format!("{skip}:"));
                }
                Ok(())
            }
            _ => Err("内部错误：非均匀条件不能走标量分支".to_string()),
        }
    }

    fn emit_line(&mut self, s: &str) {
        self.out.push('\t');
        self.out.push_str(s);
        self.out.push('\n');
    }

    fn line(&mut self, s: &str) {
        // Peephole: drop a repeated `v_lshlrev_b32 vD, 2, vS` when vD still holds
        // that value (nothing wrote vD/vS in between).  Shared-memory loads that
        // only differ by an immediate offset share one address computation.
        let (opcode, rest) = match s.find(' ') {
            Some(i) => (&s[..i], &s[i + 1..]),
            None => (s, ""),
        };
        // Persistent shift2 cache: any write to the source or the cached result
        // kills the entry, on every path (including the shift_cache early return).
        if opcode.starts_with('v') || opcode.starts_with("ds_read") || opcode.starts_with("global_load") {
            let written = written_vregs(s);
            if !written.is_empty() {
                self.shift2_live
                    .retain(|&(src, dst)| !written.contains(&src) && !written.contains(&dst));
            }
        }
        if opcode == "v_lshlrev_b32" {
            let mut it = rest.splitn(2, ',');
            let dst = it.next().unwrap_or("").trim().to_string();
            let src = it.next().unwrap_or("");
            let mut sit = src.splitn(2, ',');
            let amt = sit.next().unwrap_or("").trim();
            let src_reg = sit.next().unwrap_or("").trim();
            if amt == "2" {
                if let (Some(o), Some(i)) = (vreg_num(&dst), vreg_num(src_reg)) {
                    if self.shift_cache.contains(&(o, i)) {
                        return; // already computed and still live
                    }
                    // Writing vD invalidates any cached value that read vD.
                    self.shift_cache.retain(|&(a, b)| a != o && b != o);
                    self.shift_cache.push((o, i));
                    self.emit_line(s);
                    return;
                }
            }
        }
        let written = written_vregs(s);
        if !written.is_empty() {
            self.shift_cache
                .retain(|&(o, i)| !written.contains(&o) && !written.contains(&i));
        }
        if opcode.starts_with("s_branch")
            || opcode.starts_with("s_cbranch")
            || opcode.starts_with("s_barrier")
            || opcode.starts_with("s_endpgm")
        {
            self.shift_cache.clear();
        }
        // Predicated regions (if/elif/else) change exec_lo: a register written under
        // one mask holds the right value only for the active lanes, so any cached
        // shift must be recomputed after the mask is restored.
        if opcode.starts_with('s') {
            let dst = rest.split(',').next().unwrap_or("").trim();
            if dst == "exec_lo" || dst == "exec" {
                self.shift_cache.clear();
            }
        }
        self.emit_line(s);
    }
    /// Return a register holding `v{src} << 2` (byte offset for LDS/LDG indexing).
    /// The result register is allocated once per live source register and never
    /// freed; the entry is dropped by `line()` as soon as `src` (or the result) is
    /// written again.  Saves a `v_lshlrev_b32` per load in loops that keep a
    /// constant element index while only the immediate LDS offset changes.
    /// Returns (reg, owned).  Only named variables are cached persistently; a
    /// temporary index gets a fresh register that the caller must release.
    fn shl2_reg(&mut self, src: u32) -> Result<(u32, bool), String> {
        if let Some(&(_, d)) = self.shift2_live.iter().find(|(s, _)| *s == src) {
            return Ok((d, false));
        }
        let d = self.alloc_v()?;
        self.line(&format!("v_lshlrev_b32 v{d}, 2, v{src}"));
        if self.var_regs.contains(&src) {
            self.shift2_live.push((src, d));
            Ok((d, false))
        } else {
            Ok((d, true))
        }
    }
    fn raw(&mut self, s: &str) {
        // Labels / raw directives act as a basic-block boundary for the peephole.
        self.shift_cache.clear();
        self.out.push_str(s);
        self.out.push('\n');
    }
    fn label(&mut self, tag: &str) -> String {
        let id = self.labels;
        self.labels += 1;
        format!(".L{tag}_{id}")
    }

    fn alloc_v(&mut self) -> Result<u32, String> {
        // vg_free is kept sorted descending by free_v(), so pop() always returns
        // the lowest free register (deterministic regardless of HashMap order).
        if let Some(r) = self.vg_free.pop() {
            return Ok(r);
        }
        let r = self.vg_next;
        self.vg_next += 1;
        if self.vg_next > 256 {
            return Err(format!("GHiSDTMP: VGPR 使用超过上限（256），当前 {}", self.vg_next));
        }
        if self.vg_next > self.vg_max {
            self.vg_max = self.vg_next;
        }
        Ok(r)
    }
    /// Allocate `n` consecutive VGPRs aligned to `align` (4 for ds_read_b128,
    /// 2 for ds_read_b64), reusing a contiguous hole in the free list if any.
    fn alloc_v_run(&mut self, n: u32, align: u32) -> Result<u32, String> {
        let mut lo = ((4 + align - 1) / align) * align;
        while lo + n <= 256 {
            if (lo..lo + n).all(|r| self.vg_free.contains(&r)) {
                self.vg_free.retain(|&r| r < lo || r >= lo + n);
                return Ok(lo);
            }
            lo += align;
        }
        let mut base = self.vg_next;
        if base % align != 0 {
            base += align - base % align;
        }
        let end = base + n;
        if end > 256 {
            return Err(format!(
                "GHiSDTMP: VGPR 连续分配超过上限（256），需要 v{base}..v{end}"
            ));
        }
        self.vg_next = end;
        if self.vg_next > self.vg_max {
            self.vg_max = self.vg_next;
        }
        Ok(base)
    }
    fn free_v(&mut self, r: u32) {
        if self.var_regs.contains(&r) {
            return;
        }
        self.settle_pending(true, &[r]);
        self.settle_pending(false, &[r]);
        if r >= 4 && !self.vg_free.contains(&r) {
            self.vg_free.push(r);
            // Deterministic allocation: the free list is kept in descending order
            // so alloc_v() (pop) always hands out the lowest free register,
            // independent of HashMap iteration order when scopes are popped.
            self.vg_free.sort_unstable_by(|a, b| b.cmp(a));
        }
    }
    /// Before an instruction reads one of `regs`, wait only for outstanding loads
    /// that write those registers (lets independent loads overlap).
    fn use_regs(&mut self, regs: &[u32]) {
        self.settle_pending(true, regs);
        self.settle_pending(false, regs);
    }
    /// Precise wait: if one of `regs` is written by a pending load at position `i`
    /// of an in-order queue of length `n`, emit `s_waitcnt kind(n - 1 - i)` so only
    /// that load and its predecessors must complete; later loads stay in flight.
    /// LDS pending entries encode `base | (width << 16)`: one entry per instruction
    /// so `lgkmcnt(n)` counts LDS *instructions*, not destination registers.
    fn lds_push(&mut self, base: u32, width: u32) {
        self.pending_lds.push(base | (width << 16));
    }
    fn vm_pending_reg(&self, reg: u32) -> bool {
        self.pending_vm.iter().any(|r| {
            let base = r & 0xffff;
            let width = r >> 16;
            reg >= base && reg < base + width
        })
    }
    fn settle_pending(&mut self, is_vm: bool, regs: &[u32]) {
        let kind = if is_vm { "vmcnt" } else { "lgkmcnt" };
        let mut idx: Option<usize> = None;
        {
            let pend: &Vec<u32> = if is_vm { &self.pending_vm } else { &self.pending_lds };
            for (i, r) in pend.iter().enumerate() {
                // Entries encode base | (width << 16): one entry per load instruction so
                // vmcnt/lgkmcnt count instructions, and vector results cover width regs.
                let base = r & 0xffff;
                let width = r >> 16;
                if regs.iter().any(|x| *x >= base && *x < base + width) {
                    idx = Some(i);
                }
            }
        }
        let uncertain = if is_vm { self.vm_uncertain } else { self.lds_uncertain };
        if idx.is_some() && uncertain {
            self.line(&format!("s_waitcnt {}(0)", kind));
            let pend: &mut Vec<u32> = if is_vm { &mut self.pending_vm } else { &mut self.pending_lds };
            pend.clear();
            if is_vm {
                self.vm_uncertain = false;
            } else {
                self.lds_uncertain = false;
            }
            return;
        }
        if let Some(i) = idx {
            let pend: &mut Vec<u32> = if is_vm { &mut self.pending_vm } else { &mut self.pending_lds };
            let remain = pend.len() - 1 - i;
            self.line(&format!("s_waitcnt {}({})", kind, remain));
            let pend: &mut Vec<u32> = if is_vm { &mut self.pending_vm } else { &mut self.pending_lds };
            pend.drain(0..=i);
        }
    }
    /// Snapshot / merge of branch-local load tracking state (see `if`/`for` codegen):
    /// loads issued on one control-flow path are not pending on another.
    fn snapshot_pending(&self) -> (Vec<u32>, Vec<u32>) {
        (self.pending_vm.clone(), self.pending_lds.clone())
    }
    fn restore_pending(&mut self, snap: &(Vec<u32>, Vec<u32>)) {
        self.pending_vm = snap.0.clone();
        self.pending_lds = snap.1.clone();
    }
    fn merge_pending(&mut self, snaps: &[(Vec<u32>, Vec<u32>)]) {
        if snaps.windows(2).any(|w| w[0].1 != w[1].1) {
            self.lds_uncertain = true;
        }
        if snaps.windows(2).any(|w| w[0].0 != w[1].0) {
            self.vm_uncertain = true;
        }
        let mut vm: Vec<u32> = Vec::new();
        let mut lds: Vec<u32> = Vec::new();
        for (v, l) in snaps {
            for r in v {
                if !vm.contains(r) {
                    vm.push(*r);
                }
            }
            for r in l {
                if !lds.contains(r) {
                    lds.push(*r);
                }
            }
        }
        self.pending_vm = vm;
        self.pending_lds = lds;
    }

    fn wait_all_loads(&mut self) {
        if !self.pending_vm.is_empty() {
            self.line("s_waitcnt vmcnt(0)");
            self.pending_vm.clear();
        }
        if !self.pending_lds.is_empty() {
            self.line("s_waitcnt lgkmcnt(0)");
            self.pending_lds.clear();
        }
        self.lds_uncertain = false;
        self.vm_uncertain = false;
    }
    /// Allocate an even-aligned consecutive pair (required for 64-bit addresses).
    fn alloc_v_pair(&mut self) -> Result<(u32, u32), String> {
        // Reuse a previously freed, even-aligned consecutive pair when possible.
        let mut best: Option<u32> = None;
        for &lo in &self.vg_free {
            if lo % 2 == 0 && self.vg_free.contains(&(lo + 1)) {
                best = Some(match best {
                    Some(b) => b.min(lo),
                    None => lo,
                });
            }
        }
        if let Some(lo) = best {
            self.vg_free.retain(|&r| r != lo && r != lo + 1);
            return Ok((lo, lo + 1));
        }
        if self.vg_next % 2 == 1 {
            self.vg_next += 1;
        }
        let lo = self.vg_next;
        let hi = lo + 1;
        self.vg_next = hi + 1;
        if self.vg_next > 256 {
            return Err(format!("GHiSDTMP: VGPR 使用超过上限（256），当前 {}", self.vg_next));
        }
        if self.vg_next > self.vg_max {
            self.vg_max = self.vg_next;
        }
        Ok((lo, hi))
    }
    fn alloc_s(&mut self) -> Result<u32, String> {
        if let Some(r) = self.sg_free.pop() {
            return Ok(r);
        }
        let r = self.sg_next;
        self.sg_next += 1;
        if self.sg_next > 100 {
            return Err("GHiSDTMP: SGPR 使用超过上限（100）".to_string());
        }
        if self.sg_next > self.sg_max {
            self.sg_max = self.sg_next;
        }
        Ok(r)
    }
    fn free_s(&mut self, r: u32) {
        if r >= 9 && !self.sg_free.contains(&r) {
            self.sg_free.push(r);
        }
    }

    fn mov_const(&mut self, v: u32, bits: u32) {
        self.line(&format!("v_mov_b32 v{v}, 0x{bits:08x}"));
    }

    fn lookup_local(&self, name: &str) -> Option<Var> {
        for s in self.scopes.iter().rev() {
            if let Some(v) = s.get(name) {
                return Some(v.clone());
            }
        }
        None
    }
    fn lookup_loop_var(&self, name: &str) -> Option<u32> {
        for (n, s) in self.loop_vars.iter().rev() {
            if n == name {
                return Some(*s);
            }
        }
        None
    }

    // ----- expressions -----

    fn expr(&mut self, e: &Expr) -> Result<EVal, String> {
        match e {
            Expr::Int(n) => {
                let v = self.alloc_v()?;
                self.mov_const(v, *n);
                Ok(EVal { reg: v, ty: Ty::U32 })
            }
            Expr::Float(f) => {
                let v = self.alloc_v()?;
                self.mov_const(v, f.to_bits());
                Ok(EVal { reg: v, ty: Ty::F32 })
            }
            Expr::Bool(b) => {
                let v = self.alloc_v()?;
                self.mov_const(v, if *b { 1 } else { 0 });
                Ok(EVal { reg: v, ty: Ty::Bool })
            }
            Expr::Var(name) => {
                if let Some(v) = self.lookup_local(name) {
                    // Zero-copy borrow: the consumer only reads (and release()s) the
                    // variable's register; waits are inserted lazily by use_regs().
                    return Ok(EVal { reg: v.reg, ty: v.ty });
                }
                if let Some(s) = self.lookup_loop_var(name) {
                    let d = self.alloc_v()?;
                    self.line(&format!("v_mov_b32 v{d}, s{s}"));
                    return Ok(EVal { reg: d, ty: Ty::U32 });
                }
                if let Some((s, ty)) = self.scalar_params.get(name).cloned() {
                    let d = self.alloc_v()?;
                    self.line(&format!("v_mov_b32 v{d}, s{s}"));
                    return Ok(EVal { reg: d, ty });
                }
                if self.buffers.contains_key(name) || self.shared.contains_key(name) {
                    return Err(format!("缓冲区 {name} 必须用 {name}[index] 访问"));
                }
                Err(format!("未定义的变量 {name}"))
            }
            Expr::Bin(op, l, r) => {
                let lc = lit_of(l);
                let rc = lit_of(r);
                match (lc, rc) {
                    (Some(c), None) => {
                        let b = self.expr(r)?;
                        self.bin_lit(*op, c, b, true)
                    }
                    (None, Some(c)) => {
                        let a = self.expr(l)?;
                        self.bin_lit(*op, c, a, false)
                    }
                    (None, None) => {
                        // Uniform scalar operands (loop vars / scalar kernel params) can be
                        // used directly as SGPR operands, avoiding a v_mov into a VGPR.
                        if let Some((sreg, sty)) = self.scalar_operand(l) {
                            if !matches!(op, BinOp::Div) {
                                let b = self.expr(r)?;
                                return self.bin_scalar(*op, sreg, sty, b, true);
                            }
                        }
                        if let Some((sreg, sty)) = self.scalar_operand(r) {
                            if !matches!(op, BinOp::Div) {
                                let a = self.expr(l)?;
                                return self.bin_scalar(*op, sreg, sty, a, false);
                            }
                        }
                        let a = self.expr(l)?;
                        let b = self.expr(r)?;
                        self.bin(*op, &a, &b, l, r)
                    }
                    _ => {
                        let a = self.expr(l)?;
                        let b = self.expr(r)?;
                        self.bin(*op, &a, &b, l, r)
                    }
                }
            }
            Expr::Un(op, x) => {
                let a = self.expr(x)?;
                self.use_regs(&[a.reg]);
                let d = self.alloc_v()?;
                match (op, &a.ty) {
                    (UnOp::Neg, Ty::F32) => self.line(&format!(
                        "v_mul_f32 v{d}, v{}, 0xbf800000",
                        a.reg
                    )),
                    (UnOp::Neg, Ty::U32) => {
                        self.line(&format!("v_sub_nc_u32 v{d}, v{ZERO_V}, v{}", a.reg))
                    }
                    (UnOp::Not, Ty::Bool) => {
                        self.line(&format!("v_cmp_eq_u32 vcc_lo, v{}, v{ZERO_V}", a.reg));
                        self.line(&format!("v_cndmask_b32 v{d}, 0, 1, vcc_lo"));
                    }
                    _ => return Err("一元运算符不支持该类型".to_string()),
                }
                self.free_v(a.reg);
                let ty = if matches!(op, UnOp::Not) { Ty::Bool } else { a.ty };
                Ok(EVal { reg: d, ty })
            }
            Expr::Cmp(op, l, r) => {
                let lc = lit_of(l);
                let rc = lit_of(r);
                match (lc, rc) {
                    (None, Some(c)) => {
                        let a = self.expr(l)?;
                        return self.cmp_lit(*op, a, c, false);
                    }
                    (Some(c), None) => {
                        let b = self.expr(r)?;
                        return self.cmp_lit(*op, b, c, true);
                    }
                    _ => {}
                }
                // Uniform scalar comparisons: v_cmp_<op> vcc, s, v  /  v_cmp_<op> vcc, v, s
                if let Some((sreg, sty)) = self.scalar_operand(l) {
                    let b = self.expr(r)?;
                    if b.ty == sty {
                        let code = Self::cmp_mnemonic(*op, &sty)?;
                        self.use_regs(&[b.reg]);
                        let d = self.alloc_v()?;
                        self.line(&format!("{code} vcc_lo, s{sreg}, v{}", b.reg));
                        self.line(&format!("v_cndmask_b32 v{d}, 0, 1, vcc_lo"));
                        self.free_v(b.reg);
                        return Ok(EVal { reg: d, ty: Ty::Bool });
                    }
                    self.free_v(b.reg);
                }
                if let Some((sreg, sty)) = self.scalar_operand(r) {
                    let a = self.expr(l)?;
                    if a.ty == sty {
                        let code = Self::cmp_mnemonic(*op, &sty)?;
                        self.use_regs(&[a.reg]);
                        let d = self.alloc_v()?;
                        self.line(&format!("{code} vcc_lo, v{}, s{sreg}", a.reg));
                        self.line(&format!("v_cndmask_b32 v{d}, 0, 1, vcc_lo"));
                        self.free_v(a.reg);
                        return Ok(EVal { reg: d, ty: Ty::Bool });
                    }
                    self.free_v(a.reg);
                }
                let a = self.expr(l)?;
                let b = self.expr(r)?;
                self.use_regs(&[a.reg, b.reg]);
                if a.ty != b.ty {
                    return Err(format!("比较两侧类型不一致：{} 与 {}", a.ty.name(), b.ty.name()));
                }
                let code = match (op, &a.ty) {
                    (CmpOp::Lt, Ty::U32) => "v_cmp_lt_u32",
                    (CmpOp::Le, Ty::U32) => "v_cmp_le_u32",
                    (CmpOp::Gt, Ty::U32) => "v_cmp_gt_u32",
                    (CmpOp::Ge, Ty::U32) => "v_cmp_ge_u32",
                    (CmpOp::Eq, Ty::U32) => "v_cmp_eq_u32",
                    (CmpOp::Ne, Ty::U32) => "v_cmp_ne_u32",
                    (CmpOp::Lt, Ty::F32) => "v_cmp_lt_f32",
                    (CmpOp::Le, Ty::F32) => "v_cmp_le_f32",
                    (CmpOp::Gt, Ty::F32) => "v_cmp_gt_f32",
                    (CmpOp::Ge, Ty::F32) => "v_cmp_ge_f32",
                    (CmpOp::Eq, Ty::F32) => "v_cmp_eq_f32",
                    (CmpOp::Ne, Ty::F32) => "v_cmp_ne_f32",
                    _ => return Err(format!("不支持对 {} 做比较", a.ty.name())),
                };
                let d = self.alloc_v()?;
                self.line(&format!("{code} vcc_lo, v{}, v{}", a.reg, b.reg));
                self.line(&format!("v_cndmask_b32 v{d}, 0, 1, vcc_lo"));
                self.free_v(a.reg);
                self.free_v(b.reg);
                Ok(EVal { reg: d, ty: Ty::Bool })
            }
            Expr::Log(op, l, r) => {
                let a = self.expr(l)?;
                let b = self.expr(r)?;
                self.use_regs(&[a.reg, b.reg]);
                if a.ty != Ty::Bool || b.ty != Ty::Bool {
                    return Err("&& / || 的操作数必须是 bool".to_string());
                }
                let d = self.alloc_v()?;
                let ins = if matches!(op, LogOp::And) {
                    "v_and_b32"
                } else {
                    "v_or_b32"
                };
                self.line(&format!("{ins} v{d}, v{}, v{}", a.reg, b.reg));
                self.free_v(a.reg);
                self.free_v(b.reg);
                Ok(EVal { reg: d, ty: Ty::Bool })
            }
            Expr::Load(buf, idx) => self.load(buf, idx),
            Expr::Member(base, field) => {
                let dim = match field.as_str() {
                    "x" => 0usize,
                    "y" => 1usize,
                    "z" => 2usize,
                    _ => return Err(format!("未知分量 .{field}（仅支持 x/y/z）")),
                };
                let lid_v = dim as u32; // v0/v1/v2 hold local work-item ids
                match base.as_str() {
                    "wid" => {
                        let s = 6 + dim as u32;
                        let d = self.alloc_v()?;
                        self.line(&format!("v_mov_b32 v{d}, s{s}"));
                        Ok(EVal { reg: d, ty: Ty::U32 })
                    }
                    "lid" => {
                        let d = self.alloc_v()?;
                        self.line(&format!("v_mov_b32 v{d}, v{lid_v}"));
                        Ok(EVal { reg: d, ty: Ty::U32 })
                    }
                    "gid" => {
                        let sizes = [self.wg.0, self.wg.1, self.wg.2];
                        let size = sizes[dim];
                        let s = 6 + dim as u32;
                        let d = self.alloc_v()?;
                        self.line(&format!("v_mov_b32 v{d}, s{s}"));
                        self.line(&format!("v_mul_lo_u32 v{d}, v{d}, {size}"));
                        self.line(&format!("v_add_nc_u32 v{d}, v{d}, v{lid_v}"));
                        Ok(EVal { reg: d, ty: Ty::U32 })
                    }
                    _ => Err(format!("未知内置分量 {base}.{field}")),
                }
            }
            Expr::Call(name, args) => self.call(name, args),
            Expr::Cast(inner, to) => {
                let a = self.expr(inner)?;
                if &a.ty == to {
                    return Ok(a);
                }
                match (&a.ty, to) {
                    (Ty::U32, Ty::F32) => {
                        self.use_regs(&[a.reg]);
                        let d = self.alloc_v()?;
                        self.line(&format!("v_cvt_f32_u32 v{d}, v{}", a.reg));
                        self.free_v(a.reg);
                        Ok(EVal { reg: d, ty: Ty::F32 })
                    }
                    (Ty::F32, Ty::U32) => {
                        self.use_regs(&[a.reg]);
                        let d = self.alloc_v()?;
                        self.line(&format!("v_cvt_u32_f32 v{d}, v{}", a.reg));
                        self.free_v(a.reg);
                        Ok(EVal { reg: d, ty: Ty::U32 })
                    }
                    (Ty::Bool, Ty::U32) => Ok(EVal { reg: a.reg, ty: Ty::U32 }),
                    (Ty::U32, Ty::Bool) => {
                        self.use_regs(&[a.reg]);
                        let d = self.alloc_v()?;
                        self.line(&format!("v_cmp_ne_u32 vcc_lo, v{}, v{ZERO_V}", a.reg));
                        self.line(&format!("v_cndmask_b32 v{d}, 0, 1, vcc_lo"));
                        self.free_v(a.reg);
                        Ok(EVal { reg: d, ty: Ty::Bool })
                    }
                    _ => Err(format!(
                        "不支持的 as 转换：{} -> {}",
                        a.ty.name(),
                        to.name()
                    )),
                }
            }
        }
    }

    /// If `e` is a uniform scalar value held in an SGPR (loop variable or scalar
    /// kernel parameter), return (sgpr number, type).
    fn scalar_operand(&self, e: &Expr) -> Option<(u32, Ty)> {
        if let Expr::Var(name) = e {
            if let Some(s) = self.lookup_loop_var(name) {
                return Some((s, Ty::U32));
            }
            if let Some((s, ty)) = self.scalar_params.get(name) {
                return Some((*s, ty.clone()));
            }
        }
        None
    }

    fn bin_scalar(&mut self, op: BinOp, sreg: u32, sty: Ty, v: EVal, scalar_left: bool) -> Result<EVal, String> {
        if v.ty != sty {
            self.free_v(v.reg);
            return Err(format!(
                "二元运算两侧类型不一致：{} 与 {}",
                sty.name(),
                v.ty.name()
            ));
        }
        if matches!(op, BinOp::Rem) {
            self.free_v(v.reg);
            return Err("GHiSDTMP v0.1 不支持整数取余 %，可用位移/掩码或拆成循环下标".to_string());
        }
        let mnemonic: Option<(&str, bool)> = match (&sty, op) {
            // (mnemonic, scalar must be on the left)
            (Ty::F32, BinOp::Add) => Some(("v_add_f32", false)),
            (Ty::F32, BinOp::Mul) => Some(("v_mul_f32", false)),
            (Ty::F32, BinOp::Sub) => Some(("v_sub_f32", scalar_left)),
            (Ty::U32, BinOp::Add) => Some(("v_add_nc_u32", false)),
            (Ty::U32, BinOp::Mul) => Some(("v_mul_lo_u32", false)),
            (Ty::U32, BinOp::Sub) => Some(("v_sub_nc_u32", scalar_left)),
            (Ty::U32, BinOp::BitAnd) => Some(("v_and_b32", false)),
            (Ty::U32, BinOp::BitOr) => Some(("v_or_b32", false)),
            _ => None,
        };
        if let Some((m, need_left)) = mnemonic {
            if need_left && !scalar_left {
                // x - s : not directly encodable; materialise the scalar instead.
                let c = self.alloc_v()?;
                self.line(&format!("v_mov_b32 v{c}, s{sreg}"));
                let ce = EVal { reg: c, ty: sty };
                let dummy = Expr::Int(0);
                let (a, b) = if scalar_left { (ce, v) } else { (v, ce) };
                return self.bin(op, &a, &b, &dummy, &dummy);
            }
            self.use_regs(&[v.reg]);
            let d = self.alloc_v()?;
            if scalar_left {
                self.line(&format!("{m} v{d}, s{sreg}, v{}", v.reg));
            } else {
                self.line(&format!("{m} v{d}, v{}, s{sreg}", v.reg));
            }
            self.free_v(v.reg);
            return Ok(EVal { reg: d, ty: sty });
        }
        if let (Ty::U32, BinOp::Shl) | (Ty::U32, BinOp::Shr) = (&sty, op) {
            // x << k  ->  v_lshlrev_b32 vD, sK, vX  (shift count is the scalar operand)
            if scalar_left {
                self.use_regs(&[v.reg]);
                let d = self.alloc_v()?;
                let m = if matches!(op, BinOp::Shl) { "v_lshlrev_b32" } else { "v_lshrrev_b32" };
                self.line(&format!("{m} v{d}, s{sreg}, v{}", v.reg));
                self.free_v(v.reg);
                return Ok(EVal { reg: d, ty: sty });
            }
        }
        // Fallback: materialise the scalar into a VGPR and use the generic path.
        let c = self.alloc_v()?;
        self.line(&format!("v_mov_b32 v{c}, s{sreg}"));
        let ce = EVal { reg: c, ty: sty };
        let dummy = Expr::Int(0);
        let (a, b) = if scalar_left { (ce, v) } else { (v, ce) };
        self.bin(op, &a, &b, &dummy, &dummy)
    }

    fn bin_lit(&mut self, op: BinOp, lit: (bool, u32), other: EVal, lit_left: bool) -> Result<EVal, String> {
        let (is_float, val) = lit;
        let ty = if is_float { Ty::F32 } else { Ty::U32 };
        if other.ty != ty {
            self.free_v(other.reg);
            return Err(format!(
                "二元运算两侧类型不一致：{} 与 {}",
                other.ty.name(),
                ty.name()
            ));
        }
        if matches!(op, BinOp::Rem) {
            self.free_v(other.reg);
            return Err("GHiSDTMP v0.1 不支持整数取余 %，可用位移/掩码或拆成循环下标".to_string());
        }
        // Determine (mnemonic, literal position) or fall back to materialising the constant.
        let mnemonic: Option<&str> = match (&ty, op) {
            (Ty::F32, BinOp::Add) => Some("v_add_f32"),
            (Ty::F32, BinOp::Mul) => Some("v_mul_f32"),
            (Ty::F32, BinOp::Sub) if !lit_left => Some("v_sub_f32"),
            (Ty::U32, BinOp::Add) => Some("v_add_nc_u32"),
            (Ty::U32, BinOp::Mul) => Some("v_mul_lo_u32"),
            (Ty::U32, BinOp::Sub) if !lit_left => Some("v_sub_nc_u32"),
            (Ty::U32, BinOp::BitAnd) => Some("v_and_b32"),
            (Ty::U32, BinOp::BitOr) => Some("v_or_b32"),
            _ => None,
        };
        if let Some(m) = mnemonic {
            self.use_regs(&[other.reg]);
            let d = self.alloc_v()?;
            self.line(&format!("{} v{d}, v{}, 0x{val:08x}", m, other.reg));
            self.free_v(other.reg);
            return Ok(EVal { reg: d, ty });
        }
        // shifts: x << k is v_lshlrev_b32 vD, k, vX (literal shift amount as src0)
        if let (Ty::U32, BinOp::Shl) | (Ty::U32, BinOp::Shr) = (&ty, op) {
            if !lit_left && val <= 64 {
                self.use_regs(&[other.reg]);
                let d = self.alloc_v()?;
                let m = if matches!(op, BinOp::Shl) { "v_lshlrev_b32" } else { "v_lshrrev_b32" };
                self.line(&format!("{m} v{d}, {val}, v{}", other.reg));
                self.free_v(other.reg);
                return Ok(EVal { reg: d, ty });
            }
        }
        // Fallback: materialise the literal in a register, then use the generic path.
        let c = self.alloc_v()?;
        if is_float {
            self.mov_const(c, val);
        } else {
            self.mov_const(c, val);
        }
        let ce = EVal { reg: c, ty: ty.clone() };
        let (a, b) = if lit_left { (ce, other) } else { (other, ce) };
        let dummy = Expr::Int(0);
        self.bin(op, &a, &b, &dummy, &dummy)
    }

    fn cmp_mnemonic(op: CmpOp, ty: &Ty) -> Result<&'static str, String> {
        Ok(match (ty, op) {
            (Ty::U32, CmpOp::Lt) => "v_cmp_lt_u32",
            (Ty::U32, CmpOp::Le) => "v_cmp_le_u32",
            (Ty::U32, CmpOp::Gt) => "v_cmp_gt_u32",
            (Ty::U32, CmpOp::Ge) => "v_cmp_ge_u32",
            (Ty::U32, CmpOp::Eq) => "v_cmp_eq_u32",
            (Ty::U32, CmpOp::Ne) => "v_cmp_ne_u32",
            (Ty::F32, CmpOp::Lt) => "v_cmp_lt_f32",
            (Ty::F32, CmpOp::Le) => "v_cmp_le_f32",
            (Ty::F32, CmpOp::Gt) => "v_cmp_gt_f32",
            (Ty::F32, CmpOp::Ge) => "v_cmp_ge_f32",
            (Ty::F32, CmpOp::Eq) => "v_cmp_eq_f32",
            (Ty::F32, CmpOp::Ne) => "v_cmp_ne_f32",
            _ => return Err(format!("不支持对 {} 做比较", ty.name())),
        })
    }

    fn cmp_lit(&mut self, op: CmpOp, other: EVal, lit: (bool, u32), lit_left: bool) -> Result<EVal, String> {
        let (is_float, val) = lit;
        let want = if is_float { Ty::F32 } else { Ty::U32 };
        if other.ty != want {
            self.free_v(other.reg);
            return Err(format!(
                "比较两侧类型不一致：{} 与 {}",
                other.ty.name(),
                want.name()
            ));
        }
        // For a literal on the left of an integer comparison, flip the relation
        // so the register stays in the vector-operand position.
        let (eff_op, eff_lit_left) = if lit_left {
            if is_float {
                return self.cmp_lit_fallback(op, other, lit, lit_left);
            }
            let flipped = match op {
                CmpOp::Lt => CmpOp::Gt,
                CmpOp::Le => CmpOp::Ge,
                CmpOp::Gt => CmpOp::Lt,
                CmpOp::Ge => CmpOp::Le,
                CmpOp::Eq => CmpOp::Eq,
                CmpOp::Ne => CmpOp::Ne,
            };
            (flipped, false)
        } else {
            (op, false)
        };
        let _ = eff_lit_left;
        let code = if is_float {
            match eff_op {
                CmpOp::Lt => "v_cmp_lt_f32",
                CmpOp::Le => "v_cmp_le_f32",
                CmpOp::Gt => "v_cmp_gt_f32",
                CmpOp::Ge => "v_cmp_ge_f32",
                CmpOp::Eq => "v_cmp_eq_f32",
                CmpOp::Ne => "v_cmp_ne_f32",
            }
        } else {
            match eff_op {
                CmpOp::Lt => "v_cmp_lt_u32",
                CmpOp::Le => "v_cmp_le_u32",
                CmpOp::Gt => "v_cmp_gt_u32",
                CmpOp::Ge => "v_cmp_ge_u32",
                CmpOp::Eq => "v_cmp_eq_u32",
                CmpOp::Ne => "v_cmp_ne_u32",
            }
        };
        self.use_regs(&[other.reg]);
        let d = self.alloc_v()?;
        self.line(&format!("{code} vcc_lo, v{}, 0x{val:08x}", other.reg));
        self.line(&format!("v_cndmask_b32 v{d}, 0, 1, vcc_lo"));
        self.free_v(other.reg);
        Ok(EVal { reg: d, ty: Ty::Bool })
    }

    fn cmp_lit_fallback(&mut self, op: CmpOp, other: EVal, lit: (bool, u32), lit_left: bool) -> Result<EVal, String> {
        let c = self.alloc_v()?;
        self.mov_const(c, lit.1);
        let ce = EVal { reg: c, ty: other.ty.clone() };
        let (a, b) = if lit_left { (ce, other) } else { (other, ce) };
        let code = match (&a.ty, op) {
            (Ty::U32, CmpOp::Lt) => "v_cmp_lt_u32",
            (Ty::U32, CmpOp::Le) => "v_cmp_le_u32",
            (Ty::U32, CmpOp::Gt) => "v_cmp_gt_u32",
            (Ty::U32, CmpOp::Ge) => "v_cmp_ge_u32",
            (Ty::U32, CmpOp::Eq) => "v_cmp_eq_u32",
            (Ty::U32, CmpOp::Ne) => "v_cmp_ne_u32",
            (Ty::F32, CmpOp::Lt) => "v_cmp_lt_f32",
            (Ty::F32, CmpOp::Le) => "v_cmp_le_f32",
            (Ty::F32, CmpOp::Gt) => "v_cmp_gt_f32",
            (Ty::F32, CmpOp::Ge) => "v_cmp_ge_f32",
            (Ty::F32, CmpOp::Eq) => "v_cmp_eq_f32",
            (Ty::F32, CmpOp::Ne) => "v_cmp_ne_f32",
            _ => return Err(format!("不支持对 {} 做比较", a.ty.name())),
        };
        self.use_regs(&[a.reg, b.reg]);
        let d = self.alloc_v()?;
        self.line(&format!("{code} vcc_lo, v{}, v{}", a.reg, b.reg));
        self.line(&format!("v_cndmask_b32 v{d}, 0, 1, vcc_lo"));
        self.free_v(a.reg);
        self.free_v(b.reg);
        Ok(EVal { reg: d, ty: Ty::Bool })
    }

    fn bin(&mut self, op: BinOp, a: &EVal, b: &EVal, _l: &Expr, _r: &Expr) -> Result<EVal, String> {
        if a.ty != b.ty {
            return Err(format!(
                "二元运算两侧类型不一致：{} 与 {}",
                a.ty.name(),
                b.ty.name()
            ));
        }
        if matches!(op, BinOp::Rem) {
            return Err("GHiSDTMP v0.1 不支持整数取余 %，可用位移/掩码或拆成循环下标".to_string());
        }
        self.use_regs(&[a.reg, b.reg]);
        let d = self.alloc_v()?;
        match (&a.ty, op) {
            (Ty::F32, BinOp::Add) => self.line(&format!("v_add_f32 v{d}, v{}, v{}", a.reg, b.reg)),
            (Ty::F32, BinOp::Sub) => self.line(&format!("v_sub_f32 v{d}, v{}, v{}", a.reg, b.reg)),
            (Ty::F32, BinOp::Mul) => self.line(&format!("v_mul_f32 v{d}, v{}, v{}", a.reg, b.reg)),
            (Ty::F32, BinOp::Div) => {
                let t = self.alloc_v()?;
                self.line(&format!("v_rcp_f32 v{t}, v{}", b.reg));
                self.line(&format!("v_mul_f32 v{d}, v{}, v{t}", a.reg));
                self.free_v(t);
            }
            (Ty::U32, BinOp::Add) => {
                self.line(&format!("v_add_nc_u32 v{d}, v{}, v{}", a.reg, b.reg))
            }
            (Ty::U32, BinOp::Sub) => {
                self.line(&format!("v_sub_nc_u32 v{d}, v{}, v{}", a.reg, b.reg))
            }
            (Ty::U32, BinOp::Mul) => {
                self.line(&format!("v_mul_lo_u32 v{d}, v{}, v{}", a.reg, b.reg))
            }
            (Ty::U32, BinOp::Shl) => {
                self.line(&format!("v_lshlrev_b32 v{d}, v{}, v{}", b.reg, a.reg))
            }
            (Ty::U32, BinOp::Shr) => {
                self.line(&format!("v_lshrrev_b32 v{d}, v{}, v{}", b.reg, a.reg))
            }
            (Ty::U32, BinOp::BitAnd) => {
                self.line(&format!("v_and_b32 v{d}, v{}, v{}", a.reg, b.reg))
            }
            (Ty::U32, BinOp::BitOr) => {
                self.line(&format!("v_or_b32 v{d}, v{}, v{}", a.reg, b.reg))
            }
            _ => {
                self.free_v(d);
                return Err(format!("不支持对 {} 使用该二元运算符", a.ty.name()));
            }
        }
        let ty = a.ty.clone();
        self.free_v(a.reg);
        self.free_v(b.reg);
        Ok(EVal { reg: d, ty })
    }

    fn elem_ty(e: &Elem) -> Ty {
        match e {
            Elem::F32 => Ty::F32,
            Elem::U32 => Ty::U32,
        }
    }

    fn load(&mut self, buf: &str, idx_expr: &Expr) -> Result<EVal, String> {
        // Fold `shared_arr[base + const]` (or `const + base`) into the LDS immediate
        // offset, so `wsh[woff + 1]` becomes `ds_read_b32 vD, vOff offset:base+4`.
        if let Some(slot) = self.shared.get(buf).cloned() {
            if let Expr::Bin(BinOp::Add, l, r) = idx_expr {
                let (base_expr, extra) = match (lit_of(l), lit_of(r)) {
                    (None, Some((false, c))) => (Some(&**l), Some(c)),
                    (Some((false, c)), None) => (Some(&**r), Some(c)),
                    _ => (None, None),
                };
                if let Some(base_expr) = base_expr {
                    let idx = self.expr(base_expr)?;
                    if idx.ty != Ty::U32 {
                        self.free_v(idx.reg);
                        return Err(format!("缓冲区 {buf} 的下标必须是 u32"));
                    }
                    let byte_off = slot.offset + extra.unwrap_or(0) * 4;
                    if byte_off <= 65532 {
                        self.use_regs(&[idx.reg]);
                        let off = self.alloc_v()?;
                        self.line(&format!("v_lshlrev_b32 v{off}, 2, v{}", idx.reg));
                        let dst = self.alloc_v()?;
                        self.line(&format!("ds_read_b32 v{dst}, v{off} offset:{byte_off}"));
                        self.lds_push(dst, 1);
                        self.free_v(off);
                        self.free_v(idx.reg);
                        return Ok(EVal {
                            reg: dst,
                            ty: Self::elem_ty(&slot.elem),
                        });
                    }
                    self.free_v(idx.reg);
                }
            }
        }
        // Fold `buf[base + const]` into the 12-bit signed immediate offset of
        // global_load_dword (const in words, const*4 <= 2044), saving a v_add per load.
        if let Some((base_lo, base_hi, elem)) = self.buffers.get(buf).cloned() {
            if let Expr::Bin(BinOp::Add, l, r) = idx_expr {
                let (base_expr, extra) = match (lit_of(l), lit_of(r)) {
                    (None, Some((false, c))) => (Some(&**l), Some(c)),
                    (Some((false, c)), None) => (Some(&**r), Some(c)),
                    _ => (None, None),
                };
                if let Some(base_expr) = base_expr {
                    let c = extra.unwrap_or(0);
                    if c * 4 <= 2044 {
                        let idx = self.expr(base_expr)?;
                        if idx.ty != Ty::U32 {
                            self.free_v(idx.reg);
                            return Err(format!("缓冲区 {buf} 的下标必须是 u32"));
                        }
                        self.use_regs(&[idx.reg]);
                        let off = self.alloc_v()?;
                        self.line(&format!("v_lshlrev_b32 v{off}, 2, v{}", idx.reg));
                        let (lo, hi) = self.global_addr(base_lo, base_hi, off, idx.reg);
                        let dst = self.alloc_v()?;
                        if c == 0 {
                            self.line(&format!("global_load_dword v{dst}, v[{lo}:{hi}], off"));
                        } else {
                            self.line(&format!("global_load_dword v{dst}, v[{lo}:{hi}], off offset:{}", c * 4));
                        }
                        self.pending_vm.push(dst | (1 << 16));
                        self.free_v(lo);
                        self.free_v(hi);
                        self.free_v(off);
                        self.free_v(idx.reg);
                        return Ok(EVal {
                            reg: dst,
                            ty: Self::elem_ty(&elem),
                        });
                    }
                }
            }
        }
        let idx = self.expr(idx_expr)?;
        if idx.ty != Ty::U32 {
            self.free_v(idx.reg);
            return Err(format!("缓冲区 {buf} 的下标必须是 u32"));
        }
        if let Some((base_lo, base_hi, elem)) = self.buffers.get(buf).cloned() {
            self.use_regs(&[idx.reg]);
            let off = self.alloc_v()?;
            self.line(&format!("v_lshlrev_b32 v{off}, 2, v{}", idx.reg));
            let (lo, hi) = self.global_addr(base_lo, base_hi, off, idx.reg);
            let dst = self.alloc_v()?;
            self.line(&format!("global_load_dword v{dst}, v[{lo}:{hi}], off"));
            self.pending_vm.push(dst | (1 << 16));
            // The address pair is consumed by the load; recycle it.
            self.free_v(lo);
            self.free_v(hi);
            self.free_v(off);
            self.free_v(idx.reg);
            return Ok(EVal {
                reg: dst,
                ty: Self::elem_ty(&elem),
            });
        }
        if let Some(slot) = self.shared.get(buf).cloned() {
            self.use_regs(&[idx.reg]);
            let off = self.alloc_v()?;
            self.line(&format!("v_lshlrev_b32 v{off}, 2, v{}", idx.reg));
            let dst = self.alloc_v()?;
            self.line(&format!(
                "ds_read_b32 v{dst}, v{off} offset:{}",
                slot.offset
            ));
            self.lds_push(dst, 1);
            self.free_v(off);
            self.free_v(idx.reg);
            return Ok(EVal {
                reg: dst,
                ty: Self::elem_ty(&slot.elem),
            });
        }
        self.free_v(idx.reg);
        Err(format!("未定义的缓冲区 {buf}"))
    }

    /// `var = buf[idx]` — load straight into the variable's register so several
    /// independent loads can be in flight before any `s_waitcnt`.
    fn load_into(
        &mut self,
        buf: &str,
        idx_expr: &Expr,
        dst: u32,
        dst_ty: &Ty,
        name: &str,
    ) -> Result<(), String> {
        let elem = if let Some((_, _, e)) = self.buffers.get(buf) {
            e.clone()
        } else if let Some(sl) = self.shared.get(buf) {
            sl.elem.clone()
        } else {
            return Err(format!("未定义的缓冲区 {buf}"));
        };
        let want = Self::elem_ty(&elem);
        if want != *dst_ty {
            return Err(format!(
                "变量 {name} 类型为 {}，赋值得到 {}",
                dst_ty.name(),
                want.name()
            ));
        }
        if self.vm_pending_reg(dst) || self.pending_lds.iter().any(|r| {
            let base = r & 0xffff;
            let width = r >> 16;
            dst >= base && dst < base + width
        }) {
            self.wait_all_loads();
        }
        if let Some(slot) = self.shared.get(buf).cloned() {
            if let Expr::Bin(BinOp::Add, l, r) = idx_expr {
                let (base_expr, extra) = match (lit_of(l), lit_of(r)) {
                    (None, Some((false, c))) => (Some(&**l), Some(c)),
                    (Some((false, c)), None) => (Some(&**r), Some(c)),
                    _ => (None, None),
                };
                if let Some(base_expr) = base_expr {
                    let byte_off = slot.offset + extra.unwrap_or(0) * 4;
                    if byte_off <= 65532 {
                        let idx = self.expr(base_expr)?;
                        if idx.ty != Ty::U32 {
                            self.free_v(idx.reg);
                            return Err(format!("缓冲区 {buf} 的下标必须是 u32"));
                        }
                        self.use_regs(&[idx.reg]);
                        let off = self.alloc_v()?;
                        self.line(&format!("v_lshlrev_b32 v{off}, 2, v{}", idx.reg));
                        self.line(&format!("ds_read_b32 v{dst}, v{off} offset:{byte_off}"));
                        self.lds_push(dst, 1);
                        self.free_v(off);
                        self.free_v(idx.reg);
                        return Ok(());
                    }
                }
            }
        }
        if let Some((base_lo, base_hi, _)) = self.buffers.get(buf).cloned() {
            if let Expr::Bin(BinOp::Add, l, r) = idx_expr {
                let (base_expr, extra) = match (lit_of(l), lit_of(r)) {
                    (None, Some((false, c))) => (Some(&**l), Some(c)),
                    (Some((false, c)), None) => (Some(&**r), Some(c)),
                    _ => (None, None),
                };
                if let Some(base_expr) = base_expr {
                    let c = extra.unwrap_or(0);
                    if c * 4 <= 2044 {
                        let idx = self.expr(base_expr)?;
                        if idx.ty != Ty::U32 {
                            self.free_v(idx.reg);
                            return Err(format!("缓冲区 {buf} 的下标必须是 u32"));
                        }
                        self.use_regs(&[idx.reg]);
                        let off = self.alloc_v()?;
                        self.line(&format!("v_lshlrev_b32 v{off}, 2, v{}", idx.reg));
                        let (lo, hi) = self.global_addr(base_lo, base_hi, off, idx.reg);
                        if c == 0 {
                            self.line(&format!("global_load_dword v{dst}, v[{lo}:{hi}], off"));
                        } else {
                            self.line(&format!("global_load_dword v{dst}, v[{lo}:{hi}], off offset:{}", c * 4));
                        }
                        self.pending_vm.push(dst | (1 << 16));
                        self.free_v(lo);
                        self.free_v(hi);
                        self.free_v(off);
                        self.free_v(idx.reg);
                        return Ok(());
                    }
                }
            }
        }
        let idx = self.expr(idx_expr)?;
        if idx.ty != Ty::U32 {
            self.free_v(idx.reg);
            return Err(format!("缓冲区 {buf} 的下标必须是 u32"));
        }
        if let Some((base_lo, base_hi, _)) = self.buffers.get(buf).cloned() {
            self.use_regs(&[idx.reg]);
            let off = self.alloc_v()?;
            self.line(&format!("v_lshlrev_b32 v{off}, 2, v{}", idx.reg));
            let (lo, hi) = self.global_addr(base_lo, base_hi, off, idx.reg);
            self.line(&format!("global_load_dword v{dst}, v[{lo}:{hi}], off"));
            self.pending_vm.push(dst | (1 << 16));
            self.free_v(lo);
            self.free_v(hi);
            self.free_v(off);
            self.free_v(idx.reg);
            return Ok(());
        }
        if let Some(slot) = self.shared.get(buf).cloned() {
            self.use_regs(&[idx.reg]);
            let off = self.alloc_v()?;
            self.line(&format!("v_lshlrev_b32 v{off}, 2, v{}", idx.reg));
            self.line(&format!(
                "ds_read_b32 v{dst}, v{off} offset:{}",
                slot.offset
            ));
            self.lds_push(dst, 1);
            self.free_v(off);
            self.free_v(idx.reg);
            return Ok(());
        }
        self.free_v(idx.reg);
        Err(format!("未定义的缓冲区 {buf}"))
    }

    /// 64-bit global address from a 32-bit word index: byte offset = idx * 4 (up to 16 GiB),
    /// so the carry into the high word includes (idx >> 30).
    fn global_addr(&mut self, base_lo: u32, base_hi: u32, v_off: u32, idx_reg: u32) -> (u32, u32) {
        let (lo, hi) = self.alloc_v_pair().expect("pair");
        let hcar = self.alloc_v().expect("v");
        self.line(&format!("v_lshrrev_b32 v{hcar}, 30, v{idx_reg}"));
        self.line(&format!(
            "v_add_co_u32 v{lo}, vcc_lo, s{base_lo}, v{v_off}"
        ));
        self.line(&format!(
            "v_add_co_ci_u32_e64 v{hi}, null, s{base_hi}, v{hcar}, vcc_lo"
        ));
        self.free_v(hcar);
        (lo, hi)
    }

    /// `st4(buf, idx, a, b, c, d)`: one `ds_write_b128` when the four values are
    /// already a consecutive aligned VGPR run (e.g. tuples from `ld4`), otherwise
    /// they are packed into a fresh run with `v_mov_b32` first.
    fn st4(&mut self, buf: &str, idx_expr: &Expr, vals: &[Expr]) -> Result<(), String> {
        let slot = self
            .shared
            .get(buf)
            .cloned()
            .ok_or_else(|| format!("st4 的目标必须是 shared 数组：{buf}"))?;
        let (base_expr, imm) = match idx_expr {
            Expr::Bin(BinOp::Add, l, r) => match (lit_of(l), lit_of(r)) {
                (None, Some((false, c))) => (&**l, c),
                (Some((false, c)), None) => (&**r, c),
                _ => (idx_expr, 0),
            },
            _ => (idx_expr, 0),
        };
        let byte_off = slot.offset + imm * 4;
        if byte_off + 12 > 65532 {
            return Err(format!("{buf} 的共享内存偏移超出 LDS 立即数范围"));
        }
        let idx = self.expr(base_expr)?;
        if idx.ty != Ty::U32 {
            self.free_v(idx.reg);
            return Err(format!("缓冲区 {buf} 的下标必须是 u32"));
        }
        let want = Self::elem_ty(&slot.elem);
        let mut regs: Vec<u32> = Vec::with_capacity(4);
        for v in vals {
            let r = self.expr(v)?;
            if r.ty != want {
                self.free_v(r.reg);
                self.free_v(idx.reg);
                for q in regs {
                    self.free_v(q);
                }
                return Err(format!(
                    "写入 {buf} 的类型不匹配：期望 {}，得到 {}",
                    want.name(),
                    r.ty.name()
                ));
            }
            regs.push(r.reg);
        }
        self.use_regs(&[idx.reg]);
        for r in regs.iter() {
            self.use_regs(&[*r]);
        }
        let consecutive = regs[0] % 4 == 0
            && regs[1] == regs[0] + 1
            && regs[2] == regs[0] + 2
            && regs[3] == regs[0] + 3;
        let mut packed: Option<u32> = None;
        let data = if consecutive {
            regs[0]
        } else {
            let b = self.alloc_v_run(4, 4)?;
            for k in 0..4u32 {
                self.line(&format!("v_mov_b32 v{}, v{}", b + k, regs[k as usize]));
            }
            packed = Some(b);
            b
        };
        let (off, off_owned) = self.shl2_reg(idx.reg)?;
        self.line(&format!(
            "ds_write_b128 v{off}, v[{data}:{}] offset:{byte_off}",
            data + 3
        ));
        if off_owned {
            self.free_v(off);
        }
        self.free_v(idx.reg);
        for r in regs {
            self.free_v(r);
        }
        if let Some(b) = packed {
            for k in 0..4u32 {
                self.free_v(b + k);
            }
        }
        Ok(())
    }

    fn store(&mut self, buf: &str, idx_expr: &Expr, val_expr: &Expr) -> Result<(), String> {
        // Shared-memory immediate offset folding: `shared_arr[base + const]` becomes
        // `ds_write_b32 vOff, vVal, offset:slot+const*4`.
        if let Some(slot) = self.shared.get(buf).cloned() {
            if let Expr::Bin(BinOp::Add, l, r) = idx_expr {
                let (base_expr, extra) = match (lit_of(l), lit_of(r)) {
                    (None, Some((false, c))) => (Some(&**l), Some(c)),
                    (Some((false, c)), None) => (Some(&**r), Some(c)),
                    _ => (None, None),
                };
                if let Some(base_expr) = base_expr {
                    let byte_off = slot.offset + extra.unwrap_or(0) * 4;
                    if byte_off <= 65532 {
                        let idx = self.expr(base_expr)?;
                        if idx.ty != Ty::U32 {
                            self.free_v(idx.reg);
                            return Err(format!("缓冲区 {buf} 的下标必须是 u32"));
                        }
                        let val = self.expr(val_expr)?;
                        let want = Self::elem_ty(&slot.elem);
                        if val.ty != want {
                            self.free_v(idx.reg);
                            self.free_v(val.reg);
                            return Err(format!(
                                "写入 {buf} 的类型不匹配：期望 {}，得到 {}",
                                want.name(),
                                val.ty.name()
                            ));
                        }
                        self.use_regs(&[idx.reg, val.reg]);
                        let off = self.alloc_v()?;
                        self.line(&format!("v_lshlrev_b32 v{off}, 2, v{}", idx.reg));
                        self.line(&format!(
                            "ds_write_b32 v{off}, v{}, offset:{byte_off}",
                            val.reg
                        ));
                        self.free_v(off);
                        self.free_v(idx.reg);
                        self.free_v(val.reg);
                        return Ok(());
                    }
                }
            }
        }
        let idx = self.expr(idx_expr)?;
        if idx.ty != Ty::U32 {
            self.free_v(idx.reg);
            return Err(format!("缓冲区 {buf} 的下标必须是 u32"));
        }
        let val = self.expr(val_expr)?;
        self.use_regs(&[idx.reg, val.reg]);
        if let Some((base_lo, base_hi, elem)) = self.buffers.get(buf).cloned() {
            let want = Self::elem_ty(&elem);
            if val.ty != want {
                return Err(format!(
                    "写入 {buf} 的类型不匹配：期望 {}，得到 {}",
                    want.name(),
                    val.ty.name()
                ));
            }
            let off = self.alloc_v()?;
            self.line(&format!("v_lshlrev_b32 v{off}, 2, v{}", idx.reg));
            let (lo, hi) = self.global_addr(base_lo, base_hi, off, idx.reg);
            self.line(&format!(
                "global_store_dword v[{lo}:{hi}], v{}, off",
                val.reg
            ));
            self.free_v(lo);
            self.free_v(hi);
            self.free_v(off);
            self.free_v(idx.reg);
            self.free_v(val.reg);
            return Ok(());
        }
        if let Some(slot) = self.shared.get(buf).cloned() {
            let want = Self::elem_ty(&slot.elem);
            if val.ty != want {
                return Err(format!(
                    "写入 {buf} 的类型不匹配：期望 {}，得到 {}",
                    want.name(),
                    val.ty.name()
                ));
            }
            let off = self.alloc_v()?;
            self.line(&format!("v_lshlrev_b32 v{off}, 2, v{}", idx.reg));
            self.line(&format!(
                "ds_write_b32 v{off}, v{}, offset:{}",
                val.reg, slot.offset
            ));
            self.free_v(off);
            self.free_v(idx.reg);
            self.free_v(val.reg);
            return Ok(());
        }
        Err(format!("未定义的缓冲区 {buf}"))
    }

    fn call(&mut self, name: &str, args: &[Expr]) -> Result<EVal, String> {
        match name {
            "abs" => {
                if args.len() != 1 {
                    return Err("abs 需要 1 个参数".to_string());
                }
                let a = self.expr(&args[0])?;
                self.use_regs(&[a.reg]);
                match a.ty {
                    Ty::F32 => {
                        let d = self.alloc_v()?;
                        self.line(&format!("v_and_b32 v{d}, v{}, 0x7fffffff", a.reg));
                        self.free_v(a.reg);
                        Ok(EVal { reg: d, ty: Ty::F32 })
                    }
                    Ty::U32 => Ok(a),
                    _ => Err("abs 需要数值参数".to_string()),
                }
            }
            "min" | "max" => {
                if args.len() != 2 {
                    return Err(format!("{name} 需要 2 个参数"));
                }
                let a = self.expr(&args[0])?;
                let b = self.expr(&args[1])?;
                self.use_regs(&[a.reg, b.reg]);
                if a.ty != b.ty {
                    return Err(format!("{name} 两侧类型不一致"));
                }
                let d = self.alloc_v()?;
                let ins = match (&a.ty, name) {
                    (Ty::F32, "min") => "v_min_f32",
                    (Ty::F32, "max") => "v_max_f32",
                    (Ty::U32, "min") => "v_min_u32",
                    (Ty::U32, "max") => "v_max_u32",
                    _ => return Err(format!("{name} 不支持该类型")),
                };
                self.line(&format!("{ins} v{d}, v{}, v{}", a.reg, b.reg));
                self.free_v(a.reg);
                self.free_v(b.reg);
                Ok(EVal { reg: d, ty: a.ty })
            }
            "sqrt" | "rcp" => {
                if args.len() != 1 {
                    return Err(format!("{name} 需要 1 个参数"));
                }
                let a = self.expr(&args[0])?;
                self.use_regs(&[a.reg]);
                if a.ty != Ty::F32 {
                    return Err(format!("{name} 需要 f32 参数"));
                }
                let d = self.alloc_v()?;
                let ins = if name == "sqrt" { "v_sqrt_f32" } else { "v_rcp_f32" };
                self.line(&format!("{ins} v{d}, v{}", a.reg));
                self.free_v(a.reg);
                Ok(EVal { reg: d, ty: Ty::F32 })
            }
            "trunc" | "floor" | "ceil" | "rndne" => {
                if args.len() != 1 {
                    return Err(format!("{name} 需要 1 个参数"));
                }
                let a = self.expr(&args[0])?;
                self.use_regs(&[a.reg]);
                if a.ty != Ty::F32 {
                    return Err(format!("{name} 需要 f32 参数"));
                }
                let d = self.alloc_v()?;
                let ins = match name {
                    "trunc" => "v_trunc_f32",
                    "floor" => "v_floor_f32",
                    "ceil" => "v_ceil_f32",
                    _ => "v_rndne_f32",
                };
                self.line(&format!("{ins} v{d}, v{}", a.reg));
                self.free_v(a.reg);
                Ok(EVal { reg: d, ty: Ty::F32 })
            }
            "fma" => {
                if args.len() != 3 {
                    return Err("fma 需要 3 个参数".to_string());
                }
                let a = self.expr(&args[0])?;
                let b = self.expr(&args[1])?;
                let c = self.expr(&args[2])?;
                self.use_regs(&[a.reg, b.reg, c.reg]);
                if a.ty != Ty::F32 || b.ty != Ty::F32 || c.ty != Ty::F32 {
                    return Err("fma 需要 3 个 f32 参数".to_string());
                }
                let d = self.alloc_v()?;
                self.line(&format!(
                    "v_fma_f32 v{d}, v{}, v{}, v{}",
                    a.reg, b.reg, c.reg
                ));
                self.free_v(a.reg);
                self.free_v(b.reg);
                self.free_v(c.reg);
                Ok(EVal { reg: d, ty: Ty::F32 })
            }
            "pack_f16" => {
                if args.len() != 2 {
                    return Err("pack_f16 需要 2 个 f32 参数".to_string());
                }
                let a = self.expr(&args[0])?;
                let b = self.expr(&args[1])?;
                if a.ty != Ty::F32 || b.ty != Ty::F32 {
                    self.free_v(a.reg);
                    self.free_v(b.reg);
                    return Err("pack_f16 需要 2 个 f32 参数".to_string());
                }
                self.use_regs(&[a.reg, b.reg]);
                let lo = self.alloc_v()?;
                let hi = self.alloc_v()?;
                let d = self.alloc_v()?;
                self.line(&format!("v_cvt_f16_f32 v{lo}, v{}", a.reg));
                self.line(&format!("v_cvt_f16_f32 v{hi}, v{}", b.reg));
                self.line(&format!("v_pack_b32_f16 v{d}, v{lo}, v{hi}"));
                self.free_v(lo);
                self.free_v(hi);
                self.free_v(a.reg);
                self.free_v(b.reg);
                Ok(EVal { reg: d, ty: Ty::U32 })
            }
            "dot2" => {
                if args.len() != 3 {
                    return Err("dot2 需要 3 个参数：x(u32) w(u32) acc(f32)".to_string());
                }
                let a = self.expr(&args[0])?;
                let b = self.expr(&args[1])?;
                let c = self.expr(&args[2])?;
                if a.ty != Ty::U32 || b.ty != Ty::U32 || c.ty != Ty::F32 {
                    self.free_v(a.reg);
                    self.free_v(b.reg);
                    self.free_v(c.reg);
                    return Err("dot2 需要 x(u32) w(u32) acc(f32)".to_string());
                }
                self.use_regs(&[a.reg, b.reg, c.reg]);
                let d = self.alloc_v()?;
                self.line(&format!(
                    "v_dot2_f32_f16 v{d}, v{}, v{}, v{}",
                    a.reg, b.reg, c.reg
                ));
                self.free_v(a.reg);
                self.free_v(b.reg);
                self.free_v(c.reg);
                Ok(EVal { reg: d, ty: Ty::F32 })
            }
            "pk_fma" => {
                if args.len() != 3 {
                    return Err("pk_fma 需要 3 个 u32 打包 f16x2 参数".to_string());
                }
                let a = self.expr(&args[0])?;
                let b = self.expr(&args[1])?;
                let c = self.expr(&args[2])?;
                if a.ty != Ty::U32 || b.ty != Ty::U32 || c.ty != Ty::U32 {
                    return Err("pk_fma 需要 3 个 u32 参数".to_string());
                }
                self.use_regs(&[a.reg, b.reg, c.reg]);
                let d = self.alloc_v()?;
                self.line(&format!(
                    "v_pk_fma_f16 v{d}, v{}, v{}, v{}",
                    a.reg, b.reg, c.reg
                ));
                self.free_v(a.reg);
                self.free_v(b.reg);
                self.free_v(c.reg);
                Ok(EVal { reg: d, ty: Ty::U32 })
            }
            "lo_f16" | "hi_f16" => {
                if args.len() != 1 {
                    return Err(format!("{name} 需要 1 个 u32 打包 f16x2 参数"));
                }
                let a = self.expr(&args[0])?;
                if a.ty != Ty::U32 {
                    return Err(format!("{name} 需要 u32 参数"));
                }
                self.use_regs(&[a.reg]);
                if name == "lo_f16" {
                    let d = self.alloc_v()?;
                    self.line(&format!("v_cvt_f32_f16 v{d}, v{}", a.reg));
                    self.free_v(a.reg);
                    Ok(EVal { reg: d, ty: Ty::F32 })
                } else {
                    let t = self.alloc_v()?;
                    self.line(&format!("v_lshrrev_b32 v{t}, 16, v{}", a.reg));
                    self.free_v(a.reg);
                    let d = self.alloc_v()?;
                    self.line(&format!("v_cvt_f32_f16 v{d}, v{t}"));
                    self.free_v(t);
                    Ok(EVal { reg: d, ty: Ty::F32 })
                }
            }
            "bits_f32" => {
                if args.len() != 1 {
                    return Err("bits_f32 需要 1 个参数".to_string());
                }
                let a = self.expr(&args[0])?;
                if a.ty != Ty::U32 {
                    return Err("bits_f32 需要 u32 参数".to_string());
                }
                Ok(EVal { reg: a.reg, ty: Ty::F32 })
            }
            "bits_u32" => {
                if args.len() != 1 {
                    return Err("bits_u32 需要 1 个参数".to_string());
                }
                let a = self.expr(&args[0])?;
                if a.ty != Ty::F32 {
                    return Err("bits_u32 需要 f32 参数".to_string());
                }
                Ok(EVal { reg: a.reg, ty: Ty::U32 })
            }
            "exp2" => {
                if args.len() != 1 {
                    return Err("exp2 需要 1 个 f32 参数".to_string());
                }
                let a = self.expr(&args[0])?;
                if a.ty != Ty::F32 {
                    return Err("exp2 需要 f32 参数".to_string());
                }
                self.use_regs(&[a.reg]);
                let z = self.alloc_v()?;
                self.mov_const(z, 0x4b400000);
                self.line(&format!("v_add_f32 v{z}, v{}, v{z}", a.reg));
                let nz = self.alloc_v()?;
                self.line(&format!("v_cvt_u32_f32 v{nz}, v{z}"));
                let fnr = self.alloc_v()?;
                self.line(&format!("v_cvt_f32_u32 v{fnr}, v{nz}"));
                let mg = self.alloc_v()?;
                self.mov_const(mg, 0x4b400000);
                self.line(&format!("v_sub_f32 v{fnr}, v{fnr}, v{mg}"));
                let f = self.alloc_v()?;
                self.line(&format!("v_sub_f32 v{f}, v{}, v{fnr}", a.reg));
                self.free_v(z);
                self.free_v(nz);
                self.free_v(mg);
                self.free_v(a.reg);
                let pp = self.alloc_v()?;
                self.mov_const(pp, 0x39218489);
                for cb in [0x3aaec3ff, 0x3c1d955b, 0x3d635847, 0x3e75fdf0, 0x3f317218, 0x3f800000] {
                    let cc = self.alloc_v()?;
                    self.mov_const(cc, cb);
                    self.line(&format!("v_fma_f32 v{pp}, v{pp}, v{f}, v{cc}"));
                    self.free_v(cc);
                }
                self.free_v(f);
                let lo = self.alloc_v()?;
                self.mov_const(lo, 0xc2fc0000);
                let hi = self.alloc_v()?;
                self.mov_const(hi, 0x42fe0000);
                self.line(&format!("v_max_f32 v{fnr}, v{fnr}, v{lo}"));
                self.line(&format!("v_min_f32 v{fnr}, v{fnr}, v{hi}"));
                self.free_v(lo);
                self.free_v(hi);
                let c127 = self.alloc_v()?;
                self.mov_const(c127, 0x42fe0000);
                self.line(&format!("v_add_f32 v{fnr}, v{fnr}, v{c127}"));
                self.free_v(c127);
                let ei = self.alloc_v()?;
                self.line(&format!("v_cvt_u32_f32 v{ei}, v{fnr}"));
                self.free_v(fnr);
                self.line(&format!("v_lshlrev_b32 v{ei}, 23, v{ei}"));
                self.line(&format!("v_mul_f32 v{pp}, v{pp}, v{ei}"));
                self.free_v(ei);
                Ok(EVal { reg: pp, ty: Ty::F32 })
            }
            "to_f32" | "float" => {
                if args.len() != 1 {
                    return Err("to_f32 需要 1 个参数".to_string());
                }
                let a = self.expr(&args[0])?;
                self.use_regs(&[a.reg]);
                if a.ty != Ty::U32 {
                    return Err("to_f32 需要 u32 参数".to_string());
                }
                let d = self.alloc_v()?;
                self.line(&format!("v_cvt_f32_u32 v{d}, v{}", a.reg));
                self.free_v(a.reg);
                Ok(EVal { reg: d, ty: Ty::F32 })
            }
            "to_u32" | "int" => {
                if args.len() != 1 {
                    return Err("to_u32 需要 1 个参数".to_string());
                }
                let a = self.expr(&args[0])?;
                self.use_regs(&[a.reg]);
                if a.ty != Ty::F32 {
                    return Err("to_u32 需要 f32 参数".to_string());
                }
                let d = self.alloc_v()?;
                self.line(&format!("v_cvt_u32_f32 v{d}, v{}", a.reg));
                self.free_v(a.reg);
                Ok(EVal { reg: d, ty: Ty::U32 })
            }
            "to_i32" => {
                if args.len() != 1 {
                    return Err("to_i32 需要 1 个参数".to_string());
                }
                let a = self.expr(&args[0])?;
                self.use_regs(&[a.reg]);
                if a.ty != Ty::F32 {
                    return Err("to_i32 需要 f32 参数".to_string());
                }
                let d = self.alloc_v()?;
                self.line(&format!("v_cvt_i32_f32 v{d}, v{}", a.reg));
                self.free_v(a.reg);
                Ok(EVal { reg: d, ty: Ty::U32 })
            }
            "to_f32_i32" => {
                if args.len() != 1 {
                    return Err("to_f32_i32 需要 1 个参数".to_string());
                }
                let a = self.expr(&args[0])?;
                self.use_regs(&[a.reg]);
                if a.ty != Ty::U32 {
                    return Err("to_f32_i32 需要 u32 参数".to_string());
                }
                let d = self.alloc_v()?;
                self.line(&format!("v_cvt_f32_i32 v{d}, v{}", a.reg));
                self.free_v(a.reg);
                Ok(EVal { reg: d, ty: Ty::F32 })
            }
            "dot4" => {
                if args.len() != 3 {
                    return Err("dot4 需要 3 个 u32 参数：a b acc".to_string());
                }
                let a = self.expr(&args[0])?;
                let b = self.expr(&args[1])?;
                let c = self.expr(&args[2])?;
                if a.ty != Ty::U32 || b.ty != Ty::U32 || c.ty != Ty::U32 {
                    return Err("dot4 需要 a(u32) b(u32) acc(u32)".to_string());
                }
                self.use_regs(&[a.reg, b.reg, c.reg]);
                let d = self.alloc_v()?;
                self.line(&format!(
                    "v_dot4_i32_i8 v{d}, v{}, v{}, v{}",
                    a.reg, b.reg, c.reg
                ));
                self.free_v(a.reg);
                self.free_v(b.reg);
                self.free_v(c.reg);
                Ok(EVal { reg: d, ty: Ty::U32 })
            }
            "len" => {
                if args.len() != 1 {
                    return Err("len 需要 1 个参数".to_string());
                }
                if let Expr::Var(n) = &args[0] {
                    if let Some(count) = self.shared.get(n).map(|s| s.count) {
                        let v = self.alloc_v()?;
                        self.mov_const(v, count);
                        return Ok(EVal { reg: v, ty: Ty::U32 });
                    }
                    if self.buffers.contains_key(n) {
                        return Err("len() 只支持 shared 数组（全局缓冲区长度由调用方传入）".to_string());
                    }
                }
                Err("len() 的参数必须是 shared 数组名".to_string())
            }
            "barrier" => Err("barrier 是语句，请写成 barrier();".to_string()),
            _ => Err(format!("未知内置函数 {name}")),
        }
    }

    // ----- uniform scalar expressions (loop bounds) -----

    fn uop_sgpr(&mut self, u: UOp) -> Result<u32, String> {
        match u {
            UOp::Const(v) => {
                let s = self.alloc_s()?;
                self.line(&format!("s_mov_b32 s{s}, 0x{v:08x}"));
                Ok(s)
            }
            UOp::Sgpr { idx, owned } => {
                if owned {
                    Ok(idx)
                } else {
                    let s = self.alloc_s()?;
                    self.line(&format!("s_mov_b32 s{s}, s{idx}"));
                    Ok(s)
                }
            }
        }
    }
    fn free_uop(&mut self, u: UOp) {
        if let UOp::Sgpr { idx, owned } = u {
            if owned {
                self.free_s(idx);
            }
        }
    }

    fn uniform(&mut self, e: &Expr) -> Result<UOp, String> {
        match e {
            Expr::Int(v) => Ok(UOp::Const(*v)),
            Expr::Var(name) => {
                let bound = self
                    .uniform_scopes
                    .iter()
                    .rev()
                    .find_map(|m| m.get(name).cloned());
                if let Some(expr) = bound {
                    return self.uniform(&expr);
                }
                if let Some(s) = self.lookup_loop_var(name) {
                    return Ok(UOp::Sgpr {
                        idx: s,
                        owned: false,
                    });
                }
                if let Some((s, Ty::U32)) = self.scalar_params.get(name).cloned() {
                    return Ok(UOp::Sgpr {
                        idx: s,
                        owned: false,
                    });
                }
                Err(format!(
                    "循环边界必须是统一标量表达式（参数/循环变量/常量）；遇到变量 {name}"
                ))
            }
            Expr::Load(buf, idx) => {
                let (lo, hi, _) = self
                    .buffers
                    .get(buf)
                    .cloned()
                    .ok_or_else(|| format!("uniform 读取需要指针参数：{buf}"))?;
                let c = match &**idx {
                    Expr::Int(c) => *c,
                    _ => return Err("uniform 读取的下标必须是常量".to_string()),
                };
                let off = c.checked_mul(4).ok_or("uniform 读取偏移溢出")?;
                if off > 65535 {
                    return Err("uniform 读取偏移超过 64KB".to_string());
                }
                let d = self.alloc_s()?;
                self.line(&format!("s_load_dword s{d}, s[{lo}:{hi}], {off}"));
                self.line("s_waitcnt lgkmcnt(0)");
                Ok(UOp::Sgpr { idx: d, owned: true })
            }
            Expr::Bin(op, l, r) => {
                let a = self.uniform(l)?;
                let b = self.uniform(r)?;
                if let (UOp::Const(x), UOp::Const(y)) = (&a, &b) {
                    let v = match op {
                        BinOp::Add => x.wrapping_add(*y),
                        BinOp::Sub => x.wrapping_sub(*y),
                        BinOp::Mul => x.wrapping_mul(*y),
                        BinOp::Shl => x.wrapping_shl(*y),
                        BinOp::Shr => x.wrapping_shr(*y),
                        BinOp::BitAnd => x & y,
                        BinOp::BitOr => x | y,
                        _ => {
                            return Err("循环边界不支持该运算".to_string());
                        }
                    };
                    return Ok(UOp::Const(v));
                }
                let sa = self.uop_sgpr(a)?;
                let sb = self.uop_sgpr(b)?;
                let d = self.alloc_s()?;
                let ins = match op {
                    BinOp::Add => "s_add_u32",
                    BinOp::Sub => "s_sub_u32",
                    BinOp::Mul => "s_mul_i32",
                    BinOp::Shl => "s_lshl_b32",
                    BinOp::Shr => "s_lshr_b32",
                    BinOp::BitAnd => "s_and_b32",
                    BinOp::BitOr => "s_or_b32",
                    _ => return Err("循环边界不支持该运算".to_string()),
                };
                self.line(&format!("{ins} s{d}, s{sa}, s{sb}"));
                self.free_s(sa);
                self.free_s(sb);
                Ok(UOp::Sgpr {
                    idx: d,
                    owned: true,
                })
            }
            Expr::Call(name, args) if (name == "min" || name == "max") && args.len() == 2 => {
                let a = self.uniform(&args[0])?;
                let b = self.uniform(&args[1])?;
                let sa = self.uop_sgpr(a)?;
                let sb = self.uop_sgpr(b)?;
                let d = self.alloc_s()?;
                let ins = if name == "min" { "s_min_u32" } else { "s_max_u32" };
                self.line(&format!("{ins} s{d}, s{sa}, s{sb}"));
                self.free_s(sa);
                self.free_s(sb);
                Ok(UOp::Sgpr {
                    idx: d,
                    owned: true,
                })
            }
            Expr::Call(name, args) if name == "len" && args.len() == 1 => {
                if let Expr::Var(n) = &args[0] {
                    if let Some(slot) = self.shared.get(n) {
                        return Ok(UOp::Const(slot.count));
                    }
                }
                Err("len() 的参数必须是 shared 数组名".to_string())
            }
            _ => Err("循环边界必须是统一标量表达式（参数/循环变量/常量）".to_string()),
        }
    }

    // ----- statements -----

    /// Free a `let` variable's VGPR as soon as its last use in the block has been compiled.
    fn release_dead(&mut self, last_use: &HashMap<String, usize>, idx: usize) {
        let names: Vec<String> = last_use
            .iter()
            .filter(|(_, &l)| l == idx)
            .map(|(n, _)| n.clone())
            .collect();
        for name in names {
            if let Some(scope) = self.scopes.last_mut() {
                if let Some(v) = scope.remove(&name) {
                    if let Some(pos) = self.var_regs.iter().position(|r| *r == v.reg) {
                        self.var_regs.swap_remove(pos);
                    }
                    self.free_v(v.reg);
                }
            }
        }
    }

    fn compile_block(&mut self, stmts: &[Stmt], kernel_top: bool) -> Result<(), String> {
        let last_use = compute_last_use(stmts);
        self.scopes.push(HashMap::new());
        self.uniform_scopes.push(HashMap::new());
        let r = self.compile_stmts(stmts, kernel_top, &last_use);
        self.uniform_scopes.pop();
        if let Some(scope) = self.scopes.pop() {
            for (_, v) in scope {
                if let Some(pos) = self.var_regs.iter().position(|r| *r == v.reg) {
                    self.var_regs.swap_remove(pos);
                }
                self.free_v(v.reg);
            }
        }
        r
    }

    fn compile_stmts(
        &mut self,
        stmts: &[Stmt],
        kernel_top: bool,
        last_use: &HashMap<String, usize>,
    ) -> Result<(), String> {
        for (stmt_idx, st) in stmts.iter().enumerate() {
            match st {
                Stmt::Shared { name, .. } => {
                    if !kernel_top {
                        return Err(format!("shared {name} 必须声明在 kernel 顶层"));
                    }
                    // registered during prepass; nothing to emit
                }
                Stmt::Let { name, ty, expr, mutable } => {
                    let mut v = self.expr(expr)?;
                    if self.var_regs.contains(&v.reg) {
                        self.use_regs(&[v.reg]);
                        let d = self.alloc_v()?;
                        self.line(&format!("v_mov_b32 v{d}, v{}", v.reg));
                        v = EVal { reg: d, ty: v.ty };
                    }
                    if let Some(t) = ty {
                        if *t != v.ty {
                            return Err(format!(
                                "变量 {name} 声明为 {}，初始化为 {}",
                                t.name(),
                                v.ty.name()
                            ));
                        }
                    }
                    let scope = self.scopes.last_mut().unwrap();
                    if scope.contains_key(name) {
                        self.free_v(v.reg);
                        return Err(format!("同一作用域内重复定义变量 {name}"));
                    }
                    self.var_regs.push(v.reg);
                    scope.insert(
                        name.clone(),
                        Var {
                            reg: v.reg,
                            ty: v.ty,
                            mutable: *mutable,
                        },
                    );
                    if !*mutable && self.is_uniform(expr) {
                        if let Some(top) = self.uniform_scopes.last_mut() {
                            top.insert(name.clone(), expr.clone());
                        }
                    }
                }
                Stmt::VLet {
                    names,
                    buf,
                    index,
                    mutable,
                } => {
                    let width = names.len() as u32;
                    if width != 2 && width != 4 && width != 8 {
                        return Err("向量载入需要 2 / 4 / 8 个目标变量".to_string());
                    }
                    // Global (pointer) vector load: let (a,b,c,d) = ld4(gbuf, idx).
                    // idx must be 4-word (16-byte) aligned for width 4 (hardware requirement).
                    if !self.shared.contains_key(buf) {
                        let (base_lo, base_hi, elem) = self.buffers.get(buf).cloned()
                            .ok_or_else(|| format!("ld2/ld4 的目标必须是 shared 数组：{buf}"))?;
                        {
                            let (idx_expr, imm) = match index {
                                Expr::Bin(BinOp::Add, l, r) => match (lit_of(l), lit_of(r)) {
                                    (None, Some((false, c))) => (&**l, c),
                                    (Some((false, c)), None) => (&**r, c),
                                    _ => (index, 0),
                                },
                                _ => (index, 0),
                            };
                            if imm * 4 + (width as u32).saturating_sub(4) * 4 > 2044 {
                                return Err(format!("{buf} 的全局偏移超出全局 load 立即数范围"));
                            }
                            if imm % width != 0 {
                                return Err(format!("{buf} 的向量载入偏移必须按 {width} 对齐"));
                            }
                            let idx = self.expr(idx_expr)?;
                            if idx.ty != Ty::U32 {
                                self.free_v(idx.reg);
                                return Err(format!("缓冲区 {buf} 的下标必须是 u32"));
                            }
                            let base_reg = self.alloc_v_run(width, width)?;
                            let off = self.alloc_v()?;
                            self.use_regs(&[idx.reg]);
                            self.line(&format!("v_lshlrev_b32 v{off}, 2, v{}", idx.reg));
                            let (lo, hi) = self.global_addr(base_lo, base_hi, off, idx.reg);
                            if width == 8 {
                                self.line(&format!(
                                    "global_load_dwordx4 v[{base_reg}:{}], v[{lo}:{hi}], off offset:{}",
                                    base_reg + 3, imm * 4
                                ));
                                self.line(&format!(
                                    "global_load_dwordx4 v[{}:{}], v[{lo}:{hi}], off offset:{}",
                                    base_reg + 4, base_reg + 7, imm * 4 + 16
                                ));
                                self.pending_vm.push(base_reg | (4 << 16));
                                self.pending_vm.push((base_reg + 4) | (4 << 16));
                            } else if width == 4 {
                                self.line(&format!(
                                    "global_load_dwordx4 v[{base_reg}:{}], v[{lo}:{hi}], off offset:{}",
                                    base_reg + 3, imm * 4
                                ));
                                self.pending_vm.push(base_reg | (width << 16));
                            } else {
                                self.line(&format!(
                                    "global_load_dwordx2 v[{base_reg}:{}], v[{lo}:{hi}], off offset:{}",
                                    base_reg + 1, imm * 4
                                ));
                                self.pending_vm.push(base_reg | (width << 16));
                            }
                            self.free_v(lo);
                            self.free_v(hi);
                            self.free_v(off);
                            self.free_v(idx.reg);
                            let ty = Self::elem_ty(&elem);
                            {
                                let scope = self.scopes.last_mut().unwrap();
                                for n in names.iter() {
                                    if scope.contains_key(n) {
                                        return Err(format!("同一作用域内重复定义变量 {n}"));
                                    }
                                }
                                for (k, n) in names.iter().enumerate() {
                                    self.var_regs.push(base_reg + k as u32);
                                    scope.insert(
                                        n.clone(),
                                        Var {
                                            reg: base_reg + k as u32,
                                            ty: ty.clone(),
                                            mutable: *mutable,
                                        },
                                    );
                                }
                            }
                        }
                    } else {
                    let slot = self
                        .shared
                        .get(buf)
                        .cloned()
                        .ok_or_else(|| format!("ld2/ld4 的目标必须是 shared 数组：{buf}"))?;
                    // Fold a trailing integer constant into the LDS immediate offset.
                    let (idx_expr, imm) = match index {
                        Expr::Bin(BinOp::Add, l, r) => match (lit_of(l), lit_of(r)) {
                            (None, Some((false, c))) => (&**l, c),
                            (Some((false, c)), None) => (&**r, c),
                            _ => (index, 0),
                        },
                        _ => (index, 0),
                    };
                    let byte_off = slot.offset + imm * 4;
                    if byte_off + (width as u32).saturating_sub(4) * 4 > 65532 {
                        return Err(format!("{buf} 的共享内存偏移超出 LDS 立即数范围"));
                    }
                    let idx = self.expr(idx_expr)?;
                    if idx.ty != Ty::U32 {
                        self.free_v(idx.reg);
                        return Err(format!("缓冲区 {buf} 的下标必须是 u32"));
                    }
                    let base_reg = self.alloc_v_run(width, width)?;
                    self.use_regs(&[idx.reg]);
                    let (off, off_owned) = self.shl2_reg(idx.reg)?;
                    self.free_v(idx.reg);
                    if width == 8 {
                        self.line(&format!(
                            "ds_read_b128 v[{base_reg}:{}], v{off} offset:{byte_off}",
                            base_reg + 3
                        ));
                        self.line(&format!(
                            "ds_read_b128 v[{}:{}], v{off} offset:{}",
                            base_reg + 4, base_reg + 7, byte_off + 16
                        ));
                        self.lds_push(base_reg, 4);
                        self.lds_push(base_reg + 4, 4);
                    } else if width == 4 {
                        self.line(&format!(
                            "ds_read_b128 v[{base_reg}:{}], v{off} offset:{byte_off}",
                            base_reg + 3
                        ));
                        self.lds_push(base_reg, width);
                    } else {
                        self.line(&format!(
                            "ds_read_b64 v[{base_reg}:{}], v{off} offset:{byte_off}",
                            base_reg + 1
                        ));
                        self.lds_push(base_reg, width);
                    }
                    if off_owned {
                        self.free_v(off);
                    }
                    let ty = Self::elem_ty(&slot.elem);
                    {
                        let scope = self.scopes.last_mut().unwrap();
                        for n in names.iter() {
                            if scope.contains_key(n) {
                                return Err(format!("同一作用域内重复定义变量 {n}"));
                            }
                        }
                        for (k, n) in names.iter().enumerate() {
                            self.var_regs.push(base_reg + k as u32);
                            scope.insert(
                                n.clone(),
                                Var {
                                    reg: base_reg + k as u32,
                                    ty: ty.clone(),
                                    mutable: *mutable,
                                },
                            );
                        }
                    }
                    }
                }
                Stmt::WmmaInit { names } => {
                    if self.target != "gfx1100" {
                        return Err(format!(
                            "wmma_init 只在 gfx1100 目标可用（当前 {})",
                            self.target
                        ));
                    }
                    let base = self.alloc_v_run(8, 8)?;
                    for k in 0..8u32 {
                        self.line(&format!("v_mov_b32 v{}, 0", base + k));
                    }
                    let scope = self.scopes.last_mut().unwrap();
                    for (k, n) in names.iter().enumerate() {
                        if scope.contains_key(n) {
                            return Err(format!("同一作用域内重复定义变量 {n}"));
                        }
                        self.var_regs.push(base + k as u32);
                        scope.insert(
                            n.clone(),
                            Var {
                                reg: base + k as u32,
                                ty: Ty::F32,
                                mutable: true,
                            },
                        );
                    }
                }
                Stmt::Wmma { acc, a, b } => {
                    if self.target != "gfx1100" {
                        return Err(format!(
                            "wmma 只在 gfx1100 目标可用（当前 {})",
                            self.target
                        ));
                    }
                    // acc must be the contiguous 8-VGPR run from wmma_init.
                    let mut acc_regs = Vec::with_capacity(8);
                    for n in acc {
                        let v = self
                            .lookup_local(n)
                            .ok_or_else(|| format!("wmma 的累加器变量未定义：{n}"))?;
                        if v.ty != Ty::F32 {
                            return Err(format!("wmma 的累加器 {n} 必须是 f32"));
                        }
                        acc_regs.push(v.reg);
                    }
                    for i in 1..8 {
                        if acc_regs[i] != acc_regs[0] + i as u32 {
                            return Err(
                                "wmma 的累加器必须是 wmma_init 分配的一组连续 8 个 VGPR".to_string()
                            );
                        }
                    }
                    // a / b: 8 variables each (packed f16x2 u32). A consecutive run is
                    // used directly; scattered variables are copied to an aligned temp run.
                    let mut temps: Vec<u32> = Vec::new();
                    let mut gather = |cg: &mut Cg, names: &[String], what: &str| -> Result<u32, String> {
                        let mut regs = Vec::with_capacity(8);
                        for n in names {
                            let v = cg
                                .lookup_local(n)
                                .ok_or_else(|| format!("wmma 的 {what} 变量未定义：{n}"))?;
                            if v.ty != Ty::U32 {
                                return Err(format!(
                                    "wmma 的 {what} 变量 {n} 必须是 u32（打包 f16x2）"
                                ));
                            }
                            regs.push(v.reg);
                        }
                        cg.use_regs(&regs);
                        let contiguous = (1..8).all(|i| regs[i] == regs[0] + i as u32);
                        if contiguous {
                            Ok(regs[0])
                        } else {
                            let tmp = cg.alloc_v_run(8, 8)?;
                            for i in 0..8u32 {
                                cg.line(&format!("v_mov_b32 v{}, v{}", tmp + i, regs[i as usize]));
                            }
                            Ok(tmp)
                        }
                    };
                    let a_base = gather(self, a, "a")?;
                    let a_temp = !(1..8).all(|i| {
                        self.lookup_local(&a[i]).map(|v| v.reg) == Some(a_base + i as u32)
                    });
                    if a_temp {
                        for i in 0..8u32 {
                            temps.push(a_base + i);
                        }
                    }
                    let b_base = gather(self, b, "b")?;
                    let b_temp = !(1..8).all(|i| {
                        self.lookup_local(&b[i]).map(|v| v.reg) == Some(b_base + i as u32)
                    });
                    if b_temp {
                        for i in 0..8u32 {
                            temps.push(b_base + i);
                        }
                    }
                    self.use_regs(&acc_regs);
                    self.line(&format!(
                        "v_wmma_f32_16x16x16_f16 v[{}:{}], v[{}:{}], v[{}:{}], v[{}:{}]",
                        acc_regs[0],
                        acc_regs[0] + 7,
                        a_base,
                        a_base + 7,
                        b_base,
                        b_base + 7,
                        acc_regs[0],
                        acc_regs[0] + 7
                    ));
                    for r in temps {
                        self.free_v(r);
                    }
                }
                Stmt::AssignVar { name, expr } => {
                    let target = self
                        .lookup_local(name)
                        .ok_or_else(|| format!("只能给 let 声明的局部变量赋值：{name}"))?;
                    if !target.mutable {
                        return Err(format!(
                            "变量 {name} 不可变：按 Rust 习惯请写成 let mut {name} = ..."
                        ));
                    }
                    // In-place forms avoid a temp + v_mov per update:
                    //   acc = fma(a, b, acc)  ->  v_fma_f32 vAcc, vA, vB, vAcc
                    //   acc = acc <op> x      ->  v_<op> vAcc, vAcc, vX
                    let mut done = false;
                    match expr {
                        Expr::Load(buf, idx_expr) => {
                            self.load_into(buf, idx_expr, target.reg, &target.ty, name)?;
                            done = true;
                        }
                        Expr::Call(cn, args)
                            if cn == "fma"
                                && args.len() == 3
                                && matches!(&args[2], Expr::Var(n) if n == name)
                                && target.ty == Ty::F32 =>
                        {
                            let a = self.expr(&args[0])?;
                            let b = self.expr(&args[1])?;
                            if a.ty != Ty::F32 || b.ty != Ty::F32 {
                                self.free_v(a.reg);
                                self.free_v(b.reg);
                                return Err("fma 需要 3 个 f32 参数".to_string());
                            }
                            self.use_regs(&[a.reg, b.reg, target.reg]);
                            self.line(&format!(
                                "v_fma_f32 v{}, v{}, v{}, v{}",
                                target.reg, a.reg, b.reg, target.reg
                            ));
                            self.free_v(a.reg);
                            self.free_v(b.reg);
                            done = true;
                        }
                        Expr::Call(cn, args)
                            if cn == "dot2"
                                && args.len() == 3
                                && matches!(&args[2], Expr::Var(n) if n == name)
                                && target.ty == Ty::F32 =>
                        {
                            let a = self.expr(&args[0])?;
                            let b = self.expr(&args[1])?;
                            if a.ty != Ty::U32 || b.ty != Ty::U32 {
                                self.free_v(a.reg);
                                self.free_v(b.reg);
                                return Err("dot2 的 x / w 参数必须是 u32 打包 f16x2".to_string());
                            }
                            self.use_regs(&[a.reg, b.reg, target.reg]);
                            self.line(&format!(
                                "v_dot2_f32_f16 v{}, v{}, v{}, v{}",
                                target.reg, a.reg, b.reg, target.reg
                            ));
                            self.free_v(a.reg);
                            self.free_v(b.reg);
                            done = true;
                        }
                        Expr::Bin(op, l, r)
                            if matches!(&**l, Expr::Var(n) if n == name)
                                && matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul)
                                && matches!(target.ty, Ty::F32 | Ty::U32) =>
                        {
                            let b = self.expr(r)?;
                            if b.ty != target.ty {
                                self.free_v(b.reg);
                                return Err(format!(
                                    "变量 {name} 类型为 {}，赋值得到 {}",
                                    target.ty.name(),
                                    b.ty.name()
                                ));
                            }
                            let ins = match (&target.ty, op) {
                                (Ty::F32, BinOp::Add) => "v_add_f32",
                                (Ty::F32, BinOp::Sub) => "v_sub_f32",
                                (Ty::F32, BinOp::Mul) => "v_mul_f32",
                                (Ty::U32, BinOp::Add) => "v_add_nc_u32",
                                (Ty::U32, BinOp::Sub) => "v_sub_nc_u32",
                                (Ty::U32, BinOp::Mul) => "v_mul_lo_u32",
                                _ => unreachable!(),
                            };
                            self.use_regs(&[b.reg, target.reg]);
                            self.line(&format!(
                                "{} v{}, v{}, v{}",
                                ins, target.reg, target.reg, b.reg
                            ));
                            self.free_v(b.reg);
                            done = true;
                        }
                        _ => {}
                    }
                    if !done {
                        let v = self.expr(expr)?;
                        if v.ty != target.ty {
                            self.free_v(v.reg);
                            return Err(format!(
                                "变量 {name} 类型为 {}，赋值得到 {}",
                                target.ty.name(),
                                v.ty.name()
                            ));
                        }
                        self.use_regs(&[v.reg]);
                        if self.vm_pending_reg(target.reg) || self.pending_lds.iter().any(|r| {
                            let base = r & 0xffff;
                            let width = r >> 16;
                            target.reg >= base && target.reg < base + width
                        }) {
                            self.wait_all_loads();
                        }
                        self.line(&format!("v_mov_b32 v{}, v{}", target.reg, v.reg));
                        self.free_v(v.reg);
                    }
                }
                Stmt::Store { buf, index, value } => {
                    self.store(buf, index, value)?;
                }
                Stmt::St4 { buf, index, vals } => {
                    self.st4(buf, index, vals)?;
                }
                Stmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    if self.is_uniform_cond(cond) {
                        // Uniform condition: scalar compare + branch (no exec mask work).
                        let lbl_else = self.label("if_else");
                        let lbl_end = self.label("if_end");
                        let pin = self.snapshot_pending();
                        self.emit_branch(cond, &lbl_else, false)?;
                        self.compile_block(then_body, false)?;
                        let p_then = self.snapshot_pending();
                        if else_body.is_some() {
                            self.line(&format!("s_branch {lbl_end}"));
                        }
                        self.raw(&format!("{lbl_else}:"));
                        self.restore_pending(&pin);
                        if let Some(eb) = else_body {
                            self.compile_block(eb, false)?;
                        }
                        let p_else = self.snapshot_pending();
                        if else_body.is_some() {
                            self.raw(&format!("{lbl_end}:"));
                        }
                        self.merge_pending(&[pin, p_then, p_else]);
                    } else {
                        let c = self.expr(cond)?;
                        if c.ty != Ty::Bool {
                            self.free_v(c.reg);
                            return Err("if 条件必须是 bool（比较表达式）".to_string());
                        }
                        self.use_regs(&[c.reg]);
                        let save = self.alloc_s()?;
                        self.line(&format!("v_cmp_ne_u32 vcc_lo, v{}, v{ZERO_V}", c.reg));
                        self.line(&format!("s_mov_b32 s{save}, exec_lo"));
                        self.line(&format!("s_and_b32 exec_lo, s{save}, vcc_lo"));
                        let pin = self.snapshot_pending();
                        self.compile_block(then_body, false)?;
                        let p_then = self.snapshot_pending();
                        self.line(&format!("s_mov_b32 exec_lo, s{save}"));
                        self.restore_pending(&pin);
                        if let Some(eb) = else_body {
                            self.line(&format!(
                                "v_cmp_eq_u32 vcc_lo, v{}, v{ZERO_V}",
                                c.reg
                            ));
                            self.line(&format!("s_and_b32 exec_lo, s{save}, vcc_lo"));
                            self.compile_block(eb, false)?;
                            let p_else = self.snapshot_pending();
                            self.line(&format!("s_mov_b32 exec_lo, s{save}"));
                            self.merge_pending(&[pin, p_then, p_else]);
                        } else {
                            self.merge_pending(&[pin, p_then.clone()]);
                        }
                        self.free_s(save);
                        self.free_v(c.reg);
                    }
                }
                Stmt::For {
                    var,
                    start,
                    end,
                    body,
                } => {
                    let su = self.uniform(start)?;
                    let eu = self.uniform(end)?;
                    let s_start = self.uop_sgpr(su)?;
                    let s_end = self.uop_sgpr(eu)?;
                    let s_i = self.alloc_s()?;
                    self.line(&format!("s_mov_b32 s{s_i}, s{s_start}"));
                    self.free_s(s_start);
                    let lbl_loop = self.label("for");
                    let lbl_end = self.label("endfor");
                    self.raw(&format!("{lbl_loop}:"));
                    self.line(&format!("s_cmp_lt_u32 s{s_i}, s{s_end}"));
                    self.line(&format!("s_cbranch_scc0 {lbl_end}"));
                    self.loop_vars.push((var.clone(), s_i));
                    let pin = self.snapshot_pending();
                    let r = self.compile_block(body, false);
                    self.loop_vars.pop();
                    r?;
                    let p_body = self.snapshot_pending();
                    self.line(&format!("s_add_u32 s{s_i}, s{s_i}, 1"));
                    self.line(&format!("s_branch {lbl_loop}"));
                    self.raw(&format!("{lbl_end}:"));
                    self.merge_pending(&[pin, p_body]);
                    self.free_s(s_end);
                    self.free_s(s_i);
                }
                Stmt::Barrier => {
                    self.wait_all_loads();
                    self.line("s_waitcnt lgkmcnt(0)");
                    self.line("s_barrier");
                }
                Stmt::Nop => {}
            }
            self.release_dead(last_use, stmt_idx);
        }
        Ok(())
    }
}

pub(crate) struct CompiledKernel {
    pub(crate) text: String,
    pub(crate) kernel_desc: String,
    pub(crate) yaml: String,
    pub(crate) info: KernelInfo,
}

pub(crate) fn compile_kernel(k: &KernelDef) -> Result<CompiledKernel, String> {
    let name = &k.name;
    if name.is_empty()
        || !name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_')
    {
        return Err(format!("非法 kernel 名称 {name}"));
    }
    let target = k
        .attrs
        .target
        .trim_start_matches("amdgcn-amd-amdhsa--")
        .to_string();
    if target != "gfx1031" && target != "gfx1100" {
        return Err(format!(
            "GHiSDTMP 只支持 gfx1031（RX 6700 XT）与 gfx1100（WMMA，RDNA3），遇到 {}",
            k.attrs.target
        ));
    }
    let wg = k.attrs.workgroup;
    if wg.0 == 0 || wg.1 == 0 || wg.2 == 0 || wg.0 * wg.1 * wg.2 > 1024 {
        return Err("workgroup 尺寸无效（需 1..1024 线程）".to_string());
    }
    for (i, p) in k.params.iter().enumerate() {
        if p.ty == Ty::Bool {
            return Err(format!("kernel 参数 {} 不能是 bool", p.name));
        }
        for q in &k.params[..i] {
            if q.name == p.name {
                return Err(format!("重复参数名 {}", p.name));
            }
        }
    }
    // kernarg layout
    let mut offset = 0u32;
    let mut pdesc: Vec<ParamInfo> = Vec::new();
    for p in &k.params {
        let size = match p.ty {
            Ty::Ptr(_) => 8u32,
            Ty::U32 | Ty::F32 => 4u32,
            _ => return Err("不支持的参数类型".into()),
        };
        let align = size.min(8);
        offset = (offset + align - 1) / align * align;
        pdesc.push(ParamInfo {
            name: p.name.clone(),
            ty: p.ty.clone(),
            offset,
            size,
        });
        offset += size;
    }
    let kernarg_size = (offset + 7) / 8 * 8;

    // shared memory prepass (top-level only)
    let mut shared: HashMap<String, SharedSlot> = HashMap::new();
    let mut group_bytes = 0u32;
    for st in &k.body {
        if let Stmt::Shared { name, elem, count } = st {
            if shared.contains_key(name) {
                return Err(format!("shared {name} 重复声明"));
            }
            if *count == 0 {
                return Err(format!("shared {name} 长度必须大于 0"));
            }
            let bytes = count.checked_mul(4).ok_or("shared 尺寸溢出")?;
            if group_bytes + bytes > 65536 {
                return Err("shared 内存超过 64KB 限制".to_string());
            }
            shared.insert(
                name.clone(),
                SharedSlot {
                    offset: group_bytes,
                    count: *count,
                    elem: elem.clone(),
                },
            );
            group_bytes += bytes;
        }
    }

    let mut cg = Cg::new(wg, pdesc.clone(), kernarg_size, shared, group_bytes, &target);

    // ---- prologue: parameter loads ----
    let mut s_cursor = 9u32;
    let mut psg: Vec<(u32, Option<u32>)> = Vec::new();
    for p in &pdesc {
        if p.size == 8 {
            if s_cursor % 2 == 1 {
                s_cursor += 1;
            }
            psg.push((s_cursor, Some(s_cursor + 1)));
            s_cursor += 2;
        } else {
            psg.push((s_cursor, None));
            s_cursor += 1;
        }
    }
    for (i, p) in pdesc.iter().enumerate() {
        let (lo, hi) = psg[i];
        match p.ty {
            Ty::Ptr(_) => {
                cg.line(&format!("s_load_dwordx2 s[{lo}:{}], s[4:5], 0x{:x}", hi.unwrap(), p.offset));
            }
            _ => {
                cg.line(&format!("s_load_dword s{lo}, s[4:5], 0x{:x}", p.offset));
            }
        }
    }
    cg.line("s_waitcnt lgkmcnt(0)");
    cg.line(&format!("v_mov_b32 v{ZERO_V}, 0"));
    for (i, p) in pdesc.iter().enumerate() {
        let (lo, hi) = psg[i];
        match &p.ty {
            Ty::Ptr(elem) => {
                // Keep the 64-bit base pointer in its SGPR pair; addresses are built with
                // v_add_co_u32 vD, vcc, sBase, vOff (no VGPR copy of the pointer).
                cg.buffers.insert(p.name.clone(), (lo, hi.unwrap(), elem.clone()));
            }
            t => {
                cg.scalar_params.insert(p.name.clone(), (lo, t.clone()));
            }
        }
    }
    cg.sg_next = s_cursor;
    cg.sg_max = s_cursor;

    // ---- body ----
    cg.in_kernel_body = true;
    cg.compile_block(&k.body, true)?;
    cg.line("s_endpgm");

    // ---- assemble function text ----
    let mut text = String::new();
    text.push_str(&format!("\t.text\n\t.protected\t{name}\n\t.globl\t{name}\n"));
    text.push_str("\t.p2align\t8\n");
    text.push_str(&format!("\t.type\t{name},@function\n{name}:\n"));
    text.push_str(&cg.out);
    text.push_str(&format!(".Lfunc_end_{name}:\n"));
    text.push_str(&format!("\t.size\t{name}, .Lfunc_end_{name}-{name}\n"));

    let vg_count = cg.vg_max;
    let sg_count = cg.sg_max;

    // kernel descriptor (rodata)
    let mut kd = String::new();
    kd.push_str("\t.section\t.rodata,\"a\",@progbits\n\t.p2align\t6, 0x0\n");
    kd.push_str(&format!("\t.amdhsa_kernel {name}\n"));
    kd.push_str(&format!("\t\t.amdhsa_group_segment_fixed_size {group_bytes}\n"));
    kd.push_str("\t\t.amdhsa_private_segment_fixed_size 0\n");
    kd.push_str(&format!("\t\t.amdhsa_kernarg_size {kernarg_size}\n"));
    if target == "gfx1100" {
        // RDNA3 kernel descriptor: no private segment buffer (architected flat
        // scratch), kernarg pointer at s[4:5] via dispatch_ptr (s0:1) + queue_ptr
        // (s2:3) so the register layout matches the gfx1031 prologue; workgroup ids
        // land in s6..s8, workitem id in v0..v2.
        kd.push_str("\t\t.amdhsa_user_sgpr_count 6\n");
        kd.push_str("\t\t.amdhsa_user_sgpr_dispatch_ptr 1\n");
        kd.push_str("\t\t.amdhsa_user_sgpr_queue_ptr 1\n");
        kd.push_str("\t\t.amdhsa_user_sgpr_kernarg_segment_ptr 1\n");
        kd.push_str("\t\t.amdhsa_user_sgpr_dispatch_id 0\n");
        kd.push_str("\t\t.amdhsa_user_sgpr_private_segment_size 0\n");
        kd.push_str("\t\t.amdhsa_wavefront_size32 1\n");
        kd.push_str("\t\t.amdhsa_uses_dynamic_stack 0\n");
        kd.push_str("\t\t.amdhsa_enable_private_segment 0\n");
        kd.push_str("\t\t.amdhsa_system_sgpr_workgroup_id_x 1\n");
        kd.push_str("\t\t.amdhsa_system_sgpr_workgroup_id_y 1\n");
        kd.push_str("\t\t.amdhsa_system_sgpr_workgroup_id_z 1\n");
        kd.push_str("\t\t.amdhsa_system_sgpr_workgroup_info 0\n");
        kd.push_str("\t\t.amdhsa_system_vgpr_workitem_id 2\n");
        kd.push_str(&format!("\t\t.amdhsa_next_free_vgpr {vg_count}\n"));
        kd.push_str(&format!("\t\t.amdhsa_next_free_sgpr {sg_count}\n"));
        kd.push_str("\t\t.amdhsa_reserve_vcc 1\n");
        kd.push_str("\t\t.amdhsa_float_round_mode_32 0\n");
        kd.push_str("\t\t.amdhsa_float_round_mode_16_64 0\n");
        kd.push_str("\t\t.amdhsa_float_denorm_mode_32 3\n");
        kd.push_str("\t\t.amdhsa_float_denorm_mode_16_64 3\n");
        kd.push_str("\t\t.amdhsa_dx10_clamp 1\n");
        kd.push_str("\t\t.amdhsa_ieee_mode 1\n");
        kd.push_str("\t\t.amdhsa_fp16_overflow 0\n");
        kd.push_str("\t\t.amdhsa_workgroup_processor_mode 1\n");
        kd.push_str("\t\t.amdhsa_memory_ordered 1\n");
        kd.push_str("\t\t.amdhsa_forward_progress 1\n");
        kd.push_str("\t\t.amdhsa_shared_vgpr_count 0\n");
        kd.push_str("\t\t.amdhsa_inst_pref_size 2\n");
        kd.push_str("\t\t.amdhsa_exception_fp_ieee_invalid_op 0\n");
        kd.push_str("\t\t.amdhsa_exception_fp_denorm_src 0\n");
        kd.push_str("\t\t.amdhsa_exception_fp_ieee_div_zero 0\n");
        kd.push_str("\t\t.amdhsa_exception_fp_ieee_overflow 0\n");
        kd.push_str("\t\t.amdhsa_exception_fp_ieee_underflow 0\n");
        kd.push_str("\t\t.amdhsa_exception_fp_ieee_inexact 0\n");
        kd.push_str("\t\t.amdhsa_exception_int_div_zero 0\n");
    } else {
    kd.push_str("\t\t.amdhsa_user_sgpr_count 6\n");
    kd.push_str("\t\t.amdhsa_user_sgpr_private_segment_buffer 1\n");
    kd.push_str("\t\t.amdhsa_user_sgpr_dispatch_ptr 0\n");
    kd.push_str("\t\t.amdhsa_user_sgpr_queue_ptr 0\n");
    kd.push_str("\t\t.amdhsa_user_sgpr_kernarg_segment_ptr 1\n");
    kd.push_str("\t\t.amdhsa_user_sgpr_dispatch_id 0\n");
    kd.push_str("\t\t.amdhsa_user_sgpr_flat_scratch_init 0\n");
    kd.push_str("\t\t.amdhsa_user_sgpr_private_segment_size 0\n");
    kd.push_str("\t\t.amdhsa_wavefront_size32 1\n");
    kd.push_str("\t\t.amdhsa_uses_dynamic_stack 0\n");
    kd.push_str("\t\t.amdhsa_system_sgpr_private_segment_wavefront_offset 0\n");
    kd.push_str("\t\t.amdhsa_system_sgpr_workgroup_id_x 1\n");
    kd.push_str("\t\t.amdhsa_system_sgpr_workgroup_id_y 1\n");
    kd.push_str("\t\t.amdhsa_system_sgpr_workgroup_id_z 1\n");
    kd.push_str("\t\t.amdhsa_system_sgpr_workgroup_info 0\n");
    kd.push_str("\t\t.amdhsa_system_vgpr_workitem_id 2\n");
    kd.push_str(&format!("\t\t.amdhsa_next_free_vgpr {vg_count}\n"));
    kd.push_str(&format!("\t\t.amdhsa_next_free_sgpr {sg_count}\n"));
    kd.push_str("\t\t.amdhsa_reserve_vcc 1\n");
    kd.push_str("\t\t.amdhsa_reserve_flat_scratch 0\n");
    kd.push_str("\t\t.amdhsa_float_round_mode_32 0\n");
    kd.push_str("\t\t.amdhsa_float_round_mode_16_64 0\n");
    kd.push_str("\t\t.amdhsa_float_denorm_mode_32 3\n");
    kd.push_str("\t\t.amdhsa_float_denorm_mode_16_64 3\n");
    kd.push_str("\t\t.amdhsa_dx10_clamp 1\n");
    kd.push_str("\t\t.amdhsa_ieee_mode 1\n");
    kd.push_str("\t\t.amdhsa_fp16_overflow 0\n");
    kd.push_str("\t\t.amdhsa_workgroup_processor_mode 1\n");
    kd.push_str("\t\t.amdhsa_memory_ordered 1\n");
    kd.push_str("\t\t.amdhsa_forward_progress 1\n");
    kd.push_str("\t\t.amdhsa_shared_vgpr_count 0\n");
    kd.push_str("\t\t.amdhsa_exception_fp_ieee_invalid_op 0\n");
    kd.push_str("\t\t.amdhsa_exception_fp_denorm_src 0\n");
    kd.push_str("\t\t.amdhsa_exception_fp_ieee_div_zero 0\n");
    kd.push_str("\t\t.amdhsa_exception_fp_ieee_overflow 0\n");
    kd.push_str("\t\t.amdhsa_exception_fp_ieee_underflow 0\n");
    kd.push_str("\t\t.amdhsa_exception_fp_ieee_inexact 0\n");
    kd.push_str("\t\t.amdhsa_exception_int_div_zero 0\n");
    }
    kd.push_str("\t.end_amdhsa_kernel\n");
    kd.push_str("\t.text\n");
    kd.push_str(&format!("\t.set .L{name}.num_vgpr, {vg_count}\n"));
    kd.push_str(&format!("\t.set .L{name}.num_agpr, 0\n"));
    kd.push_str(&format!("\t.set .L{name}.numbered_sgpr, {sg_count}\n"));
    kd.push_str(&format!("\t.set .L{name}.num_named_barrier, 0\n"));
    kd.push_str(&format!("\t.set .L{name}.private_seg_size, 0\n"));
    kd.push_str(&format!("\t.set .L{name}.uses_vcc, 1\n"));
    kd.push_str(&format!("\t.set .L{name}.uses_flat_scratch, 0\n"));
    kd.push_str(&format!("\t.set .L{name}.has_dyn_sized_stack, 0\n"));
    kd.push_str(&format!("\t.set .L{name}.has_recursion, 0\n"));
    kd.push_str(&format!("\t.set .L{name}.has_indirect_call, 0\n"));
    kd.push_str("\t.section\t.AMDGPU.csdata,\"\",@progbits\n");

    // YAML metadata entry
    let mut y = String::new();
    y.push_str(&format!("  - .args:\n"));
    for p in &pdesc {
        match p.ty {
            Ty::Ptr(_) => {
                y.push_str(&format!("      - .address_space:  generic\n"));
                y.push_str(&format!("        .offset:         {}\n", p.offset));
                y.push_str(&format!("        .size:           {}\n", p.size));
                y.push_str("        .value_kind:     global_buffer\n");
            }
            _ => {
                y.push_str(&format!("      - .offset:         {}\n", p.offset));
                y.push_str(&format!("        .size:           {}\n", p.size));
                y.push_str("        .value_kind:     by_value\n");
            }
        }
    }
    y.push_str(&format!("    .group_segment_fixed_size: {group_bytes}\n"));
    y.push_str("    .kernarg_segment_align: 8\n");
    y.push_str(&format!("    .kernarg_segment_size: {kernarg_size}\n"));
    y.push_str("    .max_flat_workgroup_size: 1024\n");
    y.push_str(&format!("    .name:           {name}\n"));
    y.push_str("    .private_segment_fixed_size: 0\n");
    y.push_str(&format!("    .sgpr_count:     {sg_count}\n"));
    y.push_str("    .sgpr_spill_count: 0\n");
    y.push_str(&format!("    .symbol:         {name}.kd\n"));
    y.push_str("    .uses_dynamic_stack: false\n");
    y.push_str(&format!("    .vgpr_count:     {vg_count}\n"));
    y.push_str("    .vgpr_spill_count: 0\n");
    y.push_str("    .wavefront_size: 32\n");
    y.push_str("    .workgroup_processor_mode: 1\n");

    Ok(CompiledKernel {
        text,
        kernel_desc: kd,
        yaml: y,
        info: KernelInfo {
            name: name.clone(),
            workgroup: wg,
            kernarg_size,
            group_bytes,
        },
    })
}
