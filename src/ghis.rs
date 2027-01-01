// GHiSDTMP — GPU High-Speed Direct Translation Machine Programming.
//
// A small, explicit GPU kernel language whose compiler is pure Rust. Source files
// use the `.Ghisprog` extension. The front-end parses, type-checks and emits
// AMDGPU (gfx1031) machine-level assembly + kernel descriptor metadata, then calls
// ROCm's native llvm-mc / ld.lld to produce an HSA code object (.hsaco). At runtime
// the code object is loaded directly through the HIP driver API (amdhip64_7.dll)
// and dispatched on a highest-priority stream: no interpreter, no JIT, no Python.
//
// GHiSDTMP v0.2 — Rust 的类型与结构 + Python 的可读性：
//
//   #[workgroup(64, 1, 1)]
//   fn vector_add(a: ptr<f32>, b: ptr<f32>, out: ptr<f32>, n: u32):
//       let i = gid.x
//       if i < n:
//           out[i] = a[i] + b[i]
//
// 来自 Rust：#[workgroup(...)] 属性、fn、参数类型标注、let / let mut（默认不可变）、
//            ptr<f32>、a..b 区间、x as f32 转换、+= 等复合赋值、&& || !、// 注释、{ } 代码块。
// 来自 Python：冒号 + 缩进代码块、行尾无分号、and / or / not、elif、True / False、
//            for i in range(...)、len(共享数组)、int()/float()、pass、# 注释。
// 两种代码块写法（缩进或 {}）与两套逻辑运算符可以混用。
// 类型：u32 / f32 / bool / ptr<u32> / ptr<f32>；语句：let、赋值、if/elif/else、
// for..in、shared、barrier()、pass；内置：abs/min/max/sqrt/rcp/fma/to_f32/to_u32
// （别名 float()/int()）、len、gid/lid/wid 的 .x/.y/.z。

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;

// ===========================================================================
// Lexer (Python-style indentation + Rust-style attributes)
// ===========================================================================

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Ident(String),
    Int(u32),
    Float(f32),
    Str(String),
    Sym(String),
    Newline,
    Indent,
    Dedent,
    Eof,
}

fn is_ident_start(c: char) -> bool {
    c.is_ascii_alphabetic() || c == '_'
}
fn is_ident_cont(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// Tokenize the source into a flat stream with Newline / Indent / Dedent tokens.
/// Newlines inside (...) or [...] are ignored (implicit line continuation, like
/// Python); indentation is measured in spaces (tab = 4 spaces).
fn tokenize(src: &str) -> Result<Vec<Tok>, String> {
    let mut out: Vec<Tok> = Vec::new();
    let mut indents: Vec<usize> = vec![0];
    let mut depth: i32 = 0; // () and [] nesting
    let mut brace: i32 = 0; // { } blocks: newlines are kept but indentation is not significant
    let lines: Vec<&str> = src.split('\n').collect();
    for (lineno0, raw) in lines.iter().enumerate() {
        let lineno = lineno0 + 1;
        let line = raw.trim_end_matches('\r');
        let chars: Vec<char> = line.chars().collect();
        let mut idx = 0usize;
        let mut indent = 0usize;
        while idx < chars.len() {
            match chars[idx] {
                ' ' => {
                    indent += 1;
                    idx += 1;
                }
                '\t' => {
                    indent += 4;
                    idx += 1;
                }
                _ => break,
            }
        }
        let rest: String = chars[idx..].iter().collect();
        let rest_trim = rest.trim_start();
        let blank_or_comment = rest_trim.is_empty()
            || (rest_trim.starts_with('#') && !rest_trim.starts_with("#["))
            || rest_trim.starts_with("//");
        if depth == 0 {
            if blank_or_comment {
                continue;
            }
            let top = *indents.last().unwrap();
            if indent > top {
                indents.push(indent);
                out.push(Tok::Indent);
            } else if indent < top {
                while *indents.last().unwrap() > indent {
                    indents.pop();
                    out.push(Tok::Dedent);
                }
                if *indents.last().unwrap() != indent {
                    return Err(format!(
                        "第 {lineno} 行：缩进不一致（{indent} 个空格对不齐任何上级缩进）"
                    ));
                }
            }
        }
        let mut j = idx;
        while j < chars.len() {
            let c = chars[j];
            if c == ' ' || c == '\t' {
                j += 1;
                continue;
            }
            if c == '#' {
                if j + 1 < chars.len() && chars[j + 1] == '[' {
                    out.push(Tok::Sym("#".to_string()));
                    j += 1;
                    continue;
                }
                break; // Python-style comment
            }
            if c == '/' && j + 1 < chars.len() && chars[j + 1] == '/' {
                break; // Rust-style comment
            }
            if c == '"' {
                j += 1;
                let start = j;
                while j < chars.len() && chars[j] != '"' {
                    j += 1;
                }
                if j >= chars.len() {
                    return Err(format!("第 {lineno} 行：字符串缺少结束引号"));
                }
                out.push(Tok::Str(chars[start..j].iter().collect()));
                j += 1;
                continue;
            }
            if c.is_ascii_digit() {
                let start = j;
                while j < chars.len() && chars[j].is_ascii_digit() {
                    j += 1;
                }
                let mut is_float = false;
                if j + 1 < chars.len() && chars[j] == '.' && chars[j + 1].is_ascii_digit() {
                    is_float = true;
                    j += 1;
                    while j < chars.len() && chars[j].is_ascii_digit() {
                        j += 1;
                    }
                }
                let s: String = chars[start..j].iter().collect();
                if is_float {
                    let v: f32 = s
                        .parse()
                        .map_err(|_| format!("第 {lineno} 行：非法浮点数 {s}"))?;
                    out.push(Tok::Float(v));
                } else {
                    let v: u32 = s
                        .parse()
                        .map_err(|_| format!("第 {lineno} 行：非法整数 {s}"))?;
                    out.push(Tok::Int(v));
                }
                continue;
            }
            if is_ident_start(c) {
                let start = j;
                while j < chars.len() && is_ident_cont(chars[j]) {
                    j += 1;
                }
                out.push(Tok::Ident(chars[start..j].iter().collect()));
                continue;
            }
            if j + 1 < chars.len() {
                let two: String = [c, chars[j + 1]].iter().collect();
                if [
                    "..", "<=", ">=", "==", "!=", "&&", "||", "<<", ">>", "->", "+=", "-=", "*=",
                    "/=",
                ]
                .iter()
                .any(|x| *x == two)
                {
                    out.push(Tok::Sym(two));
                    j += 2;
                    continue;
                }
            }
            if "(){}[],:;.=+-*/%<>!@&|".contains(c) {
                if c == '(' || c == '[' {
                    depth += 1;
                }
                if c == ')' || c == ']' {
                    depth -= 1;
                }
                if c == '{' {
                    brace += 1;
                }
                if c == '}' {
                    brace -= 1;
                }
                if depth < 0 || brace < 0 {
                    return Err(format!("第 {lineno} 行：括号不匹配"));
                }
                out.push(Tok::Sym(c.to_string()));
                j += 1;
                continue;
            }
            return Err(format!("第 {lineno} 行：意外字符 '{c}'"));
        }
        if depth == 0 {
            out.push(Tok::Newline);
        }
    }
    if depth != 0 {
        return Err("源码结束：括号没有闭合".to_string());
    }
    if brace != 0 {
        return Err("源码结束：'{' 没有闭合".to_string());
    }
    while indents.len() > 1 {
        indents.pop();
        out.push(Tok::Dedent);
    }
    out.push(Tok::Eof);
    Ok(out)
}

// ===========================================================================
// AST
// ===========================================================================

#[derive(Clone, Debug, PartialEq)]
pub enum Elem {
    F32,
    U32,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Ty {
    U32,
    F32,
    Bool,
    Ptr(Elem),
}

impl Ty {
    fn name(&self) -> &'static str {
        match self {
            Ty::U32 => "u32",
            Ty::F32 => "f32",
            Ty::Bool => "bool",
            Ty::Ptr(Elem::F32) => "ptr<f32>",
            Ty::Ptr(Elem::U32) => "ptr<u32>",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Shl,
    Shr,
    BitAnd,
    BitOr,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum CmpOp {
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum LogOp {
    And,
    Or,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum UnOp {
    Neg,
    Not,
}

#[derive(Clone, Debug)]
enum Expr {
    Int(u32),
    Float(f32),
    Bool(bool),
    Var(String),
    Bin(BinOp, Box<Expr>, Box<Expr>),
    Un(UnOp, Box<Expr>),
    Cmp(CmpOp, Box<Expr>, Box<Expr>),
    Log(LogOp, Box<Expr>, Box<Expr>),
    Load(String, Box<Expr>),
    Member(String, String),
    Call(String, Vec<Expr>),
    Cast(Box<Expr>, Ty),
}

#[derive(Clone, Debug)]
struct Param {
    name: String,
    ty: Ty,
}

#[derive(Clone, Debug)]
enum Stmt {
    Let {
        name: String,
        ty: Option<Ty>,
        expr: Expr,
        mutable: bool,
    },
    /// `let (a, b, c, d) = ld4(buf, idx)` / `ld2`: vector shared load into
    /// contiguous VGPRs (aligned to the vector width).
    VLet {
        names: Vec<String>,
        buf: String,
        index: Expr,
        mutable: bool,
    },
    AssignVar {
        name: String,
        expr: Expr,
    },
    Store {
        buf: String,
        index: Expr,
        value: Expr,
    },
    If {
        cond: Expr,
        then_body: Vec<Stmt>,
        else_body: Option<Vec<Stmt>>,
    },
    For {
        var: String,
        start: Expr,
        end: Expr,
        body: Vec<Stmt>,
    },
    Shared {
        name: String,
        elem: Elem,
        count: u32,
    },
    Barrier,
    /// Python `pass`
    Nop,
}

#[derive(Clone, Debug)]
struct Attrs {
    workgroup: (u32, u32, u32),
    target: String,
}

#[derive(Clone, Debug)]
struct KernelDef {
    name: String,
    attrs: Attrs,
    params: Vec<Param>,
    body: Vec<Stmt>,
}

#[derive(Clone, Debug)]
struct Program {
    kernels: Vec<KernelDef>,
}

// ===========================================================================
// Parser
// ===========================================================================

struct Parser {
    t: Vec<Tok>,
    p: usize,
}

impl Parser {
    fn peek(&self) -> &Tok {
        &self.t[self.p]
    }
    fn peek2(&self) -> &Tok {
        if self.p + 1 < self.t.len() {
            &self.t[self.p + 1]
        } else {
            &Tok::Eof
        }
    }
    fn at_sym(&self, s: &str) -> bool {
        matches!(self.peek(), Tok::Sym(x) if x == s)
    }
    fn at_ident(&self, s: &str) -> bool {
        matches!(self.peek(), Tok::Ident(x) if x == s)
    }
    fn next(&mut self) -> Tok {
        let t = self.t[self.p].clone();
        if self.p + 1 < self.t.len() {
            self.p += 1;
        }
        t
    }
    fn skip_newlines(&mut self) {
        while matches!(self.peek(), Tok::Newline) {
            self.next();
        }
    }
    fn sym(&mut self, s: &str) -> Result<(), String> {
        if self.at_sym(s) {
            self.next();
            Ok(())
        } else {
            Err(format!("语法错误：期望 '{s}'，遇到 {:?}", self.peek()))
        }
    }
    fn ident(&mut self) -> Result<String, String> {
        match self.next() {
            Tok::Ident(s) => Ok(s),
            other => Err(format!("语法错误：期望标识符，遇到 {other:?}")),
        }
    }
    fn int(&mut self) -> Result<u32, String> {
        match self.next() {
            Tok::Int(v) => Ok(v),
            other => Err(format!("语法错误：期望整数，遇到 {other:?}")),
        }
    }

    /// Consume the end of a simple statement: optional ';' or a newline.
    fn end_stmt(&mut self) -> Result<(), String> {
        if self.at_sym(";") {
            self.next();
            return Ok(());
        }
        if matches!(self.peek(), Tok::Newline) {
            self.next();
            return Ok(());
        }
        if matches!(self.peek(), Tok::Dedent | Tok::Eof) || self.at_sym("}") {
            return Ok(());
        }
        Err(format!(
            "语法错误：语句后应为换行（或分号），遇到 {:?}",
            self.peek()
        ))
    }
    /// Consume optional terminator after a block statement.
    fn optional_end(&mut self) {
        if self.at_sym(";") {
            self.next();
        }
        while matches!(self.peek(), Tok::Newline) {
            self.next();
        }
    }

    fn parse_attributes(&mut self) -> Result<Attrs, String> {
        let mut workgroup = (256u32, 1u32, 1u32);
        let mut target = "gfx1031".to_string();
        loop {
            self.skip_newlines();
            if self.at_sym("#") && matches!(self.peek2(), Tok::Sym(s) if s == "[") {
                self.next();
                self.next();
                let an = self.ident()?;
                self.sym("(")?;
                match an.as_str() {
                    "workgroup" => {
                        let x = self.int()?;
                        self.sym(",")?;
                        let y = self.int()?;
                        self.sym(",")?;
                        let z = self.int()?;
                        if self.at_sym(",") {
                            self.next();
                        }
                        self.sym(")")?;
                        workgroup = (x, y, z);
                    }
                    "target" => {
                        target = match self.next() {
                            Tok::Str(s) => s,
                            Tok::Ident(s) => s,
                            other => {
                                return Err(format!("target 属性需要模型名，遇到 {other:?}"));
                            }
                        };
                        self.sym(")")?;
                    }
                    _ => return Err(format!("未知属性 #[{an}(...)]")),
                }
                self.sym("]")?;
                continue;
            }
            if self.at_sym("@") {
                self.next();
                let an = self.ident()?;
                match an.as_str() {
                    "workgroup" => {
                        let x = self.int()?;
                        self.sym(",")?;
                        let y = self.int()?;
                        self.sym(",")?;
                        let z = self.int()?;
                        workgroup = (x, y, z);
                    }
                    "target" => target = self.ident()?,
                    _ => return Err(format!("未知属性 @{an}")),
                }
                continue;
            }
            break;
        }
        Ok(Attrs { workgroup, target })
    }

    fn parse_program(&mut self) -> Result<Program, String> {
        let mut kernels = Vec::new();
        loop {
            self.skip_newlines();
            if matches!(self.peek(), Tok::Eof) {
                break;
            }
            let attrs = self.parse_attributes()?;
            self.skip_newlines();
            if self.at_ident("fn") || self.at_ident("kernel") {
                self.next();
            } else {
                return Err(format!(
                    "语法错误：期望 fn 声明（如 fn vector_add(...):），遇到 {:?}",
                    self.peek()
                ));
            }
            let name = self.ident()?;
            self.sym("(")?;
            let mut params = Vec::new();
            while !self.at_sym(")") {
                let pname = self.ident()?;
                self.sym(":")?;
                let ty = self.parse_type()?;
                params.push(Param { name: pname, ty });
                if self.at_sym(",") {
                    self.next();
                } else {
                    break;
                }
            }
            self.sym(")")?;
            if self.at_sym("->") {
                return Err("语法错误：kernel 不能声明返回值（-> 仅保留给未来的内联函数）".to_string());
            }
            let body = self.parse_block()?;
            self.optional_end();
            kernels.push(KernelDef {
                name,
                attrs,
                params,
                body,
            });
        }
        if kernels.is_empty() {
            return Err("程序里没有 fn 定义".to_string());
        }
        Ok(Program { kernels })
    }

    fn parse_type(&mut self) -> Result<Ty, String> {
        let n = self.ident()?;
        match n.as_str() {
            "u32" => Ok(Ty::U32),
            "f32" => Ok(Ty::F32),
            "bool" => Ok(Ty::Bool),
            "ptr" => {
                self.sym("<")?;
                let e = self.ident()?;
                self.sym(">")?;
                match e.as_str() {
                    "f32" => Ok(Ty::Ptr(Elem::F32)),
                    "u32" => Ok(Ty::Ptr(Elem::U32)),
                    _ => Err(format!("ptr 只支持 f32 / u32，遇到 {e}")),
                }
            }
            _ => Err(format!("未知类型 {n}")),
        }
    }

    fn parse_block(&mut self) -> Result<Vec<Stmt>, String> {
        if self.at_sym(":") {
            self.next();
            if matches!(self.peek(), Tok::Newline) {
                self.next();
                if !matches!(self.peek(), Tok::Indent) {
                    return Err(format!(
                        "语法错误：冒号后需要缩进代码块，遇到 {:?}",
                        self.peek()
                    ));
                }
            }
            if matches!(self.peek(), Tok::Indent) {
                self.next();
                let mut out = Vec::new();
                loop {
                    self.skip_newlines();
                    if matches!(self.peek(), Tok::Dedent) {
                        self.next();
                        break;
                    }
                    if matches!(self.peek(), Tok::Eof) {
                        return Err("语法错误：缩进代码块没有结束".to_string());
                    }
                    out.push(self.parse_stmt()?);
                }
                Ok(out)
            } else {
                // single-line suite:  if cond: stmt
                let st = self.parse_stmt()?;
                Ok(vec![st])
            }
        } else if self.at_sym("{") {
            self.next();
            let mut out = Vec::new();
            loop {
                self.skip_newlines();
                while matches!(self.peek(), Tok::Indent | Tok::Dedent) {
                    self.next();
                    self.skip_newlines();
                }
                if self.at_sym("}") {
                    self.next();
                    break;
                }
                if matches!(self.peek(), Tok::Eof) {
                    return Err("语法错误：代码块缺少 '}'".to_string());
                }
                out.push(self.parse_stmt()?);
            }
            Ok(out)
        } else {
            Err(format!(
                "语法错误：期望 ':' 或 '{{' 开始代码块，遇到 {:?}",
                self.peek()
            ))
        }
    }

    fn parse_if(&mut self) -> Result<Stmt, String> {
        self.next(); // if / elif
        self.parse_if_tail()
    }

    fn parse_if_tail(&mut self) -> Result<Stmt, String> {
        let cond = self.parse_expr()?;
        let then_body = self.parse_block()?;
        let mut else_body = None;
        self.skip_newlines();
        if self.at_ident("elif") {
            self.next();
            let nested = self.parse_if_tail()?;
            else_body = Some(vec![nested]);
        } else if self.at_ident("else") {
            self.next();
            self.skip_newlines();
            if self.at_ident("if") {
                self.next();
                let nested = self.parse_if_tail()?;
                else_body = Some(vec![nested]);
            } else {
                else_body = Some(self.parse_block()?);
            }
        }
        Ok(Stmt::If {
            cond,
            then_body,
            else_body,
        })
    }

    fn parse_for(&mut self) -> Result<Stmt, String> {
        self.next(); // for
        let var = self.ident()?;
        if !self.at_ident("in") {
            return Err("语法错误：for 缺少 in".to_string());
        }
        self.next();
        let (start, end) = if self.at_ident("range") {
            self.next();
            self.sym("(")?;
            let a = self.parse_expr()?;
            if self.at_sym(",") {
                self.next();
                if self.at_sym(")") {
                    self.next();
                    (Expr::Int(0), a)
                } else {
                    let b = self.parse_expr()?;
                    if self.at_sym(",") {
                        self.next();
                    }
                    self.sym(")")?;
                    (a, b)
                }
            } else {
                self.sym(")")?;
                (Expr::Int(0), a)
            }
        } else {
            let a = self.parse_expr()?;
            self.sym("..")?;
            let b = self.parse_expr()?;
            (a, b)
        };
        let body = self.parse_block()?;
        Ok(Stmt::For {
            var,
            start,
            end,
            body,
        })
    }

    fn parse_stmt(&mut self) -> Result<Stmt, String> {
        self.skip_newlines();
        if self.at_ident("let") {
            self.next();
            let mutable = if self.at_ident("mut") {
                self.next();
                true
            } else {
                false
            };
            if self.at_sym("(") {
                // Vector shared load: let (a, b, c, d) = ld4(buf, idx)
                self.next();
                let mut names = Vec::new();
                loop {
                    names.push(self.ident()?);
                    if self.at_sym(",") {
                        self.next();
                        continue;
                    }
                    break;
                }
                self.sym(")")?;
                self.sym("=")?;
                let call = self.parse_expr()?;
                self.end_stmt()?;
                let (fname, args) = match call {
                    Expr::Call(n, a) => (n, a),
                    _ => return Err("let (...) 右侧必须是 ld2/ld4 调用".to_string()),
                };
                let width = if fname == "ld4" {
                    4
                } else if fname == "ld2" {
                    2
                } else {
                    return Err(format!("不支持的向量载入 {fname}"));
                };
                if names.len() != width {
                    return Err(format!("{fname} 需要 {width} 个目标变量"));
                }
                if args.len() != 2 {
                    return Err(format!("{fname} 需要 2 个参数：shared 数组名与下标"));
                }
                let buf = match &args[0] {
                    Expr::Var(b) => b.clone(),
                    _ => return Err(format!("{fname} 的第一个参数必须是 shared 数组名")),
                };
                return Ok(Stmt::VLet {
                    names,
                    buf,
                    index: args[1].clone(),
                    mutable,
                });
            }
            let name = self.ident()?;
            let mut ty = None;
            if self.at_sym(":") {
                self.next();
                ty = Some(self.parse_type()?);
            }
            self.sym("=")?;
            let expr = self.parse_expr()?;
            self.end_stmt()?;
            return Ok(Stmt::Let {
                name,
                ty,
                expr,
                mutable,
            });
        }
        if self.at_ident("shared") {
            self.next();
            let name = self.ident()?;
            self.sym(":")?;
            let (ty, count) = if self.at_sym("[") {
                // Rust-style array type: [f32; 4096]
                self.next();
                let ty = self.parse_type()?;
                self.sym(";")?;
                let n = self.int()?;
                self.sym("]")?;
                (ty, n)
            } else {
                let ty = self.parse_type()?;
                self.sym("[")?;
                let n = self.int()?;
                self.sym("]")?;
                (ty, n)
            };
            let elem = match ty {
                Ty::F32 => Elem::F32,
                Ty::U32 => Elem::U32,
                _ => return Err("shared 数组元素只能是 f32 或 u32".to_string()),
            };
            self.end_stmt()?;
            return Ok(Stmt::Shared { name, elem, count });
        }
        if self.at_ident("if") {
            let s = self.parse_if()?;
            self.optional_end();
            return Ok(s);
        }
        if self.at_ident("for") {
            let s = self.parse_for()?;
            self.optional_end();
            return Ok(s);
        }
        if self.at_ident("pass") {
            self.next();
            self.end_stmt()?;
            return Ok(Stmt::Nop);
        }
        if self.at_ident("barrier") && matches!(self.peek2(), Tok::Sym(s) if s == "(") {
            self.next();
            self.next();
            self.sym(")")?;
            self.end_stmt()?;
            return Ok(Stmt::Barrier);
        }
        // Assignment: lvalue (=|+=|-=|*=|/=) expr
        let lhs = self.parse_expr()?;
        // (vector loads are parsed in the `let` branch as tuple bindings)
        let compound = if self.at_sym("=") {
            Some(None)
        } else if self.at_sym("+=") {
            Some(Some(BinOp::Add))
        } else if self.at_sym("-=") {
            Some(Some(BinOp::Sub))
        } else if self.at_sym("*=") {
            Some(Some(BinOp::Mul))
        } else if self.at_sym("/=") {
            Some(Some(BinOp::Div))
        } else {
            None
        };
        if let Some(op) = compound {
            self.next();
            let rhs = self.parse_expr()?;
            let value = match op {
                None => rhs,
                Some(o) => Expr::Bin(o, Box::new(lhs.clone()), Box::new(rhs)),
            };
            self.end_stmt()?;
            return match lhs {
                Expr::Var(name) => Ok(Stmt::AssignVar { name, expr: value }),
                Expr::Load(buf, index) => Ok(Stmt::Store {
                    buf,
                    index: *index,
                    value,
                }),
                _ => Err("赋值目标只能是变量或 buffer[index]".to_string()),
            };
        }
        if let Expr::Call(ref n, ref args) = lhs {
            if n == "barrier" && args.is_empty() {
                self.end_stmt()?;
                return Ok(Stmt::Barrier);
            }
        }
        Err(format!(
            "语法错误：不支持的表达式语句（遇到 {:?}）",
            self.peek()
        ))
    }

    fn parse_expr(&mut self) -> Result<Expr, String> {
        self.parse_or()
    }
    fn parse_or(&mut self) -> Result<Expr, String> {
        let mut l = self.parse_and()?;
        while self.at_sym("||") || self.at_ident("or") {
            self.next();
            let r = self.parse_and()?;
            l = Expr::Log(LogOp::Or, Box::new(l), Box::new(r));
        }
        Ok(l)
    }
    fn parse_and(&mut self) -> Result<Expr, String> {
        let mut l = self.parse_eq()?;
        while self.at_sym("&&") || self.at_ident("and") {
            self.next();
            let r = self.parse_eq()?;
            l = Expr::Log(LogOp::And, Box::new(l), Box::new(r));
        }
        Ok(l)
    }
    fn parse_eq(&mut self) -> Result<Expr, String> {
        let mut l = self.parse_rel()?;
        loop {
            let op = if self.at_sym("==") {
                Some(CmpOp::Eq)
            } else if self.at_sym("!=") {
                Some(CmpOp::Ne)
            } else {
                None
            };
            match op {
                Some(o) => {
                    self.next();
                    let r = self.parse_rel()?;
                    l = Expr::Cmp(o, Box::new(l), Box::new(r));
                }
                None => break,
            }
        }
        Ok(l)
    }
    fn parse_rel(&mut self) -> Result<Expr, String> {
        let mut l = self.parse_add()?;
        loop {
            let op = if self.at_sym("<") {
                Some(CmpOp::Lt)
            } else if self.at_sym("<=") {
                Some(CmpOp::Le)
            } else if self.at_sym(">") {
                Some(CmpOp::Gt)
            } else if self.at_sym(">=") {
                Some(CmpOp::Ge)
            } else {
                None
            };
            match op {
                Some(o) => {
                    self.next();
                    let r = self.parse_add()?;
                    l = Expr::Cmp(o, Box::new(l), Box::new(r));
                }
                None => break,
            }
        }
        Ok(l)
    }
    fn parse_add(&mut self) -> Result<Expr, String> {
        let mut l = self.parse_mul()?;
        loop {
            let op = if self.at_sym("+") {
                Some(BinOp::Add)
            } else if self.at_sym("-") {
                Some(BinOp::Sub)
            } else {
                None
            };
            match op {
                Some(o) => {
                    self.next();
                    let r = self.parse_mul()?;
                    l = Expr::Bin(o, Box::new(l), Box::new(r));
                }
                None => break,
            }
        }
        Ok(l)
    }
    fn parse_mul(&mut self) -> Result<Expr, String> {
        let mut l = self.parse_shift()?;
        loop {
            let op = if self.at_sym("*") {
                Some(BinOp::Mul)
            } else if self.at_sym("/") {
                Some(BinOp::Div)
            } else if self.at_sym("%") {
                Some(BinOp::Rem)
            } else if self.at_sym("&") {
                Some(BinOp::BitAnd)
            } else if self.at_sym("|") {
                Some(BinOp::BitOr)
            } else {
                None
            };
            match op {
                Some(o) => {
                    self.next();
                    let r = self.parse_shift()?;
                    l = Expr::Bin(o, Box::new(l), Box::new(r));
                }
                None => break,
            }
        }
        Ok(l)
    }
    fn parse_shift(&mut self) -> Result<Expr, String> {
        let mut l = self.parse_unary()?;
        loop {
            let op = if self.at_sym("<<") {
                Some(BinOp::Shl)
            } else if self.at_sym(">>") {
                Some(BinOp::Shr)
            } else {
                None
            };
            match op {
                Some(o) => {
                    self.next();
                    let r = self.parse_unary()?;
                    l = Expr::Bin(o, Box::new(l), Box::new(r));
                }
                None => break,
            }
        }
        Ok(l)
    }
    fn parse_unary(&mut self) -> Result<Expr, String> {
        if self.at_sym("-") {
            self.next();
            return Ok(Expr::Un(UnOp::Neg, Box::new(self.parse_unary()?)));
        }
        if self.at_sym("!") || self.at_ident("not") {
            self.next();
            return Ok(Expr::Un(UnOp::Not, Box::new(self.parse_unary()?)));
        }
        self.parse_postfix()
    }
    fn parse_postfix(&mut self) -> Result<Expr, String> {
        let mut e = self.parse_primary()?;
        loop {
            if self.at_sym("[") {
                self.next();
                let idx = self.parse_expr()?;
                self.sym("]")?;
                let name = match e {
                    Expr::Var(n) => n,
                    other => return Err(format!("只有缓冲区变量可以下标访问: {other:?}")),
                };
                e = Expr::Load(name, Box::new(idx));
            } else if self.at_ident("as") {
                self.next();
                let ty = self.parse_type()?;
                e = Expr::Cast(Box::new(e), ty);
            } else {
                break;
            }
        }
        Ok(e)
    }
    fn parse_primary(&mut self) -> Result<Expr, String> {
        match self.peek().clone() {
            Tok::Int(v) => {
                self.next();
                Ok(Expr::Int(v))
            }
            Tok::Float(v) => {
                self.next();
                Ok(Expr::Float(v))
            }
            Tok::Ident(s) => {
                self.next();
                if s == "True" {
                    return Ok(Expr::Bool(true));
                }
                if s == "False" {
                    return Ok(Expr::Bool(false));
                }
                if self.at_sym("(") {
                    self.next();
                    let mut args = Vec::new();
                    while !self.at_sym(")") {
                        args.push(self.parse_expr()?);
                        if self.at_sym(",") {
                            self.next();
                        } else {
                            break;
                        }
                    }
                    self.sym(")")?;
                    return Ok(Expr::Call(s, args));
                }
                if self.at_sym(".") && matches!(self.peek2(), Tok::Ident(_)) {
                    self.next();
                    let field = self.ident()?;
                    return Ok(Expr::Member(s, field));
                }
                Ok(Expr::Var(s))
            }
            Tok::Sym(s) if s == "(" => {
                self.next();
                let e = self.parse_expr()?;
                self.sym(")")?;
                Ok(e)
            }
            other => Err(format!("语法错误：表达式里遇到 {other:?}")),
        }
    }
}

fn lit_of(e: &Expr) -> Option<(bool, u32)> {
    match e {
        Expr::Int(v) => Some((false, *v)),
        Expr::Float(f) => Some((true, f.to_bits())),
        _ => None,
    }
}

fn parse_program(src: &str) -> Result<Program, String> {
    let toks = tokenize(src)?;
    let mut p = Parser { t: toks, p: 0 };
    let prog = p.parse_program()?;
    p.skip_newlines();
    if !matches!(p.peek(), Tok::Eof) {
        return Err(format!("语法错误：定义之后有多余内容 {:?}", p.peek()));
    }
    Ok(prog)
}

// ===========================================================================
// Codegen (AMDGPU ISA, gfx1031)
// ===========================================================================

const ZERO_V: u32 = 3; // v3 is permanently zero

#[derive(Clone, Debug)]
pub struct KernelInfo {
    pub name: String,
    pub workgroup: (u32, u32, u32),
    pub kernarg_size: u32,
    pub group_bytes: u32,
}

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
    /// Immutable `let` bindings proven loop-invariant (uniform scalar), keyed by
    /// scope; lets `for i in range(min(16, ncin - ci_base))` use them as bounds.
    uniform_scopes: Vec<HashMap<String, Expr>>,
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
            uniform_scopes: Vec::new(),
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
                    if width != 2 && width != 4 {
                        return Err("向量载入需要 2 或 4 个目标变量".to_string());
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
                            if imm * 4 > 2044 {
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
                            if width == 4 {
                                self.line(&format!(
                                    "global_load_dwordx4 v[{base_reg}:{}], v[{lo}:{hi}], off offset:{}",
                                    base_reg + 3, imm * 4
                                ));
                            } else {
                                self.line(&format!(
                                    "global_load_dwordx2 v[{base_reg}:{}], v[{lo}:{hi}], off offset:{}",
                                    base_reg + 1, imm * 4
                                ));
                            }
                            self.pending_vm.push(base_reg | (width << 16));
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
                    if byte_off > 65532 {
                        return Err(format!("{buf} 的共享内存偏移超出 LDS 立即数范围"));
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
                    self.free_v(idx.reg);
                    if width == 4 {
                        self.line(&format!(
                            "ds_read_b128 v[{base_reg}:{}], v{off} offset:{byte_off}",
                            base_reg + 3
                        ));
                    } else {
                        self.line(&format!(
                            "ds_read_b64 v[{base_reg}:{}], v{off} offset:{byte_off}",
                            base_reg + 1
                        ));
                    }
                    self.free_v(off);
                    self.lds_push(base_reg, width);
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

struct CompiledKernel {
    text: String,
    kernel_desc: String,
    yaml: String,
    info: KernelInfo,
}

fn compile_kernel(k: &KernelDef) -> Result<CompiledKernel, String> {
    let name = &k.name;
    if name.is_empty()
        || !name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_')
    {
        return Err(format!("非法 kernel 名称 {name}"));
    }
    if k.attrs.target != "gfx1031" && k.attrs.target != "amdgcn-amd-amdhsa--gfx1031" {
        return Err(format!(
            "GHiSDTMP 当前只支持 gfx1031（RX 6700 XT），遇到 {}",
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

    let mut cg = Cg::new(wg, pdesc.clone(), kernarg_size, shared, group_bytes);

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

// ===========================================================================
// Public compile API
// ===========================================================================

pub struct Compiled {
    pub assembly: String,
    pub hsaco: Vec<u8>,
    pub kernels: Vec<KernelInfo>,
}

fn kernel_infos_from_program(prog: &Program) -> Result<Vec<KernelInfo>, String> {
    let mut out = Vec::new();
    for k in &prog.kernels {
        let mut offset = 0u32;
        for p in &k.params {
            let size = match p.ty {
                Ty::Ptr(_) => 8u32,
                Ty::U32 | Ty::F32 => 4u32,
                _ => return Err("不支持的参数类型".into()),
            };
            let align = size.min(8);
            offset = (offset + align - 1) / align * align + size;
        }
        let kernarg_size = (offset + 7) / 8 * 8;
        let mut group_bytes = 0u32;
        for st in &k.body {
            if let Stmt::Shared { count, .. } = st {
                group_bytes += count * 4;
            }
        }
        out.push(KernelInfo {
            name: k.name.clone(),
            workgroup: k.attrs.workgroup,
            kernarg_size,
            group_bytes,
        });
    }
    Ok(out)
}

pub fn parse_kernel_infos(source: &str) -> Result<Vec<KernelInfo>, String> {
    let prog = parse_program(source)?;
    kernel_infos_from_program(&prog)
}

/// Compile GHiSDTMP source to an HSA code object. `build` is the directory that
/// holds the ROCm LLVM tools (llvm-mc.exe, ld.lld.exe).
pub fn compile_source(source: &str, tools: &Path, work_dir: &Path) -> Result<Compiled, String> {
    let prog = parse_program(source)?;
    let infos = kernel_infos_from_program(&prog)?;
    let mut texts = String::new();
    let mut descs = String::new();
    let mut yamls = String::new();
    for k in &prog.kernels {
        let ck = compile_kernel(k)?;
        texts.push_str(&ck.text);
        descs.push_str(&ck.kernel_desc);
        yamls.push_str(&ck.yaml);
    }
    let assembly = format!(
        "\t.amdgcn_target \"amdgcn-amd-amdhsa--gfx1031\"\n\t.amdhsa_code_object_version 6\n{}{}{}\n\t.section\t.AMDGPU.gpr_maximums,\"\",@progbits\n\t.set amdgpu.max_num_vgpr, 0\n\t.set amdgpu.max_num_agpr, 0\n\t.set amdgpu.max_num_sgpr, 0\n\t.set amdgpu.max_num_named_barrier, 0\n\t.text\n\t.amdgpu_metadata\n---\namdhsa.kernels:\n{}amdhsa.target:   amdgcn-amd-amdhsa--gfx1031\namdhsa.version:\n  - 1\n  - 2\n...\n\t.end_amdgpu_metadata\n",
        texts, descs, "", yamls
    );

    let mc = tools.join("llvm-mc.exe");
    let lld = tools.join("ld.lld.exe");
    if !mc.is_file() || !lld.is_file() {
        return Err(format!(
            "缺少 GHiSDTMP 后端工具（llvm-mc.exe / ld.lld.exe）：{}",
            tools.display()
        ));
    }
    std::fs::create_dir_all(work_dir).map_err(|e| format!("创建编译临时目录失败: {e}"))?;
    let stamp = format!(
        "{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    );
    let asm_path = work_dir.join(format!("k_{stamp}.s"));
    let obj_path = work_dir.join(format!("k_{stamp}.o"));
    let hsaco_path = work_dir.join(format!("k_{stamp}.hsaco"));
    std::fs::write(&asm_path, assembly.as_bytes()).map_err(|e| format!("写入汇编失败: {e}"))?;

    let out = Command::new(&mc)
        .arg("-triple=amdgcn-amd-amdhsa")
        .arg("-mcpu=gfx1031")
        .arg("-filetype=obj")
        .arg(&asm_path)
        .arg("-o")
        .arg(&obj_path)
        .output()
        .map_err(|e| format!("启动 llvm-mc 失败: {e}"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        let _ = std::fs::remove_file(&asm_path);
        return Err(format!("llvm-mc 汇编失败:\n{}", err.chars().take(2000).collect::<String>()));
    }
    let out = Command::new(&lld)
        .arg("-shared")
        .arg("-o")
        .arg(&hsaco_path)
        .arg(&obj_path)
        .output()
        .map_err(|e| format!("启动 ld.lld 失败: {e}"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        let _ = std::fs::remove_file(&asm_path);
        let _ = std::fs::remove_file(&obj_path);
        return Err(format!("ld.lld 链接失败:\n{}", err.chars().take(2000).collect::<String>()));
    }
    let hsaco = std::fs::read(&hsaco_path).map_err(|e| format!("读取 .hsaco 失败: {e}"))?;
    let _ = std::fs::remove_file(&asm_path);
    let _ = std::fs::remove_file(&obj_path);
    let _ = std::fs::remove_file(&hsaco_path);
    Ok(Compiled {
        assembly,
        hsaco,
        kernels: infos,
    })
}

pub fn fnv1a64(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in data {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Build with an on-disk cache keyed by source content, return hsaco path + kernels.
pub fn build_cached(
    source: &str,
    tools: &Path,
    work_dir: &Path,
    cache_dir: &Path,
) -> Result<(PathBuf, Vec<KernelInfo>), String> {
    let infos = parse_kernel_infos(source)?;
    let mut key = Vec::new();
    key.extend_from_slice(source.as_bytes());
    key.extend_from_slice(b"\nGHISDTMP_COMPILER_V20\n");
    let hash = fnv1a64(&key);
    let path = cache_dir.join(format!("{hash:016x}.hsaco"));
    if path.is_file() {
        if let Ok(meta) = std::fs::metadata(&path) {
            if meta.len() > 0 {
                return Ok((path, infos));
            }
        }
    }
    let compiled = compile_source(source, tools, work_dir)?;
    std::fs::create_dir_all(cache_dir).map_err(|e| format!("创建编译缓存目录失败: {e}"))?;
    let tmp = cache_dir.join(format!("{hash:016x}.tmp"));
    std::fs::write(&tmp, &compiled.hsaco).map_err(|e| format!("写入缓存失败: {e}"))?;
    std::fs::rename(&tmp, &path).map_err(|e| format!("提交缓存失败: {e}"))?;
    Ok((path, compiled.kernels))
}

// ===========================================================================
// HIP runtime (dynamic; direct machine-code module loading)
// ===========================================================================

#[cfg(windows)]
mod win {
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryExW(name: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const i8) -> *const c_void;
        fn FreeLibrary(module: *mut c_void) -> i32;
    }

    pub fn load_library(path: &Path) -> Result<*mut c_void, String> {
        let wide: Vec<u16> = path
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        // LOAD_WITH_ALTERED_SEARCH_PATH = 8: resolve sibling DLLs next to the HIP dll.
        let h = unsafe { LoadLibraryExW(wide.as_ptr(), std::ptr::null_mut(), 8) };
        if h.is_null() {
            return Err(format!("加载 HIP 运行库失败: {}", path.display()));
        }
        Ok(h)
    }
    pub fn proc(module: *mut c_void, name: &str) -> Result<*const c_void, String> {
        let c = std::ffi::CString::new(name).unwrap();
        let p = unsafe { GetProcAddress(module, c.as_ptr()) };
        if p.is_null() {
            return Err(format!("HIP 运行库缺少导出函数 {name}"));
        }
        Ok(p)
    }
    pub fn unload(module: *mut c_void) {
        unsafe {
            FreeLibrary(module);
        }
    }
}

type HipError = i32;
type HipHandle = *mut std::ffi::c_void;

const HIP_MEMCPY_H2D: i32 = 1;
const HIP_MEMCPY_D2H: i32 = 2;

struct Hip {
    lib: HipHandle,
    hip_init: unsafe extern "system" fn(u32) -> HipError,
    get_count: unsafe extern "system" fn(*mut i32) -> HipError,
    set_device: unsafe extern "system" fn(i32) -> HipError,
    malloc: unsafe extern "system" fn(*mut HipHandle, usize) -> HipError,
    free: unsafe extern "system" fn(HipHandle) -> HipError,
    memcpy_async: unsafe extern "system" fn(HipHandle, *const HipHandle, usize, i32, HipHandle) -> HipError,
    stream_create_prio: unsafe extern "system" fn(*mut HipHandle, u32, i32) -> HipError,
    stream_sync: unsafe extern "system" fn(HipHandle) -> HipError,
    stream_destroy: unsafe extern "system" fn(HipHandle) -> HipError,
    prio_range: unsafe extern "system" fn(*mut i32, *mut i32) -> HipError,
    mod_load: unsafe extern "system" fn(*mut HipHandle, *const HipHandle) -> HipError,
    mod_unload: unsafe extern "system" fn(HipHandle) -> HipError,
    mod_get_fn: unsafe extern "system" fn(*mut HipHandle, HipHandle, *const i8) -> HipError,
    launch: unsafe extern "system" fn(
        HipHandle,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        HipHandle,
        *mut HipHandle,
        *mut HipHandle,
    ) -> HipError,
    sync: unsafe extern "system" fn() -> HipError,
    err_str: unsafe extern "system" fn(HipError) -> *const i8,
    stream_begin_capture: unsafe extern "system" fn(HipHandle, i32) -> HipError,
    stream_end_capture: unsafe extern "system" fn(HipHandle, *mut HipHandle) -> HipError,
    graph_instantiate: unsafe extern "system" fn(*mut HipHandle, HipHandle, u64) -> HipError,
    graph_launch: unsafe extern "system" fn(HipHandle, HipHandle) -> HipError,
    graph_destroy: unsafe extern "system" fn(HipHandle) -> HipError,
    graph_exec_destroy: unsafe extern "system" fn(HipHandle) -> HipError,
}

// Raw GPU handles are process-global; the runtime serialises launches through one stream.
unsafe impl Send for Hip {}
unsafe impl Sync for Hip {}

unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

pub struct Gpu {
    hip: Hip,
    stream: HipHandle,
    priority: i32,
    /// Freed buffers kept for reuse (exact-size buckets), avoids hipMalloc per op.
    pool: std::sync::Mutex<Vec<(usize, HipHandle)>>,
}

fn hip_err(hip: &Hip, rc: HipError, what: &str) -> String {
    if rc == 0 {
        return String::new();
    }
    let msg = unsafe {
        let p = (hip.err_str)(rc);
        if p.is_null() {
            String::new()
        } else {
            std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    };
    format!("HIP 错误（{what}，代码 {rc}）: {msg}")
}

impl Gpu {
    fn load(root: &Path) -> Result<Gpu, String> {
        let candidates = [
            root.join("native").join("hip").join("amdhip64_7.dll"),
            root.join("native").join("amdhip64_7.dll"),
            root.join("native").join("hip").join("amdhip64.dll"),
        ];
        let path = candidates
            .iter()
            .find(|p| p.is_file())
            .ok_or_else(|| {
                format!(
                    "未找到 HIP 运行库 amdhip64_7.dll（应放在 {}）",
                    candidates[0].display()
                )
            })?;
        let lib = win::load_library(path)?;
        macro_rules! p {
            ($name:expr, $ty:ty) => {{
                let raw = win::proc(lib, $name)?;
                unsafe { std::mem::transmute::<*const std::ffi::c_void, $ty>(raw) }
            }};
        }
        let hip = Hip {
            lib,
            hip_init: p!("hipInit", unsafe extern "system" fn(u32) -> HipError),
            get_count: p!("hipGetDeviceCount", unsafe extern "system" fn(*mut i32) -> HipError),
            set_device: p!("hipSetDevice", unsafe extern "system" fn(i32) -> HipError),
            malloc: p!("hipMalloc", unsafe extern "system" fn(*mut HipHandle, usize) -> HipError),
            free: p!("hipFree", unsafe extern "system" fn(HipHandle) -> HipError),
            memcpy_async: p!("hipMemcpyAsync", unsafe extern "system" fn(HipHandle, *const HipHandle, usize, i32, HipHandle) -> HipError),
            stream_create_prio: p!("hipStreamCreateWithPriority", unsafe extern "system" fn(*mut HipHandle, u32, i32) -> HipError),
            stream_sync: p!("hipStreamSynchronize", unsafe extern "system" fn(HipHandle) -> HipError),
            stream_destroy: p!("hipStreamDestroy", unsafe extern "system" fn(HipHandle) -> HipError),
            prio_range: p!("hipDeviceGetStreamPriorityRange", unsafe extern "system" fn(*mut i32, *mut i32) -> HipError),
            mod_load: p!("hipModuleLoadData", unsafe extern "system" fn(*mut HipHandle, *const HipHandle) -> HipError),
            mod_unload: p!("hipModuleUnload", unsafe extern "system" fn(HipHandle) -> HipError),
            mod_get_fn: p!("hipModuleGetFunction", unsafe extern "system" fn(*mut HipHandle, HipHandle, *const i8) -> HipError),
            launch: p!("hipModuleLaunchKernel", unsafe extern "system" fn(HipHandle, u32, u32, u32, u32, u32, u32, u32, HipHandle, *mut HipHandle, *mut HipHandle) -> HipError),
            sync: p!("hipDeviceSynchronize", unsafe extern "system" fn() -> HipError),
            err_str: p!("hipGetErrorString", unsafe extern "system" fn(HipError) -> *const i8),
            stream_begin_capture: p!("hipStreamBeginCapture", unsafe extern "system" fn(HipHandle, i32) -> HipError),
            stream_end_capture: p!("hipStreamEndCapture", unsafe extern "system" fn(HipHandle, *mut HipHandle) -> HipError),
            graph_instantiate: p!("hipGraphInstantiateWithFlags", unsafe extern "system" fn(*mut HipHandle, HipHandle, u64) -> HipError),
            graph_launch: p!("hipGraphLaunch", unsafe extern "system" fn(HipHandle, HipHandle) -> HipError),
            graph_destroy: p!("hipGraphDestroy", unsafe extern "system" fn(HipHandle) -> HipError),
            graph_exec_destroy: p!("hipGraphExecDestroy", unsafe extern "system" fn(HipHandle) -> HipError),
        };
        let rc = unsafe { (hip.hip_init)(0) };
        if rc != 0 {
            return Err(hip_err(&hip, rc, "hipInit"));
        }
        let mut n = 0i32;
        let rc = unsafe { (hip.get_count)(&mut n) };
        if rc != 0 || n <= 0 {
            return Err(hip_err(&hip, rc, "hipGetDeviceCount"));
        }
        let rc = unsafe { (hip.set_device)(0) };
        if rc != 0 {
            return Err(hip_err(&hip, rc, "hipSetDevice"));
        }
        let mut least = 0i32;
        let mut greatest = 0i32;
        let rc = unsafe { (hip.prio_range)(&mut least, &mut greatest) };
        if rc != 0 {
            return Err(hip_err(&hip, rc, "hipDeviceGetStreamPriorityRange"));
        }
        let mut stream: HipHandle = std::ptr::null_mut();
        let rc = unsafe { (hip.stream_create_prio)(&mut stream, 0, greatest) };
        if rc != 0 {
            return Err(hip_err(&hip, rc, "hipStreamCreateWithPriority"));
        }
        Ok(Gpu {
            hip,
            stream,
            priority: greatest,
            pool: std::sync::Mutex::new(Vec::new()),
        })
    }

    pub fn device_name(&self) -> String {
        // HIP runtime exposes the marketing name via hipGetDeviceProperties, but the
        // stream priority is what matters here; report the API identity instead.
        format!(
            "AMD HIP (gfx1031, 最高优先级流 priority={})",
            self.priority
        )
    }

    pub fn alloc(self_arc: &'static Gpu, bytes: usize) -> Result<GpuBuffer, String> {
        let want = bytes.max(16);
        {
            let mut pool = self_arc.pool.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(pos) = pool.iter().position(|(sz, _)| *sz == want) {
                let (cap, ptr) = pool.swap_remove(pos);
                return Ok(GpuBuffer {
                    gpu: self_arc,
                    ptr,
                    bytes,
                    cap,
                });
            }
        }
        let mut ptr: HipHandle = std::ptr::null_mut();
        let rc = unsafe { (self_arc.hip.malloc)(&mut ptr, want) };
        if rc != 0 {
            return Err(hip_err(&self_arc.hip, rc, "hipMalloc"));
        }
        Ok(GpuBuffer {
            gpu: self_arc,
            ptr,
            bytes,
            cap: want,
        })
    }

    pub fn sync(&self) -> Result<(), String> {
        let rc = unsafe { (self.hip.stream_sync)(self.stream) };
        if rc != 0 {
            return Err(hip_err(&self.hip, rc, "hipStreamSynchronize"));
        }
        Ok(())
    }

    pub fn load_program(&'static self, image: &[u8], infos: Vec<KernelInfo>) -> Result<GpuProgram, String> {
        let mut module: HipHandle = std::ptr::null_mut();
        // hipModuleLoadData takes an opaque image buffer; keep a copy alive with the module.
        let image_copy = image.to_vec();
        let rc = unsafe {
            (self.hip.mod_load)(
                &mut module,
                image_copy.as_ptr() as *const HipHandle,
            )
        };
        if rc != 0 {
            return Err(hip_err(&self.hip, rc, "hipModuleLoadData"));
        }
        let mut map = HashMap::new();
        for info in infos {
            let cname = std::ffi::CString::new(info.name.as_str()).map_err(|_| "kernel 名包含 NUL".to_string())?;
            let mut func: HipHandle = std::ptr::null_mut();
            let rc = unsafe { (self.hip.mod_get_fn)(&mut func, module, cname.as_ptr()) };
            if rc != 0 {
                return Err(hip_err(&self.hip, rc, &format!("hipModuleGetFunction {}", info.name)));
            }
            map.insert(info.name.clone(), Kernel { func, info });
        }
        Ok(GpuProgram {
            gpu: self,
            module,
            _image: image_copy,
            kernels: map,
        })
    }

    pub fn launch(&self, kernel: &Kernel, grid: (u32, u32, u32), args: &[Arg]) -> Result<(), String> {
        if grid.0 == 0 || grid.1 == 0 || grid.2 == 0 {
            return Ok(()); // nothing to do
        }
        enum Store<'a> {
            Buf(*mut std::ffi::c_void),
            U32(u32),
            F32(f32),
            _Phantom(std::marker::PhantomData<&'a ()>),
        }
        let mut stores: Vec<Store> = Vec::with_capacity(args.len());
        for a in args {
            match a {
                Arg::Buffer(b) => stores.push(Store::Buf(b.ptr)),
                Arg::U32(v) => stores.push(Store::U32(*v)),
                Arg::F32(v) => stores.push(Store::F32(*v)),
            }
        }
        let mut params: Vec<*mut std::ffi::c_void> = Vec::with_capacity(stores.len());
        for s in stores.iter_mut() {
            let p = match s {
                Store::Buf(v) => v as *mut *mut std::ffi::c_void as *mut std::ffi::c_void,
                Store::U32(v) => v as *mut u32 as *mut std::ffi::c_void,
                Store::F32(v) => v as *mut f32 as *mut std::ffi::c_void,
                Store::_Phantom(_) => unreachable!(),
            };
            params.push(p);
        }
        let (bx, by, bz) = kernel.info.workgroup;
        let rc = unsafe {
            (self.hip.launch)(
                kernel.func,
                grid.0,
                grid.1,
                grid.2,
                bx,
                by,
                bz,
                0,
                self.stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(hip_err(&self.hip, rc, &format!("hipModuleLaunchKernel {}", kernel.info.name)));
        }
        Ok(())
    }

    pub fn begin_capture(&self) -> Result<(), String> {
        let rc = unsafe { (self.hip.stream_begin_capture)(self.stream, 0) };
        if rc != 0 {
            return Err(hip_err(&self.hip, rc, "hipStreamBeginCapture"));
        }
        Ok(())
    }
    pub fn end_capture(&self) -> Result<GraphExec, String> {
        let mut graph: HipHandle = std::ptr::null_mut();
        let rc = unsafe { (self.hip.stream_end_capture)(self.stream, &mut graph) };
        if rc != 0 {
            return Err(hip_err(&self.hip, rc, "hipStreamEndCapture"));
        }
        let mut exec: HipHandle = std::ptr::null_mut();
        let rc = unsafe { (self.hip.graph_instantiate)(&mut exec, graph, 0) };
        unsafe {
            (self.hip.graph_destroy)(graph);
        }
        if rc != 0 {
            return Err(hip_err(&self.hip, rc, "hipGraphInstantiateWithFlags"));
        }
        Ok(GraphExec { exec, destroy: self.hip.graph_exec_destroy })
    }
    pub fn graph_launch(&self, g: &GraphExec) -> Result<(), String> {
        let rc = unsafe { (self.hip.graph_launch)(g.exec, self.stream) };
        if rc != 0 {
            return Err(hip_err(&self.hip, rc, "hipGraphLaunch"));
        }
        Ok(())
    }
}

pub struct GraphExec {
    exec: HipHandle,
    destroy: unsafe extern "system" fn(HipHandle) -> HipError,
}
impl Drop for GraphExec {
    fn drop(&mut self) {
        unsafe {
            (self.destroy)(self.exec);
        }
    }
}
unsafe impl Send for GraphExec {}
unsafe impl Sync for GraphExec {}

pub struct GpuBuffer {
    gpu: &'static Gpu,
    ptr: HipHandle,
    bytes: usize,
    cap: usize,
}

impl GpuBuffer {
    pub fn bytes(&self) -> usize {
        self.bytes
    }
    pub fn upload(&self, data: &[u8]) -> Result<(), String> {
        let n = data.len().min(self.bytes);
        let rc = unsafe {
            (self.gpu.hip.memcpy_async)(
                self.ptr,
                data.as_ptr() as *const HipHandle,
                n,
                HIP_MEMCPY_H2D,
                self.gpu.stream,
            )
        };
        if rc != 0 {
            return Err(hip_err(&self.gpu.hip, rc, "hipMemcpyAsync(H2D)"));
        }
        self.gpu.sync()
    }
    /// Asynchronous upload (stream-ordered, no sync).
    pub fn upload_async(&self, data: &[u8]) -> Result<(), String> {
        let n = data.len().min(self.bytes);
        let rc = unsafe {
            (self.gpu.hip.memcpy_async)(
                self.ptr,
                data.as_ptr() as *const HipHandle,
                n,
                HIP_MEMCPY_H2D,
                self.gpu.stream,
            )
        };
        if rc != 0 {
            return Err(hip_err(&self.gpu.hip, rc, "hipMemcpyAsync(H2D)"));
        }
        Ok(())
    }
    /// Upload `data` into the device buffer starting at `byte_offset` (must be 4-byte aligned).
    pub fn upload_at(&self, byte_offset: usize, data: &[u8]) -> Result<(), String> {
        if byte_offset + data.len() > self.bytes {
            return Err(format!(
                "upload_at 越界：偏移 {} + {} > 容量 {}",
                byte_offset,
                data.len(),
                self.bytes
            ));
        }
        let rc = unsafe {
            let dst = (self.ptr as *mut u8).add(byte_offset) as HipHandle;
            (self.gpu.hip.memcpy_async)(
                dst,
                data.as_ptr() as *const HipHandle,
                data.len(),
                HIP_MEMCPY_H2D,
                self.gpu.stream,
            )
        };
        if rc != 0 {
            return Err(hip_err(&self.gpu.hip, rc, "hipMemcpyAsync(H2D,at)"));
        }
        self.gpu.sync()
    }
    pub fn upload_f32(&self, data: &[f32]) -> Result<(), String> {
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4)
        };
        self.upload(bytes)
    }
    pub fn download(&self, out: &mut [u8]) -> Result<(), String> {
        let n = out.len().min(self.bytes);
        let rc = unsafe {
            (self.gpu.hip.memcpy_async)(
                out.as_mut_ptr() as HipHandle,
                self.ptr as *const HipHandle,
                n,
                HIP_MEMCPY_D2H,
                self.gpu.stream,
            )
        };
        if rc != 0 {
            return Err(hip_err(&self.gpu.hip, rc, "hipMemcpyAsync(D2H)"));
        }
        self.gpu.sync()
    }
    /// Download `out.len()` bytes from the device buffer starting at `byte_offset`.
    pub fn download_at(&self, byte_offset: usize, out: &mut [u8]) -> Result<(), String> {
        if byte_offset + out.len() > self.bytes {
            return Err(format!(
                "download_at 越界：偏移 {} + {} > 容量 {}",
                byte_offset,
                out.len(),
                self.bytes
            ));
        }
        let rc = unsafe {
            (self.gpu.hip.memcpy_async)(
                out.as_mut_ptr() as HipHandle,
                (self.ptr as *mut u8).add(byte_offset) as *const HipHandle,
                out.len(),
                HIP_MEMCPY_D2H,
                self.gpu.stream,
            )
        };
        if rc != 0 {
            return Err(hip_err(&self.gpu.hip, rc, "hipMemcpyAsync(D2H,at)"));
        }
        self.gpu.sync()
    }
    pub fn download_f32(&self, out: &mut [f32]) -> Result<(), String> {
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, out.len() * 4)
        };
        self.download(bytes)
    }
}

impl Drop for GpuBuffer {
    fn drop(&mut self) {
        let mut pool = self
            .gpu
            .pool
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let total: usize = pool.iter().map(|(s, _)| *s).sum();
        // Keep the cache bounded (default 4 GiB) so huge tasks release memory.
        let limit: usize = std::env::var("GHISDTMP_POOL_BYTES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4usize * 1024 * 1024 * 1024);
        if total + self.cap <= limit {
            pool.push((self.cap, self.ptr));
        } else {
            unsafe {
                let _ = (self.gpu.hip.free)(self.ptr);
            }
        }
    }
}

pub struct GpuProgram {
    gpu: &'static Gpu,
    module: HipHandle,
    _image: Vec<u8>,
    kernels: HashMap<String, Kernel>,
}

impl GpuProgram {
    pub fn kernel(&self, name: &str) -> Result<&Kernel, String> {
        self.kernels
            .get(name)
            .ok_or_else(|| format!("程序里没有名为 {name} 的 kernel"))
    }
    pub fn kernel_names(&self) -> Vec<String> {
        let mut v: Vec<String> = self.kernels.keys().cloned().collect();
        v.sort();
        v
    }
}

impl Drop for GpuProgram {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.gpu.hip.mod_unload)(self.module);
        }
    }
}

pub struct Kernel {
    func: HipHandle,
    info: KernelInfo,
}

impl Kernel {
    pub fn name(&self) -> &str {
        &self.info.name
    }
    pub fn workgroup(&self) -> (u32, u32, u32) {
        self.info.workgroup
    }
    pub fn info(&self) -> &KernelInfo {
        &self.info
    }
    pub fn kernarg_size(&self) -> u32 {
        self.info.kernarg_size
    }
}

pub enum Arg<'a> {
    Buffer(&'a GpuBuffer),
    U32(u32),
    F32(f32),
}

// ---- process-global runtime ----

static GPU: std::sync::OnceLock<Result<&'static Gpu, String>> = std::sync::OnceLock::new();

/// Get the process-wide GHiSDTMP runtime (initialised from `root/native/hip`).
pub fn gpu(root: &Path) -> Result<&'static Gpu, String> {
    match GPU.get_or_init(|| {
        let g = Gpu::load(root)?;
        Ok(Box::leak(Box::new(g)) as &'static Gpu)
    }) {
        Ok(g) => Ok(*g),
        Err(e) => Err(e.clone()),
    }
}

/// Find project root: nearest ancestor of the running exe with `Cargo.toml` or `.Ghisprog` tool dir.
pub fn find_root() -> PathBuf {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|x| x.to_path_buf()))
        .unwrap_or_else(|| PathBuf::from("."));
    let mut cur = Some(exe_dir.as_path());
    while let Some(d) = cur {
        if d.join("Cargo.toml").is_file() || d.join("kernels").is_dir() {
            return d.to_path_buf();
        }
        cur = d.parent();
    }
    exe_dir
}

/// Locate the GHiSDTMP LLVM backend tools: `<root>/tools/ghis/` (bundled).
pub fn find_tools(root: &Path) -> Option<PathBuf> {
    let c = root.join("tools").join("ghis");
    if c.join("llvm-mc.exe").is_file() && c.join("ld.lld.exe").is_file() {
        return Some(c);
    }
    None
}
