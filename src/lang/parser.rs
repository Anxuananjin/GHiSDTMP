//! L1 — GHiSDTMP parser: tokens → AST (Rust-style types, Python-style layout).

use super::ast::*;
use super::lexer::{tokenize, Tok};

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
                } else if fname == "ld8" {
                    8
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
        // gfx1100 WMMA statements: wmma_init(8 names) / wmma(8 acc, 8 a, 8 b)
        if self.at_ident("wmma_init") && matches!(self.peek2(), Tok::Sym(s) if s == "(") {
            self.next();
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
            self.end_stmt()?;
            if names.len() != 8 {
                return Err(format!("wmma_init 需要 8 个累加器变量名，得到 {}", names.len()));
            }
            return Ok(Stmt::WmmaInit { names });
        }
        if self.at_ident("wmma") && matches!(self.peek2(), Tok::Sym(s) if s == "(") {
            self.next();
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
            self.end_stmt()?;
            if names.len() != 24 {
                return Err(format!(
                    "wmma 需要 24 个变量名（acc x8, a x8, b x8），得到 {}",
                    names.len()
                ));
            }
            return Ok(Stmt::Wmma {
                acc: names[0..8].to_vec(),
                a: names[8..16].to_vec(),
                b: names[16..24].to_vec(),
            });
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
            if n == "st4" {
                if args.len() != 6 {
                    return Err(format!(
                        "st4 需要 6 个参数：st4(shared数组, 下标, v0, v1, v2, v3)，得到 {}",
                        args.len()
                    ));
                }
                if let Expr::Var(ref b) = args[0] {
                    self.end_stmt()?;
                    return Ok(Stmt::St4 {
                        buf: b.clone(),
                        index: args[1].clone(),
                        vals: args[2..].to_vec(),
                    });
                }
                return Err("st4 的第一个参数必须是 shared 数组名".to_string());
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

pub(crate) fn lit_of(e: &Expr) -> Option<(bool, u32)> {
    match e {
        Expr::Int(v) => Some((false, *v)),
        Expr::Float(f) => Some((true, f.to_bits())),
        _ => None,
    }
}

pub fn parse_program(src: &str) -> Result<Program, String> {
    let toks = tokenize(src)?;
    let mut p = Parser { t: toks, p: 0 };
    let prog = p.parse_program()?;
    p.skip_newlines();
    if !matches!(p.peek(), Tok::Eof) {
        return Err(format!("语法错误：定义之后有多余内容 {:?}", p.peek()));
    }
    Ok(prog)
}
