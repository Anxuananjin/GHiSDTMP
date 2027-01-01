//! L1 — GHiSDTMP abstract syntax tree: types, expressions, statements, kernels.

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
    pub fn name(&self) -> &'static str {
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
pub enum BinOp {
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
pub enum CmpOp {
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LogOp {
    And,
    Or,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum UnOp {
    Neg,
    Not,
}

#[derive(Clone, Debug)]
pub enum Expr {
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
pub struct Param {
    pub name: String,
    pub ty: Ty,
}

#[derive(Clone, Debug)]
pub enum Stmt {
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
pub struct Attrs {
    pub workgroup: (u32, u32, u32),
    pub target: String,
}

#[derive(Clone, Debug)]
pub struct KernelDef {
    pub name: String,
    pub attrs: Attrs,
    pub params: Vec<Param>,
    pub body: Vec<Stmt>,
}

#[derive(Clone, Debug)]
pub struct Program {
    pub kernels: Vec<KernelDef>,
}
