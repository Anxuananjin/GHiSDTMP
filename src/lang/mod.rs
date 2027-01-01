//! L1 — the GHiSDTMP language front end.
//!
//! `lexer` (text → tokens) → `parser` (tokens → AST). Pure: no I/O, no GPU.
//! Only this layer knows the surface syntax; the compiler layer consumes the AST.

pub mod ast;
pub mod lexer;
pub mod parser;

pub use ast::*;
pub use parser::parse_program;
