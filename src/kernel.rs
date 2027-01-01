//! L0 — kernel metadata contract between the compiler and the runtime.
//!
//! `compile::codegen` produces one `KernelInfo` per kernel; `runtime` consumes it
//! to bind the module function and to size the kernarg buffer / workgroup.
//! Keeping this type in its own leaf module lets the runtime compile without
//! depending on the compiler layer.

/// Static metadata of one compiled kernel.
#[derive(Clone, Debug)]
pub struct KernelInfo {
    pub name: String,
    pub workgroup: (u32, u32, u32),
    pub kernarg_size: u32,
    pub group_bytes: u32,
}
