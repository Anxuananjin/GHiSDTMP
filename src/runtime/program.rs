//! L3 — loaded kernel modules: `GpuProgram`, `Kernel`, launch arguments (`Arg`).

use std::collections::HashMap;

use crate::kernel::KernelInfo;
use super::buffer::GpuBuffer;
use super::hip::{Gpu, HipHandle};

pub struct GpuProgram {
    pub(crate) gpu: &'static Gpu,
    pub(crate) module: HipHandle,
    pub(crate) _image: Vec<u8>,
    pub(crate) kernels: HashMap<String, Kernel>,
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
    pub(crate) func: HipHandle,
    pub(crate) info: KernelInfo,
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
