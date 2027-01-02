//! L3 — HIP runtime core: dynamic `amdhip64` loading, device, streams, kernel launch, Graph.

use std::collections::HashMap;
use std::path::Path;

use crate::kernel::KernelInfo;
use super::buffer::GpuBuffer;
use super::program::{Arg, GpuProgram, Kernel};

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

pub(crate) type HipError = i32;
pub(crate) type HipHandle = *mut std::ffi::c_void;

pub(crate) const HIP_MEMCPY_H2D: i32 = 1;
pub(crate) const HIP_MEMCPY_D2H: i32 = 2;

pub(crate) struct Hip {
    pub(crate) lib: HipHandle,
    pub(crate) hip_init: unsafe extern "system" fn(u32) -> HipError,
    pub(crate) get_count: unsafe extern "system" fn(*mut i32) -> HipError,
    pub(crate) set_device: unsafe extern "system" fn(i32) -> HipError,
    pub(crate) malloc: unsafe extern "system" fn(*mut HipHandle, usize) -> HipError,
    pub(crate) free: unsafe extern "system" fn(HipHandle) -> HipError,
    pub(crate) memcpy_async: unsafe extern "system" fn(HipHandle, *const HipHandle, usize, i32, HipHandle) -> HipError,
    pub(crate) stream_create_prio: unsafe extern "system" fn(*mut HipHandle, u32, i32) -> HipError,
    pub(crate) stream_sync: unsafe extern "system" fn(HipHandle) -> HipError,
    pub(crate) stream_destroy: unsafe extern "system" fn(HipHandle) -> HipError,
    pub(crate) prio_range: unsafe extern "system" fn(*mut i32, *mut i32) -> HipError,
    pub(crate) mod_load: unsafe extern "system" fn(*mut HipHandle, *const HipHandle) -> HipError,
    pub(crate) mod_unload: unsafe extern "system" fn(HipHandle) -> HipError,
    pub(crate) mod_get_fn: unsafe extern "system" fn(*mut HipHandle, HipHandle, *const i8) -> HipError,
    pub(crate) launch: unsafe extern "system" fn(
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
    pub(crate) sync: unsafe extern "system" fn() -> HipError,
    pub(crate) err_str: unsafe extern "system" fn(HipError) -> *const i8,
    pub(crate) get_props: unsafe extern "system" fn(*mut std::ffi::c_void, i32) -> HipError,
    pub(crate) stream_begin_capture: unsafe extern "system" fn(HipHandle, i32) -> HipError,
    pub(crate) stream_end_capture: unsafe extern "system" fn(HipHandle, *mut HipHandle) -> HipError,
    pub(crate) graph_instantiate: unsafe extern "system" fn(*mut HipHandle, HipHandle, u64) -> HipError,
    pub(crate) graph_launch: unsafe extern "system" fn(HipHandle, HipHandle) -> HipError,
    pub(crate) graph_destroy: unsafe extern "system" fn(HipHandle) -> HipError,
    pub(crate) graph_exec_destroy: unsafe extern "system" fn(HipHandle) -> HipError,
}

// Raw GPU handles are process-global; the runtime serialises launches through one stream.
unsafe impl Send for Hip {}
unsafe impl Sync for Hip {}

unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

pub struct Gpu {
    pub(crate) hip: Hip,
    pub(crate) stream: HipHandle,
    pub(crate) priority: i32,
    /// Freed buffers kept for reuse (exact-size buckets), avoids hipMalloc per op.
    pub(crate) pool: std::sync::Mutex<Vec<(usize, HipHandle)>>,
}

pub(crate) fn hip_err(hip: &Hip, rc: HipError, what: &str) -> String {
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
    pub(crate) fn load(root: &Path) -> Result<Gpu, String> {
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
            get_props: p!("hipGetDevicePropertiesR0600", unsafe extern "system" fn(*mut std::ffi::c_void, i32) -> HipError),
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
        format!(
            "AMD HIP ({}, 最高优先级流 priority={})",
            self.device_arch(),
            self.priority
        )
    }

    /// Target GPU architecture of device 0, e.g. "gfx1031", "gfx1100".
    ///
    /// Reads `hipGetDevicePropertiesR0600` into an opaque buffer and scans it for
    /// the `gcnArchName` string ("gfx1xxx[:feature]"), which avoids hard-coding
    /// the (version-dependent) hipDeviceProp_t layout.
    pub fn device_arch(&self) -> String {
        let mut buf = vec![0u8; 8192];
        let rc = unsafe {
            (self.hip.get_props)(buf.as_mut_ptr() as *mut std::ffi::c_void, 0)
        };
        if rc != 0 {
            return "unknown".to_string();
        }
        for i in 0..buf.len().saturating_sub(3) {
            if &buf[i..i + 3] == b"gfx" {
                let end = buf[i..].iter().position(|&c| c == 0).unwrap_or(0) + i;
                let s = String::from_utf8_lossy(&buf[i..end]);
                let s = s.split(':').next().unwrap_or("").to_string();
                if s.len() >= 6 && s[3..].chars().all(|c| c.is_ascii_digit() || c.is_ascii_hexdigit()) {
                    return s;
                }
            }
        }
        "unknown".to_string()
    }

    /// True only for gfx1100 (RDNA3, WMMA). gfx1101/1102/1103/1150 etc. are NOT
    /// included: the WMMA kernels are enabled per measured architecture.
    pub fn is_gfx1100(&self) -> bool {
        self.device_arch() == "gfx1100"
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
