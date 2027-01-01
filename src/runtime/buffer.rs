//! L3 — device memory: `GpuBuffer` with a size-bucketed free-list pool.

use super::hip::{hip_err, Gpu, HipHandle, HIP_MEMCPY_D2H, HIP_MEMCPY_H2D};

pub struct GpuBuffer {
    pub(crate) gpu: &'static Gpu,
    pub(crate) ptr: HipHandle,
    pub(crate) bytes: usize,
    pub(crate) cap: usize,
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
