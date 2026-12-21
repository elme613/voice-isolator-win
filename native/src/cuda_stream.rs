//! Minimal dynamic loader for cudart64_13.dll to create a high-priority CUDA stream
//! so audio denoising kernels are scheduled ahead of heavy game rendering.

use anyhow::{bail, Result};
use libloading::Library;
use std::ffi::c_void;
use std::path::{Path, PathBuf};

type CudaDeviceGetStreamPriorityRange = unsafe extern "C" fn(*mut i32, *mut i32) -> i32;
type CudaStreamCreateWithPriority = unsafe extern "C" fn(*mut *mut c_void, u32, i32) -> i32;
type CudaStreamDestroy = unsafe extern "C" fn(*mut c_void) -> i32;
type CudaStreamSynchronize = unsafe extern "C" fn(*mut c_void) -> i32;
type CudaMemcpyAsync = unsafe extern "C" fn(*mut c_void, *const c_void, usize, i32, *mut c_void) -> i32;
type CudaMemsetAsync = unsafe extern "C" fn(*mut c_void, i32, usize, *mut c_void) -> i32;

const CUDA_STREAM_NON_BLOCKING: u32 = 0x01;
const CUDA_MEMCPY_HOST_TO_DEVICE: i32 = 1;
const CUDA_MEMCPY_DEVICE_TO_HOST: i32 = 2;
const CUDA_MEMCPY_DEVICE_TO_DEVICE: i32 = 3;

pub struct HighPriorityCudaStream {
    lib: Library,
    stream: *mut c_void,
    pub priority: i32,
    pub least_priority: i32,
    pub greatest_priority: i32,
}

unsafe impl Send for HighPriorityCudaStream {}
unsafe impl Sync for HighPriorityCudaStream {}

impl HighPriorityCudaStream {
    pub fn new(dll_dirs: &[PathBuf]) -> Result<Self> {
        let lib = load_cudart(dll_dirs)?;
        unsafe {
            let get_range: libloading::Symbol<CudaDeviceGetStreamPriorityRange> =
                lib.get(b"cudaDeviceGetStreamPriorityRange")?;
            let create: libloading::Symbol<CudaStreamCreateWithPriority> =
                lib.get(b"cudaStreamCreateWithPriority")?;

            let mut least = 0i32;
            let mut greatest = 0i32;
            let rc = get_range(&mut least, &mut greatest);
            if rc != 0 {
                bail!("cudaDeviceGetStreamPriorityRange failed with code {rc}");
            }

            let mut stream: *mut c_void = std::ptr::null_mut();
            let rc = create(&mut stream, CUDA_STREAM_NON_BLOCKING, greatest);
            if rc != 0 || stream.is_null() {
                bail!("cudaStreamCreateWithPriority failed with code {rc}");
            }

            Ok(Self {
                lib,
                stream,
                priority: greatest,
                least_priority: least,
                greatest_priority: greatest,
            })
        }
    }

    #[inline]
    pub fn raw_ptr(&self) -> *mut c_void {
        self.stream
    }

    pub fn synchronize(&self) -> Result<()> {
        unsafe {
            let sync: libloading::Symbol<CudaStreamSynchronize> =
                self.lib.get(b"cudaStreamSynchronize")?;
            let rc = sync(self.stream);
            if rc != 0 {
                bail!("cudaStreamSynchronize failed with code {rc}");
            }
            Ok(())
        }
    }

    pub unsafe fn copy_h2d_async(&self, dst_dev: *mut c_void, src_host: *const c_void, bytes: usize) -> Result<()> {
        let f: libloading::Symbol<CudaMemcpyAsync> = self.lib.get(b"cudaMemcpyAsync")?;
        let rc = f(dst_dev, src_host, bytes, CUDA_MEMCPY_HOST_TO_DEVICE, self.stream);
        if rc != 0 {
            bail!("cudaMemcpyAsync H2D failed with code {rc}");
        }
        Ok(())
    }

    pub unsafe fn copy_d2h_async(&self, dst_host: *mut c_void, src_dev: *const c_void, bytes: usize) -> Result<()> {
        let f: libloading::Symbol<CudaMemcpyAsync> = self.lib.get(b"cudaMemcpyAsync")?;
        let rc = f(dst_host, src_dev, bytes, CUDA_MEMCPY_DEVICE_TO_HOST, self.stream);
        if rc != 0 {
            bail!("cudaMemcpyAsync D2H failed with code {rc}");
        }
        Ok(())
    }

    pub unsafe fn copy_d2d_async(&self, dst_dev: *mut c_void, src_dev: *const c_void, bytes: usize) -> Result<()> {
        let f: libloading::Symbol<CudaMemcpyAsync> = self.lib.get(b"cudaMemcpyAsync")?;
        let rc = f(dst_dev, src_dev, bytes, CUDA_MEMCPY_DEVICE_TO_DEVICE, self.stream);
        if rc != 0 {
            bail!("cudaMemcpyAsync D2D failed with code {rc}");
        }
        Ok(())
    }

    pub unsafe fn memset_zero_async(&self, dst_dev: *mut c_void, bytes: usize) -> Result<()> {
        let f: libloading::Symbol<CudaMemsetAsync> = self.lib.get(b"cudaMemsetAsync")?;
        let rc = f(dst_dev, 0, bytes, self.stream);
        if rc != 0 {
            bail!("cudaMemsetAsync failed with code {rc}");
        }
        Ok(())
    }
}

impl Drop for HighPriorityCudaStream {
    fn drop(&mut self) {
        if !self.stream.is_null() {
            unsafe {
                if let Ok(destroy) = self.lib.get::<CudaStreamDestroy>(b"cudaStreamDestroy") {
                    let _ = destroy(self.stream);
                }
            }
            self.stream = std::ptr::null_mut();
        }
    }
}

fn load_cudart(dll_dirs: &[PathBuf]) -> Result<Library> {
    let candidates = ["cudart64_13.dll", "cudart64_12.dll"];
    for dir in dll_dirs {
        for name in candidates {
            let p = dir.join(name);
            if p.is_file() {
                if let Ok(lib) = unsafe { Library::new(&p) } {
                    return Ok(lib);
                }
            }
        }
    }
    for name in candidates {
        if let Ok(lib) = unsafe { Library::new(name) } {
            return Ok(lib);
        }
    }
    bail!(
        "Could not locate cudart64_13.dll / cudart64_12.dll in {:?}",
        dll_dirs.iter().map(|p| Path::as_os_str(p)).collect::<Vec<_>>()
    )
}
