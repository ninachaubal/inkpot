//! The Metal layer: one device, one queue, MSL compiled at load from source in the binary, and
//! buffers that wrap our own mmapped pages without a copy.

use std::ffi::c_void;
use std::ptr::NonNull;
use std::time::Instant;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue, MTLCompileOptions,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice, MTLLanguageVersion,
    MTLLibrary, MTLMathMode, MTLResourceOptions, MTLSize,
};

pub type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
pub type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
pub type Library = Retained<ProtocolObject<dyn MTLLibrary>>;
pub type Encoder = ProtocolObject<dyn MTLComputeCommandEncoder>;

pub struct Gpu {
    pub device: Retained<ProtocolObject<dyn MTLDevice>>,
    pub queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
}

#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub name: String,
    pub max_buffer_length: u64,
    pub recommended_max_working_set: u64,
    pub unified_memory: bool,
    pub max_threads_per_threadgroup: u64,
}

/// GPU-side and host-side duration of one command buffer.
#[derive(Debug, Clone, Copy)]
pub struct Timing {
    pub gpu_s: f64,
    pub wall_s: f64,
}

pub fn size1(n: usize) -> MTLSize {
    MTLSize { width: n, height: 1, depth: 1 }
}

pub fn size2(x: usize, y: usize) -> MTLSize {
    MTLSize { width: x, height: y, depth: 1 }
}

impl Gpu {
    pub fn new() -> Result<Gpu, String> {
        let device = MTLCreateSystemDefaultDevice().ok_or("no Metal device")?;
        let queue = device.newCommandQueue().ok_or("newCommandQueue failed")?;
        Ok(Gpu { device, queue })
    }

    pub fn info(&self) -> DeviceInfo {
        let d = &self.device;
        DeviceInfo {
            name: d.name().to_string(),
            max_buffer_length: d.maxBufferLength() as u64,
            recommended_max_working_set: d.recommendedMaxWorkingSetSize(),
            unified_memory: d.hasUnifiedMemory(),
            max_threads_per_threadgroup: d.maxThreadsPerThreadgroup().width as u64,
        }
    }

    /// Compile MSL at load (there is no offline `metal` compiler on this Mac, and none is needed).
    pub fn library(&self, source: &str) -> Result<Library, String> {
        self.library_with(source, MTLMathMode::Fast)
    }

    /// As `library`, with a chosen math mode (`Safe`: IEEE f32, no reassociation, precise
    /// transcendentals; the inference kernels use it so they compare with the CPU reference).
    pub fn library_with(&self, source: &str, mode: MTLMathMode) -> Result<Library, String> {
        let opts = MTLCompileOptions::new();
        opts.setLanguageVersion(MTLLanguageVersion::Version4_0);
        opts.setMathMode(mode);
        self.device
            .newLibraryWithSource_options_error(&NSString::from_str(source), Some(&opts))
            .map_err(|e| format!("MSL compile failed: {}", e.localizedDescription()))
    }

    /// As `library_with`, at another MSL version (`MTLLanguageVersion`'s raw value: major << 16 | minor). T2's
    /// probes of macOS 27's tensor types compile at 4.1 (0x40001); everything else stays at 4.0.
    pub fn library_with_version(&self, source: &str, mode: MTLMathMode, version: usize) -> Result<Library, String> {
        let opts = MTLCompileOptions::new();
        opts.setLanguageVersion(MTLLanguageVersion(version as _));
        opts.setMathMode(mode);
        self.device
            .newLibraryWithSource_options_error(&NSString::from_str(source), Some(&opts))
            .map_err(|e| format!("MSL compile failed: {}", e.localizedDescription()))
    }

    pub fn pipeline(&self, lib: &Library, name: &str) -> Result<Pipeline, String> {
        let f = lib.newFunctionWithName(&NSString::from_str(name)).ok_or(format!("no kernel {name}"))?;
        self.device
            .newComputePipelineStateWithFunction_error(&f)
            .map_err(|e| format!("pipeline {name}: {}", e.localizedDescription()))
    }

    /// A Metal-allocated shared buffer (small things: vectors, outputs).
    pub fn buffer(&self, len: usize) -> Result<Buffer, String> {
        self.device
            .newBufferWithLength_options(len.max(16), MTLResourceOptions::StorageModeShared)
            .ok_or(format!("newBufferWithLength({len}) failed"))
    }

    /// Wrap pages we own as a buffer, without a copy.
    ///
    /// # Safety
    /// `ptr..ptr+len` must be page-aligned, mapped, and outlive the returned buffer; `len` must be a
    /// multiple of the VM page size.
    pub unsafe fn buffer_no_copy(&self, ptr: NonNull<c_void>, len: usize) -> Result<Buffer, String> {
        // SAFETY: forwarded to the caller; no deallocator, so the mapping's owner frees it.
        unsafe {
            self.device.newBufferWithBytesNoCopy_length_options_deallocator(
                ptr,
                len,
                MTLResourceOptions::StorageModeShared,
                None,
            )
        }
        .ok_or(format!(
            "newBufferWithBytesNoCopy({len} bytes) returned nil (maxBufferLength {})",
            self.device.maxBufferLength()
        ))
    }

    /// Encode with `f` into one compute encoder, commit, wait, and time it.
    pub fn run(&self, f: impl FnOnce(&Encoder)) -> Result<Timing, String> {
        let cb = self.queue.commandBuffer().ok_or("commandBuffer failed")?;
        let enc = cb.computeCommandEncoder().ok_or("computeCommandEncoder failed")?;
        f(&enc);
        enc.endEncoding();
        let t0 = Instant::now();
        cb.commit();
        cb.waitUntilCompleted();
        let wall_s = t0.elapsed().as_secs_f64();
        if cb.status() != MTLCommandBufferStatus::Completed {
            let why = cb.error().map(|e| e.localizedDescription().to_string()).unwrap_or_default();
            return Err(format!("command buffer status {:?}: {why}", cb.status()));
        }
        let gpu_s = cb.GPUEndTime() - cb.GPUStartTime();
        Ok(Timing { gpu_s, wall_s })
    }
}

/// Bind a buffer at `index`.
pub fn set_buffer(enc: &Encoder, buf: &Buffer, index: usize) {
    // SAFETY: the buffer is retained by the caller until the command buffer completes (`Gpu::run`
    // waits before returning), and our kernels' indices match their signatures.
    unsafe { enc.setBuffer_offset_atIndex(Some(buf), 0, index) }
}

/// Bind a buffer at `index`, starting `offset` bytes in.
pub fn set_buffer_at(enc: &Encoder, buf: &Buffer, offset: usize, index: usize) {
    // SAFETY: as `set_buffer`; the offset is inside the buffer (asserted) and aligned for what the
    // kernel reads there (the tensor table checks 16-byte alignment of every large tensor).
    assert!(offset < buf.length().max(1), "offset {offset} past a buffer of {}", buf.length());
    unsafe { enc.setBuffer_offset_atIndex(Some(buf), offset, index) }
}

/// Bind a small constant at `index`.
pub fn set_bytes<T: Copy>(enc: &Encoder, v: &T, index: usize) {
    // SAFETY: Metal copies `size_of::<T>()` bytes out of `v` during the call.
    unsafe { enc.setBytes_length_atIndex(NonNull::from(v).cast(), std::mem::size_of::<T>(), index) }
}

/// B1: raw parameter bytes (a captured dispatch's).
pub fn set_bytes_raw(enc: &Encoder, v: &[u8], index: usize) {
    assert!(!v.is_empty());
    // SAFETY: Metal copies `v.len()` bytes out of `v` during the call.
    unsafe { enc.setBytes_length_atIndex(NonNull::from(&v[0]).cast(), v.len(), index) }
}

pub fn buffer_slice<T>(buf: &Buffer, n: usize) -> &[T] {
    assert!(n * std::mem::size_of::<T>() <= buf.length());
    // SAFETY: shared storage is CPU-visible; the length was checked; callers read only after the
    // GPU work that wrote it has completed.
    unsafe { std::slice::from_raw_parts(buf.contents().as_ptr().cast::<T>(), n) }
}

pub fn buffer_slice_mut<T>(buf: &Buffer, n: usize) -> &mut [T] {
    assert!(n * std::mem::size_of::<T>() <= buf.length());
    // SAFETY: as above, and no GPU work is in flight on this buffer while the CPU writes it.
    unsafe { std::slice::from_raw_parts_mut(buf.contents().as_ptr().cast::<T>(), n) }
}

pub fn pipeline_limits(p: &Pipeline) -> (usize, usize) {
    (p.maxTotalThreadsPerThreadgroup(), p.threadExecutionWidth())
}

pub fn dispatch(enc: &Encoder, p: &Pipeline, groups: usize, threads_per_group: usize) {
    enc.setComputePipelineState(p);
    enc.dispatchThreadgroups_threadsPerThreadgroup(size1(groups), size1(threads_per_group));
}
