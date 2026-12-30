//! Safe Rust FFI wrapper for `qwen4_vision.cu` (Qwen4-35B-A3B BF16 Tensor-Core ViT-27).

use std::ptr::NonNull;

use crate::error::{CudaError, Result};

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Q4VisDesc {
    pub n_layers: u32,
    pub hidden: u32,
    pub ff_raw: u32,
    pub ff_pad: u32,
    pub n_heads: u32,
    pub head_dim: u32,
    pub patch_size: u32,
    pub merge_size: u32,
    pub pos_grid: u32,
    pub proj_dim: u32,
    pub llm_dim: u32,
    pub max_patches: u32,
    pub ln_eps: f32,
    pub rope_theta: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Q4VisBatchItem {
    pub rgb_t0: *const u8,
    pub rgb_t1: *const u8,
    pub orig_h: u32,
    pub orig_w: u32,
    pub grid_h: u32,
    pub grid_w: u32,
}

pub const Q4V_MAT_PATCH_STATIC: u32 = 0;
pub const Q4V_MAT_PATCH_T0: u32 = 1;
pub const Q4V_MAT_PATCH_T1: u32 = 2;
pub const Q4V_MAT_QKV: u32 = 3;
pub const Q4V_MAT_OUT: u32 = 4;
pub const Q4V_MAT_FFN_UP: u32 = 5;
pub const Q4V_MAT_FFN_DN: u32 = 6;
pub const Q4V_MAT_MM0: u32 = 7;
pub const Q4V_MAT_MM2: u32 = 8;

pub const Q4V_F32_PATCH_B: u32 = 0;
pub const Q4V_F32_POS_TABLE: u32 = 1;
pub const Q4V_F32_LN1_W: u32 = 2;
pub const Q4V_F32_LN1_B: u32 = 3;
pub const Q4V_F32_QKV_B: u32 = 4;
pub const Q4V_F32_OUT_B: u32 = 5;
pub const Q4V_F32_LN2_W: u32 = 6;
pub const Q4V_F32_LN2_B: u32 = 7;
pub const Q4V_F32_FFN_UP_B: u32 = 8;
pub const Q4V_F32_FFN_DN_B: u32 = 9;
pub const Q4V_F32_POST_LN_W: u32 = 10;
pub const Q4V_F32_POST_LN_B: u32 = 11;
pub const Q4V_F32_MM0_B: u32 = 12;
pub const Q4V_F32_MM2_B: u32 = 13;

#[repr(C)]
struct Q4VisContextOpaque {
    _private: [u8; 0],
}

extern "C" {
    fn loopy_q4v_create(out: *mut *mut Q4VisContextOpaque, desc: *const Q4VisDesc) -> i32;
    fn loopy_q4v_destroy(ctx: *mut Q4VisContextOpaque);
    fn loopy_q4v_vram_bytes(ctx: *const Q4VisContextOpaque) -> u64;
    fn loopy_q4v_upload_bf16(
        ctx: *mut Q4VisContextOpaque,
        kind: u32,
        layer: u32,
        data: *const u16,
        count: u64,
    ) -> i32;
    fn loopy_q4v_upload_f32(
        ctx: *mut Q4VisContextOpaque,
        kind: u32,
        layer: u32,
        data: *const f32,
        count: u64,
    ) -> i32;
    fn loopy_q4v_encode_batch(
        ctx: *mut Q4VisContextOpaque,
        items: *const Q4VisBatchItem,
        n_items: u32,
        out_embeds_f32: *mut f32,
    ) -> i32;
    fn loopy_q4v_encode_batch_to_device(
        ctx: *mut Q4VisContextOpaque,
        items: *const Q4VisBatchItem,
        n_items: u32,
        dst_dev_f32: u64,
        dst_stream: u64,
    ) -> i32;
}

fn check(rc: i32, op: &'static str) -> Result<()> {
    if rc == 0 {
        Ok(())
    } else {
        Err(CudaError::Runtime {
            code: rc,
            message: format!("{op} failed"),
        })
    }
}

pub struct Q4VisionContext {
    ptr: NonNull<Q4VisContextOpaque>,
}

unsafe impl Send for Q4VisionContext {}

impl Q4VisionContext {
    pub fn new(desc: &Q4VisDesc) -> Result<Self> {
        let mut raw: *mut Q4VisContextOpaque = std::ptr::null_mut();
        let rc = unsafe { loopy_q4v_create(&mut raw, desc) };
        check(rc, "loopy_q4v_create")?;
        let ptr = NonNull::new(raw).ok_or_else(|| CudaError::Runtime {
            code: -1,
            message: "loopy_q4v_create returned null".into(),
        })?;
        Ok(Self { ptr })
    }

    pub fn vram_bytes(&self) -> u64 {
        unsafe { loopy_q4v_vram_bytes(self.ptr.as_ptr()) }
    }

    pub fn upload_bf16(&mut self, kind: u32, layer: u32, data: &[u16]) -> Result<()> {
        let rc = unsafe {
            loopy_q4v_upload_bf16(
                self.ptr.as_ptr(),
                kind,
                layer,
                data.as_ptr(),
                data.len() as u64,
            )
        };
        check(rc, "loopy_q4v_upload_bf16")
    }

    pub fn upload_f32(&mut self, kind: u32, layer: u32, data: &[f32]) -> Result<()> {
        let rc = unsafe {
            loopy_q4v_upload_f32(
                self.ptr.as_ptr(),
                kind,
                layer,
                data.as_ptr(),
                data.len() as u64,
            )
        };
        check(rc, "loopy_q4v_upload_f32")
    }

    pub fn encode_batch(&mut self, items: &[Q4VisBatchItem], out: &mut [f32]) -> Result<()> {
        let rc = unsafe {
            loopy_q4v_encode_batch(
                self.ptr.as_ptr(),
                items.as_ptr(),
                items.len() as u32,
                out.as_mut_ptr(),
            )
        };
        check(rc, "loopy_q4v_encode_batch")
    }

    /// Zero-bounce device-direct ViT batch encoding: writes `[total_merged, llm_dim]` F32 visual
    /// embeddings directly into `dst_dev_ptr` and synchronizes asynchronously with `dst_stream`.
    pub fn encode_batch_to_device(
        &mut self,
        items: &[Q4VisBatchItem],
        dst_dev_ptr: u64,
        dst_stream: u64,
    ) -> Result<()> {
        let rc = unsafe {
            loopy_q4v_encode_batch_to_device(
                self.ptr.as_ptr(),
                items.as_ptr(),
                items.len() as u32,
                dst_dev_ptr,
                dst_stream,
            )
        };
        check(rc, "loopy_q4v_encode_batch_to_device")
    }
}

impl Drop for Q4VisionContext {
    fn drop(&mut self) {
        unsafe { loopy_q4v_destroy(self.ptr.as_ptr()) };
    }
}
