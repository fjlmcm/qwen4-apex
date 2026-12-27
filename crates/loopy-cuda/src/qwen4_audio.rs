//! Safe Rust FFI wrapper for `qwen4_audio.cu` (Qwen3-Omni AuT 648M + Qwen4-Omni Zero-LoRA Bridge).

use std::ptr::NonNull;

use crate::error::{CudaError, Result};

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Q4AudDesc {
    pub n_layers: u32,
    pub d_model: u32,
    pub n_heads: u32,
    pub head_dim: u32,
    pub ffn_dim: u32,
    pub ds_hidden: u32,
    pub num_mel_bins: u32,
    pub n_window: u32,
    pub n_window_infer: u32,
    pub output_dim: u32,
    pub proj_hidden: u32,
    pub llm_dim: u32,
    pub max_mel_frames: u32,
    pub proj_res_alpha: f32,
    pub proj_rms_scale: f32,
}

pub const Q4A_MAT_CONV_OUT: u32 = 0;
pub const Q4A_MAT_QKV: u32 = 1;
pub const Q4A_MAT_OUT: u32 = 2;
pub const Q4A_MAT_FC1: u32 = 3;
pub const Q4A_MAT_FC2: u32 = 4;
pub const Q4A_MAT_PROJ1: u32 = 5;
pub const Q4A_MAT_PROJ2: u32 = 6;
pub const Q4A_MAT_P_FC1: u32 = 7;
pub const Q4A_MAT_P_FC2: u32 = 8;

pub const Q4A_F32_CONV1_W: u32 = 0;
pub const Q4A_F32_CONV1_B: u32 = 1;
pub const Q4A_F32_CONV2_W: u32 = 2;
pub const Q4A_F32_CONV2_B: u32 = 3;
pub const Q4A_F32_CONV3_W: u32 = 4;
pub const Q4A_F32_CONV3_B: u32 = 5;
pub const Q4A_F32_LN1_W: u32 = 6;
pub const Q4A_F32_LN1_B: u32 = 7;
pub const Q4A_F32_QKV_B: u32 = 8;
pub const Q4A_F32_OUT_B: u32 = 9;
pub const Q4A_F32_LN2_W: u32 = 10;
pub const Q4A_F32_LN2_B: u32 = 11;
pub const Q4A_F32_FC1_B: u32 = 12;
pub const Q4A_F32_FC2_B: u32 = 13;
pub const Q4A_F32_LN_POST_W: u32 = 14;
pub const Q4A_F32_LN_POST_B: u32 = 15;
pub const Q4A_F32_PROJ1_B: u32 = 16;
pub const Q4A_F32_PROJ2_B: u32 = 17;
pub const Q4A_F32_P_IN_NORM: u32 = 18;
pub const Q4A_F32_P_FC1_B: u32 = 19;
pub const Q4A_F32_P_FC2_B: u32 = 20;
pub const Q4A_F32_P_OUT_NORM: u32 = 21;

#[repr(C)]
struct Q4AudContextOpaque {
    _private: [u8; 0],
}

extern "C" {
    fn loopy_q4a_audio_create(out: *mut *mut Q4AudContextOpaque, desc: *const Q4AudDesc) -> i32;
    fn loopy_q4a_audio_destroy(ctx: *mut Q4AudContextOpaque);
    fn loopy_q4a_audio_vram_bytes(ctx: *const Q4AudContextOpaque) -> u64;
    fn loopy_q4a_audio_upload_bf16(
        ctx: *mut Q4AudContextOpaque,
        kind: u32,
        layer: u32,
        data: *const u16,
        count: u64,
    ) -> i32;
    fn loopy_q4a_audio_upload_f32(
        ctx: *mut Q4AudContextOpaque,
        kind: u32,
        layer: u32,
        data: *const f32,
        count: u64,
    ) -> i32;
    fn loopy_q4a_audio_encode(
        ctx: *mut Q4AudContextOpaque,
        mel_128_by_t: *const f32,
        n_mel_frames: u32,
        out_embeds_f32: *mut f32,
        out_n_tokens: *mut u32,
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

pub struct Q4AudioContext {
    ptr: NonNull<Q4AudContextOpaque>,
}

unsafe impl Send for Q4AudioContext {}

impl Q4AudioContext {
    pub fn new(desc: &Q4AudDesc) -> Result<Self> {
        let mut raw: *mut Q4AudContextOpaque = std::ptr::null_mut();
        let rc = unsafe { loopy_q4a_audio_create(&mut raw, desc) };
        check(rc, "loopy_q4a_audio_create")?;
        let ptr = NonNull::new(raw).ok_or_else(|| CudaError::Runtime {
            code: -1,
            message: "loopy_q4a_audio_create returned null".into(),
        })?;
        Ok(Self { ptr })
    }

    pub fn vram_bytes(&self) -> u64 {
        unsafe { loopy_q4a_audio_vram_bytes(self.ptr.as_ptr()) }
    }

    pub fn upload_bf16(&mut self, kind: u32, layer: u32, data: &[u16]) -> Result<()> {
        let rc = unsafe {
            loopy_q4a_audio_upload_bf16(
                self.ptr.as_ptr(),
                kind,
                layer,
                data.as_ptr(),
                data.len() as u64,
            )
        };
        check(rc, "loopy_q4a_audio_upload_bf16")
    }

    pub fn upload_f32(&mut self, kind: u32, layer: u32, data: &[f32]) -> Result<()> {
        let rc = unsafe {
            loopy_q4a_audio_upload_f32(
                self.ptr.as_ptr(),
                kind,
                layer,
                data.as_ptr(),
                data.len() as u64,
            )
        };
        check(rc, "loopy_q4a_audio_upload_f32")
    }

    pub fn encode(&mut self, mel_128_by_t: &[f32], n_mel_frames: u32, out: &mut [f32]) -> Result<u32> {
        let mut n_out = 0u32;
        let rc = unsafe {
            loopy_q4a_audio_encode(
                self.ptr.as_ptr(),
                mel_128_by_t.as_ptr(),
                n_mel_frames,
                out.as_mut_ptr(),
                &mut n_out,
            )
        };
        check(rc, "loopy_q4a_audio_encode")?;
        Ok(n_out)
    }
}

impl Drop for Q4AudioContext {
    fn drop(&mut self) {
        unsafe { loopy_q4a_audio_destroy(self.ptr.as_ptr()) };
    }
}
