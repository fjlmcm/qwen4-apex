//! Safe Rust FFI wrappers for Qwen3.5 Dense / SenseNova-Decision-4B CUDA kernels.

use crate::device::CudaStream;
use crate::error::{CudaError, Result};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Q35AttnTile {
    pub seg_beg: u32,
    pub seg_end: u32,
    pub q_beg: u32,
    pub q_end: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Q35WyChunkDesc {
    pub t_base: u32,
    pub len: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Q35SegWyRange {
    pub chunk_beg: u32,
    pub chunk_cnt: u32,
}

unsafe extern "C" {
    fn loopy_cuda_q35_rmsnorm_f32(
        stream: u64,
        x: u64,
        weight: u64,
        out: u64,
        n_tok: u32,
        d: u32,
        eps: f32,
    ) -> i32;

    fn loopy_cuda_q35_residual_add_f32(
        stream: u64,
        dst: u64,
        src: u64,
        count: u64,
    ) -> i32;

    fn loopy_cuda_q35_silu_mul_f32(
        stream: u64,
        gate: u64,
        up: u64,
        out: u64,
        count: u64,
    ) -> i32;

    fn loopy_cuda_q35_swiglu_interleaved_f32(
        stream: u64,
        gate_up: u64,
        out: u64,
        n_tok: u32,
        ff: u32,
    ) -> i32;

    fn loopy_cuda_q35_gdn_beta_decay_f32(
        stream: u64,
        ba: u64,
        ssm_a: u64,
        dt_bias: u64,
        beta_out: u64,
        g_out: u64,
        n_tok: u32,
        h_v: u32,
    ) -> i32;

    fn loopy_cuda_q35_gdn_conv1d_silu_l2norm_ragged(
        stream: u64,
        qkvz: u64,
        qkvz_stride: u32,
        conv_w: u64,
        seg_offsets: u64,
        n_segs: u32,
        h_k: u32,
        h_v: u32,
        head_k_dim: u32,
        head_v_dim: u32,
        conv_kernel: u32,
        eps: f32,
        q_out: u64,
        k_out: u64,
        v_out: u64,
    ) -> i32;

    fn loopy_cuda_q35_gdn_prefill_ragged_silu(
        stream: u64,
        q: u64,
        k: u64,
        v: u64,
        g: u64,
        beta: u64,
        seg_offsets: u64,
        n_segs: u32,
        n_tok: u32,
        h_k: u32,
        h_v: u32,
        out: u64,
        z: u64,
        z_stride: u32,
        z_offset: u32,
        ssm_norm: u64,
        eps: f32,
    ) -> i32;

    fn loopy_cuda_q35_gdn_prefill_ragged_wy_tc(
        stream: u64,
        q: u64,
        k: u64,
        v: u64,
        g: u64,
        beta: u64,
        seg_offsets: u64,
        wy_chunks: u64,
        seg_wy_ranges: u64,
        n_segs: u32,
        n_wy_chunks: u32,
        n_tok: u32,
        h_k: u32,
        h_v: u32,
        wy_w: u64,
        wy_u: u64,
        wy_q_sc: u64,
        wy_k_sc: u64,
        wy_qk: u64,
        wy_g_end: u64,
        out: u64,
        z: u64,
        z_stride: u32,
        z_offset: u32,
        ssm_norm: u64,
        eps: f32,
    ) -> i32;

    fn loopy_cuda_q35_full_attn_prep_bf16(
        stream: u64,
        q_full: u64,
        k_in: u64,
        v_in: u64,
        qkv_stride: u32,
        q_norm: u64,
        k_norm: u64,
        pos_3d: u64,
        n_tok: u32,
        n_heads: u32,
        n_kv: u32,
        head_dim: u32,
        rope_dim: u32,
        rope_theta: f32,
        eps: f32,
        q_bf16_out: u64,
        gate_out: u64,
        k_bf16_out: u64,
        v_bf16_out: u64,
    ) -> i32;

    fn loopy_cuda_q35_full_attn_ragged_gated_f32(
        stream: u64,
        q_bf16: u64,
        k_bf16: u64,
        v_bf16: u64,
        gate_f32: u64,
        tiles: u64,
        n_tiles: u32,
        n_heads: u32,
        n_kv: u32,
        is_causal: u32,
        attn_scale: f32,
        out_f32: u64,
    ) -> i32;

    fn loopy_cuda_q35_gather_rows_f32(
        stream: u64,
        src: u64,
        row_indices: u64,
        dst: u64,
        n_rows: u32,
        d: u32,
    ) -> i32;

    fn loopy_cuda_q35_scatter_rows_f32(
        stream: u64,
        src_vis: u64,
        dst_indices: u64,
        dst: u64,
        n_vis_tok: u32,
        d: u32,
    ) -> i32;

    fn loopy_cuda_q35_cls_logits_f32(
        stream: u64,
        normed_h: u64,
        cls_w: u64,
        logits_out: u64,
        n_rows: u32,
        num_classes: u32,
        d: u32,
    ) -> i32;

    fn loopy_cuda_q35_scalar_head_f32(
        stream: u64,
        states: u64,
        norm_w: u64,
        norm_b: u64,
        in_w: u64,
        in_b: u64,
        out_w: u64,
        out_b: f32,
        normed_tmp: u64,
        out_f32: u64,
        n_rows: u32,
        hidden: u32,
        slots: u32,
        width: u32,
    ) -> i32;
}

fn check(code: i32, op: &'static str) -> Result<()> {
    if code == 0 {
        Ok(())
    } else {
        Err(CudaError::Runtime {
            code,
            message: format!("{op} failed with CUDA error {code}"),
        })
    }
}

pub fn q35_rmsnorm_f32(
    stream: &CudaStream,
    x: u64,
    weight: u64,
    out: u64,
    n_tok: u32,
    d: u32,
    eps: f32,
) -> Result<()> {
    let rc = unsafe { loopy_cuda_q35_rmsnorm_f32(stream.raw(), x, weight, out, n_tok, d, eps) };
    check(rc, "q35_rmsnorm_f32")
}

pub fn q35_residual_add_f32(stream: &CudaStream, dst: u64, src: u64, count: u64) -> Result<()> {
    let rc = unsafe { loopy_cuda_q35_residual_add_f32(stream.raw(), dst, src, count) };
    check(rc, "q35_residual_add_f32")
}

pub fn q35_silu_mul_f32(
    stream: &CudaStream,
    gate: u64,
    up: u64,
    out: u64,
    count: u64,
) -> Result<()> {
    let rc = unsafe { loopy_cuda_q35_silu_mul_f32(stream.raw(), gate, up, out, count) };
    check(rc, "q35_silu_mul_f32")
}

pub fn q35_swiglu_interleaved_f32(
    stream: &CudaStream,
    gate_up: u64,
    out: u64,
    n_tok: u32,
    ff: u32,
) -> Result<()> {
    let rc = unsafe { loopy_cuda_q35_swiglu_interleaved_f32(stream.raw(), gate_up, out, n_tok, ff) };
    check(rc, "q35_swiglu_interleaved_f32")
}

#[allow(clippy::too_many_arguments)]
pub fn q35_gdn_beta_decay_f32(
    stream: &CudaStream,
    ba: u64,
    ssm_a: u64,
    dt_bias: u64,
    beta_out: u64,
    g_out: u64,
    n_tok: u32,
    h_v: u32,
) -> Result<()> {
    let rc = unsafe {
        loopy_cuda_q35_gdn_beta_decay_f32(
            stream.raw(),
            ba,
            ssm_a,
            dt_bias,
            beta_out,
            g_out,
            n_tok,
            h_v,
        )
    };
    check(rc, "q35_gdn_beta_decay_f32")
}

#[allow(clippy::too_many_arguments)]
pub fn q35_gdn_conv1d_silu_l2norm_ragged(
    stream: &CudaStream,
    qkvz: u64,
    qkvz_stride: u32,
    conv_w: u64,
    seg_offsets: u64,
    n_segs: u32,
    h_k: u32,
    h_v: u32,
    head_k_dim: u32,
    head_v_dim: u32,
    conv_kernel: u32,
    eps: f32,
    q_out: u64,
    k_out: u64,
    v_out: u64,
) -> Result<()> {
    let rc = unsafe {
        loopy_cuda_q35_gdn_conv1d_silu_l2norm_ragged(
            stream.raw(),
            qkvz,
            qkvz_stride,
            conv_w,
            seg_offsets,
            n_segs,
            h_k,
            h_v,
            head_k_dim,
            head_v_dim,
            conv_kernel,
            eps,
            q_out,
            k_out,
            v_out,
        )
    };
    check(rc, "q35_gdn_conv1d_silu_l2norm_ragged")
}

#[allow(clippy::too_many_arguments)]
pub fn q35_gdn_prefill_ragged_silu(
    stream: &CudaStream,
    q: u64,
    k: u64,
    v: u64,
    g: u64,
    beta: u64,
    seg_offsets: u64,
    n_segs: u32,
    n_tok: u32,
    h_k: u32,
    h_v: u32,
    out: u64,
    z: u64,
    z_stride: u32,
    z_offset: u32,
    ssm_norm: u64,
    eps: f32,
) -> Result<()> {
    let rc = unsafe {
        loopy_cuda_q35_gdn_prefill_ragged_silu(
            stream.raw(),
            q,
            k,
            v,
            g,
            beta,
            seg_offsets,
            n_segs,
            n_tok,
            h_k,
            h_v,
            out,
            z,
            z_stride,
            z_offset,
            ssm_norm,
            eps,
        )
    };
    check(rc, "q35_gdn_prefill_ragged_silu")
}

#[allow(clippy::too_many_arguments)]
pub fn q35_gdn_prefill_ragged_wy_tc(
    stream: &CudaStream,
    q: u64,
    k: u64,
    v: u64,
    g: u64,
    beta: u64,
    seg_offsets: u64,
    wy_chunks: u64,
    seg_wy_ranges: u64,
    n_segs: u32,
    n_wy_chunks: u32,
    n_tok: u32,
    h_k: u32,
    h_v: u32,
    wy_w: u64,
    wy_u: u64,
    wy_q_sc: u64,
    wy_k_sc: u64,
    wy_qk: u64,
    wy_g_end: u64,
    out: u64,
    z: u64,
    z_stride: u32,
    z_offset: u32,
    ssm_norm: u64,
    eps: f32,
) -> Result<()> {
    let rc = unsafe {
        loopy_cuda_q35_gdn_prefill_ragged_wy_tc(
            stream.raw(),
            q,
            k,
            v,
            g,
            beta,
            seg_offsets,
            wy_chunks,
            seg_wy_ranges,
            n_segs,
            n_wy_chunks,
            n_tok,
            h_k,
            h_v,
            wy_w,
            wy_u,
            wy_q_sc,
            wy_k_sc,
            wy_qk,
            wy_g_end,
            out,
            z,
            z_stride,
            z_offset,
            ssm_norm,
            eps,
        )
    };
    check(rc, "q35_gdn_prefill_ragged_wy_tc")
}

#[allow(clippy::too_many_arguments)]
pub fn q35_full_attn_prep_bf16(
    stream: &CudaStream,
    q_full: u64,
    k_in: u64,
    v_in: u64,
    qkv_stride: u32,
    q_norm: u64,
    k_norm: u64,
    pos_3d: u64,
    n_tok: u32,
    n_heads: u32,
    n_kv: u32,
    head_dim: u32,
    rope_dim: u32,
    rope_theta: f32,
    eps: f32,
    q_bf16_out: u64,
    gate_out: u64,
    k_bf16_out: u64,
    v_bf16_out: u64,
) -> Result<()> {
    let rc = unsafe {
        loopy_cuda_q35_full_attn_prep_bf16(
            stream.raw(),
            q_full,
            k_in,
            v_in,
            qkv_stride,
            q_norm,
            k_norm,
            pos_3d,
            n_tok,
            n_heads,
            n_kv,
            head_dim,
            rope_dim,
            rope_theta,
            eps,
            q_bf16_out,
            gate_out,
            k_bf16_out,
            v_bf16_out,
        )
    };
    check(rc, "q35_full_attn_prep_bf16")
}

#[allow(clippy::too_many_arguments)]
pub fn q35_full_attn_ragged_gated_f32(
    stream: &CudaStream,
    q_bf16: u64,
    k_bf16: u64,
    v_bf16: u64,
    gate_f32: u64,
    tiles: u64,
    n_tiles: u32,
    n_heads: u32,
    n_kv: u32,
    is_causal: bool,
    attn_scale: f32,
    out_f32: u64,
) -> Result<()> {
    let rc = unsafe {
        loopy_cuda_q35_full_attn_ragged_gated_f32(
            stream.raw(),
            q_bf16,
            k_bf16,
            v_bf16,
            gate_f32,
            tiles,
            n_tiles,
            n_heads,
            n_kv,
            if is_causal { 1 } else { 0 },
            attn_scale,
            out_f32,
        )
    };
    check(rc, "q35_full_attn_ragged_gated_f32")
}

pub fn q35_gather_rows_f32(
    stream: &CudaStream,
    src: u64,
    row_indices: u64,
    dst: u64,
    n_rows: u32,
    d: u32,
) -> Result<()> {
    let rc = unsafe { loopy_cuda_q35_gather_rows_f32(stream.raw(), src, row_indices, dst, n_rows, d) };
    check(rc, "q35_gather_rows_f32")
}

pub fn q35_scatter_rows_f32(
    stream: &CudaStream,
    src_vis: u64,
    dst_indices: u64,
    dst: u64,
    n_vis_tok: u32,
    d: u32,
) -> Result<()> {
    let rc = unsafe {
        loopy_cuda_q35_scatter_rows_f32(stream.raw(), src_vis, dst_indices, dst, n_vis_tok, d)
    };
    check(rc, "q35_scatter_rows_f32")
}

pub fn q35_cls_logits_f32(
    stream: &CudaStream,
    normed_h: u64,
    cls_w: u64,
    logits_out: u64,
    n_rows: u32,
    num_classes: u32,
    d: u32,
) -> Result<()> {
    let rc = unsafe {
        loopy_cuda_q35_cls_logits_f32(stream.raw(), normed_h, cls_w, logits_out, n_rows, num_classes, d)
    };
    check(rc, "q35_cls_logits_f32")
}

#[allow(clippy::too_many_arguments)]
pub fn q35_scalar_head_f32(
    stream: &CudaStream,
    states: u64,
    norm_w: u64,
    norm_b: u64,
    in_w: u64,
    in_b: u64,
    out_w: u64,
    out_b: f32,
    normed_tmp: u64,
    out_f32: u64,
    n_rows: u32,
    hidden: u32,
    slots: u32,
    width: u32,
) -> Result<()> {
    let rc = unsafe {
        loopy_cuda_q35_scalar_head_f32(
            stream.raw(),
            states,
            norm_w,
            norm_b,
            in_w,
            in_b,
            out_w,
            out_b,
            normed_tmp,
            out_f32,
            n_rows,
            hidden,
            slots,
            width,
        )
    };
    check(rc, "q35_scalar_head_f32")
}
