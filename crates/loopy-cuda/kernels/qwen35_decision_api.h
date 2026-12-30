// C ABI for Qwen3.5 Dense / SenseNova-Decision-4B Packed Ragged Batch CUDA Kernels.
// Supports zero-KV-cache, zero-GDN-state single-shot packed decision batches (C = 1..128+)
// with 2-Stage BT=64 WY Tensor-Core GDN, GQA-4 KV-shared Tensor-Core Bidirectional/Causal FA2,
// strided packed projections, GPU FP32 readout heads, and Discrete-Bucket Ragged CUDA Graphs.
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t seg_beg;
    uint32_t seg_end;
    uint32_t q_beg;
    uint32_t q_end;
} Q35AttnTile;

typedef struct {
    uint32_t t_base;
    uint32_t len;
} Q35WyChunkDesc;

typedef struct {
    uint32_t chunk_beg;
    uint32_t chunk_cnt;
} Q35SegWyRange;

int32_t loopy_cuda_q35_rmsnorm_f32(
    uint64_t stream,
    uint64_t x,          // [n_tok, d] f32
    uint64_t weight,     // [d] f32
    uint64_t out,        // [n_tok, d] f32
    uint32_t n_tok,
    uint32_t d,
    float eps
);

int32_t loopy_cuda_q35_residual_add_f32(
    uint64_t stream,
    uint64_t dst,        // [count] f32 (in-place += src)
    uint64_t src,        // [count] f32
    uint64_t count
);

int32_t loopy_cuda_q35_silu_mul_f32(
    uint64_t stream,
    uint64_t gate,       // [count] f32
    uint64_t up,         // [count] f32
    uint64_t out,        // [count] f32
    uint64_t count
);

// Fused interleaved SwiGLU for packed [n_tok, 2 * ff] gate+up projection output:
// out[t, i] = silu(gate_up[t, i]) * gate_up[t, ff + i].
int32_t loopy_cuda_q35_swiglu_interleaved_f32(
    uint64_t stream,
    uint64_t gate_up,    // [n_tok, 2 * ff] f32
    uint64_t out,        // [n_tok, ff] f32
    uint32_t n_tok,
    uint32_t ff
);

// Split fused [n_tok, 2 * h_v] (beta_raw[0..h_v], alpha_raw[h_v..2*h_v]) into
// beta = sigmoid(beta_raw) and clamped g = max(ssm_a * softplus(alpha_raw + dt_bias), -69.07755f).
int32_t loopy_cuda_q35_gdn_beta_decay_f32(
    uint64_t stream,
    uint64_t ba,         // [n_tok, 2 * h_v] f32
    uint64_t ssm_a,      // [h_v] f32 (already -exp(A_log))
    uint64_t dt_bias,    // [h_v] f32
    uint64_t beta_out,   // [n_tok, h_v] f32
    uint64_t g_out,      // [n_tok, h_v] f32
    uint32_t n_tok,
    uint32_t h_v
);

// Stateless per-segment causal depthwise conv1d + SiLU + L2-norm(Q, K) for packed batch.
// qkvz layout: [n_tok, qkvz_stride], with Q[h_k*128], K[h_k*128], V[h_v*128], Z[h_v*128].
int32_t loopy_cuda_q35_gdn_conv1d_silu_l2norm_ragged(
    uint64_t stream,
    uint64_t qkvz,         // [n_tok, qkvz_stride] f32
    uint32_t qkvz_stride,
    uint64_t conv_w,       // [conv_ch, conv_kernel] f32
    uint64_t seg_offsets,  // [n_segs + 1] u32
    uint32_t n_segs,
    uint32_t h_k,
    uint32_t h_v,
    uint32_t head_k_dim,
    uint32_t head_v_dim,
    uint32_t conv_kernel,
    float eps,
    uint64_t q_out,        // [n_tok, h_k * head_k_dim] f32
    uint64_t k_out,        // [n_tok, h_k * head_k_dim] f32
    uint64_t v_out         // [n_tok, h_v * head_v_dim] f32
);

// Stateless per-segment GDN recurrence (S_0 = 0, zero persistent state VRAM) +
// exact Qwen3.5 SiLU-gated RMSNorm: RMSNorm(core_out, ssm_norm, eps) * silu(z).
int32_t loopy_cuda_q35_gdn_prefill_ragged_silu(
    uint64_t stream,
    uint64_t q,            // [n_tok, h_k * 128] f32
    uint64_t k,            // [n_tok, h_k * 128] f32
    uint64_t v,            // [n_tok, h_v * 128] f32
    uint64_t g,            // [n_tok, h_v] f32
    uint64_t beta,         // [n_tok, h_v] f32
    uint64_t seg_offsets,  // [n_segs + 1] u32
    uint32_t n_segs,
    uint32_t n_tok,
    uint32_t h_k,
    uint32_t h_v,
    uint64_t out,          // [n_tok, h_v * 128] f32
    uint64_t z,            // [n_tok, z_stride] f32
    uint32_t z_stride,
    uint32_t z_offset,
    uint64_t ssm_norm,     // [128] f32
    float eps
);

// Graph-capturable hybrid ragged GDN: runs 2-Stage BT=64 BF16 Tensor-Core WY (37.5 KiB SMEM =
// 2 CTAs/SM) on all ragged segments with len >= 64 and warp-register recurrence on segments < 64,
// followed by SiLU-gated RMSNorm.
int32_t loopy_cuda_q35_gdn_prefill_ragged_wy_tc(
    uint64_t stream,
    uint64_t q,             // [n_tok, h_k * 128] f32
    uint64_t k,             // [n_tok, h_k * 128] f32
    uint64_t v,             // [n_tok, h_v * 128] f32
    uint64_t g,             // [n_tok, h_v] f32
    uint64_t beta,          // [n_tok, h_v] f32
    uint64_t seg_offsets,   // [n_segs + 1] u32
    uint64_t wy_chunks,     // [n_wy_chunks] Q35WyChunkDesc
    uint64_t seg_wy_ranges, // [n_segs] Q35SegWyRange
    uint32_t n_segs,
    uint32_t n_wy_chunks,
    uint32_t n_tok,
    uint32_t h_k,
    uint32_t h_v,
    uint64_t wy_w,          // [n_wy_chunks, h_v, 64, 128] bf16
    uint64_t wy_u,          // [n_wy_chunks, h_v, 64, 128] f32
    uint64_t wy_q_sc,       // [n_wy_chunks, h_v, 64, 128] bf16
    uint64_t wy_k_sc,       // [n_wy_chunks, h_v, 64, 128] bf16
    uint64_t wy_qk,         // [n_wy_chunks, h_v, 64, 64]  bf16
    uint64_t wy_g_end,      // [n_wy_chunks, h_v]          f32
    uint64_t out,           // [n_tok, h_v * 128] f32
    uint64_t z,             // [n_tok, z_stride] f32
    uint32_t z_stride,
    uint32_t z_offset,
    uint64_t ssm_norm,      // [128] f32
    float eps
);

// Full-attention prep: split interleaved [Q_h, Gate_h] (with optional shared `qkv_stride` when
// Q+K+V are packed into one GEMM!), apply per-head QK RMSNorm + Partial 3D IMRoPE, convert -> BF16.
int32_t loopy_cuda_q35_full_attn_prep_bf16(
    uint64_t stream,
    uint64_t q_full,       // [n_tok, qkv_stride or n_heads * 2 * head_dim] f32
    uint64_t k_in,         // [n_tok, qkv_stride or n_kv * head_dim] f32
    uint64_t v_in,         // [n_tok, qkv_stride or n_kv * head_dim] f32
    uint32_t qkv_stride,   // 0 = split buffers; >0 = packed QKV row stride in floats
    uint64_t q_norm,       // [head_dim] f32
    uint64_t k_norm,       // [head_dim] f32
    uint64_t pos_3d,       // [n_tok * 3] i32 (pt, ph, pw)
    uint32_t n_tok,
    uint32_t n_heads,
    uint32_t n_kv,
    uint32_t head_dim,
    uint32_t rope_dim,
    float rope_theta,
    float eps,
    uint64_t q_bf16_out,   // [n_tok, n_heads * head_dim] bf16
    uint64_t gate_out,     // [n_tok, n_heads * head_dim] f32
    uint64_t k_bf16_out,   // [n_tok, n_kv * head_dim] bf16
    uint64_t v_bf16_out    // [n_tok, n_kv * head_dim] bf16
);

// Packed Ragged Bidirectional (is_causal=0) or Causal (is_causal=1) GQA-4 KV-Shared BF16
// Tensor-Core FlashAttention-2 (head_dim=256) + fused sigmoid output gate.
int32_t loopy_cuda_q35_full_attn_ragged_gated_f32(
    uint64_t stream,
    uint64_t q_bf16,       // [n_tok, n_heads * 256] bf16
    uint64_t k_bf16,       // [n_tok, n_kv * 256] bf16
    uint64_t v_bf16,       // [n_tok, n_kv * 256] bf16
    uint64_t gate_f32,     // [n_tok, n_heads * 256] f32
    uint64_t tiles,        // [n_tiles] Q35AttnTile (up to 16 query tokens/tile)
    uint32_t n_tiles,
    uint32_t n_heads,
    uint32_t n_kv,
    uint32_t is_causal,    // 0 = bidirectional (SenseNova-4B), 1 = causal
    float attn_scale,
    uint64_t out_f32       // [n_tok, n_heads * 256] f32
);

// Gather selected token rows [n_rows, d] from [n_tok, d].
int32_t loopy_cuda_q35_gather_rows_f32(
    uint64_t stream,
    uint64_t src,          // [n_tok, d] f32
    uint64_t row_indices,  // [n_rows] u32
    uint64_t dst,          // [n_rows, d] f32
    uint32_t n_rows,
    uint32_t d
);

// Scatter vision embeddings [n_vis_tok, d] into hidden buffer [n_tok, d] at token positions.
int32_t loopy_cuda_q35_scatter_rows_f32(
    uint64_t stream,
    uint64_t src_vis,      // [n_vis_tok, d] f32
    uint64_t dst_indices,  // [n_vis_tok] u32
    uint64_t dst,          // [n_tok, d] f32
    uint32_t n_vis_tok,
    uint32_t d
);

// Exact FP32 classifier readout: logits[r, c] = dot(normed_h[r], cls_w[c]) for [n_rows, num_classes].
int32_t loopy_cuda_q35_cls_logits_f32(
    uint64_t stream,
    uint64_t normed_h,     // [n_rows, d] f32
    uint64_t cls_w,        // [num_classes, d] f32
    uint64_t logits_out,   // [n_rows, num_classes] f32
    uint32_t n_rows,
    uint32_t num_classes,
    uint32_t d
);

// Exact FP32 ScalarHead localization readout:
// LayerNorm(eps=1e-5) -> Linear(slots * hidden -> width) -> SiLU -> Linear(width -> 1) -> Sigmoid.
// When slots == 1, writes `n_rows` scalars; when slots > 1, writes `n_rows / slots` scalars.
int32_t loopy_cuda_q35_scalar_head_f32(
    uint64_t stream,
    uint64_t states,       // [n_rows, hidden] f32
    uint64_t norm_w,       // [hidden] f32
    uint64_t norm_b,       // [hidden] f32
    uint64_t in_w,         // [width, slots * hidden] f32
    uint64_t in_b,         // [width] f32
    uint64_t out_w,        // [width] f32
    float out_b,
    uint64_t normed_tmp,   // [n_rows, hidden] f32 scratch
    uint64_t out_f32,      // [out_count] f32
    uint32_t n_rows,
    uint32_t hidden,
    uint32_t slots,
    uint32_t width
);

#ifdef __cplusplus
}
#endif
