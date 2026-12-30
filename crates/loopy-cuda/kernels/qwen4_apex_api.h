// C ABI for Qwen4-Apex extreme CUDA kernels (qwen4_apex.cu).
// - Paged QSA KV Cache (FP16 / FP8_64 / NF4_64) + 16-tok k_raw ring + FP16 paged k_pool
// - Arbitrary-batch (C=1..128+) Paged GQA-8 Dense & Sparse Attention (0 atomics, 100% deterministic)
// - Optional BF16 GDN recurrent state (FP32 compute, 2x less VRAM & 2x less HBM bandwidth)
// - GPU L2 Multinomial / Top-K / Top-P / Min-P / Repetition-Penalty + JSON Schema Bitmask Sampler
// - GPU L2 Lossless Speculative Rejection Sampling (unlocks MTP & DFlash2 at temp > 0)
// - Native 0-Decode Decision Engine (Sparse Gather + exact 248K-vocab LogSumExp / Entropy calibration)
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define Q4A_PAGE_TOKENS 256u
#define Q4A_KRAW_RING_CAP 32u
#define Q4A_KPOOL_PER_PAGE 64u   // 256 / 4

#define Q4A_KV_FMT_FP16   0u
#define Q4A_KV_FMT_FP8_64 1u
#define Q4A_KV_FMT_NF4_64 2u

#define Q4A_MAX_DECIDE_LABELS 16u
#define Q4A_MAX_LABEL_VARS    8u

typedef struct {
    float temp;
    float top_p;
    float min_p;
    uint32_t top_k;
    float rng_u;
    float rep_penalty;    // 1.0 = disabled
    float freq_penalty;   // 0.0 = disabled
    float pres_penalty;   // 0.0 = disabled
    int32_t mask_row;     // -1 = unconstrained; >= 0 = row index in logit_masks
    uint32_t hist_offset; // start offset in flat hist_tokens array
    uint32_t hist_len;    // number of history tokens for penalties (0 = none)
    uint32_t pad;
} Q4aSampleParam;

typedef struct {
    uint32_t n_labels;
    float temperature;
    uint32_t cand_counts[Q4A_MAX_DECIDE_LABELS];
    uint32_t cand_ids[Q4A_MAX_DECIDE_LABELS * Q4A_MAX_LABEL_VARS];
} Q4aDecideSpec;

typedef struct {
    uint32_t best_label;
    uint32_t top_vocab_token;
    float top_vocab_prob;
    float label_mass;
    float vocab_entropy;
    float label_entropy;
    float margin;
    float pad;
    float raw_probs[Q4A_MAX_DECIDE_LABELS];
    float norm_probs[Q4A_MAX_DECIDE_LABELS];
} Q4aDecideResult;

// 1. Paged QSA QK-Norm + Partial IMRoPE + Quantized KV Write (FP16 / FP8_64 / NF4_64).
int32_t loopy_cuda_q4a_qsa_kvwrite_paged(
    uint64_t stream,
    uint64_t q_full,
    uint64_t k_in,
    uint64_t v_in,
    uint64_t q_norm,
    uint64_t k_norm,
    uint64_t kv_k_data,
    uint64_t kv_k_scales,
    uint64_t kv_v_data,
    uint64_t kv_v_scales,
    uint32_t kv_fmt,
    uint64_t page_table,      // [max_slots, max_pages] u32 (0 = contiguous single-slot)
    uint32_t max_pages,
    uint32_t imm_slot,
    uint32_t n_tok,
    uint32_t n_heads,
    uint32_t n_kv,
    uint32_t head_dim,
    uint32_t rope_dim,
    float rope_theta,
    float eps,
    uint32_t imm_start_pos,
    uint64_t state,           // DeviceStepState* or 0
    int32_t indirect_pos,
    uint64_t batch_pos,       // [n_tok] u32 or 0
    uint64_t batch_slots,     // [n_tok] u32 or 0
    uint64_t q_out,
    uint64_t gate_out,
    uint32_t qkv_stride,
    uint64_t mrope_pos_3d,      // [mrope_pos_len * 3] i32 (pt, ph, pw) or 0
    uint32_t mrope_pos_len,
    uint64_t slot_mrope_deltas  // [max_slots] i32 or 0
);

// 2. Compact 16-tok k_raw ring + Paged FP16 k_pool updater (race-free for prefill & decode!).
int32_t loopy_cuda_q4a_qsa_indexer_update_paged(
    uint64_t stream,
    uint64_t k_raw_in,
    uint64_t indexer_k_norm,
    uint64_t k_raw_ring,      // [max_slots, 16, idx_head_dim] f32
    uint64_t k_pool_pages,    // [num_pages, 64, idx_head_dim] f16
    uint64_t page_table,      // [max_slots, max_pages] u32 (0 = contiguous)
    uint32_t max_pages,
    uint32_t imm_slot,
    uint32_t n_tok,
    uint32_t indexer_head_dim,
    uint32_t kpool,
    uint32_t rope_dim,
    float rope_theta,
    float eps,
    uint32_t imm_start_pos,
    uint64_t state,
    int32_t indirect_pos,
    uint64_t batch_pos,
    uint64_t batch_slots,
    uint64_t mrope_pos_3d,
    uint32_t mrope_pos_len,
    uint64_t slot_mrope_deltas
);

// 3. Paged FP16 Lightning Indexer block scorer -> writes block_scores [n_tok, max_blocks] f32.
int32_t loopy_cuda_q4a_qsa_indexer_score_paged(
    uint64_t stream,
    uint64_t q_idx_in,
    uint64_t indexer_q_norm,
    uint64_t k_pool_pages,    // [num_pages, 64, idx_head_dim] f16
    uint64_t page_table,      // [max_slots, max_pages] u32 (0 = contiguous)
    uint32_t max_pages,
    uint32_t imm_slot,
    uint32_t n_tok,
    uint32_t indexer_n_heads,
    uint32_t indexer_head_dim,
    uint32_t kpool,
    uint32_t n_top_pool,
    uint32_t rope_dim,
    float rope_theta,
    float eps,
    uint32_t imm_start_pos,
    uint64_t state,
    int32_t indirect_pos,
    uint64_t batch_pos,
    uint64_t batch_slots,
    uint32_t max_blocks,
    uint64_t block_scores,
    uint64_t mrope_pos_3d,
    uint32_t mrope_pos_len,
    uint64_t slot_mrope_deltas
);

// 3b. Deterministic 8-bit radix top-K block selector (mirrors qwen4_ops.cu, exported standalone).
int32_t loopy_cuda_q4a_qsa_indexer_select_topk(
    uint64_t stream,
    uint64_t block_scores,    // [n_tok, max_blocks] f32
    uint32_t n_tok,
    uint32_t kpool,
    uint32_t n_top_pool,
    uint32_t max_blocks,
    uint32_t imm_start_pos,
    uint64_t state,
    int32_t indirect_pos,
    uint64_t batch_pos,
    uint64_t top_blocks       // [n_tok, n_top_pool] i32
);

// 4. Paged Quantized GQA-8 Attention (Dense or Sparse, FP16 / FP8_64 / NF4_64, n_tok=1..2048).
// Uses deterministic Split-K merge when n_splits > 1 (using caller partial_o/partial_ml),
// or single-launch direct gated output when n_splits == 1. Zero atomics!
int32_t loopy_cuda_q4a_qsa_attn_gqa8_paged(
    uint64_t stream,
    uint64_t q_attn,
    uint64_t kv_k_data,
    uint64_t kv_k_scales,
    uint64_t kv_v_data,
    uint64_t kv_v_scales,
    uint32_t kv_fmt,
    uint64_t page_table,      // [max_slots, max_pages] u32 (0 = contiguous)
    uint32_t max_pages,
    uint32_t imm_slot,
    uint64_t top_blocks,      // [n_tok, n_top_pool] i32 (0 = dense)
    uint32_t use_sparse,
    uint32_t n_tok,
    uint32_t n_heads,
    uint32_t n_kv,
    uint32_t head_dim,
    uint32_t kpool,
    uint32_t n_top_pool,
    uint32_t n_splits,
    float attn_scale,
    uint32_t imm_start_pos,
    uint64_t state,
    int32_t indirect_pos,
    int32_t tree3_mode,
    uint64_t batch_pos,
    uint64_t batch_slots,
    uint64_t partial_o,       // [n_tok, n_heads, n_splits, head_dim] f32 (used if n_splits > 1)
    uint64_t partial_ml,      // [n_tok, n_heads, n_splits, 2] f32 (used if n_splits > 1)
    uint64_t attn_out,
    uint64_t gate
);

// 5. BF16-state GDN Recurrence + Fused Gated RMSNorm (FP32 compute, BF16 HBM state: 2x VRAM & BW).
int32_t loopy_cuda_q4a_gdn_recurrence_bf16_batched(
    uint64_t stream,
    uint64_t q,
    uint64_t k,
    uint64_t v,
    uint64_t g,
    uint64_t beta,
    uint64_t ssm_state_bf16,  // [max_slots, h_v, 128, 128] bf16
    uint32_t n_tok,
    uint32_t h_k,
    uint32_t h_v,
    uint64_t batch_slots,
    uint64_t batch_state_stride,
    uint64_t out,
    uint64_t z,
    uint32_t z_stride,
    uint32_t z_offset,
    uint64_t ssm_norm,
    float eps
);

int32_t loopy_cuda_q4a_gdn_prefill_bf16(
    uint64_t stream,
    uint64_t q,
    uint64_t k,
    uint64_t v,
    uint64_t g,
    uint64_t beta,
    uint64_t ssm_state_bf16,  // [h_v, 128, 128] bf16 (single slot)
    uint32_t n_tok,
    uint32_t h_k,
    uint32_t h_v,
    uint64_t out,
    uint64_t z,
    uint32_t z_stride,
    uint32_t z_offset,
    uint64_t ssm_norm,
    float eps
);

// 6. GPU L2 Multinomial / Greedy / Bitmask / Penalty Sampler over [n_tok, vocab] f32 logits.
int32_t loopy_cuda_q4a_sample_logits(
    uint64_t stream,
    uint64_t logits,          // [n_tok, vocab] f32
    uint32_t n_tok,
    uint32_t vocab,
    uint64_t params,          // [n_tok] Q4aSampleParam (0 = greedy all)
    uint64_t logit_masks,     // [n_mask_rows, mask_stride] u32 or 0
    uint32_t mask_stride,
    uint64_t hist_tokens,     // flat u32 history buffer or 0
    uint64_t out_tokens       // [n_tok] u32
);

// 7. GPU L2 Lossless Speculative Rejection Sampling for MTP / DFlash2 at temp > 0.
// Evaluates target logits [k_draft + 1, vocab] against draft_tokens[0..k_draft-1] and
// draft_probs[0..k_draft-1] under sampling param `param` + SplitMix uniforms `u_acc`/`u_draw`.
// Writes `out_accept_flags[0..k_draft-1]` (0/1) and `out_draw_tokens[0..k_draft]` (residual/bonus).
int32_t loopy_cuda_q4a_spec_verify_sample(
    uint64_t stream,
    uint64_t logits,            // [k_draft + 1, vocab] f32
    uint32_t k_draft,
    uint32_t vocab,
    uint64_t draft_tokens,      // [k_draft] u32
    uint64_t draft_probs,       // [k_draft] f32 (use 1.0f for greedy draft)
    uint64_t param,             // 1x Q4aSampleParam
    uint64_t u_acc,             // [k_draft] f32 in [0, 1)
    uint64_t u_draw,            // [k_draft + 1] f32 in [0, 1)
    uint64_t logit_masks,       // optional [k_draft + 1, mask_stride] u32 or 0
    uint32_t mask_stride,
    uint64_t hist_tokens,
    uint64_t out_accept_flags,  // [k_draft] u32
    uint64_t out_draw_tokens    // [k_draft + 1] u32
);

// 8. Native 0-Decode Decision Engine helpers: Sparse Row Gather + L2 Exact 248K-Vocab Prob Calibration.
int32_t loopy_cuda_q4a_gather_rows_f32(
    uint64_t stream,
    uint64_t src,
    uint64_t row_indices,     // [n_req] u32
    uint64_t dst,
    uint32_t n_req,
    uint32_t d
);

int32_t loopy_cuda_q4a_decide_probs(
    uint64_t stream,
    uint64_t logits,          // [n_req, vocab] f32
    uint64_t specs,           // [n_req] Q4aDecideSpec
    uint64_t out_results,     // [n_req] Q4aDecideResult
    uint32_t n_req,
    uint32_t vocab
);

// 9. Paged QSA KV page copy (CoW split for 16-token sub-page prefix cache).
int32_t loopy_cuda_q4a_copy_qsa_page(
    uint64_t stream,
    uint64_t buf,
    uint64_t dst_page,
    uint64_t src_page,
    uint64_t page_bytes
);

// 10. GPU L2 Full-Distribution (p/q) Lossless Speculative Rejection Sampling.
// Supports Mode A (sparse top-K q: q_cand_ids + q_cand_probs + q_cand_k <= 64, e.g. DFlash2),
// Mode B (full-vocab draft_logits [k_draft, vocab], e.g. MTP blk.40), or Mode C (one-hot fallback).
int32_t loopy_cuda_q4a_spec_verify_sample_pq(
    uint64_t stream,
    uint64_t target_logits,     // [k_draft + 1, vocab] f32
    uint32_t k_draft,
    uint32_t vocab,
    uint64_t draft_tokens,      // [k_draft] u32
    uint64_t q_cand_ids,        // optional [k_draft, q_cand_k] u32 (0 = unused)
    uint64_t q_cand_probs,      // optional [k_draft, q_cand_k] f32 (0 = unused)
    uint32_t q_cand_k,          // <= 64 (0 = unused)
    uint64_t draft_logits,      // optional [k_draft, vocab] f32 (0 = unused)
    uint64_t param,             // 1x Q4aSampleParam
    uint64_t u_acc,             // [k_draft] f32 in [0, 1)
    uint64_t u_draw,            // [k_draft + 1] f32 in [0, 1)
    uint64_t logit_masks,       // optional [k_draft + 1, mask_stride] u32 or 0
    uint32_t mask_stride,
    uint64_t hist_tokens,
    uint64_t out_accept_flags,  // [k_draft] u32
    uint64_t out_draw_tokens    // [k_draft + 1] u32
);

// 10b. 1-thread GPU state advance after MTP sampled draft token.
int32_t loopy_cuda_q4a_mtp_advance_state(
    uint64_t stream,
    uint64_t state,             // DeviceStepState*
    uint64_t sampled_tok_ptr,   // const uint32_t* (1 elem)
    uint32_t step_idx
);

// 11. Packed Ragged Batch Prefill Kernels (pack B multi-token slots into ONE 40-layer pass!).
int32_t loopy_cuda_q4a_ple_dilated_conv1d_add_ragged(
    uint64_t stream,
    uint64_t normed,            // [n_tok, channels] f32
    uint64_t gated,             // [n_tok, channels] f32
    uint64_t conv_w_f16,        // [channels, conv_kernel] f16
    uint64_t ple_conv_state,    // [max_slots, batch_state_stride] f32
    uint64_t seg_slots,         // [n_segs] u32
    uint64_t seg_offsets,       // [n_segs + 1] u32
    uint32_t n_segs,
    uint32_t channels,
    uint32_t conv_kernel,
    uint32_t dilation,
    uint64_t batch_state_stride,
    uint64_t res_hc,            // [n_tok, channels] f32 in-place
    uint64_t chk_state,         // optional [n_segs * chk_k, batch_state_stride] f32 or 0
    uint32_t chk_k
);

int32_t loopy_cuda_q4a_gdn_conv1d_silu_l2norm_ragged(
    uint64_t stream,
    uint64_t qkv_in,            // [n_tok, qkv_stride] f32
    uint32_t qkv_stride,
    uint64_t conv_w,            // [conv_ch, conv_kernel] f32
    uint64_t conv_state,        // [max_slots, batch_state_stride] f32
    uint64_t seg_slots,         // [n_segs] u32
    uint64_t seg_offsets,       // [n_segs + 1] u32
    uint32_t n_segs,
    uint32_t h_k,
    uint32_t h_v,
    uint32_t head_k_dim,
    uint32_t head_v_dim,
    uint32_t conv_kernel,
    float eps,
    uint64_t batch_state_stride,
    uint64_t q_out,
    uint64_t k_out,
    uint64_t v_out,
    uint64_t chk_state,
    uint32_t chk_k
);

int32_t loopy_cuda_q4a_gdn_prefill_ragged(
    uint64_t stream,
    uint64_t q,
    uint64_t k,
    uint64_t v,
    uint64_t g,
    uint64_t beta,
    uint64_t ssm_state,         // [max_slots, batch_state_stride] f32 or bf16
    uint32_t gdn_bf16,          // 0 = f32 state, 1 = bf16 state
    uint64_t seg_slots,         // [n_segs] u32
    uint64_t seg_offsets,       // [n_segs + 1] u32
    uint32_t n_segs,
    uint32_t n_tok,
    uint32_t h_k,
    uint32_t h_v,
    uint64_t batch_state_stride,
    uint64_t out,
    uint64_t z,
    uint32_t z_stride,
    uint32_t z_offset,
    uint64_t ssm_norm,
    float eps,
    uint64_t chk_state,
    uint32_t chk_k
);

int32_t loopy_cuda_q4a_qsa_indexer_update_ragged(
    uint64_t stream,
    uint64_t k_raw_in,          // [n_tok, indexer_head_dim] f32
    uint64_t indexer_k_norm,    // [indexer_head_dim] f32
    uint64_t k_raw_ring,        // [max_slots, 32, indexer_head_dim] f32
    uint64_t k_pool_pages,      // [num_pages, 64, indexer_head_dim] f16
    uint64_t page_table,        // [max_slots, max_pages] u32
    uint32_t max_pages,
    uint64_t seg_slots,         // [n_segs] u32
    uint64_t seg_offsets,       // [n_segs + 1] u32
    uint64_t seg_start_pos,     // [n_segs] u32
    uint32_t n_segs,
    uint32_t indexer_head_dim,
    uint32_t kpool,
    uint32_t rope_dim,
    float rope_theta,
    float eps,
    uint64_t mrope_pos_3d,
    uint32_t mrope_pos_len,
    uint64_t slot_mrope_deltas
);

// Zero-NCCL P2P Expert Parallelism helpers (Dir 9):
// 1. Pack x_f32 [n_tok, d] + shifted topk_experts (e - exp_offset) [n_tok, top_k] + topk_weights [n_tok, top_k]
//    into one contiguous 16B-aligned buffer for a single async transfer per layer.
int32_t loopy_cuda_q4a_p2p_pack_moe_in(
    uint64_t stream,
    uint64_t x_f32,
    uint64_t topk_experts_i32,
    uint64_t topk_weights_f32,
    uint32_t n_tok,
    uint32_t d,
    uint32_t top_k,
    int32_t exp_offset,
    uint64_t out_packed,
    uint32_t exp_byte_offset,
    uint32_t w_byte_offset
);

// 2. Vectorized float4 elementwise residual add: dst[i] += src[i].
int32_t loopy_cuda_q4a_vec_add_f32(
    uint64_t stream,
    uint64_t dst_f32,
    uint64_t src_f32,
    uint32_t n_elems
);

// 3. Fast BF16 & LL16 Tagged P2P / Pinned-Host Transport & Fused Reduce (`--tp 2` TP2+EP2):
int32_t loopy_cuda_q4a_p2p_pack_f32_to_bf16(
    uint64_t stream,
    uint64_t src_f32,
    uint64_t dst_bf16,
    uint32_t n_elems
);

int32_t loopy_cuda_q4a_p2p_unpack_bf16_to_f32(
    uint64_t stream,
    uint64_t src_bf16,
    uint64_t dst_f32,
    uint32_t n_elems
);

int32_t loopy_cuda_q4a_p2p_add_bf16_to_f32(
    uint64_t stream,
    uint64_t dst_f32,
    uint64_t src_bf16,
    uint32_t n_elems
);

int32_t loopy_cuda_q4a_p2p_ll16_send(
    uint64_t stream,
    uint64_t src_f32,
    uint64_t dst_ll16_peer,
    uint64_t seq_counter_dev,
    uint32_t n_elems
);

int32_t loopy_cuda_q4a_p2p_ll16_recv_to_f32(
    uint64_t stream,
    uint64_t src_ll16_local,
    uint64_t dst_f32,
    uint64_t seq_counter_dev,
    uint32_t n_elems,
    int32_t accum
);

#ifdef __cplusplus
}
#endif
