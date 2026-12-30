//! Rust FFI bindings for `qwen4_apex.cu` (Paged FP8/NF4 QSA KV, 16-tok k_raw ring,
//! arbitrary-batch Paged GQA-8 Attention, BF16 GDN state, GPU L2 Sampler, Lossless temp>0
//! Speculative Rejection Sampling, and Native 0-Decode `/v1/decide` Engine).

use crate::device::CudaStream;
use crate::error::{CudaError, Result};

pub const Q4A_PAGE_TOKENS: usize = 256;
pub const Q4A_KRAW_RING_CAP: usize = 32;
pub const Q4A_KPOOL_PER_PAGE: usize = 64;

pub const Q4A_KV_FMT_FP16: u32 = 0;
pub const Q4A_KV_FMT_FP8_64: u32 = 1;
pub const Q4A_KV_FMT_NF4_64: u32 = 2;

/// Flag OR'd into `mrope_pos_len` to index `mrope_pos_3d` by packed wave token index `tok`
/// instead of logical sequence position `pos` (enables packed ragged multimodal prefill!).
pub const Q4A_MROPE_BY_TOK_FLAG: u32 = 0x8000_0000;

pub const Q4A_MAX_DECIDE_LABELS: usize = 16;
pub const Q4A_MAX_LABEL_VARS: usize = 8;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q4aSampleParam {
    pub temp: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub top_k: u32,
    pub rng_u: f32,
    pub rep_penalty: f32,
    pub freq_penalty: f32,
    pub pres_penalty: f32,
    pub mask_row: i32,
    pub hist_offset: u32,
    pub hist_len: u32,
    pub pad: u32,
}

impl Default for Q4aSampleParam {
    fn default() -> Self {
        Self {
            temp: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            top_k: 0,
            rng_u: 0.5,
            rep_penalty: 1.0,
            freq_penalty: 0.0,
            pres_penalty: 0.0,
            mask_row: -1,
            hist_offset: 0,
            hist_len: 0,
            pad: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q4aDecideSpec {
    pub n_labels: u32,
    pub temperature: f32,
    pub cand_counts: [u32; Q4A_MAX_DECIDE_LABELS],
    pub cand_ids: [u32; Q4A_MAX_DECIDE_LABELS * Q4A_MAX_LABEL_VARS],
}

impl Default for Q4aDecideSpec {
    fn default() -> Self {
        Self {
            n_labels: 0,
            temperature: 1.0,
            cand_counts: [0; Q4A_MAX_DECIDE_LABELS],
            cand_ids: [0; Q4A_MAX_DECIDE_LABELS * Q4A_MAX_LABEL_VARS],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Q4aDecideResult {
    pub best_label: u32,
    pub top_vocab_token: u32,
    pub top_vocab_prob: f32,
    pub label_mass: f32,
    pub vocab_entropy: f32,
    pub label_entropy: f32,
    pub margin: f32,
    pub pad: f32,
    pub raw_probs: [f32; Q4A_MAX_DECIDE_LABELS],
    pub norm_probs: [f32; Q4A_MAX_DECIDE_LABELS],
}

impl Default for Q4aDecideResult {
    fn default() -> Self {
        Self {
            best_label: 0,
            top_vocab_token: 0,
            top_vocab_prob: 0.0,
            label_mass: 0.0,
            vocab_entropy: 0.0,
            label_entropy: 0.0,
            margin: 0.0,
            pad: 0.0,
            raw_probs: [0.0; Q4A_MAX_DECIDE_LABELS],
            norm_probs: [0.0; Q4A_MAX_DECIDE_LABELS],
        }
    }
}

extern "C" {
    fn loopy_cuda_q4a_qsa_kvwrite_paged(
        stream: u64,
        q_full: u64,
        k_in: u64,
        v_in: u64,
        q_norm: u64,
        k_norm: u64,
        kv_k_data: u64,
        kv_k_scales: u64,
        kv_v_data: u64,
        kv_v_scales: u64,
        kv_fmt: u32,
        page_table: u64,
        max_pages: u32,
        imm_slot: u32,
        n_tok: u32,
        n_heads: u32,
        n_kv: u32,
        head_dim: u32,
        rope_dim: u32,
        rope_theta: f32,
        eps: f32,
        imm_start_pos: u32,
        state: u64,
        indirect_pos: i32,
        batch_pos: u64,
        batch_slots: u64,
        q_out: u64,
        gate_out: u64,
        qkv_stride: u32,
        mrope_pos_3d: u64,
        mrope_pos_len: u32,
        slot_mrope_deltas: u64,
    ) -> i32;

    fn loopy_cuda_q4a_qsa_indexer_update_paged(
        stream: u64,
        k_raw_in: u64,
        indexer_k_norm: u64,
        k_raw_ring: u64,
        k_pool_pages: u64,
        page_table: u64,
        max_pages: u32,
        imm_slot: u32,
        n_tok: u32,
        indexer_head_dim: u32,
        kpool: u32,
        rope_dim: u32,
        rope_theta: f32,
        eps: f32,
        imm_start_pos: u32,
        state: u64,
        indirect_pos: i32,
        batch_pos: u64,
        batch_slots: u64,
        mrope_pos_3d: u64,
        mrope_pos_len: u32,
        slot_mrope_deltas: u64,
    ) -> i32;

    fn loopy_cuda_q4a_qsa_indexer_score_paged(
        stream: u64,
        q_idx_in: u64,
        indexer_q_norm: u64,
        k_pool_pages: u64,
        page_table: u64,
        max_pages: u32,
        imm_slot: u32,
        n_tok: u32,
        indexer_n_heads: u32,
        indexer_head_dim: u32,
        kpool: u32,
        n_top_pool: u32,
        rope_dim: u32,
        rope_theta: f32,
        eps: f32,
        imm_start_pos: u32,
        state: u64,
        indirect_pos: i32,
        batch_pos: u64,
        batch_slots: u64,
        max_blocks: u32,
        block_scores: u64,
        mrope_pos_3d: u64,
        mrope_pos_len: u32,
        slot_mrope_deltas: u64,
    ) -> i32;

    fn loopy_cuda_q4a_qsa_indexer_select_topk(
        stream: u64,
        block_scores: u64,
        n_tok: u32,
        kpool: u32,
        n_top_pool: u32,
        max_blocks: u32,
        imm_start_pos: u32,
        state: u64,
        indirect_pos: i32,
        batch_pos: u64,
        top_blocks: u64,
    ) -> i32;

    fn loopy_cuda_q4a_qsa_attn_gqa8_paged(
        stream: u64,
        q_attn: u64,
        kv_k_data: u64,
        kv_k_scales: u64,
        kv_v_data: u64,
        kv_v_scales: u64,
        kv_fmt: u32,
        page_table: u64,
        max_pages: u32,
        imm_slot: u32,
        top_blocks: u64,
        use_sparse: u32,
        n_tok: u32,
        n_heads: u32,
        n_kv: u32,
        head_dim: u32,
        kpool: u32,
        n_top_pool: u32,
        n_splits: u32,
        attn_scale: f32,
        imm_start_pos: u32,
        state: u64,
        indirect_pos: i32,
        tree3_mode: i32,
        batch_pos: u64,
        batch_slots: u64,
        partial_o: u64,
        partial_ml: u64,
        attn_out: u64,
        gate: u64,
    ) -> i32;

    fn loopy_cuda_q4a_gdn_recurrence_bf16_batched(
        stream: u64,
        q: u64,
        k: u64,
        v: u64,
        g: u64,
        beta: u64,
        ssm_state_bf16: u64,
        n_tok: u32,
        h_k: u32,
        h_v: u32,
        batch_slots: u64,
        batch_state_stride: u64,
        out: u64,
        z: u64,
        z_stride: u32,
        z_offset: u32,
        ssm_norm: u64,
        eps: f32,
    ) -> i32;

    fn loopy_cuda_q4a_gdn_prefill_bf16(
        stream: u64,
        q: u64,
        k: u64,
        v: u64,
        g: u64,
        beta: u64,
        ssm_state_bf16: u64,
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

    fn loopy_cuda_q4a_sample_logits(
        stream: u64,
        logits: u64,
        n_tok: u32,
        vocab: u32,
        params: u64,
        logit_masks: u64,
        mask_stride: u32,
        hist_tokens: u64,
        out_tokens: u64,
    ) -> i32;

    fn loopy_cuda_q4a_spec_verify_sample(
        stream: u64,
        logits: u64,
        k_draft: u32,
        vocab: u32,
        draft_tokens: u64,
        draft_probs: u64,
        param: u64,
        u_acc: u64,
        u_draw: u64,
        logit_masks: u64,
        mask_stride: u32,
        hist_tokens: u64,
        out_accept_flags: u64,
        out_draw_tokens: u64,
    ) -> i32;

    fn loopy_cuda_q4a_gather_rows_f32(
        stream: u64,
        src: u64,
        row_indices: u64,
        dst: u64,
        n_req: u32,
        d: u32,
    ) -> i32;

    fn loopy_cuda_q4a_decide_probs(
        stream: u64,
        logits: u64,
        specs: u64,
        out_results: u64,
        n_req: u32,
        vocab: u32,
    ) -> i32;

    fn loopy_cuda_q4a_copy_qsa_page(
        stream: u64,
        buf: u64,
        dst_page: u64,
        src_page: u64,
        page_bytes: u64,
    ) -> i32;

    fn loopy_cuda_q4a_spec_verify_sample_pq(
        stream: u64,
        target_logits: u64,
        k_draft: u32,
        vocab: u32,
        draft_tokens: u64,
        q_cand_ids: u64,
        q_cand_probs: u64,
        q_cand_k: u32,
        draft_logits: u64,
        param: u64,
        u_acc: u64,
        u_draw: u64,
        logit_masks: u64,
        mask_stride: u32,
        hist_tokens: u64,
        out_accept_flags: u64,
        out_draw_tokens: u64,
    ) -> i32;

    fn loopy_cuda_q4a_mtp_advance_state(
        stream: u64,
        state: u64,
        sampled_tok_ptr: u64,
        step_idx: u32,
    ) -> i32;

    fn loopy_cuda_q4a_ple_dilated_conv1d_add_ragged(
        stream: u64,
        normed: u64,
        gated: u64,
        conv_w_f16: u64,
        ple_conv_state: u64,
        seg_slots: u64,
        seg_offsets: u64,
        n_segs: u32,
        channels: u32,
        conv_kernel: u32,
        dilation: u32,
        batch_state_stride: u64,
        res_hc: u64,
        chk_state: u64,
        chk_k: u32,
    ) -> i32;

    fn loopy_cuda_q4a_gdn_conv1d_silu_l2norm_ragged(
        stream: u64,
        qkv_in: u64,
        qkv_stride: u32,
        conv_w: u64,
        conv_state: u64,
        seg_slots: u64,
        seg_offsets: u64,
        n_segs: u32,
        h_k: u32,
        h_v: u32,
        head_k_dim: u32,
        head_v_dim: u32,
        conv_kernel: u32,
        eps: f32,
        batch_state_stride: u64,
        q_out: u64,
        k_out: u64,
        v_out: u64,
        chk_state: u64,
        chk_k: u32,
    ) -> i32;

    fn loopy_cuda_q4a_gdn_prefill_ragged(
        stream: u64,
        q: u64,
        k: u64,
        v: u64,
        g: u64,
        beta: u64,
        ssm_state: u64,
        gdn_bf16: u32,
        seg_slots: u64,
        seg_offsets: u64,
        n_segs: u32,
        n_tok: u32,
        h_k: u32,
        h_v: u32,
        batch_state_stride: u64,
        out: u64,
        z: u64,
        z_stride: u32,
        z_offset: u32,
        ssm_norm: u64,
        eps: f32,
        chk_state: u64,
        chk_k: u32,
    ) -> i32;

    fn loopy_cuda_q4a_qsa_indexer_update_ragged(
        stream: u64,
        k_raw_in: u64,
        indexer_k_norm: u64,
        k_raw_ring: u64,
        k_pool_pages: u64,
        page_table: u64,
        max_pages: u32,
        seg_slots: u64,
        seg_offsets: u64,
        seg_start_pos: u64,
        n_segs: u32,
        indexer_head_dim: u32,
        kpool: u32,
        rope_dim: u32,
        rope_theta: f32,
        eps: f32,
        mrope_pos_3d: u64,
        mrope_pos_len: u32,
        slot_mrope_deltas: u64,
    ) -> i32;

    fn loopy_cuda_q4a_p2p_pack_moe_in(
        stream: u64,
        x_f32: u64,
        topk_experts_i32: u64,
        topk_weights_f32: u64,
        n_tok: u32,
        d: u32,
        top_k: u32,
        exp_offset: i32,
        out_packed: u64,
        exp_byte_offset: u32,
        w_byte_offset: u32,
    ) -> i32;

    fn loopy_cuda_q4a_vec_add_f32(
        stream: u64,
        dst_f32: u64,
        src_f32: u64,
        n_elems: u32,
    ) -> i32;

    fn loopy_cuda_q4a_p2p_pack_f32_to_bf16(
        stream: u64,
        src_f32: u64,
        dst_bf16: u64,
        n_elems: u32,
    ) -> i32;

    fn loopy_cuda_q4a_p2p_pack_and_snap_f32_to_bf16(
        stream: u64,
        src_f32: u64,
        dst_bf16: u64,
        n_elems: u32,
    ) -> i32;

    fn loopy_cuda_q4a_p2p_unpack_bf16_to_f32(
        stream: u64,
        src_bf16: u64,
        dst_f32: u64,
        n_elems: u32,
    ) -> i32;

    fn loopy_cuda_q4a_p2p_add_bf16_to_f32(
        stream: u64,
        dst_f32: u64,
        src_bf16: u64,
        n_elems: u32,
    ) -> i32;

    fn loopy_cuda_q4a_p2p_ll16_send(
        stream: u64,
        src_f32: u64,
        dst_ll16_peer: u64,
        seq_counter_dev: u64,
        n_elems: u32,
    ) -> i32;

    fn loopy_cuda_q4a_p2p_ll16_send_and_snap(
        stream: u64,
        src_f32: u64,
        dst_ll16_peer: u64,
        seq_counter_dev: u64,
        n_elems: u32,
    ) -> i32;

    fn loopy_cuda_q4a_p2p_ll16_recv_to_f32(
        stream: u64,
        src_ll16_local: u64,
        dst_f32: u64,
        seq_counter_dev: u64,
        n_elems: u32,
        accum: i32,
    ) -> i32;
}

#[inline]
fn chk(code: i32, op: &'static str) -> Result<()> {
    if code == 0 {
        Ok(())
    } else {
        Err(CudaError::Runtime {
            code,
            message: format!("{op} failed"),
        })
    }
}

#[allow(clippy::too_many_arguments)]
pub fn qsa_kvwrite_paged(
    stream: &CudaStream,
    q_full: u64,
    k_in: u64,
    v_in: u64,
    q_norm: u64,
    k_norm: u64,
    kv_k_data: u64,
    kv_k_scales: u64,
    kv_v_data: u64,
    kv_v_scales: u64,
    kv_fmt: u32,
    page_table: u64,
    max_pages: u32,
    imm_slot: u32,
    n_tok: u32,
    n_heads: u32,
    n_kv: u32,
    head_dim: u32,
    rope_dim: u32,
    rope_theta: f32,
    eps: f32,
    imm_start_pos: u32,
    state: u64,
    indirect_pos: i32,
    batch_pos: u64,
    batch_slots: u64,
    q_out: u64,
    gate_out: u64,
    qkv_stride: u32,
) -> Result<()> {
    qsa_kvwrite_paged_mrope(
        stream, q_full, k_in, v_in, q_norm, k_norm, kv_k_data, kv_k_scales, kv_v_data,
        kv_v_scales, kv_fmt, page_table, max_pages, imm_slot, n_tok, n_heads, n_kv, head_dim,
        rope_dim, rope_theta, eps, imm_start_pos, state, indirect_pos, batch_pos, batch_slots,
        q_out, gate_out, qkv_stride, 0, 0, 0,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn qsa_kvwrite_paged_mrope(
    stream: &CudaStream,
    q_full: u64,
    k_in: u64,
    v_in: u64,
    q_norm: u64,
    k_norm: u64,
    kv_k_data: u64,
    kv_k_scales: u64,
    kv_v_data: u64,
    kv_v_scales: u64,
    kv_fmt: u32,
    page_table: u64,
    max_pages: u32,
    imm_slot: u32,
    n_tok: u32,
    n_heads: u32,
    n_kv: u32,
    head_dim: u32,
    rope_dim: u32,
    rope_theta: f32,
    eps: f32,
    imm_start_pos: u32,
    state: u64,
    indirect_pos: i32,
    batch_pos: u64,
    batch_slots: u64,
    q_out: u64,
    gate_out: u64,
    qkv_stride: u32,
    mrope_pos_3d: u64,
    mrope_pos_len: u32,
    slot_mrope_deltas: u64,
) -> Result<()> {
    let rc = unsafe {
        loopy_cuda_q4a_qsa_kvwrite_paged(
            stream.raw(),
            q_full,
            k_in,
            v_in,
            q_norm,
            k_norm,
            kv_k_data,
            kv_k_scales,
            kv_v_data,
            kv_v_scales,
            kv_fmt,
            page_table,
            max_pages,
            imm_slot,
            n_tok,
            n_heads,
            n_kv,
            head_dim,
            rope_dim,
            rope_theta,
            eps,
            imm_start_pos,
            state,
            indirect_pos,
            batch_pos,
            batch_slots,
            q_out,
            gate_out,
            qkv_stride,
            mrope_pos_3d,
            mrope_pos_len,
            slot_mrope_deltas,
        )
    };
    chk(rc, "loopy_cuda_q4a_qsa_kvwrite_paged")
}

#[allow(clippy::too_many_arguments)]
pub fn qsa_indexer_update_paged(
    stream: &CudaStream,
    k_raw_in: u64,
    indexer_k_norm: u64,
    k_raw_ring: u64,
    k_pool_pages: u64,
    page_table: u64,
    max_pages: u32,
    imm_slot: u32,
    n_tok: u32,
    indexer_head_dim: u32,
    kpool: u32,
    rope_dim: u32,
    rope_theta: f32,
    eps: f32,
    imm_start_pos: u32,
    state: u64,
    indirect_pos: i32,
    batch_pos: u64,
    batch_slots: u64,
) -> Result<()> {
    qsa_indexer_update_paged_mrope(
        stream, k_raw_in, indexer_k_norm, k_raw_ring, k_pool_pages, page_table, max_pages,
        imm_slot, n_tok, indexer_head_dim, kpool, rope_dim, rope_theta, eps, imm_start_pos, state,
        indirect_pos, batch_pos, batch_slots, 0, 0, 0,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn qsa_indexer_update_paged_mrope(
    stream: &CudaStream,
    k_raw_in: u64,
    indexer_k_norm: u64,
    k_raw_ring: u64,
    k_pool_pages: u64,
    page_table: u64,
    max_pages: u32,
    imm_slot: u32,
    n_tok: u32,
    indexer_head_dim: u32,
    kpool: u32,
    rope_dim: u32,
    rope_theta: f32,
    eps: f32,
    imm_start_pos: u32,
    state: u64,
    indirect_pos: i32,
    batch_pos: u64,
    batch_slots: u64,
    mrope_pos_3d: u64,
    mrope_pos_len: u32,
    slot_mrope_deltas: u64,
) -> Result<()> {
    let rc = unsafe {
        loopy_cuda_q4a_qsa_indexer_update_paged(
            stream.raw(),
            k_raw_in,
            indexer_k_norm,
            k_raw_ring,
            k_pool_pages,
            page_table,
            max_pages,
            imm_slot,
            n_tok,
            indexer_head_dim,
            kpool,
            rope_dim,
            rope_theta,
            eps,
            imm_start_pos,
            state,
            indirect_pos,
            batch_pos,
            batch_slots,
            mrope_pos_3d,
            mrope_pos_len,
            slot_mrope_deltas,
        )
    };
    chk(rc, "loopy_cuda_q4a_qsa_indexer_update_paged")
}

#[allow(clippy::too_many_arguments)]
pub fn qsa_indexer_score_paged(
    stream: &CudaStream,
    q_idx_in: u64,
    indexer_q_norm: u64,
    k_pool_pages: u64,
    page_table: u64,
    max_pages: u32,
    imm_slot: u32,
    n_tok: u32,
    indexer_n_heads: u32,
    indexer_head_dim: u32,
    kpool: u32,
    n_top_pool: u32,
    rope_dim: u32,
    rope_theta: f32,
    eps: f32,
    imm_start_pos: u32,
    state: u64,
    indirect_pos: i32,
    batch_pos: u64,
    batch_slots: u64,
    max_blocks: u32,
    block_scores: u64,
) -> Result<()> {
    qsa_indexer_score_paged_mrope(
        stream, q_idx_in, indexer_q_norm, k_pool_pages, page_table, max_pages, imm_slot, n_tok,
        indexer_n_heads, indexer_head_dim, kpool, n_top_pool, rope_dim, rope_theta, eps,
        imm_start_pos, state, indirect_pos, batch_pos, batch_slots, max_blocks, block_scores,
        0, 0, 0,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn qsa_indexer_score_paged_mrope(
    stream: &CudaStream,
    q_idx_in: u64,
    indexer_q_norm: u64,
    k_pool_pages: u64,
    page_table: u64,
    max_pages: u32,
    imm_slot: u32,
    n_tok: u32,
    indexer_n_heads: u32,
    indexer_head_dim: u32,
    kpool: u32,
    n_top_pool: u32,
    rope_dim: u32,
    rope_theta: f32,
    eps: f32,
    imm_start_pos: u32,
    state: u64,
    indirect_pos: i32,
    batch_pos: u64,
    batch_slots: u64,
    max_blocks: u32,
    block_scores: u64,
    mrope_pos_3d: u64,
    mrope_pos_len: u32,
    slot_mrope_deltas: u64,
) -> Result<()> {
    let rc = unsafe {
        loopy_cuda_q4a_qsa_indexer_score_paged(
            stream.raw(),
            q_idx_in,
            indexer_q_norm,
            k_pool_pages,
            page_table,
            max_pages,
            imm_slot,
            n_tok,
            indexer_n_heads,
            indexer_head_dim,
            kpool,
            n_top_pool,
            rope_dim,
            rope_theta,
            eps,
            imm_start_pos,
            state,
            indirect_pos,
            batch_pos,
            batch_slots,
            max_blocks,
            block_scores,
            mrope_pos_3d,
            mrope_pos_len,
            slot_mrope_deltas,
        )
    };
    chk(rc, "loopy_cuda_q4a_qsa_indexer_score_paged")
}

#[allow(clippy::too_many_arguments)]
pub fn qsa_indexer_select_topk(
    stream: &CudaStream,
    block_scores: u64,
    n_tok: u32,
    kpool: u32,
    n_top_pool: u32,
    max_blocks: u32,
    imm_start_pos: u32,
    state: u64,
    indirect_pos: i32,
    batch_pos: u64,
    top_blocks: u64,
) -> Result<()> {
    let rc = unsafe {
        loopy_cuda_q4a_qsa_indexer_select_topk(
            stream.raw(),
            block_scores,
            n_tok,
            kpool,
            n_top_pool,
            max_blocks,
            imm_start_pos,
            state,
            indirect_pos,
            batch_pos,
            top_blocks,
        )
    };
    chk(rc, "loopy_cuda_q4a_qsa_indexer_select_topk")
}

#[allow(clippy::too_many_arguments)]
pub fn qsa_attn_gqa8_paged(
    stream: &CudaStream,
    q_attn: u64,
    kv_k_data: u64,
    kv_k_scales: u64,
    kv_v_data: u64,
    kv_v_scales: u64,
    kv_fmt: u32,
    page_table: u64,
    max_pages: u32,
    imm_slot: u32,
    top_blocks: u64,
    use_sparse: bool,
    n_tok: u32,
    n_heads: u32,
    n_kv: u32,
    head_dim: u32,
    kpool: u32,
    n_top_pool: u32,
    n_splits: u32,
    attn_scale: f32,
    imm_start_pos: u32,
    state: u64,
    indirect_pos: i32,
    tree3_mode: i32,
    batch_pos: u64,
    batch_slots: u64,
    partial_o: u64,
    partial_ml: u64,
    attn_out: u64,
    gate: u64,
) -> Result<()> {
    let rc = unsafe {
        loopy_cuda_q4a_qsa_attn_gqa8_paged(
            stream.raw(),
            q_attn,
            kv_k_data,
            kv_k_scales,
            kv_v_data,
            kv_v_scales,
            kv_fmt,
            page_table,
            max_pages,
            imm_slot,
            top_blocks,
            u32::from(use_sparse),
            n_tok,
            n_heads,
            n_kv,
            head_dim,
            kpool,
            n_top_pool,
            n_splits,
            attn_scale,
            imm_start_pos,
            state,
            indirect_pos,
            tree3_mode,
            batch_pos,
            batch_slots,
            partial_o,
            partial_ml,
            attn_out,
            gate,
        )
    };
    chk(rc, "loopy_cuda_q4a_qsa_attn_gqa8_paged")
}

#[allow(clippy::too_many_arguments)]
pub fn gdn_recurrence_bf16_batched(
    stream: &CudaStream,
    q: u64,
    k: u64,
    v: u64,
    g: u64,
    beta: u64,
    ssm_state_bf16: u64,
    n_tok: u32,
    h_k: u32,
    h_v: u32,
    batch_slots: u64,
    batch_state_stride: u64,
    out: u64,
    z: u64,
    z_stride: u32,
    z_offset: u32,
    ssm_norm: u64,
    eps: f32,
) -> Result<()> {
    let rc = unsafe {
        loopy_cuda_q4a_gdn_recurrence_bf16_batched(
            stream.raw(),
            q,
            k,
            v,
            g,
            beta,
            ssm_state_bf16,
            n_tok,
            h_k,
            h_v,
            batch_slots,
            batch_state_stride,
            out,
            z,
            z_stride,
            z_offset,
            ssm_norm,
            eps,
        )
    };
    chk(rc, "loopy_cuda_q4a_gdn_recurrence_bf16_batched")
}

#[allow(clippy::too_many_arguments)]
pub fn gdn_prefill_bf16(
    stream: &CudaStream,
    q: u64,
    k: u64,
    v: u64,
    g: u64,
    beta: u64,
    ssm_state_bf16: u64,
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
        loopy_cuda_q4a_gdn_prefill_bf16(
            stream.raw(),
            q,
            k,
            v,
            g,
            beta,
            ssm_state_bf16,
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
    chk(rc, "loopy_cuda_q4a_gdn_prefill_bf16")
}

#[allow(clippy::too_many_arguments)]
pub fn sample_logits(
    stream: &CudaStream,
    logits: u64,
    n_tok: u32,
    vocab: u32,
    params: u64,
    logit_masks: u64,
    mask_stride: u32,
    hist_tokens: u64,
    out_tokens: u64,
) -> Result<()> {
    let rc = unsafe {
        loopy_cuda_q4a_sample_logits(
            stream.raw(),
            logits,
            n_tok,
            vocab,
            params,
            logit_masks,
            mask_stride,
            hist_tokens,
            out_tokens,
        )
    };
    chk(rc, "loopy_cuda_q4a_sample_logits")
}

#[allow(clippy::too_many_arguments)]
pub fn spec_verify_sample(
    stream: &CudaStream,
    logits: u64,
    k_draft: u32,
    vocab: u32,
    draft_tokens: u64,
    draft_probs: u64,
    param: u64,
    u_acc: u64,
    u_draw: u64,
    logit_masks: u64,
    mask_stride: u32,
    hist_tokens: u64,
    out_accept_flags: u64,
    out_draw_tokens: u64,
) -> Result<()> {
    let rc = unsafe {
        loopy_cuda_q4a_spec_verify_sample(
            stream.raw(),
            logits,
            k_draft,
            vocab,
            draft_tokens,
            draft_probs,
            param,
            u_acc,
            u_draw,
            logit_masks,
            mask_stride,
            hist_tokens,
            out_accept_flags,
            out_draw_tokens,
        )
    };
    chk(rc, "loopy_cuda_q4a_spec_verify_sample")
}

pub fn gather_rows_f32(
    stream: &CudaStream,
    src: u64,
    row_indices: u64,
    dst: u64,
    n_req: u32,
    d: u32,
) -> Result<()> {
    let rc = unsafe { loopy_cuda_q4a_gather_rows_f32(stream.raw(), src, row_indices, dst, n_req, d) };
    chk(rc, "loopy_cuda_q4a_gather_rows_f32")
}

pub fn decide_probs(
    stream: &CudaStream,
    logits: u64,
    specs: u64,
    out_results: u64,
    n_req: u32,
    vocab: u32,
) -> Result<()> {
    let rc = unsafe {
        loopy_cuda_q4a_decide_probs(stream.raw(), logits, specs, out_results, n_req, vocab)
    };
    chk(rc, "loopy_cuda_q4a_decide_probs")
}

pub fn copy_qsa_page(
    stream: &CudaStream,
    buf: u64,
    dst_page: u64,
    src_page: u64,
    page_bytes: u64,
) -> Result<()> {
    let rc = unsafe {
        loopy_cuda_q4a_copy_qsa_page(stream.raw(), buf, dst_page, src_page, page_bytes)
    };
    chk(rc, "loopy_cuda_q4a_copy_qsa_page")
}

#[allow(clippy::too_many_arguments)]
pub fn spec_verify_sample_pq(
    stream: &CudaStream,
    target_logits: u64,
    k_draft: u32,
    vocab: u32,
    draft_tokens: u64,
    q_cand_ids: u64,
    q_cand_probs: u64,
    q_cand_k: u32,
    draft_logits: u64,
    param: u64,
    u_acc: u64,
    u_draw: u64,
    logit_masks: u64,
    mask_stride: u32,
    hist_tokens: u64,
    out_accept_flags: u64,
    out_draw_tokens: u64,
) -> Result<()> {
    let rc = unsafe {
        loopy_cuda_q4a_spec_verify_sample_pq(
            stream.raw(),
            target_logits,
            k_draft,
            vocab,
            draft_tokens,
            q_cand_ids,
            q_cand_probs,
            q_cand_k,
            draft_logits,
            param,
            u_acc,
            u_draw,
            logit_masks,
            mask_stride,
            hist_tokens,
            out_accept_flags,
            out_draw_tokens,
        )
    };
    chk(rc, "loopy_cuda_q4a_spec_verify_sample_pq")
}

pub fn mtp_advance_state(
    stream: &CudaStream,
    state: u64,
    sampled_tok_ptr: u64,
    step_idx: u32,
) -> Result<()> {
    let rc = unsafe {
        loopy_cuda_q4a_mtp_advance_state(stream.raw(), state, sampled_tok_ptr, step_idx)
    };
    chk(rc, "loopy_cuda_q4a_mtp_advance_state")
}

#[allow(clippy::too_many_arguments)]
pub fn ple_dilated_conv1d_add_ragged(
    stream: &CudaStream,
    normed: u64,
    gated: u64,
    conv_w_f16: u64,
    ple_conv_state: u64,
    seg_slots: u64,
    seg_offsets: u64,
    n_segs: u32,
    channels: u32,
    conv_kernel: u32,
    dilation: u32,
    batch_state_stride: u64,
    res_hc: u64,
) -> Result<()> {
    ple_dilated_conv1d_add_ragged_chk(
        stream, normed, gated, conv_w_f16, ple_conv_state, seg_slots, seg_offsets, n_segs,
        channels, conv_kernel, dilation, batch_state_stride, res_hc, 0, 0,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn ple_dilated_conv1d_add_ragged_chk(
    stream: &CudaStream,
    normed: u64,
    gated: u64,
    conv_w_f16: u64,
    ple_conv_state: u64,
    seg_slots: u64,
    seg_offsets: u64,
    n_segs: u32,
    channels: u32,
    conv_kernel: u32,
    dilation: u32,
    batch_state_stride: u64,
    res_hc: u64,
    chk_state: u64,
    chk_k: u32,
) -> Result<()> {
    let rc = unsafe {
        loopy_cuda_q4a_ple_dilated_conv1d_add_ragged(
            stream.raw(),
            normed,
            gated,
            conv_w_f16,
            ple_conv_state,
            seg_slots,
            seg_offsets,
            n_segs,
            channels,
            conv_kernel,
            dilation,
            batch_state_stride,
            res_hc,
            chk_state,
            chk_k,
        )
    };
    chk(rc, "loopy_cuda_q4a_ple_dilated_conv1d_add_ragged")
}

#[allow(clippy::too_many_arguments)]
pub fn gdn_conv1d_silu_l2norm_ragged(
    stream: &CudaStream,
    qkv_in: u64,
    qkv_stride: u32,
    conv_w: u64,
    conv_state: u64,
    seg_slots: u64,
    seg_offsets: u64,
    n_segs: u32,
    h_k: u32,
    h_v: u32,
    head_k_dim: u32,
    head_v_dim: u32,
    conv_kernel: u32,
    eps: f32,
    batch_state_stride: u64,
    q_out: u64,
    k_out: u64,
    v_out: u64,
) -> Result<()> {
    gdn_conv1d_silu_l2norm_ragged_chk(
        stream, qkv_in, qkv_stride, conv_w, conv_state, seg_slots, seg_offsets, n_segs,
        h_k, h_v, head_k_dim, head_v_dim, conv_kernel, eps, batch_state_stride, q_out, k_out,
        v_out, 0, 0,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gdn_conv1d_silu_l2norm_ragged_chk(
    stream: &CudaStream,
    qkv_in: u64,
    qkv_stride: u32,
    conv_w: u64,
    conv_state: u64,
    seg_slots: u64,
    seg_offsets: u64,
    n_segs: u32,
    h_k: u32,
    h_v: u32,
    head_k_dim: u32,
    head_v_dim: u32,
    conv_kernel: u32,
    eps: f32,
    batch_state_stride: u64,
    q_out: u64,
    k_out: u64,
    v_out: u64,
    chk_state: u64,
    chk_k: u32,
) -> Result<()> {
    let rc = unsafe {
        loopy_cuda_q4a_gdn_conv1d_silu_l2norm_ragged(
            stream.raw(),
            qkv_in,
            qkv_stride,
            conv_w,
            conv_state,
            seg_slots,
            seg_offsets,
            n_segs,
            h_k,
            h_v,
            head_k_dim,
            head_v_dim,
            conv_kernel,
            eps,
            batch_state_stride,
            q_out,
            k_out,
            v_out,
            chk_state,
            chk_k,
        )
    };
    chk(rc, "loopy_cuda_q4a_gdn_conv1d_silu_l2norm_ragged")
}

#[allow(clippy::too_many_arguments)]
pub fn gdn_prefill_ragged(
    stream: &CudaStream,
    q: u64,
    k: u64,
    v: u64,
    g: u64,
    beta: u64,
    ssm_state: u64,
    gdn_bf16: bool,
    seg_slots: u64,
    seg_offsets: u64,
    n_segs: u32,
    n_tok: u32,
    h_k: u32,
    h_v: u32,
    batch_state_stride: u64,
    out: u64,
    z: u64,
    z_stride: u32,
    z_offset: u32,
    ssm_norm: u64,
    eps: f32,
) -> Result<()> {
    gdn_prefill_ragged_chk(
        stream, q, k, v, g, beta, ssm_state, gdn_bf16, seg_slots, seg_offsets, n_segs, n_tok,
        h_k, h_v, batch_state_stride, out, z, z_stride, z_offset, ssm_norm, eps, 0, 0,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gdn_prefill_ragged_chk(
    stream: &CudaStream,
    q: u64,
    k: u64,
    v: u64,
    g: u64,
    beta: u64,
    ssm_state: u64,
    gdn_bf16: bool,
    seg_slots: u64,
    seg_offsets: u64,
    n_segs: u32,
    n_tok: u32,
    h_k: u32,
    h_v: u32,
    batch_state_stride: u64,
    out: u64,
    z: u64,
    z_stride: u32,
    z_offset: u32,
    ssm_norm: u64,
    eps: f32,
    chk_state: u64,
    chk_k: u32,
) -> Result<()> {
    let rc = unsafe {
        loopy_cuda_q4a_gdn_prefill_ragged(
            stream.raw(),
            q,
            k,
            v,
            g,
            beta,
            ssm_state,
            u32::from(gdn_bf16),
            seg_slots,
            seg_offsets,
            n_segs,
            n_tok,
            h_k,
            h_v,
            batch_state_stride,
            out,
            z,
            z_stride,
            z_offset,
            ssm_norm,
            eps,
            chk_state,
            chk_k,
        )
    };
    chk(rc, "loopy_cuda_q4a_gdn_prefill_ragged")
}

#[allow(clippy::too_many_arguments)]
pub fn qsa_indexer_update_ragged(
    stream: &CudaStream,
    k_raw_in: u64,
    indexer_k_norm: u64,
    k_raw_ring: u64,
    k_pool_pages: u64,
    page_table: u64,
    max_pages: u32,
    seg_slots: u64,
    seg_offsets: u64,
    seg_start_pos: u64,
    n_segs: u32,
    indexer_head_dim: u32,
    kpool: u32,
    rope_dim: u32,
    rope_theta: f32,
    eps: f32,
) -> Result<()> {
    qsa_indexer_update_ragged_mrope(
        stream, k_raw_in, indexer_k_norm, k_raw_ring, k_pool_pages, page_table, max_pages,
        seg_slots, seg_offsets, seg_start_pos, n_segs, indexer_head_dim, kpool, rope_dim,
        rope_theta, eps, 0, 0, 0,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn qsa_indexer_update_ragged_mrope(
    stream: &CudaStream,
    k_raw_in: u64,
    indexer_k_norm: u64,
    k_raw_ring: u64,
    k_pool_pages: u64,
    page_table: u64,
    max_pages: u32,
    seg_slots: u64,
    seg_offsets: u64,
    seg_start_pos: u64,
    n_segs: u32,
    indexer_head_dim: u32,
    kpool: u32,
    rope_dim: u32,
    rope_theta: f32,
    eps: f32,
    mrope_pos_3d: u64,
    mrope_pos_len: u32,
    slot_mrope_deltas: u64,
) -> Result<()> {
    let rc = unsafe {
        loopy_cuda_q4a_qsa_indexer_update_ragged(
            stream.raw(),
            k_raw_in,
            indexer_k_norm,
            k_raw_ring,
            k_pool_pages,
            page_table,
            max_pages,
            seg_slots,
            seg_offsets,
            seg_start_pos,
            n_segs,
            indexer_head_dim,
            kpool,
            rope_dim,
            rope_theta,
            eps,
            mrope_pos_3d,
            mrope_pos_len,
            slot_mrope_deltas,
        )
    };
    chk(rc, "loopy_cuda_q4a_qsa_indexer_update_ragged")
}

#[allow(clippy::too_many_arguments)]
pub fn p2p_pack_moe_in(
    stream: &CudaStream,
    x_f32: u64,
    topk_experts_i32: u64,
    topk_weights_f32: u64,
    n_tok: u32,
    d: u32,
    top_k: u32,
    exp_offset: i32,
    out_packed: u64,
    exp_byte_offset: u32,
    w_byte_offset: u32,
) -> Result<()> {
    let rc = unsafe {
        loopy_cuda_q4a_p2p_pack_moe_in(
            stream.raw(),
            x_f32,
            topk_experts_i32,
            topk_weights_f32,
            n_tok,
            d,
            top_k,
            exp_offset,
            out_packed,
            exp_byte_offset,
            w_byte_offset,
        )
    };
    chk(rc, "loopy_cuda_q4a_p2p_pack_moe_in")
}

pub fn vec_add_f32(stream: &CudaStream, dst_f32: u64, src_f32: u64, n_elems: u32) -> Result<()> {
    let rc = unsafe { loopy_cuda_q4a_vec_add_f32(stream.raw(), dst_f32, src_f32, n_elems) };
    chk(rc, "loopy_cuda_q4a_vec_add_f32")
}

pub fn p2p_pack_f32_to_bf16(
    stream: &CudaStream,
    src_f32: u64,
    dst_bf16: u64,
    n_elems: u32,
) -> Result<()> {
    let rc = unsafe {
        loopy_cuda_q4a_p2p_pack_f32_to_bf16(stream.raw(), src_f32, dst_bf16, n_elems)
    };
    chk(rc, "loopy_cuda_q4a_p2p_pack_f32_to_bf16")
}

pub fn p2p_pack_and_snap_f32_to_bf16(
    stream: &CudaStream,
    src_f32: u64,
    dst_bf16: u64,
    n_elems: u32,
) -> Result<()> {
    let rc = unsafe {
        loopy_cuda_q4a_p2p_pack_and_snap_f32_to_bf16(stream.raw(), src_f32, dst_bf16, n_elems)
    };
    chk(rc, "loopy_cuda_q4a_p2p_pack_and_snap_f32_to_bf16")
}

pub fn p2p_unpack_bf16_to_f32(
    stream: &CudaStream,
    src_bf16: u64,
    dst_f32: u64,
    n_elems: u32,
) -> Result<()> {
    let rc = unsafe {
        loopy_cuda_q4a_p2p_unpack_bf16_to_f32(stream.raw(), src_bf16, dst_f32, n_elems)
    };
    chk(rc, "loopy_cuda_q4a_p2p_unpack_bf16_to_f32")
}

pub fn p2p_add_bf16_to_f32(
    stream: &CudaStream,
    dst_f32: u64,
    src_bf16: u64,
    n_elems: u32,
) -> Result<()> {
    let rc =
        unsafe { loopy_cuda_q4a_p2p_add_bf16_to_f32(stream.raw(), dst_f32, src_bf16, n_elems) };
    chk(rc, "loopy_cuda_q4a_p2p_add_bf16_to_f32")
}

pub fn p2p_ll16_send(
    stream: &CudaStream,
    src_f32: u64,
    dst_ll16_peer: u64,
    seq_counter_dev: u64,
    n_elems: u32,
) -> Result<()> {
    let rc = unsafe {
        loopy_cuda_q4a_p2p_ll16_send(
            stream.raw(),
            src_f32,
            dst_ll16_peer,
            seq_counter_dev,
            n_elems,
        )
    };
    chk(rc, "loopy_cuda_q4a_p2p_ll16_send")
}

pub fn p2p_ll16_send_and_snap(
    stream: &CudaStream,
    src_f32: u64,
    dst_ll16_peer: u64,
    seq_counter_dev: u64,
    n_elems: u32,
) -> Result<()> {
    let rc = unsafe {
        loopy_cuda_q4a_p2p_ll16_send_and_snap(
            stream.raw(),
            src_f32,
            dst_ll16_peer,
            seq_counter_dev,
            n_elems,
        )
    };
    chk(rc, "loopy_cuda_q4a_p2p_ll16_send_and_snap")
}

pub fn p2p_ll16_recv_to_f32(
    stream: &CudaStream,
    src_ll16_local: u64,
    dst_f32: u64,
    seq_counter_dev: u64,
    n_elems: u32,
    accum: bool,
) -> Result<()> {
    let rc = unsafe {
        loopy_cuda_q4a_p2p_ll16_recv_to_f32(
            stream.raw(),
            src_ll16_local,
            dst_f32,
            seq_counter_dev,
            n_elems,
            i32::from(accum),
        )
    };
    chk(rc, "loopy_cuda_q4a_p2p_ll16_recv_to_f32")
}
