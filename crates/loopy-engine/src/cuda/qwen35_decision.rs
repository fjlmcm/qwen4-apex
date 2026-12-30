//! Packed Ragged Batch CUDA Runtime for Qwen3.5 Dense Hybrid / SenseNova-Decision-4B.
//!
//! Packs `C = 1..128+` heterogeneous text / image / video decision requests into ONE 32-layer
//! GPU pass with ZERO persistent KV-cache VRAM and ZERO persistent GDN-state VRAM:
//! - GQA-4 KV-Shared BF16 Tensor-Core Bidirectional/Causal FlashAttention-2 (`4×` less KV BW, `8–12×` compute)
//! - 2-Stage `BT=64` WY Tensor-Core Ragged GDN (`37.5 KiB` SMEM = 2 CTAs/SM) for segments `len >= 64`
//! - Packed `attn_qkv` and packed `ffn_gate_up` (`[18432, 2560]`) + fused interleaved SwiGLU
//! - Zero-bounce device-direct ViT (`encode_raw_media_to_device`) + GPU LRU visual cache
//! - Pinned host DMA staging + GPU exact FP32 readout (`[255, 2560]` `cls.output` + 4 `ScalarHead`s)
//! - 11 Discrete-Bucket Ragged CUDA Graphs (`192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 8192`)
//!   padded with zero-length dummy segments/tiles so `C=1..128` launches in ONE `cudaGraphLaunch`!

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use loopy_cuda::qwen35_decision::{
    q35_cls_logits_f32, q35_full_attn_prep_bf16, q35_full_attn_ragged_gated_f32,
    q35_gather_rows_f32, q35_gdn_beta_decay_f32, q35_gdn_conv1d_silu_l2norm_ragged,
    q35_gdn_prefill_ragged_wy_tc, q35_residual_add_f32, q35_rmsnorm_f32, q35_scalar_head_f32,
    q35_scatter_rows_f32, q35_silu_mul_f32, q35_swiglu_interleaved_f32, Q35AttnTile,
    Q35SegWyRange, Q35WyChunkDesc,
};
use loopy_cuda::{
    CudaBuffer, CudaDevice, CudaGraphExec, CudaKernels, CudaStream, GraphCapture, PinnedHostBuffer,
};

use super::qwen35_weights::{
    Qwen35AttnKind, Qwen35DecisionWeights, Qwen35FfnGateUpWeight, Qwen35FullAttnQkvWeight,
    Qwen35GdnBetaAlphaWeight, Qwen35GdnQkvGateWeight, Qwen35ScalarHeadWeights,
};
use super::qwen4_vision::CudaQwen4Vision;
use super::qwen4_weights::Qwen4MatrixWeight;
use crate::error::{EngineError, Result};
use crate::qwen4_mm::{build_qwen4_mrope_positions, Qwen4RawMedia};

/// 11 Discrete Ragged CUDA Graph token buckets covering `C=1` short prompts through `C=64+` & high-res multimodal.
pub const Q35_GRAPH_BUCKETS: [usize; 11] = [
    192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 8192,
];

#[inline]
fn bucket_shape_for_tokens(b_tok: usize) -> (usize, usize, usize, usize) {
    let b_segs = (b_tok / 12).clamp(16, 128);
    let b_tiles = (b_tok / 16) + b_segs;
    let b_wy = (b_tok / 64) + b_segs;
    let b_ro = (b_segs * 4).min(512);
    (b_segs, b_tiles, b_wy, b_ro)
}

#[inline]
fn select_q35_graph_bucket(
    n_tok: usize,
    n_segs: usize,
    n_tiles: usize,
    n_wy: usize,
    n_ro: usize,
) -> Option<(usize, usize, usize, usize, usize)> {
    if std::env::var("LOOPY_Q35_NO_GRAPH")
        .is_ok_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes"))
    {
        return None;
    }
    for &b_tok in &Q35_GRAPH_BUCKETS {
        if b_tok < n_tok {
            continue;
        }
        let (b_segs, b_tiles, b_wy, b_ro) = bucket_shape_for_tokens(b_tok);
        if n_segs <= b_segs && n_tiles <= b_tiles && n_wy <= b_wy && n_ro <= b_ro {
            return Some((b_tok, b_segs, b_tiles, b_wy, b_ro));
        }
    }
    None
}

#[derive(Debug, Clone)]
pub enum Qwen35DecisionTaskKind {
    /// Classification (`choice` / `score` / `noul`): reads the final token hidden state.
    Classification { n_classes: usize },
    /// Image bounding box: reads hidden states at the 4 marker positions (`<|bbox_x1|>..<|bbox_y2|>`).
    Bbox { marker_positions: [usize; 4] },
    /// Video temporal grounding: reads hidden states at the 2 marker positions (`<|time_start|>, <|time_end|>`).
    TemporalGrounding { marker_positions: [usize; 2] },
}

#[derive(Debug, Clone)]
pub struct Qwen35DecisionInput {
    pub tokens: Vec<u32>,
    pub media: Vec<Qwen4RawMedia>,
    pub task: Qwen35DecisionTaskKind,
}

#[derive(Debug, Clone)]
pub enum Qwen35DecisionOutput {
    Classification {
        logits: Vec<f32>,
        prompt_tokens: usize,
        wall_ms: f64,
    },
    Localization {
        coords: Vec<f32>,
        predicted_iou: f32,
        prompt_tokens: usize,
        wall_ms: f64,
    },
}

struct Q35Scratch {
    cap_tokens: usize,
    cap_segs: usize,
    cap_tiles: usize,
    cap_wy_chunks: usize,
    cap_readout: usize,
    cap_vis_tokens: usize,
    // Device metadata buffers
    tok_ids: Arc<CudaBuffer>,       // [cap_tokens] u32
    pos_3d: Arc<CudaBuffer>,        // [cap_tokens * 3] i32
    seg_offsets: Arc<CudaBuffer>,   // [cap_segs + 1] u32
    attn_tiles: Arc<CudaBuffer>,    // [cap_tiles] Q35AttnTile
    wy_chunks: Arc<CudaBuffer>,     // [cap_wy_chunks] Q35WyChunkDesc
    seg_wy_ranges: Arc<CudaBuffer>, // [cap_segs] Q35SegWyRange
    readout_idx: Arc<CudaBuffer>,   // [cap_readout] u32
    vis_idx: Arc<CudaBuffer>,       // [cap_vis_tokens] u32
    vis_emb: Arc<CudaBuffer>,       // [cap_vis_tokens * d] f32
    // Pinned host staging buffers (zero pageable DMA stalls!)
    host_tok_ids: PinnedHostBuffer,
    host_pos_3d: PinnedHostBuffer,
    host_seg_offsets: PinnedHostBuffer,
    host_attn_tiles: PinnedHostBuffer,
    host_wy_chunks: PinnedHostBuffer,
    host_seg_wy_ranges: PinnedHostBuffer,
    host_readout_idx: PinnedHostBuffer,
    host_vis_idx: PinnedHostBuffer,
    host_cls_logits: PinnedHostBuffer,
    host_loc_out: PinnedHostBuffer,
    host_readout_h: PinnedHostBuffer,
    // Trunk activation buffers
    h: Arc<CudaBuffer>,        // [cap_tokens * d] f32
    norm: Arc<CudaBuffer>,     // [cap_tokens * d] f32
    proj_out: Arc<CudaBuffer>, // [cap_tokens * d] f32
    // GDN scratch + 2-Stage BT=64 WY TC buffers
    qkvz: Arc<CudaBuffer>,     // [cap_tokens * (qkv_dim + z_dim)] f32
    ba: Arc<CudaBuffer>,       // [cap_tokens * 2 * h_v] f32
    beta: Arc<CudaBuffer>,     // [cap_tokens * h_v] f32
    g: Arc<CudaBuffer>,        // [cap_tokens * h_v] f32
    gdn_q: Arc<CudaBuffer>,    // [cap_tokens * h_k * head_k] f32
    gdn_k: Arc<CudaBuffer>,    // [cap_tokens * h_k * head_k] f32
    gdn_v: Arc<CudaBuffer>,    // [cap_tokens * h_v * head_v] f32
    gdn_out: Arc<CudaBuffer>,  // [cap_tokens * h_v * head_v] f32 (zeroed for graph padding)
    wy_w: Arc<CudaBuffer>,     // [cap_wy_chunks * h_v * 64 * 128] bf16
    wy_u: Arc<CudaBuffer>,     // [cap_wy_chunks * h_v * 64 * 128] f32
    wy_q_sc: Arc<CudaBuffer>,  // [cap_wy_chunks * h_v * 64 * 128] bf16
    wy_k_sc: Arc<CudaBuffer>,  // [cap_wy_chunks * h_v * 64 * 128] bf16
    wy_qk: Arc<CudaBuffer>,    // [cap_wy_chunks * h_v * 64 * 64]  bf16
    wy_g_end: Arc<CudaBuffer>, // [cap_wy_chunks * h_v]            f32
    // Full-Attention scratch (packed QKV + split fallback)
    qkv_packed: Arc<CudaBuffer>, // [cap_tokens * (2 * q_dim + 2 * kv_dim)] f32
    q_bf16: Arc<CudaBuffer>,     // [cap_tokens * q_dim] bf16
    k_bf16: Arc<CudaBuffer>,     // [cap_tokens * kv_dim] bf16
    v_bf16: Arc<CudaBuffer>,     // [cap_tokens * kv_dim] bf16
    attn_gate: Arc<CudaBuffer>,  // [cap_tokens * q_dim] f32
    attn_out: Arc<CudaBuffer>,   // [cap_tokens * q_dim] f32 (zeroed for graph padding)
    // Dense SwiGLU FFN scratch (packed [n_tok, 2*ff] + [n_tok, ff])
    ffn_gate_up: Arc<CudaBuffer>, // [cap_tokens * 2 * ff] f32
    ffn_mid: Arc<CudaBuffer>,     // [cap_tokens * ff] f32
    // GPU FP32 readout buffers
    readout_h: Arc<CudaBuffer>,      // [cap_readout * d] f32
    cls_logits_dev: Arc<CudaBuffer>, // [cap_readout * num_classes] f32
    loc_norm_tmp: Arc<CudaBuffer>,   // [cap_readout * d] f32
    loc_out_dev: Arc<CudaBuffer>,    // [cap_readout * 2] f32
}

pub struct CudaQwen35DecisionEngine {
    weights: Arc<Qwen35DecisionWeights>,
    vision: Option<CudaQwen4Vision>,
    device: CudaDevice,
    stream: CudaStream,
    kernels: CudaKernels,
    scratch: Option<Q35Scratch>,
    bucket_graphs: HashMap<usize, CudaGraphExec>,
}

impl CudaQwen35DecisionEngine {
    pub fn new(
        weights: Arc<Qwen35DecisionWeights>,
        vision: Option<CudaQwen4Vision>,
    ) -> Result<Self> {
        let device = weights.device().clone();
        let stream = CudaStream::new()?;
        let kernels = CudaKernels::new();
        kernels.qwen4_quant_warmup(&stream)?;
        Ok(Self {
            weights,
            vision,
            device,
            stream,
            kernels,
            scratch: None,
            bucket_graphs: HashMap::new(),
        })
    }

    pub fn weights(&self) -> &Arc<Qwen35DecisionWeights> {
        &self.weights
    }

    pub fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    pub fn vram_bytes(&self) -> u64 {
        self.weights.vram_bytes() + self.vision.as_ref().map_or(0, |v| v.vram_bytes())
    }

    fn ensure_scratch(
        &mut self,
        n_tokens: usize,
        n_segs: usize,
        n_tiles: usize,
        n_wy_chunks: usize,
        n_readout: usize,
        n_vis: usize,
    ) -> Result<()> {
        let need_full_realloc = match &self.scratch {
            None => true,
            Some(s) => {
                s.cap_tokens < n_tokens
                    || s.cap_segs < n_segs
                    || s.cap_tiles < n_tiles
                    || s.cap_wy_chunks < n_wy_chunks
                    || s.cap_readout < n_readout
            }
        };
        if !need_full_realloc {
            if let Some(ref mut s) = self.scratch {
                if s.cap_vis_tokens < n_vis {
                    self.stream.synchronize()?;
                    let cap_vis = n_vis.next_power_of_two().max(256);
                    let d = self.weights.config().hidden_size;
                    s.vis_idx = self
                        .device
                        .alloc_uninit(cap_vis * 4, Some("q35_vis_idx"))?;
                    s.vis_emb = self
                        .device
                        .alloc_uninit(cap_vis * d * 4, Some("q35_vis_emb"))?;
                    s.host_vis_idx = PinnedHostBuffer::alloc(cap_vis * 4)?;
                    s.cap_vis_tokens = cap_vis;
                }
            }
            return Ok(());
        }

        self.stream.synchronize()?;
        self.bucket_graphs.clear();
        let prev = self.scratch.take();
        // Size base trunk scratch to >= 8192 tokens once so all 11 Discrete-Bucket Ragged CUDA Graphs
        // share stable device pointers with zero invalidations across `192..=8192`!
        let (max_b_segs, max_b_tiles, max_b_wy, max_b_ro) = bucket_shape_for_tokens(8192);
        let cap_tokens = n_tokens
            .max(prev.as_ref().map_or(0, |s| s.cap_tokens))
            .max(8192)
            .next_power_of_two();
        let cap_segs = n_segs
            .max(prev.as_ref().map_or(0, |s| s.cap_segs))
            .max(max_b_segs)
            .next_power_of_two();
        let cap_tiles = n_tiles
            .max(prev.as_ref().map_or(0, |s| s.cap_tiles))
            .max(max_b_tiles)
            .next_power_of_two();
        let cap_wy_chunks = n_wy_chunks
            .max(prev.as_ref().map_or(0, |s| s.cap_wy_chunks))
            .max(max_b_wy)
            .next_power_of_two();
        let cap_readout = n_readout
            .max(prev.as_ref().map_or(0, |s| s.cap_readout))
            .max(max_b_ro)
            .next_power_of_two();
        let cap_vis_tokens = n_vis
            .max(prev.as_ref().map_or(0, |s| s.cap_vis_tokens))
            .max(1024)
            .next_power_of_two();
        drop(prev);

        let cfg = self.weights.config();
        let d = cfg.hidden_size;
        let ff = cfg.intermediate_size;
        let h_k = cfg.ssm_group_count;
        let h_v = cfg.ssm_time_step_rank;
        let head_k = cfg.ssm_state_size;
        let head_v = cfg.ssm_inner_size / h_v.max(1);
        let qkv_dim = 2 * h_k * head_k + h_v * head_v;
        let z_dim = h_v * head_v;
        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let n_cls = cfg.num_classes.max(255);

        let dev = &self.device;
        let tile_bytes = cap_tiles * std::mem::size_of::<Q35AttnTile>();
        let wy_desc_bytes = cap_wy_chunks * std::mem::size_of::<Q35WyChunkDesc>();
        let seg_wy_bytes = cap_segs * std::mem::size_of::<Q35SegWyRange>();

        self.scratch = Some(Q35Scratch {
            cap_tokens,
            cap_segs,
            cap_tiles,
            cap_wy_chunks,
            cap_readout,
            cap_vis_tokens,
            tok_ids: dev.alloc_zeroed(cap_tokens * 4, Some("q35_tok_ids"))?,
            pos_3d: dev.alloc_zeroed(cap_tokens * 3 * 4, Some("q35_pos_3d"))?,
            seg_offsets: dev.alloc_zeroed((cap_segs + 1) * 4, Some("q35_seg_off"))?,
            attn_tiles: dev.alloc_zeroed(tile_bytes, Some("q35_attn_tiles"))?,
            wy_chunks: dev.alloc_zeroed(wy_desc_bytes, Some("q35_wy_chunks"))?,
            seg_wy_ranges: dev.alloc_zeroed(seg_wy_bytes, Some("q35_seg_wy"))?,
            readout_idx: dev.alloc_zeroed(cap_readout * 4, Some("q35_ro_idx"))?,
            vis_idx: dev.alloc_uninit(cap_vis_tokens * 4, Some("q35_vis_idx"))?,
            vis_emb: dev.alloc_uninit(cap_vis_tokens * d * 4, Some("q35_vis_emb"))?,
            host_tok_ids: PinnedHostBuffer::alloc(cap_tokens * 4)?,
            host_pos_3d: PinnedHostBuffer::alloc(cap_tokens * 3 * 4)?,
            host_seg_offsets: PinnedHostBuffer::alloc((cap_segs + 1) * 4)?,
            host_attn_tiles: PinnedHostBuffer::alloc(tile_bytes)?,
            host_wy_chunks: PinnedHostBuffer::alloc(wy_desc_bytes)?,
            host_seg_wy_ranges: PinnedHostBuffer::alloc(seg_wy_bytes)?,
            host_readout_idx: PinnedHostBuffer::alloc(cap_readout * 4)?,
            host_vis_idx: PinnedHostBuffer::alloc(cap_vis_tokens * 4)?,
            host_cls_logits: PinnedHostBuffer::alloc((cap_readout * n_cls * 4).max(64))?,
            host_loc_out: PinnedHostBuffer::alloc((cap_readout * 2 * 4).max(64))?,
            host_readout_h: PinnedHostBuffer::alloc((cap_readout * d * 4).max(64))?,
            h: dev.alloc_zeroed(cap_tokens * d * 4, Some("q35_h"))?,
            norm: dev.alloc_zeroed(cap_tokens * d * 4, Some("q35_norm"))?,
            proj_out: dev.alloc_zeroed(cap_tokens * d * 4, Some("q35_proj_out"))?,
            qkvz: dev.alloc_uninit(cap_tokens * (qkv_dim + z_dim) * 4, Some("q35_qkvz"))?,
            ba: dev.alloc_uninit(cap_tokens * 2 * h_v * 4, Some("q35_ba"))?,
            beta: dev.alloc_uninit(cap_tokens * h_v * 4, Some("q35_beta"))?,
            g: dev.alloc_uninit(cap_tokens * h_v * 4, Some("q35_g"))?,
            gdn_q: dev.alloc_zeroed(cap_tokens * h_k * head_k * 4, Some("q35_gdn_q"))?,
            gdn_k: dev.alloc_zeroed(cap_tokens * h_k * head_k * 4, Some("q35_gdn_k"))?,
            gdn_v: dev.alloc_zeroed(cap_tokens * h_v * head_v * 4, Some("q35_gdn_v"))?,
            gdn_out: dev.alloc_zeroed(cap_tokens * h_v * head_v * 4, Some("q35_gdn_out"))?,
            wy_w: dev.alloc_uninit(cap_wy_chunks * h_v * 64 * 128 * 2, Some("q35_wy_w"))?,
            wy_u: dev.alloc_uninit(cap_wy_chunks * h_v * 64 * 128 * 4, Some("q35_wy_u"))?,
            wy_q_sc: dev.alloc_uninit(cap_wy_chunks * h_v * 64 * 128 * 2, Some("q35_wy_q"))?,
            wy_k_sc: dev.alloc_uninit(cap_wy_chunks * h_v * 64 * 128 * 2, Some("q35_wy_k"))?,
            wy_qk: dev.alloc_uninit(cap_wy_chunks * h_v * 64 * 64 * 2, Some("q35_wy_qk"))?,
            wy_g_end: dev.alloc_uninit(cap_wy_chunks * h_v * 4, Some("q35_wy_ge"))?,
            qkv_packed: dev.alloc_uninit(
                cap_tokens * (2 * q_dim + 2 * kv_dim) * 4,
                Some("q35_qkv_packed"),
            )?,
            q_bf16: dev.alloc_zeroed(cap_tokens * q_dim * 2, Some("q35_q_bf16"))?,
            k_bf16: dev.alloc_zeroed(cap_tokens * kv_dim * 2, Some("q35_k_bf16"))?,
            v_bf16: dev.alloc_zeroed(cap_tokens * kv_dim * 2, Some("q35_v_bf16"))?,
            attn_gate: dev.alloc_zeroed(cap_tokens * q_dim * 4, Some("q35_attn_gate"))?,
            attn_out: dev.alloc_zeroed(cap_tokens * q_dim * 4, Some("q35_attn_out"))?,
            ffn_gate_up: dev.alloc_uninit(cap_tokens * 2 * ff * 4, Some("q35_ffn_gu"))?,
            ffn_mid: dev.alloc_uninit(cap_tokens * ff * 4, Some("q35_ffn_mid"))?,
            readout_h: dev.alloc_zeroed(cap_readout * d * 4, Some("q35_readout_h"))?,
            cls_logits_dev: dev.alloc_zeroed((cap_readout * n_cls * 4).max(64), Some("q35_cls_l"))?,
            loc_norm_tmp: dev.alloc_uninit((cap_readout * d * 4).max(64), Some("q35_loc_norm"))?,
            loc_out_dev: dev.alloc_zeroed((cap_readout * 2 * 4).max(64), Some("q35_loc_out"))?,
        });
        Ok(())
    }

    fn encode_trunk_and_cls_readout(
        weights: &Qwen35DecisionWeights,
        kernels: &CudaKernels,
        stream: &CudaStream,
        s: &Q35Scratch,
        run_tok: usize,
        run_segs: usize,
        run_tiles: usize,
        run_wy: usize,
        run_ro: usize,
    ) -> Result<()> {
        let cfg = weights.config();
        let d = cfg.hidden_size;
        let ff = cfg.intermediate_size;
        let h_k = cfg.ssm_group_count;
        let h_v = cfg.ssm_time_step_rank;
        let head_k = cfg.ssm_state_size;
        let head_v = cfg.ssm_inner_size / h_v.max(1);
        let qkv_dim = 2 * h_k * head_k + h_v * head_v;
        let z_dim = h_v * head_v;
        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let n_tok_u32 = run_tok as u32;
        let attn_scale = 1.0f32 / (cfg.head_dim as f32).sqrt();

        for lw in &weights.layers {
            q35_rmsnorm_f32(
                stream,
                s.h.dev_ptr(),
                lw.attn_norm.dev_ptr(),
                s.norm.dev_ptr(),
                n_tok_u32,
                d as u32,
                cfg.rms_norm_eps,
            )?;

            match &lw.attn {
                Qwen35AttnKind::Gdn(gdn) => {
                    let (qkv_ptr, qkv_stride, z_ptr, z_stride, z_offset) = match &gdn.qkv_gate {
                        Qwen35GdnQkvGateWeight::Fused(w) => {
                            w.encode_gemm(kernels, stream, s.norm.dev_ptr(), n_tok_u32, s.qkvz.dev_ptr())?;
                            (
                                s.qkvz.dev_ptr(),
                                (qkv_dim + z_dim) as u32,
                                s.qkvz.dev_ptr(),
                                (qkv_dim + z_dim) as u32,
                                qkv_dim as u32,
                            )
                        }
                        Qwen35GdnQkvGateWeight::Split { qkv, gate } => {
                            let qkv_bytes = run_tok * qkv_dim * 4;
                            let z_base = s.qkvz.dev_ptr() + qkv_bytes as u64;
                            qkv.encode_gemm(kernels, stream, s.norm.dev_ptr(), n_tok_u32, s.qkvz.dev_ptr())?;
                            gate.encode_gemm(kernels, stream, s.norm.dev_ptr(), n_tok_u32, z_base)?;
                            (s.qkvz.dev_ptr(), qkv_dim as u32, z_base, z_dim as u32, 0u32)
                        }
                    };

                    match &gdn.beta_alpha {
                        Qwen35GdnBetaAlphaWeight::Fused(w) => {
                            w.encode_gemm(kernels, stream, s.norm.dev_ptr(), n_tok_u32, s.ba.dev_ptr())?;
                            q35_gdn_beta_decay_f32(
                                stream,
                                s.ba.dev_ptr(),
                                gdn.ssm_a.dev_ptr(),
                                gdn.ssm_dt_bias.dev_ptr(),
                                s.beta.dev_ptr(),
                                s.g.dev_ptr(),
                                n_tok_u32,
                                h_v as u32,
                            )?;
                        }
                        Qwen35GdnBetaAlphaWeight::Split { beta, alpha } => {
                            beta.encode_gemm(kernels, stream, s.norm.dev_ptr(), n_tok_u32, s.beta.dev_ptr())?;
                            alpha.encode_gemm(kernels, stream, s.norm.dev_ptr(), n_tok_u32, s.g.dev_ptr())?;
                            kernels.qwen4_gdn_beta_decay(
                                stream,
                                s.beta.dev_ptr(),
                                s.g.dev_ptr(),
                                gdn.ssm_dt_bias.dev_ptr(),
                                gdn.ssm_a.dev_ptr(),
                                n_tok_u32,
                                h_v as u32,
                                s.beta.dev_ptr(),
                                s.g.dev_ptr(),
                            )?;
                        }
                    }

                    q35_gdn_conv1d_silu_l2norm_ragged(
                        stream,
                        qkv_ptr,
                        qkv_stride,
                        gdn.ssm_conv1d.dev_ptr(),
                        s.seg_offsets.dev_ptr(),
                        run_segs as u32,
                        h_k as u32,
                        h_v as u32,
                        head_k as u32,
                        head_v as u32,
                        cfg.ssm_conv_kernel as u32,
                        cfg.rms_norm_eps,
                        s.gdn_q.dev_ptr(),
                        s.gdn_k.dev_ptr(),
                        s.gdn_v.dev_ptr(),
                    )?;

                    q35_gdn_prefill_ragged_wy_tc(
                        stream,
                        s.gdn_q.dev_ptr(),
                        s.gdn_k.dev_ptr(),
                        s.gdn_v.dev_ptr(),
                        s.g.dev_ptr(),
                        s.beta.dev_ptr(),
                        s.seg_offsets.dev_ptr(),
                        s.wy_chunks.dev_ptr(),
                        s.seg_wy_ranges.dev_ptr(),
                        run_segs as u32,
                        run_wy as u32,
                        n_tok_u32,
                        h_k as u32,
                        h_v as u32,
                        s.wy_w.dev_ptr(),
                        s.wy_u.dev_ptr(),
                        s.wy_q_sc.dev_ptr(),
                        s.wy_k_sc.dev_ptr(),
                        s.wy_qk.dev_ptr(),
                        s.wy_g_end.dev_ptr(),
                        s.gdn_out.dev_ptr(),
                        z_ptr,
                        z_stride,
                        z_offset,
                        gdn.ssm_norm.dev_ptr(),
                        cfg.rms_norm_eps,
                    )?;

                    gdn.ssm_out.encode_gemm(
                        kernels,
                        stream,
                        s.gdn_out.dev_ptr(),
                        n_tok_u32,
                        s.proj_out.dev_ptr(),
                    )?;
                }
                Qwen35AttnKind::FullAttn(fa) => {
                    let (qf_ptr, k_ptr, v_ptr, qkv_stride) = match &fa.qkv {
                        Qwen35FullAttnQkvWeight::Packed(w) => {
                            let base = s.qkv_packed.dev_ptr();
                            let stride = 2 * q_dim + 2 * kv_dim;
                            w.encode_gemm(kernels, stream, s.norm.dev_ptr(), n_tok_u32, base)?;
                            (
                                base,
                                base + (2 * q_dim * 4) as u64,
                                base + ((2 * q_dim + kv_dim) * 4) as u64,
                                stride as u32,
                            )
                        }
                        Qwen35FullAttnQkvWeight::Split {
                            attn_q,
                            attn_k,
                            attn_v,
                        } => {
                            let q_base = s.qkv_packed.dev_ptr();
                            let k_base = q_base + (run_tok * 2 * q_dim * 4) as u64;
                            let v_base = k_base + (run_tok * kv_dim * 4) as u64;
                            attn_q.encode_gemm(kernels, stream, s.norm.dev_ptr(), n_tok_u32, q_base)?;
                            attn_k.encode_gemm(kernels, stream, s.norm.dev_ptr(), n_tok_u32, k_base)?;
                            attn_v.encode_gemm(kernels, stream, s.norm.dev_ptr(), n_tok_u32, v_base)?;
                            (q_base, k_base, v_base, 0u32)
                        }
                    };

                    q35_full_attn_prep_bf16(
                        stream,
                        qf_ptr,
                        k_ptr,
                        v_ptr,
                        qkv_stride,
                        fa.attn_q_norm.dev_ptr(),
                        fa.attn_k_norm.dev_ptr(),
                        s.pos_3d.dev_ptr(),
                        n_tok_u32,
                        cfg.n_heads as u32,
                        cfg.n_kv_heads as u32,
                        cfg.head_dim as u32,
                        cfg.rope_dim as u32,
                        cfg.rope_theta,
                        cfg.rms_norm_eps,
                        s.q_bf16.dev_ptr(),
                        s.attn_gate.dev_ptr(),
                        s.k_bf16.dev_ptr(),
                        s.v_bf16.dev_ptr(),
                    )?;

                    q35_full_attn_ragged_gated_f32(
                        stream,
                        s.q_bf16.dev_ptr(),
                        s.k_bf16.dev_ptr(),
                        s.v_bf16.dev_ptr(),
                        s.attn_gate.dev_ptr(),
                        s.attn_tiles.dev_ptr(),
                        run_tiles as u32,
                        cfg.n_heads as u32,
                        cfg.n_kv_heads as u32,
                        cfg.attention_causal,
                        attn_scale,
                        s.attn_out.dev_ptr(),
                    )?;

                    fa.attn_output.encode_gemm(
                        kernels,
                        stream,
                        s.attn_out.dev_ptr(),
                        n_tok_u32,
                        s.proj_out.dev_ptr(),
                    )?;
                }
            }

            q35_residual_add_f32(
                stream,
                s.h.dev_ptr(),
                s.proj_out.dev_ptr(),
                (run_tok * d) as u64,
            )?;

            // Dense SwiGLU FFN (single packed [2*ff, d] GEMM + fused interleaved SwiGLU!)
            q35_rmsnorm_f32(
                stream,
                s.h.dev_ptr(),
                lw.post_attn_norm.dev_ptr(),
                s.norm.dev_ptr(),
                n_tok_u32,
                d as u32,
                cfg.rms_norm_eps,
            )?;
            match &lw.ffn_gu {
                Qwen35FfnGateUpWeight::Packed(w) => {
                    w.encode_gemm(
                        kernels,
                        stream,
                        s.norm.dev_ptr(),
                        n_tok_u32,
                        s.ffn_gate_up.dev_ptr(),
                    )?;
                    q35_swiglu_interleaved_f32(
                        stream,
                        s.ffn_gate_up.dev_ptr(),
                        s.ffn_mid.dev_ptr(),
                        n_tok_u32,
                        ff as u32,
                    )?;
                }
                Qwen35FfnGateUpWeight::Split { ffn_gate, ffn_up } => {
                    let g_ptr = s.ffn_gate_up.dev_ptr();
                    let u_ptr = g_ptr + (run_tok * ff * 4) as u64;
                    ffn_gate.encode_gemm(kernels, stream, s.norm.dev_ptr(), n_tok_u32, g_ptr)?;
                    ffn_up.encode_gemm(kernels, stream, s.norm.dev_ptr(), n_tok_u32, u_ptr)?;
                    q35_silu_mul_f32(
                        stream,
                        g_ptr,
                        u_ptr,
                        s.ffn_mid.dev_ptr(),
                        (run_tok * ff) as u64,
                    )?;
                }
            }
            lw.ffn_down.encode_gemm(
                kernels,
                stream,
                s.ffn_mid.dev_ptr(),
                n_tok_u32,
                s.proj_out.dev_ptr(),
            )?;
            q35_residual_add_f32(
                stream,
                s.h.dev_ptr(),
                s.proj_out.dev_ptr(),
                (run_tok * d) as u64,
            )?;
        }

        // Gather readout rows + final RMSNorm + GPU exact FP32 classifier logits inside the Graph!
        q35_gather_rows_f32(
            stream,
            s.h.dev_ptr(),
            s.readout_idx.dev_ptr(),
            s.norm.dev_ptr(),
            run_ro as u32,
            d as u32,
        )?;
        q35_rmsnorm_f32(
            stream,
            s.norm.dev_ptr(),
            weights.output_norm.dev_ptr(),
            s.readout_h.dev_ptr(),
            run_ro as u32,
            d as u32,
            cfg.rms_norm_eps,
        )?;
        if let Some(ref cls_gpu) = weights.cls_output_gpu {
            q35_cls_logits_f32(
                stream,
                s.readout_h.dev_ptr(),
                cls_gpu.dev_ptr(),
                s.cls_logits_dev.dev_ptr(),
                run_ro as u32,
                cfg.num_classes as u32,
                d as u32,
            )?;
        }
        Ok(())
    }

    fn eval_localization_gpu(
        stream: &CudaStream,
        s: &Q35Scratch,
        coord_head: &Qwen35ScalarHeadWeights,
        qual_head: &Qwen35ScalarHeadWeights,
        ro_start: usize,
        n_markers: usize,
        d: usize,
        out_slot_off: usize,
    ) -> Result<bool> {
        let (Some(ref cg), Some(ref qg)) = (&coord_head.gpu, &qual_head.gpu) else {
            return Ok(false);
        };
        let states_ptr = s.readout_h.dev_ptr() + (ro_start * d * 4) as u64;
        let out_coords_ptr = s.loc_out_dev.dev_ptr() + (out_slot_off * 4) as u64;
        let out_iou_ptr = out_coords_ptr + (n_markers * 4) as u64;
        q35_scalar_head_f32(
            stream,
            states_ptr,
            cg.norm_w.dev_ptr(),
            cg.norm_b.dev_ptr(),
            cg.in_w.dev_ptr(),
            cg.in_b.dev_ptr(),
            cg.out_w.dev_ptr(),
            coord_head.out_b,
            s.loc_norm_tmp.dev_ptr(),
            out_coords_ptr,
            n_markers as u32,
            d as u32,
            coord_head.slots as u32,
            coord_head.width as u32,
        )?;
        q35_scalar_head_f32(
            stream,
            states_ptr,
            qg.norm_w.dev_ptr(),
            qg.norm_b.dev_ptr(),
            qg.in_w.dev_ptr(),
            qg.in_b.dev_ptr(),
            qg.out_w.dev_ptr(),
            qual_head.out_b,
            s.loc_norm_tmp.dev_ptr(),
            out_iou_ptr,
            n_markers as u32,
            d as u32,
            qual_head.slots as u32,
            qual_head.width as u32,
        )?;
        Ok(true)
    }

    /// Execute a packed ragged batch of heterogeneous SenseNova-Decision-4B requests
    /// (mixed text, images, video, `choice`, `score`, `noul`, `bbox`, `temporal_grounding`)
    /// in ONE 32-layer GPU pass (captured into Discrete-Bucket Ragged CUDA Graphs!).
    pub fn decide_batch(
        &mut self,
        inputs: &[Qwen35DecisionInput],
    ) -> Result<Vec<Qwen35DecisionOutput>> {
        if inputs.is_empty() {
            return Ok(Vec::new());
        }
        let t0 = Instant::now();
        let cfg = self.weights.config().clone();
        let d = cfg.hidden_size;
        let n_cls_full = cfg.num_classes;

        // 1. Count raw media tokens up front so device-direct ViT writes straight into `s.vis_emb`!
        let mut all_media: Vec<Qwen4RawMedia> = Vec::new();
        let mut media_req_ranges: Vec<(usize, usize)> = Vec::with_capacity(inputs.len());
        let mut total_vis_tokens = 0usize;
        let mut total_tokens_est = 0usize;
        for inp in inputs {
            if inp.tokens.is_empty() {
                return Err(EngineError::InvalidArgument(
                    "Qwen3.5 decision input has 0 tokens".into(),
                ));
            }
            total_tokens_est += inp.tokens.len();
            let m0 = all_media.len();
            for m in &inp.media {
                total_vis_tokens += m.n_merged;
                all_media.push(m.clone());
            }
            media_req_ranges.push((m0, all_media.len()));
        }

        let est_segs = inputs.len();
        let est_tiles = (total_tokens_est / 16) + est_segs + 1;
        let est_wy = (total_tokens_est / 64) + est_segs + 1;
        let est_ro = est_segs * 4;
        self.ensure_scratch(
            total_tokens_est,
            est_segs,
            est_tiles,
            est_wy,
            est_ro,
            total_vis_tokens,
        )?;

        // 2. Zero-bounce device-direct ViT encoding directly into `s.vis_emb`!
        let encoded_spans = if all_media.is_empty() {
            Vec::new()
        } else {
            let vis_emb_buf = Arc::clone(&self.scratch.as_ref().unwrap().vis_emb);
            let vis = self.vision.as_mut().ok_or_else(|| {
                EngineError::Unsupported(
                    "multimodal decision request received but SenseNova mmproj vision projector is not loaded"
                        .into(),
                )
            })?;
            vis.encode_raw_media_to_device(&self.device, &self.stream, &all_media, &vis_emb_buf)?
        };

        // 3. Build packed ragged metadata + 16-query FA2 tiles + BT=64 WY chunks.
        let mut flat_tokens: Vec<u32> = Vec::with_capacity(total_tokens_est);
        let mut flat_pos_3d: Vec<i32> = Vec::with_capacity(total_tokens_est * 3);
        let mut seg_offsets: Vec<u32> = Vec::with_capacity(inputs.len() + 1);
        let mut attn_tiles: Vec<Q35AttnTile> = Vec::with_capacity(est_tiles);
        let mut wy_chunks: Vec<Q35WyChunkDesc> = Vec::with_capacity(est_wy);
        let mut seg_wy_ranges: Vec<Q35SegWyRange> = Vec::with_capacity(inputs.len());
        let mut readout_indices: Vec<u32> = Vec::with_capacity(est_ro);
        let mut req_readout_spans: Vec<(usize, usize)> = Vec::with_capacity(inputs.len());
        let mut flat_vis_idx: Vec<u32> = Vec::with_capacity(total_vis_tokens);

        seg_offsets.push(0);
        for (req_i, inp) in inputs.iter().enumerate() {
            let seq_len = inp.tokens.len();
            let seg_beg = flat_tokens.len() as u32;
            flat_tokens.extend_from_slice(&inp.tokens);
            let seg_end = flat_tokens.len() as u32;
            seg_offsets.push(seg_end);

            let (m0, m1) = media_req_ranges[req_i];
            let spans_slice = &encoded_spans[m0..m1];
            let (pos3, _delta) = build_qwen4_mrope_positions(seq_len, spans_slice);
            flat_pos_3d.extend_from_slice(&pos3);

            for sp in spans_slice {
                for local in 0..sp.n_tokens {
                    let abs_tok = (seg_beg as usize) + sp.token_offset + local;
                    flat_vis_idx.push(abs_tok as u32);
                }
            }

            // 16-query tiles for GQA-4 KV-Shared BF16 Tensor-Core FA2
            let mut q0 = seg_beg;
            while q0 < seg_end {
                let q1 = (q0 + 16).min(seg_end);
                attn_tiles.push(Q35AttnTile {
                    seg_beg,
                    seg_end,
                    q_beg: q0,
                    q_end: q1,
                });
                q0 = q1;
            }

            // BT=64 WY chunks for segments `len >= 64`
            if seq_len >= 64 {
                let c_beg = wy_chunks.len() as u32;
                let mut t0_seg = seg_beg;
                while t0_seg < seg_end {
                    let rem = seg_end - t0_seg;
                    let clen = rem.min(64);
                    wy_chunks.push(Q35WyChunkDesc {
                        t_base: t0_seg,
                        len: clen,
                    });
                    t0_seg += clen;
                }
                let c_cnt = (wy_chunks.len() as u32) - c_beg;
                seg_wy_ranges.push(Q35SegWyRange {
                    chunk_beg: c_beg,
                    chunk_cnt: c_cnt,
                });
            } else {
                seg_wy_ranges.push(Q35SegWyRange {
                    chunk_beg: 0,
                    chunk_cnt: 0,
                });
            }

            let ro0 = readout_indices.len();
            match &inp.task {
                Qwen35DecisionTaskKind::Classification { .. } => {
                    readout_indices.push(seg_end - 1);
                }
                Qwen35DecisionTaskKind::Bbox { marker_positions } => {
                    for &mp in marker_positions {
                        if mp >= seq_len {
                            return Err(EngineError::InvalidArgument(format!(
                                "bbox marker pos {mp} out of bounds (seq_len={seq_len})"
                            )));
                        }
                        readout_indices.push(seg_beg + mp as u32);
                    }
                }
                Qwen35DecisionTaskKind::TemporalGrounding { marker_positions } => {
                    for &mp in marker_positions {
                        if mp >= seq_len {
                            return Err(EngineError::InvalidArgument(format!(
                                "temporal marker pos {mp} out of bounds (seq_len={seq_len})"
                            )));
                        }
                        readout_indices.push(seg_beg + mp as u32);
                    }
                }
            }
            req_readout_spans.push((ro0, readout_indices.len()));
        }

        let total_tokens = flat_tokens.len();
        let n_segs = inputs.len();
        let n_tiles = attn_tiles.len();
        let n_wy = wy_chunks.len();
        let n_readout = readout_indices.len();
        let n_vis = flat_vis_idx.len();

        let bucket = select_q35_graph_bucket(total_tokens, n_segs, n_tiles, n_wy, n_readout);
        let (run_tok, run_segs, run_tiles, run_wy, run_ro) =
            bucket.unwrap_or((total_tokens, n_segs, n_tiles, n_wy, n_readout));

        if run_tok > total_tokens {
            flat_tokens.resize(run_tok, 0);
            flat_pos_3d.resize(run_tok * 3, 0);
        }
        if run_segs > n_segs {
            seg_offsets.resize(run_segs + 1, total_tokens as u32);
            seg_wy_ranges.resize(run_segs, Q35SegWyRange::default());
        }
        if run_tiles > n_tiles {
            attn_tiles.resize(run_tiles, Q35AttnTile::default());
        }
        if run_wy > n_wy {
            wy_chunks.resize(run_wy, Q35WyChunkDesc::default());
        }
        if run_ro > n_readout {
            readout_indices.resize(run_ro, 0);
        }

        self.ensure_scratch(run_tok, run_segs, run_tiles, run_wy, run_ro, n_vis)?;

        // 4. Pinned H2D DMA upload of metadata + Embedding lookup + Vision scatter
        {
            let s = self.scratch.as_mut().unwrap();
            let tb = s.host_tok_ids.write_pod(&flat_tokens)?;
            s.tok_ids
                .upload_from_pinned_async(&self.stream, &s.host_tok_ids, tb)?;
            let pb = s.host_pos_3d.write_pod(&flat_pos_3d)?;
            s.pos_3d
                .upload_from_pinned_async(&self.stream, &s.host_pos_3d, pb)?;
            let sb = s.host_seg_offsets.write_pod(&seg_offsets)?;
            s.seg_offsets
                .upload_from_pinned_async(&self.stream, &s.host_seg_offsets, sb)?;
            let atb = s.host_attn_tiles.write_pod(&attn_tiles)?;
            s.attn_tiles
                .upload_from_pinned_async(&self.stream, &s.host_attn_tiles, atb)?;
            if run_wy > 0 {
                let wyb = s.host_wy_chunks.write_pod(&wy_chunks)?;
                s.wy_chunks
                    .upload_from_pinned_async(&self.stream, &s.host_wy_chunks, wyb)?;
            }
            let swb = s.host_seg_wy_ranges.write_pod(&seg_wy_ranges)?;
            s.seg_wy_ranges
                .upload_from_pinned_async(&self.stream, &s.host_seg_wy_ranges, swb)?;
            let rob = s.host_readout_idx.write_pod(&readout_indices)?;
            s.readout_idx
                .upload_from_pinned_async(&self.stream, &s.host_readout_idx, rob)?;
            if n_vis > 0 {
                let vb = s.host_vis_idx.write_pod(&flat_vis_idx)?;
                s.vis_idx
                    .upload_from_pinned_async(&self.stream, &s.host_vis_idx, vb)?;
            }
        }

        let s_ref = self.scratch.as_ref().unwrap();
        let n_tok_u32 = run_tok as u32;
        match &self.weights.token_embd {
            Qwen4MatrixWeight::Q8_0(p) => self.kernels.embed_lookup_q8_0(
                &self.stream,
                p.qs.dev_ptr(),
                p.scales.dev_ptr(),
                cfg.vocab_size as u32,
                d as u32,
                s_ref.tok_ids.dev_ptr(),
                n_tok_u32,
                0,
                0,
                false,
                s_ref.h.dev_ptr(),
            )?,
            Qwen4MatrixWeight::Q6_K(p) => self.kernels.embed_q6k(
                &self.stream,
                p.as_view(),
                s_ref.tok_ids.dev_ptr(),
                n_tok_u32,
                0,
                0,
                false,
                1.0,
                s_ref.h.dev_ptr(),
            )?,
            _ => {
                let (qt, view) = self.weights.token_embd_raw.as_ref().ok_or_else(|| {
                    EngineError::Unsupported("missing raw token_embd fallback".into())
                })?;
                self.kernels.embed_raw(
                    &self.stream,
                    *qt,
                    view.dev_ptr(),
                    cfg.vocab_size as u32,
                    d as u32,
                    s_ref.tok_ids.dev_ptr(),
                    n_tok_u32,
                    0,
                    false,
                    1.0,
                    s_ref.h.dev_ptr(),
                )?;
            }
        }
        if n_vis > 0 {
            q35_scatter_rows_f32(
                &self.stream,
                s_ref.vis_emb.dev_ptr(),
                s_ref.vis_idx.dev_ptr(),
                s_ref.h.dev_ptr(),
                n_vis as u32,
                d as u32,
            )?;
        }

        // 5. Execute 32-layer trunk + readout norm + GPU FP32 cls logits (via Discrete-Bucket Ragged CUDA Graph!)
        if let Some((b_tok, b_segs, b_tiles, b_wy, b_ro)) = bucket {
            if !self.bucket_graphs.contains_key(&b_tok) {
                let s = self.scratch.as_ref().unwrap();
                GraphCapture::begin(&self.stream)?;
                let cap_res = Self::encode_trunk_and_cls_readout(
                    &self.weights,
                    &self.kernels,
                    &self.stream,
                    s,
                    b_tok,
                    b_segs,
                    b_tiles,
                    b_wy,
                    b_ro,
                );
                match cap_res {
                    Ok(()) => {
                        let exec = GraphCapture::end_instantiate(&self.stream)?;
                        self.bucket_graphs.insert(b_tok, exec);
                    }
                    Err(e) => {
                        let _ = GraphCapture::end_instantiate(&self.stream);
                        return Err(e);
                    }
                }
            }
            self.bucket_graphs
                .get(&b_tok)
                .unwrap()
                .launch(&self.stream)?;
        } else {
            let s = self.scratch.as_ref().unwrap();
            Self::encode_trunk_and_cls_readout(
                &self.weights,
                &self.kernels,
                &self.stream,
                s,
                run_tok,
                run_segs,
                run_tiles,
                run_wy,
                run_ro,
            )?;
        }

        // 6. Enqueue GPU FP32 ScalarHead readouts + tiny pinned D2H downloads, then synchronize ONCE!
        let has_cls_gpu = self.weights.cls_output_gpu.is_some();
        let any_cls = inputs
            .iter()
            .any(|i| matches!(i.task, Qwen35DecisionTaskKind::Classification { .. }));
        let mut loc_gpu_offsets: Vec<Option<usize>> = vec![None; inputs.len()];
        let mut loc_cursor = 0usize;
        let mut need_host_h_fallback = any_cls && !has_cls_gpu;

        {
            let s = self.scratch.as_ref().unwrap();
            for (req_i, inp) in inputs.iter().enumerate() {
                let (r0, r1) = req_readout_spans[req_i];
                match &inp.task {
                    Qwen35DecisionTaskKind::Classification { .. } => {}
                    Qwen35DecisionTaskKind::Bbox { .. } => {
                        let coord_head = self.weights.bbox_head.as_ref().ok_or_else(|| {
                            EngineError::Unsupported("checkpoint has no decision.bbox head".into())
                        })?;
                        let qual_head = self.weights.bbox_quality_head.as_ref().ok_or_else(|| {
                            EngineError::Unsupported(
                                "checkpoint has no decision.bbox_quality head".into(),
                            )
                        })?;
                        if Self::eval_localization_gpu(
                            &self.stream,
                            s,
                            coord_head,
                            qual_head,
                            r0,
                            r1 - r0,
                            d,
                            loc_cursor,
                        )? {
                            loc_gpu_offsets[req_i] = Some(loc_cursor);
                            loc_cursor += (r1 - r0) + 1;
                        } else {
                            need_host_h_fallback = true;
                        }
                    }
                    Qwen35DecisionTaskKind::TemporalGrounding { .. } => {
                        let coord_head = self.weights.time_head.as_ref().ok_or_else(|| {
                            EngineError::Unsupported("checkpoint has no decision.time head".into())
                        })?;
                        let qual_head = self.weights.time_quality_head.as_ref().ok_or_else(|| {
                            EngineError::Unsupported(
                                "checkpoint has no decision.time_quality head".into(),
                            )
                        })?;
                        if Self::eval_localization_gpu(
                            &self.stream,
                            s,
                            coord_head,
                            qual_head,
                            r0,
                            r1 - r0,
                            d,
                            loc_cursor,
                        )? {
                            loc_gpu_offsets[req_i] = Some(loc_cursor);
                            loc_cursor += (r1 - r0) + 1;
                        } else {
                            need_host_h_fallback = true;
                        }
                    }
                }
            }
        }

        {
            let s = self.scratch.as_mut().unwrap();
            if any_cls && has_cls_gpu {
                s.cls_logits_dev.download_to_pinned_async(
                    &self.stream,
                    &mut s.host_cls_logits,
                    n_readout * n_cls_full * 4,
                )?;
            }
            if loc_cursor > 0 {
                s.loc_out_dev.download_to_pinned_async(
                    &self.stream,
                    &mut s.host_loc_out,
                    loc_cursor * 4,
                )?;
            }
            if need_host_h_fallback {
                s.readout_h.download_to_pinned_async(
                    &self.stream,
                    &mut s.host_readout_h,
                    n_readout * d * 4,
                )?;
            }
        }
        self.stream.synchronize()?;

        let s = self.scratch.as_ref().unwrap();
        let cls_all = if any_cls && has_cls_gpu {
            s.host_cls_logits
                .read_pod_vec::<f32>(n_readout * n_cls_full)?
        } else {
            Vec::new()
        };
        let loc_all = if loc_cursor > 0 {
            s.host_loc_out.read_pod_vec::<f32>(loc_cursor)?
        } else {
            Vec::new()
        };
        let host_h_all = if need_host_h_fallback {
            s.host_readout_h.read_pod_vec::<f32>(n_readout * d)?
        } else {
            Vec::new()
        };

        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let mut results = Vec::with_capacity(inputs.len());
        for (req_i, inp) in inputs.iter().enumerate() {
            let (r0, r1) = req_readout_spans[req_i];
            match &inp.task {
                Qwen35DecisionTaskKind::Classification { n_classes } => {
                    let logits = if has_cls_gpu {
                        let k = (*n_classes).min(n_cls_full);
                        let base = r0 * n_cls_full;
                        cls_all[base..base + k].to_vec()
                    } else {
                        self.weights
                            .eval_cls_logits(&host_h_all[r0 * d..r1 * d], *n_classes)?
                    };
                    results.push(Qwen35DecisionOutput::Classification {
                        logits,
                        prompt_tokens: inp.tokens.len(),
                        wall_ms,
                    });
                }
                Qwen35DecisionTaskKind::Bbox { .. } => {
                    let (coords, iou) = if let Some(off) = loc_gpu_offsets[req_i] {
                        (loc_all[off..off + 4].to_vec(), loc_all[off + 4])
                    } else {
                        let slice = &host_h_all[r0 * d..r1 * d];
                        let ch = self.weights.bbox_head.as_ref().unwrap();
                        let qh = self.weights.bbox_quality_head.as_ref().unwrap();
                        (ch.forward_sigmoid(slice)?, qh.forward_sigmoid(slice)?[0])
                    };
                    results.push(Qwen35DecisionOutput::Localization {
                        coords,
                        predicted_iou: iou,
                        prompt_tokens: inp.tokens.len(),
                        wall_ms,
                    });
                }
                Qwen35DecisionTaskKind::TemporalGrounding { .. } => {
                    let (coords, iou) = if let Some(off) = loc_gpu_offsets[req_i] {
                        (loc_all[off..off + 2].to_vec(), loc_all[off + 2])
                    } else {
                        let slice = &host_h_all[r0 * d..r1 * d];
                        let ch = self.weights.time_head.as_ref().unwrap();
                        let qh = self.weights.time_quality_head.as_ref().unwrap();
                        (ch.forward_sigmoid(slice)?, qh.forward_sigmoid(slice)?[0])
                    };
                    results.push(Qwen35DecisionOutput::Localization {
                        coords,
                        predicted_iou: iou,
                        prompt_tokens: inp.tokens.len(),
                        wall_ms,
                    });
                }
            }
        }
        Ok(results)
    }
}
