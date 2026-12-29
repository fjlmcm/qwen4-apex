//! Packed Ragged Batch CUDA Runtime for Qwen3.5 Dense Hybrid / SenseNova-Decision-4B.
//!
//! Packs `C = 1..128+` heterogeneous text / image / video decision requests into ONE 32-layer
//! GPU pass with ZERO persistent KV-cache VRAM and ZERO persistent GDN-state VRAM, supporting:
//! - Exact 255-class `choice`, `score`, and `noul`/`boolean` logits (`cls.output.weight`)
//! - Exact 4-marker `bbox` + `predicted_iou` localization (`decision.bbox` + `decision.bbox_quality`)
//! - Exact 2-marker `temporal_grounding` + `predicted_temporal_iou` (`decision.time` + `decision.time_quality`)
//! - Shared BF16/FP8 Tensor-Core CUDA ViT (`mmproj-SenseNova-Decision-4B-F16.gguf`) with LRU + intra-batch dedup.

use std::sync::Arc;
use std::time::Instant;

use loopy_cuda::qwen35_decision::{
    q35_full_attn_prep_bf16, q35_full_attn_ragged_gated_f32, q35_gather_rows_f32,
    q35_gdn_beta_decay_f32, q35_gdn_conv1d_silu_l2norm_ragged, q35_gdn_prefill_ragged_silu,
    q35_residual_add_f32, q35_rmsnorm_f32, q35_scatter_rows_f32, q35_silu_mul_f32, Q35AttnTile,
};
use loopy_cuda::{CudaBuffer, CudaDevice, CudaKernels, CudaStream};

use super::qwen35_weights::{
    Qwen35AttnKind, Qwen35DecisionWeights, Qwen35GdnBetaAlphaWeight, Qwen35GdnQkvGateWeight,
};
use super::qwen4_vision::CudaQwen4Vision;
use super::qwen4_weights::Qwen4MatrixWeight;
use crate::error::{EngineError, Result};
use crate::qwen4_mm::{build_qwen4_mrope_positions, Qwen4RawMedia};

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
    cap_readout: usize,
    cap_vis_tokens: usize,
    // Metadata buffers
    tok_ids: Arc<CudaBuffer>,     // [cap_tokens] u32
    pos_3d: Arc<CudaBuffer>,      // [cap_tokens * 3] i32
    seg_offsets: Arc<CudaBuffer>, // [cap_segs + 1] u32
    attn_tiles: Arc<CudaBuffer>,  // [cap_tiles] Q35AttnTile
    readout_idx: Arc<CudaBuffer>, // [cap_readout] u32
    vis_idx: Arc<CudaBuffer>,     // [cap_vis_tokens] u32
    vis_emb: Arc<CudaBuffer>,     // [cap_vis_tokens * d] f32
    // Activation buffers
    h: Arc<CudaBuffer>,           // [cap_tokens * d] f32
    norm: Arc<CudaBuffer>,        // [cap_tokens * d] f32
    proj_out: Arc<CudaBuffer>,    // [cap_tokens * d] f32
    // GDN scratch
    qkvz: Arc<CudaBuffer>,        // [cap_tokens * (qkv_dim + z_dim)] f32
    ba: Arc<CudaBuffer>,          // [cap_tokens * 2 * h_v] f32
    beta: Arc<CudaBuffer>,        // [cap_tokens * h_v] f32
    g: Arc<CudaBuffer>,           // [cap_tokens * h_v] f32
    gdn_q: Arc<CudaBuffer>,       // [cap_tokens * h_k * head_k] f32
    gdn_k: Arc<CudaBuffer>,       // [cap_tokens * h_k * head_k] f32
    gdn_v: Arc<CudaBuffer>,       // [cap_tokens * h_v * head_v] f32
    gdn_out: Arc<CudaBuffer>,     // [cap_tokens * h_v * head_v] f32
    // Full-Attention scratch (reuses GDN memory? Keep distinct for crystal clarity — small at C=64)
    q_full: Arc<CudaBuffer>,      // [cap_tokens * n_heads * 2 * head_dim] f32
    k_in: Arc<CudaBuffer>,        // [cap_tokens * n_kv * head_dim] f32
    v_in: Arc<CudaBuffer>,        // [cap_tokens * n_kv * head_dim] f32
    q_bf16: Arc<CudaBuffer>,      // [cap_tokens * n_heads * head_dim] bf16
    k_bf16: Arc<CudaBuffer>,      // [cap_tokens * n_kv * head_dim] bf16
    v_bf16: Arc<CudaBuffer>,      // [cap_tokens * n_kv * head_dim] bf16
    attn_gate: Arc<CudaBuffer>,   // [cap_tokens * n_heads * head_dim] f32
    attn_out: Arc<CudaBuffer>,    // [cap_tokens * n_heads * head_dim] f32
    // Dense SwiGLU FFN scratch
    ffn_gate: Arc<CudaBuffer>,    // [cap_tokens * ff] f32
    ffn_up: Arc<CudaBuffer>,      // [cap_tokens * ff] f32
    // Readout gathered rows
    readout_h: Arc<CudaBuffer>,   // [cap_readout * d] f32
}

pub struct CudaQwen35DecisionEngine {
    weights: Arc<Qwen35DecisionWeights>,
    vision: Option<CudaQwen4Vision>,
    device: CudaDevice,
    stream: CudaStream,
    kernels: CudaKernels,
    scratch: Option<Q35Scratch>,
}

impl CudaQwen35DecisionEngine {
    pub fn new(
        weights: Arc<Qwen35DecisionWeights>,
        vision: Option<CudaQwen4Vision>,
    ) -> Result<Self> {
        let device = weights.device().clone();
        let stream = CudaStream::new()?;
        let kernels = CudaKernels::new();
        // Pre-warm this stream's isolated cuBLAS handle, 96 MiB MMQ scratch, and dynamic SMEM
        // attributes up front so concurrent execution alongside Qwen4-35B avoids live reallocations.
        kernels.qwen4_quant_warmup(&stream)?;
        Ok(Self {
            weights,
            vision,
            device,
            stream,
            kernels,
            scratch: None,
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
        n_readout: usize,
        n_vis: usize,
    ) -> Result<&Q35Scratch> {
        let need_realloc = match &self.scratch {
            None => true,
            Some(s) => {
                s.cap_tokens < n_tokens
                    || s.cap_segs < n_segs
                    || s.cap_tiles < n_tiles
                    || s.cap_readout < n_readout
                    || s.cap_vis_tokens < n_vis
            }
        };
        if need_realloc {
            let prev = self.scratch.take();
            let cap_tokens = n_tokens
                .max(prev.as_ref().map_or(0, |s| s.cap_tokens))
                .next_power_of_two()
                .max(256);
            let cap_segs = n_segs
                .max(prev.as_ref().map_or(0, |s| s.cap_segs))
                .next_power_of_two()
                .max(16);
            let cap_tiles = n_tiles
                .max(prev.as_ref().map_or(0, |s| s.cap_tiles))
                .next_power_of_two()
                .max(64);
            let cap_readout = n_readout
                .max(prev.as_ref().map_or(0, |s| s.cap_readout))
                .next_power_of_two()
                .max(32);
            let cap_vis_tokens = n_vis
                .max(prev.as_ref().map_or(0, |s| s.cap_vis_tokens))
                .next_power_of_two()
                .max(64);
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

            let dev = &self.device;
            self.scratch = Some(Q35Scratch {
                cap_tokens,
                cap_segs,
                cap_tiles,
                cap_readout,
                cap_vis_tokens,
                tok_ids: dev.alloc_uninit(cap_tokens * 4, Some("q35_tok_ids"))?,
                pos_3d: dev.alloc_uninit(cap_tokens * 3 * 4, Some("q35_pos_3d"))?,
                seg_offsets: dev.alloc_uninit((cap_segs + 1) * 4, Some("q35_seg_off"))?,
                attn_tiles: dev.alloc_uninit(
                    cap_tiles * std::mem::size_of::<Q35AttnTile>(),
                    Some("q35_attn_tiles"),
                )?,
                readout_idx: dev.alloc_uninit(cap_readout * 4, Some("q35_ro_idx"))?,
                vis_idx: dev.alloc_uninit(cap_vis_tokens * 4, Some("q35_vis_idx"))?,
                vis_emb: dev.alloc_uninit(cap_vis_tokens * d * 4, Some("q35_vis_emb"))?,
                h: dev.alloc_uninit(cap_tokens * d * 4, Some("q35_h"))?,
                norm: dev.alloc_uninit(cap_tokens * d * 4, Some("q35_norm"))?,
                proj_out: dev.alloc_uninit(cap_tokens * d * 4, Some("q35_proj_out"))?,
                qkvz: dev.alloc_uninit(cap_tokens * (qkv_dim + z_dim) * 4, Some("q35_qkvz"))?,
                ba: dev.alloc_uninit(cap_tokens * 2 * h_v * 4, Some("q35_ba"))?,
                beta: dev.alloc_uninit(cap_tokens * h_v * 4, Some("q35_beta"))?,
                g: dev.alloc_uninit(cap_tokens * h_v * 4, Some("q35_g"))?,
                gdn_q: dev.alloc_uninit(cap_tokens * h_k * head_k * 4, Some("q35_gdn_q"))?,
                gdn_k: dev.alloc_uninit(cap_tokens * h_k * head_k * 4, Some("q35_gdn_k"))?,
                gdn_v: dev.alloc_uninit(cap_tokens * h_v * head_v * 4, Some("q35_gdn_v"))?,
                gdn_out: dev.alloc_uninit(cap_tokens * h_v * head_v * 4, Some("q35_gdn_out"))?,
                q_full: dev.alloc_uninit(cap_tokens * 2 * q_dim * 4, Some("q35_q_full"))?,
                k_in: dev.alloc_uninit(cap_tokens * kv_dim * 4, Some("q35_k_in"))?,
                v_in: dev.alloc_uninit(cap_tokens * kv_dim * 4, Some("q35_v_in"))?,
                q_bf16: dev.alloc_uninit(cap_tokens * q_dim * 2, Some("q35_q_bf16"))?,
                k_bf16: dev.alloc_uninit(cap_tokens * kv_dim * 2, Some("q35_k_bf16"))?,
                v_bf16: dev.alloc_uninit(cap_tokens * kv_dim * 2, Some("q35_v_bf16"))?,
                attn_gate: dev.alloc_uninit(cap_tokens * q_dim * 4, Some("q35_attn_gate"))?,
                attn_out: dev.alloc_uninit(cap_tokens * q_dim * 4, Some("q35_attn_out"))?,
                ffn_gate: dev.alloc_uninit(cap_tokens * ff * 4, Some("q35_ffn_gate"))?,
                ffn_up: dev.alloc_uninit(cap_tokens * ff * 4, Some("q35_ffn_up"))?,
                readout_h: dev.alloc_uninit(cap_readout * d * 4, Some("q35_readout_h"))?,
            });
        }
        Ok(self.scratch.as_ref().unwrap())
    }

    /// Execute a packed ragged batch of heterogeneous SenseNova-Decision-4B requests
    /// (mixed text, images, video, `choice`, `score`, `noul`, `bbox`, `temporal_grounding`)
    /// in ONE 32-layer GPU pass.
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
        let ff = cfg.intermediate_size;
        let h_k = cfg.ssm_group_count;
        let h_v = cfg.ssm_time_step_rank;
        let head_k = cfg.ssm_state_size;
        let head_v = cfg.ssm_inner_size / h_v.max(1);
        let qkv_dim = 2 * h_k * head_k + h_v * head_v;
        let z_dim = h_v * head_v;

        // 1. Pack tokens, vision embeddings, 3D M-RoPE positions, segments, attention tiles, and readout indices.
        let mut flat_tokens: Vec<u32> = Vec::new();
        let mut flat_pos_3d: Vec<i32> = Vec::new();
        let mut seg_offsets: Vec<u32> = Vec::with_capacity(inputs.len() + 1);
        let mut attn_tiles: Vec<Q35AttnTile> = Vec::new();
        let mut readout_indices: Vec<u32> = Vec::new();
        let mut req_readout_spans: Vec<(usize, usize)> = Vec::with_capacity(inputs.len());

        // Flatten all raw media across batch so `CudaQwen4Vision` deduplicates identical media across questions!
        let mut all_media: Vec<Qwen4RawMedia> = Vec::new();
        let mut media_req_ranges: Vec<(usize, usize)> = Vec::with_capacity(inputs.len());
        for inp in inputs {
            let m0 = all_media.len();
            all_media.extend(inp.media.iter().cloned());
            media_req_ranges.push((m0, all_media.len()));
        }
        let encoded_spans = if all_media.is_empty() {
            Vec::new()
        } else {
            let vis = self.vision.as_mut().ok_or_else(|| {
                EngineError::Unsupported(
                    "multimodal decision request received but SenseNova mmproj vision projector is not loaded"
                        .into(),
                )
            })?;
            vis.encode_raw_media(&all_media)?
        };

        let mut flat_vis_idx: Vec<u32> = Vec::new();
        let mut flat_vis_emb: Vec<f32> = Vec::new();

        seg_offsets.push(0);
        for (req_i, inp) in inputs.iter().enumerate() {
            let seq_len = inp.tokens.len();
            if seq_len == 0 {
                return Err(EngineError::InvalidArgument(
                    "Qwen3.5 decision input has 0 tokens".into(),
                ));
            }
            let seg_beg = flat_tokens.len() as u32;
            flat_tokens.extend_from_slice(&inp.tokens);
            let seg_end = flat_tokens.len() as u32;
            seg_offsets.push(seg_end);

            // Build exact 3D M-RoPE positions for this segment (text + image/video spans)
            let (m0, m1) = media_req_ranges[req_i];
            let spans_slice = &encoded_spans[m0..m1];
            let (pos3, _delta) = build_qwen4_mrope_positions(seq_len, spans_slice);
            flat_pos_3d.extend_from_slice(&pos3);

            // Collect vision scatter indices & embeddings
            for sp in spans_slice {
                for local in 0..sp.n_tokens {
                    let abs_tok = (seg_beg as usize) + sp.token_offset + local;
                    flat_vis_idx.push(abs_tok as u32);
                }
                flat_vis_emb.extend_from_slice(&sp.embeds[..sp.n_tokens * d]);
            }

            // Build 8-query attention tiles for this segment
            let mut q0 = seg_beg;
            while q0 < seg_end {
                let q1 = (q0 + 8).min(seg_end);
                attn_tiles.push(Q35AttnTile {
                    seg_beg,
                    seg_end,
                    q_beg: q0,
                    q_end: q1,
                });
                q0 = q1;
            }

            // Record readout hidden-state row positions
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
        let n_readout = readout_indices.len();
        let n_vis = flat_vis_idx.len();

        self.ensure_scratch(total_tokens, n_segs, n_tiles, n_readout, n_vis)?;
        let s = self.scratch.as_ref().unwrap();

        // 2. Upload batch metadata H2D
        unsafe {
            s.tok_ids.upload_async(
                &self.stream,
                std::slice::from_raw_parts(flat_tokens.as_ptr() as *const u8, total_tokens * 4),
            )?;
            s.pos_3d.upload_async(
                &self.stream,
                std::slice::from_raw_parts(flat_pos_3d.as_ptr() as *const u8, flat_pos_3d.len() * 4),
            )?;
            s.seg_offsets.upload_async(
                &self.stream,
                std::slice::from_raw_parts(seg_offsets.as_ptr() as *const u8, seg_offsets.len() * 4),
            )?;
            s.attn_tiles.upload_async(
                &self.stream,
                std::slice::from_raw_parts(
                    attn_tiles.as_ptr() as *const u8,
                    n_tiles * std::mem::size_of::<Q35AttnTile>(),
                ),
            )?;
            s.readout_idx.upload_async(
                &self.stream,
                std::slice::from_raw_parts(readout_indices.as_ptr() as *const u8, n_readout * 4),
            )?;
            if n_vis > 0 {
                s.vis_idx.upload_async(
                    &self.stream,
                    std::slice::from_raw_parts(flat_vis_idx.as_ptr() as *const u8, n_vis * 4),
                )?;
                s.vis_emb.upload_async(
                    &self.stream,
                    std::slice::from_raw_parts(
                        flat_vis_emb.as_ptr() as *const u8,
                        flat_vis_emb.len() * 4,
                    ),
                )?;
            }
        }

        // 3. Token embeddings + scatter vision embeddings into `h`
        let n_tok_u32 = total_tokens as u32;
        match &self.weights.token_embd {
            Qwen4MatrixWeight::Q8_0(p) => self.kernels.embed_lookup_q8_0(
                &self.stream,
                p.qs.dev_ptr(),
                p.scales.dev_ptr(),
                cfg.vocab_size as u32,
                d as u32,
                s.tok_ids.dev_ptr(),
                n_tok_u32,
                0,
                0,
                false,
                s.h.dev_ptr(),
            )?,
            Qwen4MatrixWeight::Q6_K(p) => self.kernels.embed_q6k(
                &self.stream,
                p.as_view(),
                s.tok_ids.dev_ptr(),
                n_tok_u32,
                0,
                0,
                false,
                1.0,
                s.h.dev_ptr(),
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
                    s.tok_ids.dev_ptr(),
                    n_tok_u32,
                    0,
                    false,
                    1.0,
                    s.h.dev_ptr(),
                )?;
            }
        }
        if n_vis > 0 {
            q35_scatter_rows_f32(
                &self.stream,
                s.vis_emb.dev_ptr(),
                s.vis_idx.dev_ptr(),
                s.h.dev_ptr(),
                n_vis as u32,
                d as u32,
            )?;
        }

        // 4. 32 Hybrid Layers (24 Causal Gated DeltaNet + 8 Bidirectional/Causal Full Attention)
        let attn_scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
        for lw in &self.weights.layers {
            q35_rmsnorm_f32(
                &self.stream,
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
                            w.encode_gemm(
                                &self.kernels,
                                &self.stream,
                                s.norm.dev_ptr(),
                                n_tok_u32,
                                s.qkvz.dev_ptr(),
                            )?;
                            (
                                s.qkvz.dev_ptr(),
                                (qkv_dim + z_dim) as u32,
                                s.qkvz.dev_ptr(),
                                (qkv_dim + z_dim) as u32,
                                qkv_dim as u32,
                            )
                        }
                        Qwen35GdnQkvGateWeight::Split { qkv, gate } => {
                            let qkv_bytes = total_tokens * qkv_dim * 4;
                            let z_base = s.qkvz.dev_ptr() + qkv_bytes as u64;
                            qkv.encode_gemm(
                                &self.kernels,
                                &self.stream,
                                s.norm.dev_ptr(),
                                n_tok_u32,
                                s.qkvz.dev_ptr(),
                            )?;
                            gate.encode_gemm(
                                &self.kernels,
                                &self.stream,
                                s.norm.dev_ptr(),
                                n_tok_u32,
                                z_base,
                            )?;
                            (
                                s.qkvz.dev_ptr(),
                                qkv_dim as u32,
                                z_base,
                                z_dim as u32,
                                0u32,
                            )
                        }
                    };

                    match &gdn.beta_alpha {
                        Qwen35GdnBetaAlphaWeight::Fused(w) => {
                            w.encode_gemm(
                                &self.kernels,
                                &self.stream,
                                s.norm.dev_ptr(),
                                n_tok_u32,
                                s.ba.dev_ptr(),
                            )?;
                            q35_gdn_beta_decay_f32(
                                &self.stream,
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
                            // Separate projections: beta [n_tok, h_v] + alpha [n_tok, h_v]
                            beta.encode_gemm(
                                &self.kernels,
                                &self.stream,
                                s.norm.dev_ptr(),
                                n_tok_u32,
                                s.beta.dev_ptr(),
                            )?;
                            alpha.encode_gemm(
                                &self.kernels,
                                &self.stream,
                                s.norm.dev_ptr(),
                                n_tok_u32,
                                s.g.dev_ptr(),
                            )?;
                            self.kernels.qwen4_gdn_beta_decay(
                                &self.stream,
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
                        &self.stream,
                        qkv_ptr,
                        qkv_stride,
                        gdn.ssm_conv1d.dev_ptr(),
                        s.seg_offsets.dev_ptr(),
                        n_segs as u32,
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

                    q35_gdn_prefill_ragged_silu(
                        &self.stream,
                        s.gdn_q.dev_ptr(),
                        s.gdn_k.dev_ptr(),
                        s.gdn_v.dev_ptr(),
                        s.g.dev_ptr(),
                        s.beta.dev_ptr(),
                        s.seg_offsets.dev_ptr(),
                        n_segs as u32,
                        n_tok_u32,
                        h_k as u32,
                        h_v as u32,
                        s.gdn_out.dev_ptr(),
                        z_ptr,
                        z_stride,
                        z_offset,
                        gdn.ssm_norm.dev_ptr(),
                        cfg.rms_norm_eps,
                    )?;

                    gdn.ssm_out.encode_gemm(
                        &self.kernels,
                        &self.stream,
                        s.gdn_out.dev_ptr(),
                        n_tok_u32,
                        s.proj_out.dev_ptr(),
                    )?;
                }
                Qwen35AttnKind::FullAttn(fa) => {
                    fa.attn_q.encode_gemm(
                        &self.kernels,
                        &self.stream,
                        s.norm.dev_ptr(),
                        n_tok_u32,
                        s.q_full.dev_ptr(),
                    )?;
                    fa.attn_k.encode_gemm(
                        &self.kernels,
                        &self.stream,
                        s.norm.dev_ptr(),
                        n_tok_u32,
                        s.k_in.dev_ptr(),
                    )?;
                    fa.attn_v.encode_gemm(
                        &self.kernels,
                        &self.stream,
                        s.norm.dev_ptr(),
                        n_tok_u32,
                        s.v_in.dev_ptr(),
                    )?;

                    q35_full_attn_prep_bf16(
                        &self.stream,
                        s.q_full.dev_ptr(),
                        s.k_in.dev_ptr(),
                        s.v_in.dev_ptr(),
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
                        &self.stream,
                        s.q_bf16.dev_ptr(),
                        s.k_bf16.dev_ptr(),
                        s.v_bf16.dev_ptr(),
                        s.attn_gate.dev_ptr(),
                        s.attn_tiles.dev_ptr(),
                        n_tiles as u32,
                        cfg.n_heads as u32,
                        cfg.n_kv_heads as u32,
                        cfg.attention_causal,
                        attn_scale,
                        s.attn_out.dev_ptr(),
                    )?;

                    fa.attn_output.encode_gemm(
                        &self.kernels,
                        &self.stream,
                        s.attn_out.dev_ptr(),
                        n_tok_u32,
                        s.proj_out.dev_ptr(),
                    )?;
                }
            }

            q35_residual_add_f32(
                &self.stream,
                s.h.dev_ptr(),
                s.proj_out.dev_ptr(),
                (total_tokens * d) as u64,
            )?;

            // Dense SwiGLU FFN
            q35_rmsnorm_f32(
                &self.stream,
                s.h.dev_ptr(),
                lw.post_attn_norm.dev_ptr(),
                s.norm.dev_ptr(),
                n_tok_u32,
                d as u32,
                cfg.rms_norm_eps,
            )?;
            lw.ffn_gate.encode_gemm(
                &self.kernels,
                &self.stream,
                s.norm.dev_ptr(),
                n_tok_u32,
                s.ffn_gate.dev_ptr(),
            )?;
            lw.ffn_up.encode_gemm(
                &self.kernels,
                &self.stream,
                s.norm.dev_ptr(),
                n_tok_u32,
                s.ffn_up.dev_ptr(),
            )?;
            q35_silu_mul_f32(
                &self.stream,
                s.ffn_gate.dev_ptr(),
                s.ffn_up.dev_ptr(),
                s.ffn_gate.dev_ptr(),
                (total_tokens * ff) as u64,
            )?;
            lw.ffn_down.encode_gemm(
                &self.kernels,
                &self.stream,
                s.ffn_gate.dev_ptr(),
                n_tok_u32,
                s.proj_out.dev_ptr(),
            )?;
            q35_residual_add_f32(
                &self.stream,
                s.h.dev_ptr(),
                s.proj_out.dev_ptr(),
                (total_tokens * d) as u64,
            )?;
        }

        // 5. Gather ONLY readout rows -> final RMSNorm -> D2H copy (tiny: 1..4 rows per request!)
        q35_gather_rows_f32(
            &self.stream,
            s.h.dev_ptr(),
            s.readout_idx.dev_ptr(),
            s.norm.dev_ptr(),
            n_readout as u32,
            d as u32,
        )?;
        q35_rmsnorm_f32(
            &self.stream,
            s.norm.dev_ptr(),
            self.weights.output_norm.dev_ptr(),
            s.readout_h.dev_ptr(),
            n_readout as u32,
            d as u32,
            cfg.rms_norm_eps,
        )?;

        let mut host_readout = vec![0.0f32; n_readout * d];
        let readout_bytes = n_readout * d * 4;
        unsafe {
            s.readout_h.download_sync(
                &self.stream,
                std::slice::from_raw_parts_mut(
                    host_readout.as_mut_ptr() as *mut u8,
                    readout_bytes,
                ),
            )?;
        }

        // 6. Evaluate exact FP32 decision heads (`cls.output` / `ScalarHead`) per request
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let mut results = Vec::with_capacity(inputs.len());
        for (req_i, inp) in inputs.iter().enumerate() {
            let (r0, r1) = req_readout_spans[req_i];
            let slice = &host_readout[r0 * d..r1 * d];
            match &inp.task {
                Qwen35DecisionTaskKind::Classification { n_classes } => {
                    let logits = self.weights.eval_cls_logits(slice, *n_classes)?;
                    results.push(Qwen35DecisionOutput::Classification {
                        logits,
                        prompt_tokens: inp.tokens.len(),
                        wall_ms,
                    });
                }
                Qwen35DecisionTaskKind::Bbox { .. } => {
                    let coord_head = self.weights.bbox_head.as_ref().ok_or_else(|| {
                        EngineError::Unsupported("checkpoint has no decision.bbox head".into())
                    })?;
                    let qual_head = self.weights.bbox_quality_head.as_ref().ok_or_else(|| {
                        EngineError::Unsupported(
                            "checkpoint has no decision.bbox_quality head".into(),
                        )
                    })?;
                    let coords = coord_head.forward_sigmoid(slice)?;
                    let iou = qual_head.forward_sigmoid(slice)?[0];
                    results.push(Qwen35DecisionOutput::Localization {
                        coords,
                        predicted_iou: iou,
                        prompt_tokens: inp.tokens.len(),
                        wall_ms,
                    });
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
                    let coords = coord_head.forward_sigmoid(slice)?;
                    let iou = qual_head.forward_sigmoid(slice)?[0];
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
