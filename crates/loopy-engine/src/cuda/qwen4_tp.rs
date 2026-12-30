//! Zero-NCCL Native CUDA P2P Symmetric `TP2 + EP2` Parallelism (`--tp 2`) for Qwen4-35B-A3B.
//!
//! Upgrades `--tp 2` from `EP=2`-only to full **Symmetric `TP2 + EP2`**:
//! - **GDN (`TP=2`)**: shards `16 QK / 32 V` heads modulo-aligned (`hk = hv % H_k`) into `8 QK / 16 V`
//!   heads per GPU (`50%` GDN weights, compute, and recurrent state VRAM/HBM bandwidth per GPU).
//! - **QSA (`TP=2`)**: shards `16 Q / 2 KV` heads into `8 Q / 1 KV` heads per GPU (`50%` QKV/`o_proj`
//!   weights and `50%` QSA KV cache VRAM/HBM bandwidth per GPU, replicating only the `1.3 MiB`
//!   Lightning Indexer so both GPUs select identical sparse `top_blocks` with zero extra sync).
//! - **Shared Expert (`TP=2`) + Routed MoE (`EP=2`)**: shards Shared Expert `ff = 512 -> 256` per GPU
//!   alongside `128` disjoint routed experts per GPU, replicating the `2 MiB` router on GPU 1 so
//!   GPU 0 sends ONLY `[n_tok, 2048]` BF16 (`4 KiB/tok` instead of `8,256 B/tok` packed MoE inputs)
//!   before launching its router, coalescing sublayer communication down to **2 lightweight BF16 /
//!   `LL16` graph-capturable reduces per layer**!
//! - Automatically falls back cleanly to `EP=2` whenever a model's head/FFN dimensions are not
//!   divisible by 2 (or when `LOOPY_QWEN4_TP_EP_ONLY=1` is set).

use std::cell::RefCell;
use std::sync::Arc;

use loopy_core::Qwen4Config;
use loopy_cuda::qwen4_apex::{self as q4a, Q4A_KRAW_RING_CAP, Q4A_PAGE_TOKENS};
use loopy_cuda::{
    cuda_memcpy_d2h_raw_async, cuda_memcpy_h2d_raw_async, cuda_memcpy_peer_async, CudaBuffer,
    CudaBufferView, CudaDevice, CudaEvent, CudaKernels, CudaStream, DeviceStepState,
    PortablePinnedBuffer, MAX_ATTN_SPLITS, MAX_VERIFY_TOKENS, MOE_PREFILL_MAX_PAIRS,
    QWEN4_MOE_PLAN_BYTES,
};

use crate::cuda::qwen4_paged_kv::Qwen4KvBits;
use crate::cuda::qwen4_weights::{
    Qwen4AttentionWeights, Qwen4GdnBetaAlpha, Qwen4GdnQkvGate, Qwen4GdnWeights, Qwen4MatrixWeight,
    Qwen4QsaWeights,
};
use crate::error::{EngineError, Result};
pub use crate::qwen4_spec_policy::{can_tp2_symmetric, make_tp2_local_config};

#[derive(Clone)]
pub struct Qwen4TpPeerShexp {
    pub gate_inp: CudaBufferView,
    pub gate: Qwen4MatrixWeight,
    pub up: Qwen4MatrixWeight,
    pub down: Qwen4MatrixWeight,
}

#[derive(Clone)]
pub struct Qwen4TpPeerLayer {
    pub attn: Option<Qwen4AttentionWeights>,
    pub router: Option<Qwen4MatrixWeight>,
    pub shexp: Option<Qwen4TpPeerShexp>,
    pub gate_exps: Qwen4MatrixWeight,
    pub up_exps: Qwen4MatrixWeight,
    pub down_exps: Qwen4MatrixWeight,
}

pub struct Qwen4TpPeer {
    pub device: CudaDevice,
    pub dev0_id: i32,
    pub dev1_id: i32,
    pub p2p_ok: bool,
    pub symmetric_tp2: bool,
    pub exp_offset: usize,
    pub n_exp_local: usize,
    pub layers: Vec<Qwen4TpPeerLayer>,
    pub mtp_layer: Option<Qwen4TpPeerLayer>,
}

/// Encoded `TrunkStateMode` for GPU 1 single-stream GDN execution.
#[derive(Clone, Copy, Debug)]
pub enum TpSingleGdnMode {
    Normal(usize),
    K1PingPong { live: usize, mid: usize },
    K2PingPong { live: usize, mid0: usize, mid1: usize },
    PingPongDst { src: usize, dst: usize },
}

struct TpSingleGdnReplay {
    qkv_saved: Arc<CudaBuffer>,
    g_saved: Arc<CudaBuffer>,
    beta_saved: Arc<CudaBuffer>,
    qkv_stride: usize,
}

struct TpPeerQsaCache {
    capacity: usize,
    compress_ratio: usize,
    kv_bits: Qwen4KvBits,
    compact_kv: bool,
    k_buf: Arc<CudaBuffer>,
    v_buf: Arc<CudaBuffer>,
    k_scales: Option<Arc<CudaBuffer>>,
    v_scales: Option<Arc<CudaBuffer>>,
    k_raw_buf: Option<Arc<CudaBuffer>>,
    k_pool_buf: Option<Arc<CudaBuffer>>,
}

impl TpPeerQsaCache {
    fn alloc(
        dev: &CudaDevice,
        cfg: &Qwen4Config,
        compress_ratio: usize,
        cap: usize,
        kv_bits: Qwen4KvBits,
        compact_kv: bool,
    ) -> Result<Self> {
        let cap = cap.max(256);
        let n_kv = cfg.n_kv_heads;
        let hd = cfg.head_dim;
        let (k_bytes, sc_elems) = if !compact_kv || kv_bits == Qwen4KvBits::Fp16 {
            (cap * n_kv * hd * 2, 0)
        } else if kv_bits == Qwen4KvBits::Fp8 {
            (cap * n_kv * hd, cap * n_kv * (hd / 64))
        } else {
            (cap * n_kv * (hd / 2), cap * n_kv * (hd / 64))
        };
        let k_buf = dev.alloc_zeroed(k_bytes.max(64), Some("q4_tp1_qsa_k"))?;
        let v_buf = dev.alloc_zeroed(k_bytes.max(64), Some("q4_tp1_qsa_v"))?;
        let (k_scales, v_scales) = if sc_elems > 0 {
            (
                Some(dev.alloc_zeroed((sc_elems * 2).max(64), Some("q4_tp1_qsa_ks"))?),
                Some(dev.alloc_zeroed((sc_elems * 2).max(64), Some("q4_tp1_qsa_vs"))?),
            )
        } else {
            (None, None)
        };
        let (k_raw_buf, k_pool_buf) = if compress_ratio > 0 {
            let idx_hd = cfg.indexer_head_dim;
            let n_blks = (cap / compress_ratio).max(64);
            (
                Some(dev.alloc_zeroed(
                    (Q4A_KRAW_RING_CAP * idx_hd * 4).max(64),
                    Some("q4_tp1_kraw"),
                )?),
                Some(dev.alloc_zeroed((n_blks * idx_hd * 2).max(64), Some("q4_tp1_kpool"))?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            capacity: cap,
            compress_ratio,
            kv_bits,
            compact_kv,
            k_buf,
            v_buf,
            k_scales,
            v_scales,
            k_raw_buf,
            k_pool_buf,
        })
    }

    fn max_blocks(&self) -> usize {
        if self.compress_ratio > 0 {
            (self.capacity / self.compress_ratio).max(1)
        } else {
            1
        }
    }

    fn k_scales_ptr(&self) -> u64 {
        self.k_scales.as_ref().map_or(0, |b| b.dev_ptr())
    }

    fn v_scales_ptr(&self) -> u64 {
        self.v_scales.as_ref().map_or(0, |b| b.dev_ptr())
    }

    fn grow(
        &mut self,
        dev: &CudaDevice,
        stream: &CudaStream,
        cfg: &Qwen4Config,
        needed: usize,
        cur_len: usize,
    ) -> Result<()> {
        if self.capacity >= needed {
            return Ok(());
        }
        let new_cap = needed.next_power_of_two().max(self.capacity * 2);
        let next = Self::alloc(
            dev,
            cfg,
            self.compress_ratio,
            new_cap,
            self.kv_bits,
            self.compact_kv,
        )?;
        let copy_toks = cur_len.min(self.capacity);
        if copy_toks > 0 {
            let n_kv = cfg.n_kv_heads;
            let hd = cfg.head_dim;
            let (row_b, sc_b) = if !self.compact_kv || self.kv_bits == Qwen4KvBits::Fp16 {
                (n_kv * hd * 2, 0)
            } else if self.kv_bits == Qwen4KvBits::Fp8 {
                (n_kv * hd, n_kv * (hd / 64) * 2)
            } else {
                (n_kv * (hd / 2), n_kv * (hd / 64) * 2)
            };
            next.k_buf
                .copy_d2d_async(0, self.k_buf.dev_ptr(), copy_toks * row_b, stream)?;
            next.v_buf
                .copy_d2d_async(0, self.v_buf.dev_ptr(), copy_toks * row_b, stream)?;
            if sc_b > 0 {
                if let (Some(dst_ks), Some(src_ks)) = (&next.k_scales, &self.k_scales) {
                    dst_ks.copy_d2d_async(0, src_ks.dev_ptr(), copy_toks * sc_b, stream)?;
                }
                if let (Some(dst_vs), Some(src_vs)) = (&next.v_scales, &self.v_scales) {
                    dst_vs.copy_d2d_async(0, src_vs.dev_ptr(), copy_toks * sc_b, stream)?;
                }
            }
            if let (Some(dst_kr), Some(src_kr)) = (&next.k_raw_buf, &self.k_raw_buf) {
                let copy_b = src_kr.len().min(dst_kr.len());
                dst_kr.copy_d2d_async(0, src_kr.dev_ptr(), copy_b, stream)?;
            }
            if let (Some(dst_kp), Some(src_kp)) = (&next.k_pool_buf, &self.k_pool_buf) {
                let blks = copy_toks / self.compress_ratio.max(1);
                let blk_b = cfg.indexer_head_dim * 2;
                if blks > 0 {
                    dst_kp.copy_d2d_async(
                        0,
                        src_kp.dev_ptr(),
                        (blks * blk_b).min(src_kp.len()),
                        stream,
                    )?;
                }
            }
        }
        stream.synchronize()?;
        *self = next;
        Ok(())
    }
}

struct TpSingleAttnState {
    gdn_conv_banks: [Vec<Option<Arc<CudaBuffer>>>; 3],
    gdn_ssm_banks: [Vec<Option<CudaBufferView>>; 3],
    gdn_conv_bytes: usize,
    gdn_ssm_bytes: usize,
    replay_cap: usize,
    gdn_replay: Vec<Option<TpSingleGdnReplay>>,
    qsa_caches: Vec<Option<TpPeerQsaCache>>,
    mtp_qsa_cache: Option<TpPeerQsaCache>,
}

struct TpPeerPagedQsaLayer {
    compress_ratio: usize,
    k_data: Arc<CudaBuffer>,
    v_data: Arc<CudaBuffer>,
    k_scales: Option<Arc<CudaBuffer>>,
    v_scales: Option<Arc<CudaBuffer>>,
    k_raw_ring: Option<Arc<CudaBuffer>>,
    k_pool_pages: Option<Arc<CudaBuffer>>,
}

struct TpBatchAttnState {
    max_batch: usize,
    total_pages: usize,
    max_pages_per_slot: usize,
    kv_bits: Qwen4KvBits,
    gdn_bf16: bool,
    conv_slot_elems: usize,
    ssm_slot_elems: usize,
    ssm_elem_bytes: usize,
    gdn_conv: Vec<Option<Arc<CudaBuffer>>>,
    gdn_ssm: Vec<Option<Arc<CudaBuffer>>>,
    chk_cap: usize,
    chk_conv: Vec<Option<Arc<CudaBuffer>>>,
    chk_ssm: Vec<Option<Arc<CudaBuffer>>>,
    qsa_layers: Vec<Option<TpPeerPagedQsaLayer>>,
    mtp_qsa: Option<TpPeerPagedQsaLayer>,
    dev1_page_table: Arc<CudaBuffer>,
    dev1_zero: Arc<CudaBuffer>,
}

struct TpAttnDynamic {
    single: Option<TpSingleAttnState>,
    batch: Option<TpBatchAttnState>,
    idx_scores: Option<Arc<CudaBuffer>>,
    idx_scores_cap: usize,
    idx_top: Option<Arc<CudaBuffer>>,
    idx_top_cap: usize,
}

/// Per-engine scratch & cross-device synchronization state for `TP2 + EP2` execution.
pub struct Qwen4TpScratch {
    dev0_id: i32,
    dev1_id: i32,
    p2p_ok: bool,
    ll16_on: bool,
    max_tok: usize,
    d: usize,
    top_k: usize,
    // GPU 0 wire & event buffers
    dev0_pack_in: Arc<CudaBuffer>,
    dev0_send_bf16: Arc<CudaBuffer>,
    dev0_recv_bf16: Arc<CudaBuffer>,
    dev0_recv_out: Arc<CudaBuffer>,
    dev0_ll16_inbox: Arc<CudaBuffer>,
    dev0_ll16_send_seq: Arc<CudaBuffer>,
    dev0_ll16_recv_seq: Arc<CudaBuffer>,
    ev_go: CudaEvent,
    // Optional portable pinned host staging (when !p2p_ok)
    h_stage_in: Option<PortablePinnedBuffer>,
    h_stage_out: Option<PortablePinnedBuffer>,
    // GPU 1 stream, event & compute workspace
    dev1: CudaDevice,
    stream1: CudaStream,
    ev_done: CudaEvent,
    dev1_pack_in: Arc<CudaBuffer>,
    dev1_recv_bf16: Arc<CudaBuffer>,
    dev1_send_bf16: Arc<CudaBuffer>,
    dev1_ll16_inbox: Arc<CudaBuffer>,
    dev1_ll16_send_seq: Arc<CudaBuffer>,
    dev1_ll16_recv_seq: Arc<CudaBuffer>,
    dev1_cur: Arc<CudaBuffer>,
    dev1_block_out: Arc<CudaBuffer>,
    dev1_step_state: Arc<CudaBuffer>,
    dev1_meta: Arc<CudaBuffer>,
    // GPU 1 router + MoE + shared-expert scratch
    dev1_router_logits: Arc<CudaBuffer>,
    dev1_router_done: Arc<CudaBuffer>,
    dev1_topk_experts: Arc<CudaBuffer>,
    dev1_topk_weights: Arc<CudaBuffer>,
    dev1_moe_plan: Arc<CudaBuffer>,
    dev1_moe_slot_inter: Arc<CudaBuffer>,
    dev1_moe_slot_out: Arc<CudaBuffer>,
    dev1_shexp_inter: Arc<CudaBuffer>,
    // GPU 1 GDN + QSA attention scratch
    dev1_gdn_qkvz: Arc<CudaBuffer>,
    dev1_gdn_ba: Arc<CudaBuffer>,
    dev1_gdn_beta: Arc<CudaBuffer>,
    dev1_gdn_g: Arc<CudaBuffer>,
    dev1_gdn_q: Arc<CudaBuffer>,
    dev1_gdn_k: Arc<CudaBuffer>,
    dev1_gdn_v: Arc<CudaBuffer>,
    dev1_gdn_out: Arc<CudaBuffer>,
    dev1_gdn_done: Arc<CudaBuffer>,
    dev1_qsa_qkv: Arc<CudaBuffer>,
    dev1_qsa_q_full: Arc<CudaBuffer>,
    dev1_qsa_q: Arc<CudaBuffer>,
    dev1_qsa_gate: Arc<CudaBuffer>,
    dev1_qsa_k: Arc<CudaBuffer>,
    dev1_qsa_v: Arc<CudaBuffer>,
    dev1_qsa_out: Arc<CudaBuffer>,
    dev1_qsa_idx_q: Arc<CudaBuffer>,
    dev1_qsa_idx_k: Arc<CudaBuffer>,
    dev1_part_o: Arc<CudaBuffer>,
    dev1_part_ml: Arc<CudaBuffer>,
    dev1_mrope_deltas: Arc<CudaBuffer>,
    dyn_state: RefCell<TpAttnDynamic>,
}

#[inline]
fn align16(n: usize) -> usize {
    (n + 15) & !15
}

const TP_META_MAX_BYTES: usize = 16 * 1024;

impl Qwen4TpScratch {
    #[inline]
    fn pack_layout(n_tok: usize, d: usize, top_k: usize) -> (usize, usize, usize) {
        let x_bytes = align16(n_tok * d * 4);
        let exp_bytes = align16(n_tok * top_k * 4);
        let w_bytes = align16(n_tok * top_k * 4);
        (x_bytes, x_bytes + exp_bytes, x_bytes + exp_bytes + w_bytes)
    }

    pub fn new(
        dev0: &CudaDevice,
        peer: &Qwen4TpPeer,
        cfg: &Qwen4Config,
        max_tok: usize,
    ) -> Result<Self> {
        let d = cfg.hidden_size;
        let top_k = cfg.n_experts_used;
        let cap_tok = max_tok.max(64);
        let (_, _, max_pack_bytes) = Self::pack_layout(cap_tok, d, top_k);
        let max_out_bytes = cap_tok * d * 4;
        let max_bf16_wire = align16(cap_tok * d * 2) + TP_META_MAX_BYTES;
        let ll16_bytes = ((4 * d + 5) / 6) * 16 + 64;
        let moe_pairs = (cap_tok * top_k)
            .min(MOE_PREFILL_MAX_PAIRS)
            .max(16 * top_k);
        let ll16_on = peer.p2p_ok
            && std::env::var("LOOPY_QWEN4_TP_LL16")
                .is_ok_and(|v| matches!(v.trim(), "1" | "true" | "TRUE"));

        let conv_ch = cfg.ssm_conv_channels().max(16);
        let val_dim = cfg.ssm_value_dim().max(16);
        let key_dim = cfg.ssm_key_dim().max(16);
        let h_v = cfg.ssm_time_step_rank.max(1);
        let q_dim = (cfg.n_heads * cfg.head_dim).max(16);
        let kv_dim = (cfg.n_kv_heads * cfg.head_dim).max(16);
        let idx_q_dim = (cfg.indexer_n_heads * cfg.indexer_head_dim).max(16);
        let idx_k_dim = cfg.indexer_head_dim.max(16);

        dev0.set_current()?;
        let dev0_pack_in = dev0.alloc_uninit(max_pack_bytes, Some("q4_tp_d0_pack"))?;
        let dev0_send_bf16 = dev0.alloc_zeroed(max_bf16_wire, Some("q4_tp_d0_sbf16"))?;
        let dev0_recv_bf16 = dev0.alloc_zeroed(max_bf16_wire, Some("q4_tp_d0_rbf16"))?;
        let dev0_recv_out = dev0.alloc_uninit(max_out_bytes, Some("q4_tp_d0_recv"))?;
        let dev0_ll16_inbox = dev0.alloc_zeroed(ll16_bytes, Some("q4_tp_d0_ll16"))?;
        let dev0_ll16_send_seq = dev0.alloc_zeroed(16, Some("q4_tp_d0_ll16_sseq"))?;
        let dev0_ll16_recv_seq = dev0.alloc_zeroed(16, Some("q4_tp_d0_ll16_rseq"))?;
        let ev_go = CudaEvent::new_disable_timing()?;

        let (h_stage_in, h_stage_out) = if !peer.p2p_ok {
            (
                Some(PortablePinnedBuffer::alloc(max_pack_bytes.max(max_bf16_wire))?),
                Some(PortablePinnedBuffer::alloc(max_out_bytes.max(max_bf16_wire))?),
            )
        } else {
            (None, None)
        };

        peer.device.set_current()?;
        let stream1 = CudaStream::new()?;
        let ev_done = CudaEvent::new_disable_timing()?;
        CudaKernels::new().qwen4_quant_warmup(&stream1)?;
        stream1.synchronize()?;

        let d1 = &peer.device;
        let dev1_pack_in = d1.alloc_uninit(max_pack_bytes, Some("q4_tp_d1_pack"))?;
        let dev1_recv_bf16 = d1.alloc_zeroed(max_bf16_wire, Some("q4_tp_d1_rbf16"))?;
        let dev1_send_bf16 = d1.alloc_zeroed(max_bf16_wire, Some("q4_tp_d1_sbf16"))?;
        let dev1_ll16_inbox = d1.alloc_zeroed(ll16_bytes, Some("q4_tp_d1_ll16"))?;
        let dev1_ll16_send_seq = d1.alloc_zeroed(16, Some("q4_tp_d1_ll16_sseq"))?;
        let dev1_ll16_recv_seq = d1.alloc_zeroed(16, Some("q4_tp_d1_ll16_rseq"))?;
        let dev1_cur = d1.alloc_uninit(max_out_bytes, Some("q4_tp_d1_cur"))?;
        let dev1_block_out = d1.alloc_uninit(max_out_bytes, Some("q4_tp_d1_out"))?;
        let dev1_step_state = d1.alloc_zeroed(
            std::mem::size_of::<DeviceStepState>().max(64),
            Some("q4_tp_d1_step"),
        )?;
        let dev1_meta = d1.alloc_zeroed(TP_META_MAX_BYTES, Some("q4_tp_d1_meta"))?;

        let dev1_router_logits = d1.alloc_uninit(
            (cap_tok * cfg.n_experts * 4).max(16),
            Some("q4_tp_d1_rtr"),
        )?;
        let dev1_router_done = d1.alloc_zeroed(16, Some("q4_tp_d1_rtr_done"))?;
        let dev1_topk_experts =
            d1.alloc_uninit((cap_tok * top_k * 4).max(16), Some("q4_tp_d1_topke"))?;
        let dev1_topk_weights =
            d1.alloc_uninit((cap_tok * top_k * 4).max(16), Some("q4_tp_d1_topkw"))?;
        let dev1_moe_plan = d1.alloc_zeroed(QWEN4_MOE_PLAN_BYTES, Some("q4_tp_d1_plan"))?;
        let dev1_moe_slot_inter = d1.alloc_uninit(
            (moe_pairs * cfg.expert_ff).max(16 * (top_k + 1) * cfg.expert_ff) * 4,
            Some("q4_tp_d1_inter"),
        )?;
        let dev1_moe_slot_out = d1.alloc_uninit(
            (moe_pairs * d).max(16 * (top_k + 1) * d) * 4,
            Some("q4_tp_d1_slot_out"),
        )?;
        let dev1_shexp_inter = d1.alloc_uninit(
            (cap_tok * cfg.shared_expert_ff.max(16) * 4).max(16),
            Some("q4_tp_d1_sh_inter"),
        )?;

        let (
            dev1_gdn_qkvz,
            dev1_gdn_ba,
            dev1_gdn_beta,
            dev1_gdn_g,
            dev1_gdn_q,
            dev1_gdn_k,
            dev1_gdn_v,
            dev1_gdn_out,
            dev1_gdn_done,
            dev1_qsa_qkv,
            dev1_qsa_q_full,
            dev1_qsa_q,
            dev1_qsa_gate,
            dev1_qsa_k,
            dev1_qsa_v,
            dev1_qsa_out,
            dev1_qsa_idx_q,
            dev1_qsa_idx_k,
            dev1_part_o,
            dev1_part_ml,
            dev1_mrope_deltas,
        ) = if peer.symmetric_tp2 {
            (
                d1.alloc_uninit(
                    (cap_tok * (conv_ch + val_dim) * 4).max(16),
                    Some("q4_tp1_qkvz"),
                )?,
                d1.alloc_uninit((cap_tok * 2 * h_v * 4).max(16), Some("q4_tp1_ba"))?,
                d1.alloc_uninit((cap_tok * h_v * 4).max(16), Some("q4_tp1_beta"))?,
                d1.alloc_uninit((cap_tok * h_v * 4).max(16), Some("q4_tp1_g"))?,
                d1.alloc_uninit((cap_tok * key_dim * 4).max(16), Some("q4_tp1_gq"))?,
                d1.alloc_uninit((cap_tok * key_dim * 4).max(16), Some("q4_tp1_gk"))?,
                d1.alloc_uninit((cap_tok * val_dim * 4).max(16), Some("q4_tp1_gv"))?,
                d1.alloc_uninit((cap_tok * val_dim * 4).max(16), Some("q4_tp1_gout"))?,
                d1.alloc_zeroed((h_v * 4).max(16), Some("q4_tp1_gdone"))?,
                d1.alloc_uninit(
                    (cap_tok * (2 * q_dim + 2 * kv_dim) * 4).max(16),
                    Some("q4_tp1_qqkv"),
                )?,
                d1.alloc_uninit((cap_tok * 2 * q_dim * 4).max(16), Some("q4_tp1_qqf"))?,
                d1.alloc_uninit((cap_tok * q_dim * 4).max(16), Some("q4_tp1_qq"))?,
                d1.alloc_uninit((cap_tok * q_dim * 4).max(16), Some("q4_tp1_qg"))?,
                d1.alloc_uninit((cap_tok * kv_dim * 4).max(16), Some("q4_tp1_qk"))?,
                d1.alloc_uninit((cap_tok * kv_dim * 4).max(16), Some("q4_tp1_qv"))?,
                d1.alloc_uninit((cap_tok * q_dim * 4).max(16), Some("q4_tp1_qout"))?,
                d1.alloc_uninit((cap_tok * idx_q_dim * 4).max(16), Some("q4_tp1_iq"))?,
                d1.alloc_uninit((cap_tok * idx_k_dim * 4).max(16), Some("q4_tp1_ik"))?,
                d1.alloc_zeroed(
                    (64 * MAX_ATTN_SPLITS * cfg.n_heads.max(1) * cfg.value_dim.max(1) * 4).max(16),
                    Some("q4_tp1_parto"),
                )?,
                d1.alloc_zeroed(
                    (64 * MAX_ATTN_SPLITS * cfg.n_heads.max(1) * 2 * 4).max(16),
                    Some("q4_tp1_partml"),
                )?,
                d1.alloc_zeroed(512, Some("q4_tp1_mrope_d"))?,
            )
        } else {
            let tiny = || d1.alloc_zeroed(16, Some("q4_tp1_stub"));
            (
                tiny()?,
                tiny()?,
                tiny()?,
                tiny()?,
                tiny()?,
                tiny()?,
                tiny()?,
                tiny()?,
                tiny()?,
                tiny()?,
                tiny()?,
                tiny()?,
                tiny()?,
                tiny()?,
                tiny()?,
                tiny()?,
                tiny()?,
                tiny()?,
                tiny()?,
                tiny()?,
                tiny()?,
            )
        };

        dev0.set_current()?;

        Ok(Self {
            dev0_id: peer.dev0_id,
            dev1_id: peer.dev1_id,
            p2p_ok: peer.p2p_ok,
            ll16_on,
            max_tok: cap_tok,
            d,
            top_k,
            dev0_pack_in,
            dev0_send_bf16,
            dev0_recv_bf16,
            dev0_recv_out,
            dev0_ll16_inbox,
            dev0_ll16_send_seq,
            dev0_ll16_recv_seq,
            ev_go,
            h_stage_in,
            h_stage_out,
            dev1: peer.device.clone(),
            stream1,
            ev_done,
            dev1_pack_in,
            dev1_recv_bf16,
            dev1_send_bf16,
            dev1_ll16_inbox,
            dev1_ll16_send_seq,
            dev1_ll16_recv_seq,
            dev1_cur,
            dev1_block_out,
            dev1_step_state,
            dev1_meta,
            dev1_router_logits,
            dev1_router_done,
            dev1_topk_experts,
            dev1_topk_weights,
            dev1_moe_plan,
            dev1_moe_slot_inter,
            dev1_moe_slot_out,
            dev1_shexp_inter,
            dev1_gdn_qkvz,
            dev1_gdn_ba,
            dev1_gdn_beta,
            dev1_gdn_g,
            dev1_gdn_q,
            dev1_gdn_k,
            dev1_gdn_v,
            dev1_gdn_out,
            dev1_gdn_done,
            dev1_qsa_qkv,
            dev1_qsa_q_full,
            dev1_qsa_q,
            dev1_qsa_gate,
            dev1_qsa_k,
            dev1_qsa_v,
            dev1_qsa_out,
            dev1_qsa_idx_q,
            dev1_qsa_idx_k,
            dev1_part_o,
            dev1_part_ml,
            dev1_mrope_deltas,
            dyn_state: RefCell::new(TpAttnDynamic {
                single: None,
                batch: None,
                idx_scores: None,
                idx_scores_cap: 0,
                idx_top: None,
                idx_top_cap: 0,
            }),
        })
    }

    pub fn ensure_capacity(
        &mut self,
        dev0: &CudaDevice,
        peer: &Qwen4TpPeer,
        cfg: &Qwen4Config,
        need_tok: usize,
    ) -> Result<()> {
        if need_tok <= self.max_tok {
            return Ok(());
        }
        let prev_dyn = self.dyn_state.replace(TpAttnDynamic {
            single: None,
            batch: None,
            idx_scores: None,
            idx_scores_cap: 0,
            idx_top: None,
            idx_top_cap: 0,
        });
        *self = Self::new(dev0, peer, cfg, need_tok.next_power_of_two())?;
        *self.dyn_state.borrow_mut() = prev_dyn;
        Ok(())
    }

    fn with_dev1<F, T>(&self, f: F) -> Result<T>
    where
        F: FnOnce() -> Result<T>,
    {
        self.dev1.set_current()?;
        let res = f();
        let rc = unsafe { loopy_cuda::ffi::loopy_cuda_set_device(self.dev0_id) };
        let val = res?;
        loopy_cuda::ffi::check_cuda(rc)?;
        Ok(val)
    }

    fn ensure_dev1_indexer_scratch(
        &self,
        dyn_st: &mut TpAttnDynamic,
        n_tok: usize,
        max_blocks: usize,
        n_top: usize,
    ) -> Result<(u64, u64)> {
        let need_sc = (n_tok * max_blocks).max(4096);
        if dyn_st.idx_scores_cap < need_sc || dyn_st.idx_scores.is_none() {
            self.stream1.synchronize()?;
            dyn_st.idx_scores = Some(
                self.dev1
                    .alloc_uninit(need_sc * 4, Some("q4_tp1_idx_scores"))?,
            );
            dyn_st.idx_scores_cap = need_sc;
        }
        let need_top = (n_tok * n_top.max(1)).max(1024);
        if dyn_st.idx_top_cap < need_top || dyn_st.idx_top.is_none() {
            self.stream1.synchronize()?;
            dyn_st.idx_top =
                Some(self.dev1.alloc_uninit(need_top * 4, Some("q4_tp1_idx_top"))?);
            dyn_st.idx_top_cap = need_top;
        }
        Ok((
            dyn_st.idx_scores.as_ref().unwrap().dev_ptr(),
            dyn_st.idx_top.as_ref().unwrap().dev_ptr(),
        ))
    }

    // -----------------------------------------------------------------------
    // Single-Stream (`CudaQwen4Engine`) Peer Attention State Management
    // -----------------------------------------------------------------------

    pub fn init_single_attn_state(
        &self,
        peer: &Qwen4TpPeer,
        cfg: &Qwen4Config,
        init_cap: usize,
        kv_bits: Qwen4KvBits,
        compact_kv: bool,
    ) -> Result<()> {
        if !peer.symmetric_tp2 {
            return Ok(());
        }
        let mut dyn_st = self.dyn_state.borrow_mut();
        if dyn_st.single.is_some() {
            return Ok(());
        }
        let st = self.with_dev1(|| {
            let gdn_conv_bytes = cfg.ssm_conv_history() * cfg.ssm_conv_channels() * 4;
            let gdn_ssm_bytes = cfg.ssm_time_step_rank * cfg.ssm_state_size * cfg.ssm_state_size * 4;
            let n_gdn = peer
                .layers
                .iter()
                .filter(|l| matches!(l.attn, Some(Qwen4AttentionWeights::Gdn(_))))
                .count();
            let ssm_stride = (gdn_ssm_bytes.max(16) + 255) & !255;
            let arena_a = self
                .dev1
                .alloc_zeroed((n_gdn * ssm_stride).max(256), Some("q4_tp1_ssm_a"))?;
            let arena_b = self
                .dev1
                .alloc_zeroed((n_gdn * ssm_stride).max(256), Some("q4_tp1_ssm_b"))?;
            let arena_c = self
                .dev1
                .alloc_zeroed((n_gdn * ssm_stride).max(256), Some("q4_tp1_ssm_c"))?;

            let mut conv_a = Vec::with_capacity(peer.layers.len());
            let mut conv_b = Vec::with_capacity(peer.layers.len());
            let mut conv_c = Vec::with_capacity(peer.layers.len());
            let mut ssm_a = Vec::with_capacity(peer.layers.len());
            let mut ssm_b = Vec::with_capacity(peer.layers.len());
            let mut ssm_c = Vec::with_capacity(peer.layers.len());
            let mut gdn_replay = Vec::with_capacity(peer.layers.len());
            let mut qsa_caches = Vec::with_capacity(peer.layers.len());
            let mut gdn_idx = 0usize;
            let conv_ch = cfg.ssm_conv_channels();
            let val_dim = cfg.ssm_value_dim();
            let h_v = cfg.ssm_time_step_rank;

            for (il, pl) in peer.layers.iter().enumerate() {
                let lcfg = &cfg.layers[il];
                match &pl.attn {
                    Some(Qwen4AttentionWeights::Gdn(gw)) => {
                        conv_a.push(Some(
                            self.dev1
                                .alloc_zeroed(gdn_conv_bytes.max(16), Some("q4_tp1_conva"))?,
                        ));
                        conv_b.push(Some(
                            self.dev1
                                .alloc_zeroed(gdn_conv_bytes.max(16), Some("q4_tp1_convb"))?,
                        ));
                        conv_c.push(Some(
                            self.dev1
                                .alloc_zeroed(gdn_conv_bytes.max(16), Some("q4_tp1_convc"))?,
                        ));
                        ssm_a.push(Some(
                            arena_a.view(gdn_idx * ssm_stride, gdn_ssm_bytes.max(16))?,
                        ));
                        ssm_b.push(Some(
                            arena_b.view(gdn_idx * ssm_stride, gdn_ssm_bytes.max(16))?,
                        ));
                        ssm_c.push(Some(
                            arena_c.view(gdn_idx * ssm_stride, gdn_ssm_bytes.max(16))?,
                        ));
                        gdn_idx += 1;
                        let qkv_stride = match &gw.qkv_gate {
                            Qwen4GdnQkvGate::Merged(_) => conv_ch + val_dim,
                            Qwen4GdnQkvGate::Split { .. } => conv_ch,
                        };
                        gdn_replay.push(Some(TpSingleGdnReplay {
                            qkv_saved: self.dev1.alloc_uninit(
                                (MAX_VERIFY_TOKENS * qkv_stride * 4).max(16),
                                Some("q4_tp1_qkvs"),
                            )?,
                            g_saved: self.dev1.alloc_uninit(
                                (MAX_VERIFY_TOKENS * h_v * 4).max(16),
                                Some("q4_tp1_gs"),
                            )?,
                            beta_saved: self.dev1.alloc_uninit(
                                (MAX_VERIFY_TOKENS * h_v * 4).max(16),
                                Some("q4_tp1_bs"),
                            )?,
                            qkv_stride,
                        }));
                        qsa_caches.push(None);
                    }
                    Some(Qwen4AttentionWeights::Qsa(_)) => {
                        conv_a.push(None);
                        conv_b.push(None);
                        conv_c.push(None);
                        ssm_a.push(None);
                        ssm_b.push(None);
                        ssm_c.push(None);
                        gdn_replay.push(None);
                        qsa_caches.push(Some(TpPeerQsaCache::alloc(
                            &self.dev1,
                            cfg,
                            lcfg.compress_ratio,
                            init_cap,
                            kv_bits,
                            compact_kv,
                        )?));
                    }
                    None => {
                        conv_a.push(None);
                        conv_b.push(None);
                        conv_c.push(None);
                        ssm_a.push(None);
                        ssm_b.push(None);
                        ssm_c.push(None);
                        gdn_replay.push(None);
                        qsa_caches.push(None);
                    }
                }
            }
            let mtp_qsa_cache = if peer
                .mtp_layer
                .as_ref()
                .is_some_and(|m| matches!(m.attn, Some(Qwen4AttentionWeights::Qsa(_))))
            {
                let mcfg = &cfg.layers[cfg.n_trunk_layers];
                Some(TpPeerQsaCache::alloc(
                    &self.dev1,
                    cfg,
                    mcfg.compress_ratio,
                    init_cap,
                    kv_bits,
                    compact_kv,
                )?)
            } else {
                None
            };
            Ok(TpSingleAttnState {
                gdn_conv_banks: [conv_a, conv_b, conv_c],
                gdn_ssm_banks: [ssm_a, ssm_b, ssm_c],
                gdn_conv_bytes,
                gdn_ssm_bytes,
                replay_cap: MAX_VERIFY_TOKENS,
                gdn_replay,
                qsa_caches,
                mtp_qsa_cache,
            })
        })?;
        dyn_st.single = Some(st);
        Ok(())
    }

    pub fn reset_single(&self) -> Result<()> {
        let dyn_st = self.dyn_state.borrow();
        let Some(ref st) = dyn_st.single else {
            return Ok(());
        };
        self.with_dev1(|| {
            for b in 0..3 {
                for c in st.gdn_conv_banks[b].iter().flatten() {
                    c.zero_async(&self.stream1)?;
                }
                for s in st.gdn_ssm_banks[b].iter().flatten() {
                    s.zero_async(&self.stream1)?;
                }
            }
            for qsa in st.qsa_caches.iter().flatten() {
                if let Some(ref kr) = qsa.k_raw_buf {
                    kr.zero_async(&self.stream1)?;
                }
            }
            if let Some(ref mq) = st.mtp_qsa_cache {
                if let Some(ref kr) = mq.k_raw_buf {
                    kr.zero_async(&self.stream1)?;
                }
            }
            self.dev1_mrope_deltas.zero_async(&self.stream1)?;
            self.stream1.synchronize()?;
            Ok(())
        })
    }

    pub fn ensure_single_qsa_capacity(
        &self,
        cfg: &Qwen4Config,
        needed: usize,
        cur_len: usize,
        mtp_len: usize,
    ) -> Result<()> {
        let mut dyn_st = self.dyn_state.borrow_mut();
        let Some(ref mut st) = dyn_st.single else {
            return Ok(());
        };
        let needs_grow = st.qsa_caches.iter().flatten().any(|c| c.capacity < needed)
            || st.mtp_qsa_cache.as_ref().is_some_and(|c| c.capacity < needed);
        if !needs_grow {
            return Ok(());
        }
        self.with_dev1(|| {
            for qsa in st.qsa_caches.iter_mut().flatten() {
                qsa.grow(&self.dev1, &self.stream1, cfg, needed, cur_len)?;
            }
            if let Some(ref mut mq) = st.mtp_qsa_cache {
                mq.grow(&self.dev1, &self.stream1, cfg, needed, mtp_len)?;
            }
            Ok(())
        })
    }

    pub fn ensure_single_replay_cap(&self, cfg: &Qwen4Config, need_tok: usize) -> Result<()> {
        let mut dyn_st = self.dyn_state.borrow_mut();
        let Some(ref mut st) = dyn_st.single else {
            return Ok(());
        };
        if st.replay_cap >= need_tok {
            return Ok(());
        }
        let new_cap = need_tok.max(64);
        let h_v = cfg.ssm_time_step_rank;
        self.with_dev1(|| {
            self.stream1.synchronize()?;
            for slot in st.gdn_replay.iter_mut().flatten() {
                slot.qkv_saved = self.dev1.alloc_uninit(
                    (new_cap * slot.qkv_stride * 4).max(16),
                    Some("q4_tp1_qkvs"),
                )?;
                slot.g_saved = self
                    .dev1
                    .alloc_uninit((new_cap * h_v * 4).max(16), Some("q4_tp1_gs"))?;
                slot.beta_saved = self
                    .dev1
                    .alloc_uninit((new_cap * h_v * 4).max(16), Some("q4_tp1_bs"))?;
            }
            st.replay_cap = new_cap;
            Ok(())
        })
    }

    /// Mirrors `encode_snapshot_replay_states_for_bank` onto GPU 1 (`stream0 -> ev_go -> stream1 -> ev_done -> stream0`).
    pub fn encode_single_snapshot_or_restore(&self, stream0: &CudaStream, bank: usize) -> Result<()> {
        let dyn_st = self.dyn_state.borrow();
        let Some(ref st) = dyn_st.single else {
            return Ok(());
        };
        let (src_b, dst_b) = if bank % 2 == 1 { (1, 0) } else { (0, 1) };
        self.ev_go.record(stream0)?;
        self.with_dev1(|| {
            self.stream1.wait_event(&self.ev_go)?;
            for il in 0..st.gdn_conv_banks[0].len() {
                if let (Some(sc), Some(dc)) = (
                    &st.gdn_conv_banks[src_b][il],
                    &st.gdn_conv_banks[dst_b][il],
                ) {
                    dc.copy_d2d_async(0, sc.dev_ptr(), st.gdn_conv_bytes, &self.stream1)?;
                }
                if let (Some(ss), Some(ds)) = (
                    &st.gdn_ssm_banks[src_b][il],
                    &st.gdn_ssm_banks[dst_b][il],
                ) {
                    ds.copy_d2d_async(0, ss.dev_ptr(), st.gdn_ssm_bytes, &self.stream1)?;
                }
            }
            self.ev_done.record(&self.stream1)?;
            Ok(())
        })?;
        stream0.wait_event(&self.ev_done)?;
        Ok(())
    }

    pub fn sync_single_bank_to_zero(&self, stream0: &CudaStream, active_bank: usize) -> Result<()> {
        let b = active_bank % 3;
        if b == 0 {
            return Ok(());
        }
        let dyn_st = self.dyn_state.borrow();
        let Some(ref st) = dyn_st.single else {
            return Ok(());
        };
        self.ev_go.record(stream0)?;
        self.with_dev1(|| {
            self.stream1.wait_event(&self.ev_go)?;
            for il in 0..st.gdn_conv_banks[0].len() {
                if let (Some(sc), Some(dc)) =
                    (&st.gdn_conv_banks[b][il], &st.gdn_conv_banks[0][il])
                {
                    dc.copy_d2d_async(0, sc.dev_ptr(), st.gdn_conv_bytes, &self.stream1)?;
                }
                if let (Some(ss), Some(ds)) = (&st.gdn_ssm_banks[b][il], &st.gdn_ssm_banks[0][il]) {
                    ds.copy_d2d_async(0, ss.dev_ptr(), st.gdn_ssm_bytes, &self.stream1)?;
                }
            }
            self.ev_done.record(&self.stream1)?;
            Ok(())
        })?;
        stream0.wait_event(&self.ev_done)?;
        Ok(())
    }

    /// Mirrors `encode_replay_commit_kernels` onto GPU 1 (graph-capturable!).
    pub fn encode_single_replay_commit(
        &self,
        peer: &Qwen4TpPeer,
        cfg: &Qwen4Config,
        kernels: &CudaKernels,
        stream0: &CudaStream,
        mode: u8,
        bank: usize,
        n_keep: usize,
    ) -> Result<()> {
        if !peer.symmetric_tp2 {
            return Ok(());
        }
        let dyn_st = self.dyn_state.borrow();
        let Some(ref st) = dyn_st.single else {
            return Ok(());
        };
        let h_k = cfg.ssm_group_count as u32;
        let h_v = cfg.ssm_time_step_rank as u32;
        let hd = cfg.ssm_state_size as u32;
        let d_conv = cfg.ssm_conv_kernel as u32;
        let eps = cfg.rms_norm_eps;
        let b = bank % 3;

        self.ev_go.record(stream0)?;
        self.with_dev1(|| {
            self.stream1.wait_event(&self.ev_go)?;
            if mode != 0 {
                let (src_b, dst_b) = if b == 1 { (0, 1) } else { (1, 0) };
                for il in 0..peer.layers.len() {
                    if let (Some(sc), Some(dc)) = (
                        &st.gdn_conv_banks[src_b][il],
                        &st.gdn_conv_banks[dst_b][il],
                    ) {
                        dc.copy_d2d_async(0, sc.dev_ptr(), st.gdn_conv_bytes, &self.stream1)?;
                    }
                    if let (Some(ss), Some(ds)) =
                        (&st.gdn_ssm_banks[src_b][il], &st.gdn_ssm_banks[dst_b][il])
                    {
                        ds.copy_d2d_async(0, ss.dev_ptr(), st.gdn_ssm_bytes, &self.stream1)?;
                    }
                }
            }
            for (il, pl) in peer.layers.iter().enumerate() {
                if let (
                    Some(Qwen4AttentionWeights::Gdn(gw)),
                    Some(slot),
                    Some(conv_dst),
                    Some(ssm_dst),
                ) = (
                    &pl.attn,
                    &st.gdn_replay[il],
                    &st.gdn_conv_banks[b][il],
                    &st.gdn_ssm_banks[b][il],
                ) {
                    kernels.qwen4_gdn_conv1d_silu_l2norm(
                        &self.stream1,
                        slot.qkv_saved.dev_ptr(),
                        slot.qkv_stride as u32,
                        gw.conv1d.dev_ptr(),
                        conv_dst.dev_ptr(),
                        n_keep as u32,
                        h_k,
                        h_v,
                        hd,
                        hd,
                        d_conv,
                        eps,
                        0,
                        0,
                        0,
                        self.dev1_gdn_k.dev_ptr(),
                        self.dev1_gdn_v.dev_ptr(),
                    )?;
                    kernels.qwen4_gdn_recurrence(
                        &self.stream1,
                        self.dev1_gdn_q.dev_ptr(),
                        self.dev1_gdn_k.dev_ptr(),
                        self.dev1_gdn_v.dev_ptr(),
                        slot.g_saved.dev_ptr(),
                        slot.beta_saved.dev_ptr(),
                        ssm_dst.dev_ptr(),
                        n_keep as u32,
                        h_k,
                        h_v,
                        hd,
                        hd,
                        0,
                        0,
                        0,
                    )?;
                }
            }
            self.ev_done.record(&self.stream1)?;
            Ok(())
        })?;
        stream0.wait_event(&self.ev_done)?;
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Wire Transport Helpers (BF16 4 KiB/tok + Optional Zero-Event LL16)
    // -----------------------------------------------------------------------

    fn send_cur_and_meta_to_dev1(
        &self,
        stream0: &CudaStream,
        x_f32_ptr: u64,
        n_tok: u32,
        meta_dev0_ptr: u64,
        meta_bytes: usize,
    ) -> Result<bool> {
        let n_elems = (n_tok as usize) * self.d;
        let bf16_bytes = align16(n_elems * 2);
        let total_wire = bf16_bytes + meta_bytes;

        if self.ll16_on && meta_bytes == 0 && n_tok <= 4 {
            q4a::p2p_ll16_send_and_snap(
                stream0,
                x_f32_ptr,
                self.dev1_ll16_inbox.dev_ptr(),
                self.dev0_ll16_send_seq.dev_ptr(),
                n_elems as u32,
            )?;
            return Ok(true);
        }

        // Snap GPU 0's sublayer input (`cur`) to the exact BF16-rounded FP32 values sent to GPU 1
        // so both GPUs' replicated MoE routers and replicated QSA Lightning Indexers see 100%
        // bit-identical inputs and never disagree on boundary top-k experts or sparse KV blocks!
        q4a::p2p_pack_and_snap_f32_to_bf16(
            stream0,
            x_f32_ptr,
            self.dev0_send_bf16.dev_ptr(),
            n_elems as u32,
        )?;
        if meta_bytes > 0 && meta_dev0_ptr != 0 {
            self.dev0_send_bf16
                .copy_d2d_async(bf16_bytes, meta_dev0_ptr, meta_bytes, stream0)?;
        }
        if !self.p2p_ok {
            let h_in = self.h_stage_in.as_ref().expect("host stage in");
            cuda_memcpy_d2h_raw_async(
                h_in.raw_ptr(),
                self.dev0_send_bf16.dev_ptr(),
                total_wire,
                stream0,
            )?;
        }
        self.ev_go.record(stream0)?;
        Ok(false)
    }

    fn recv_cur_and_meta_on_dev1(
        &self,
        n_tok: u32,
        meta_bytes: usize,
        used_ll16: bool,
    ) -> Result<u64> {
        let n_elems = (n_tok as usize) * self.d;
        let bf16_bytes = align16(n_elems * 2);
        let total_wire = bf16_bytes + meta_bytes;
        if used_ll16 {
            q4a::p2p_ll16_recv_to_f32(
                &self.stream1,
                self.dev1_ll16_inbox.dev_ptr(),
                self.dev1_cur.dev_ptr(),
                self.dev1_ll16_recv_seq.dev_ptr(),
                n_elems as u32,
                false,
            )?;
            return Ok(0);
        }
        self.stream1.wait_event(&self.ev_go)?;
        if self.p2p_ok {
            cuda_memcpy_peer_async(
                self.dev1_recv_bf16.dev_ptr(),
                self.dev1_id,
                self.dev0_send_bf16.dev_ptr(),
                self.dev0_id,
                total_wire,
                &self.stream1,
            )?;
        } else {
            let h_in = self.h_stage_in.as_ref().expect("host stage in");
            cuda_memcpy_h2d_raw_async(
                self.dev1_recv_bf16.dev_ptr(),
                h_in.raw_ptr(),
                total_wire,
                &self.stream1,
            )?;
        }
        q4a::p2p_unpack_bf16_to_f32(
            &self.stream1,
            self.dev1_recv_bf16.dev_ptr(),
            self.dev1_cur.dev_ptr(),
            n_elems as u32,
        )?;
        Ok(if meta_bytes > 0 {
            self.dev1_recv_bf16.dev_ptr() + bf16_bytes as u64
        } else {
            0
        })
    }

    fn push_dev1_partial_to_dev0(&self, n_tok: u32, use_ll16: bool) -> Result<()> {
        let n_elems = (n_tok as usize) * self.d;
        let bf16_bytes = n_elems * 2;
        if use_ll16 {
            q4a::p2p_ll16_send(
                &self.stream1,
                self.dev1_block_out.dev_ptr(),
                self.dev0_ll16_inbox.dev_ptr(),
                self.dev1_ll16_send_seq.dev_ptr(),
                n_elems as u32,
            )?;
            return Ok(());
        }
        q4a::p2p_pack_f32_to_bf16(
            &self.stream1,
            self.dev1_block_out.dev_ptr(),
            self.dev1_send_bf16.dev_ptr(),
            n_elems as u32,
        )?;
        if self.p2p_ok {
            cuda_memcpy_peer_async(
                self.dev0_recv_bf16.dev_ptr(),
                self.dev0_id,
                self.dev1_send_bf16.dev_ptr(),
                self.dev1_id,
                bf16_bytes,
                &self.stream1,
            )?;
        } else {
            let h_out = self.h_stage_out.as_ref().expect("host stage out");
            cuda_memcpy_d2h_raw_async(
                h_out.raw_ptr(),
                self.dev1_send_bf16.dev_ptr(),
                bf16_bytes,
                &self.stream1,
            )?;
        }
        self.ev_done.record(&self.stream1)?;
        Ok(())
    }

    fn finish_bf16_add_on_dev0(
        &self,
        stream0: &CudaStream,
        block_out_ptr: u64,
        n_tok: u32,
        used_ll16: bool,
    ) -> Result<()> {
        let n_elems = (n_tok as usize) * self.d;
        if used_ll16 {
            return Ok(q4a::p2p_ll16_recv_to_f32(
                stream0,
                self.dev0_ll16_inbox.dev_ptr(),
                block_out_ptr,
                self.dev0_ll16_recv_seq.dev_ptr(),
                n_elems as u32,
                true,
            )?);
        }
        stream0.wait_event(&self.ev_done)?;
        if !self.p2p_ok {
            let h_out = self.h_stage_out.as_ref().expect("host stage out");
            cuda_memcpy_h2d_raw_async(
                self.dev0_recv_bf16.dev_ptr(),
                h_out.raw_ptr(),
                n_elems * 2,
                stream0,
            )?;
        }
        q4a::p2p_add_bf16_to_f32(
            stream0,
            block_out_ptr,
            self.dev0_recv_bf16.dev_ptr(),
            n_elems as u32,
        )?;
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Sublayer 1 (`TP=2` Attention: Single-Stream GDN & QSA)
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_single_attn_start(
        &self,
        peer: &Qwen4TpPeer,
        layer_idx: Option<usize>,
        cfg: &Qwen4Config,
        kernels: &CudaKernels,
        stream0: &CudaStream,
        cur_ptr: u64,
        step_state_ptr: u64,
        n_tok: u32,
        start_pos: u32,
        indirect_pos: bool,
        dense_splits: u32,
        use_sparse_kernel: bool,
        save_replay: bool,
        gdn_mode: TpSingleGdnMode,
        mrope_delta_dev0_ptr: u64,
    ) -> Result<bool> {
        if !peer.symmetric_tp2 {
            return Ok(false);
        }
        let pl = match layer_idx {
            Some(il) => &peer.layers[il],
            None => match peer.mtp_layer.as_ref() {
                Some(m) => m,
                None => return Ok(false),
            },
        };
        let Some(ref attn_w) = pl.attn else {
            return Ok(false);
        };

        let meta_bytes = if indirect_pos { 16 } else { 0 };
        let used_ll16 = self.send_cur_and_meta_to_dev1(
            stream0,
            cur_ptr,
            n_tok,
            if indirect_pos { step_state_ptr } else { 0 },
            meta_bytes,
        )?;
        if !indirect_pos && mrope_delta_dev0_ptr != 0 && self.p2p_ok {
            // Optional M-RoPE decode delta mirror (4 bytes)
            let _ = mrope_delta_dev0_ptr;
        }

        let mut dyn_st = self.dyn_state.borrow_mut();
        self.with_dev1(|| {
            let meta_ptr1 = self.recv_cur_and_meta_on_dev1(n_tok, meta_bytes, used_ll16)?;
            let state_ptr1 = if indirect_pos {
                self.dev1_step_state
                    .copy_d2d_async(0, meta_ptr1, 16, &self.stream1)?;
                self.dev1_step_state.dev_ptr()
            } else {
                0
            };

            match attn_w {
                Qwen4AttentionWeights::Gdn(gdn_w) => {
                    let il = layer_idx.expect("MTP layer cannot be GDN");
                    let st = dyn_st
                        .single
                        .as_ref()
                        .ok_or_else(|| EngineError::Unsupported("TP2 single GDN state uninit".into()))?;
                    let (conv_in, conv_mid, conv_mid0, conv_mid1, ssm_in, ssm_mid, ssm_mid0, ssm_mid1) =
                        match gdn_mode {
                            TpSingleGdnMode::Normal(b) => (
                                st.gdn_conv_banks[b % 3][il].as_ref().unwrap().dev_ptr(),
                                0,
                                0,
                                0,
                                st.gdn_ssm_banks[b % 3][il].as_ref().unwrap().dev_ptr(),
                                0,
                                0,
                                0,
                            ),
                            TpSingleGdnMode::K1PingPong { live, mid } => (
                                st.gdn_conv_banks[live % 3][il].as_ref().unwrap().dev_ptr(),
                                st.gdn_conv_banks[mid % 3][il].as_ref().unwrap().dev_ptr(),
                                0,
                                0,
                                st.gdn_ssm_banks[live % 3][il].as_ref().unwrap().dev_ptr(),
                                st.gdn_ssm_banks[mid % 3][il].as_ref().unwrap().dev_ptr(),
                                0,
                                0,
                            ),
                            TpSingleGdnMode::K2PingPong { live, mid0, mid1 } => (
                                st.gdn_conv_banks[live % 3][il].as_ref().unwrap().dev_ptr(),
                                0,
                                st.gdn_conv_banks[mid0 % 3][il].as_ref().unwrap().dev_ptr(),
                                st.gdn_conv_banks[mid1 % 3][il].as_ref().unwrap().dev_ptr(),
                                st.gdn_ssm_banks[live % 3][il].as_ref().unwrap().dev_ptr(),
                                0,
                                st.gdn_ssm_banks[mid0 % 3][il].as_ref().unwrap().dev_ptr(),
                                st.gdn_ssm_banks[mid1 % 3][il].as_ref().unwrap().dev_ptr(),
                            ),
                            TpSingleGdnMode::PingPongDst { src, dst } => (
                                st.gdn_conv_banks[src % 3][il].as_ref().unwrap().dev_ptr(),
                                st.gdn_conv_banks[dst % 3][il].as_ref().unwrap().dev_ptr(),
                                0,
                                0,
                                st.gdn_ssm_banks[src % 3][il].as_ref().unwrap().dev_ptr(),
                                st.gdn_ssm_banks[dst % 3][il].as_ref().unwrap().dev_ptr(),
                                0,
                                0,
                            ),
                        };
                    let replay = if save_replay {
                        st.gdn_replay[il].as_ref()
                    } else {
                        None
                    };
                    self.encode_dev1_gdn_single(
                        gdn_w,
                        cfg,
                        kernels,
                        n_tok,
                        conv_in,
                        conv_mid,
                        conv_mid0,
                        conv_mid1,
                        ssm_in,
                        ssm_mid,
                        ssm_mid0,
                        ssm_mid1,
                        matches!(gdn_mode, TpSingleGdnMode::PingPongDst { .. }),
                        replay,
                    )?;
                }
                Qwen4AttentionWeights::Qsa(qsa_w) => {
                    let (mb, kv_bits, compact_kv, k_ptr, ks_ptr, v_ptr, vs_ptr, kr_ptr, kp_ptr, kpool) = {
                        let st = dyn_st
                            .single
                            .as_ref()
                            .ok_or_else(|| EngineError::Unsupported("TP2 single QSA state uninit".into()))?;
                        let qsa_c = match layer_idx {
                            Some(il) => st.qsa_caches[il].as_ref().unwrap(),
                            None => st.mtp_qsa_cache.as_ref().unwrap(),
                        };
                        (
                            qsa_c.max_blocks(),
                            qsa_c.kv_bits,
                            qsa_c.compact_kv,
                            qsa_c.k_buf.dev_ptr(),
                            qsa_c.k_scales_ptr(),
                            qsa_c.v_buf.dev_ptr(),
                            qsa_c.v_scales_ptr(),
                            qsa_c.k_raw_buf.as_ref().map_or(0, |b| b.dev_ptr()),
                            qsa_c.k_pool_buf.as_ref().map_or(0, |b| b.dev_ptr()),
                            qsa_c.compress_ratio,
                        )
                    };
                    let n_top = (cfg.indexer_top_k / kpool.max(1)).max(1);
                    let (sp, tp) = if use_sparse_kernel {
                        self.ensure_dev1_indexer_scratch(&mut dyn_st, n_tok as usize, mb, n_top)?
                    } else {
                        (0, 0)
                    };
                    self.encode_dev1_qsa_single(
                        qsa_w,
                        cfg,
                        kernels,
                        n_tok,
                        start_pos,
                        state_ptr1,
                        i32::from(indirect_pos),
                        dense_splits,
                        use_sparse_kernel,
                        mb as u32,
                        sp,
                        tp,
                        kv_bits,
                        compact_kv,
                        k_ptr,
                        ks_ptr,
                        v_ptr,
                        vs_ptr,
                        kr_ptr,
                        kp_ptr,
                        kpool,
                    )?;
                }
            }

            self.push_dev1_partial_to_dev0(n_tok, used_ll16)?;
            Ok(())
        })?;
        Ok(true)
    }

    pub fn dispatch_attn_peer_finish(
        &self,
        stream0: &CudaStream,
        block_out_ptr: u64,
        n_tok: u32,
    ) -> Result<()> {
        let used_ll16 = self.ll16_on && n_tok <= 4;
        self.finish_bf16_add_on_dev0(stream0, block_out_ptr, n_tok, used_ll16)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_dev1_gdn_single(
        &self,
        gdn_w: &Qwen4GdnWeights,
        cfg: &Qwen4Config,
        kernels: &CudaKernels,
        n_tok: u32,
        conv_live: u64,
        conv_mid: u64,
        conv_mid0: u64,
        conv_mid1: u64,
        ssm_live: u64,
        ssm_mid: u64,
        ssm_mid0: u64,
        ssm_mid1: u64,
        pp_dst_only: bool,
        replay: Option<&TpSingleGdnReplay>,
    ) -> Result<()> {
        let conv_ch = cfg.ssm_conv_channels() as u32;
        let val_dim = cfg.ssm_value_dim() as u32;
        let h_k = cfg.ssm_group_count as u32;
        let h_v = cfg.ssm_time_step_rank as u32;
        let hd = cfg.ssm_state_size as u32;
        let d_conv = cfg.ssm_conv_kernel as u32;
        let eps = cfg.rms_norm_eps;

        let qkv_buf = match replay {
            Some(s) => s.qkv_saved.dev_ptr(),
            None => self.dev1_gdn_qkvz.dev_ptr(),
        };
        let (qkv_ptr, qkv_stride, z_ptr, z_stride, z_offset) = match &gdn_w.qkv_gate {
            Qwen4GdnQkvGate::Merged(w) => {
                w.encode_gemm(kernels, &self.stream1, self.dev1_cur.dev_ptr(), n_tok, qkv_buf)?;
                let stride = conv_ch + val_dim;
                (qkv_buf, stride, qkv_buf, stride, conv_ch)
            }
            Qwen4GdnQkvGate::Split { qkv, gate } => {
                let z_p = self.dev1_gdn_qkvz.dev_ptr()
                    + ((n_tok as usize) * (conv_ch as usize) * 4) as u64;
                qkv.encode_gemm(kernels, &self.stream1, self.dev1_cur.dev_ptr(), n_tok, qkv_buf)?;
                gate.encode_gemm(kernels, &self.stream1, self.dev1_cur.dev_ptr(), n_tok, z_p)?;
                (qkv_buf, conv_ch, z_p, val_dim, 0)
            }
        };

        let beta_buf = replay.map_or(self.dev1_gdn_beta.dev_ptr(), |s| s.beta_saved.dev_ptr());
        let g_buf = replay.map_or(self.dev1_gdn_g.dev_ptr(), |s| s.g_saved.dev_ptr());
        match &gdn_w.beta_alpha {
            Qwen4GdnBetaAlpha::Merged(w) => {
                w.encode_gemm(
                    kernels,
                    &self.stream1,
                    self.dev1_cur.dev_ptr(),
                    n_tok,
                    self.dev1_gdn_ba.dev_ptr(),
                )?;
                kernels.qwen4_gdn_beta_decay(
                    &self.stream1,
                    self.dev1_gdn_ba.dev_ptr(),
                    0,
                    gdn_w.dt_bias.dev_ptr(),
                    gdn_w.ssm_a.dev_ptr(),
                    n_tok,
                    h_v,
                    beta_buf,
                    g_buf,
                )?;
            }
            Qwen4GdnBetaAlpha::Split { beta, alpha } => {
                let b_raw = self.dev1_gdn_ba.dev_ptr();
                let a_raw = b_raw + ((n_tok as usize) * (h_v as usize) * 4) as u64;
                beta.encode_gemm(kernels, &self.stream1, self.dev1_cur.dev_ptr(), n_tok, b_raw)?;
                alpha.encode_gemm(kernels, &self.stream1, self.dev1_cur.dev_ptr(), n_tok, a_raw)?;
                kernels.qwen4_gdn_beta_decay(
                    &self.stream1,
                    b_raw,
                    a_raw,
                    gdn_w.dt_bias.dev_ptr(),
                    gdn_w.ssm_a.dev_ptr(),
                    n_tok,
                    h_v,
                    beta_buf,
                    g_buf,
                )?;
            }
        }

        if conv_mid0 != 0 && conv_mid1 != 0 {
            kernels.qwen4_gdn_conv1d_silu_l2norm_pp2(
                &self.stream1,
                qkv_ptr,
                qkv_stride,
                gdn_w.conv1d.dev_ptr(),
                conv_live,
                n_tok,
                h_k,
                h_v,
                hd,
                hd,
                d_conv,
                eps,
                0,
                0,
                self.dev1_gdn_q.dev_ptr(),
                self.dev1_gdn_k.dev_ptr(),
                self.dev1_gdn_v.dev_ptr(),
                conv_mid0,
                conv_mid1,
            )?;
        } else if pp_dst_only {
            let conv_bytes = cfg.ssm_conv_history() * cfg.ssm_conv_channels() * 4;
            loopy_cuda::ffi::check_cuda(unsafe {
                loopy_cuda::ffi::loopy_cuda_memcpy_d2d(
                    conv_mid,
                    conv_live,
                    conv_bytes as u64,
                    self.stream1.raw(),
                )
            })?;
            kernels.qwen4_gdn_conv1d_silu_l2norm(
                &self.stream1,
                qkv_ptr,
                qkv_stride,
                gdn_w.conv1d.dev_ptr(),
                conv_mid,
                n_tok,
                h_k,
                h_v,
                hd,
                hd,
                d_conv,
                eps,
                0,
                0,
                self.dev1_gdn_q.dev_ptr(),
                self.dev1_gdn_k.dev_ptr(),
                self.dev1_gdn_v.dev_ptr(),
            )?;
        } else if conv_mid != 0 {
            kernels.qwen4_gdn_conv1d_silu_l2norm_pp(
                &self.stream1,
                qkv_ptr,
                qkv_stride,
                gdn_w.conv1d.dev_ptr(),
                conv_live,
                n_tok,
                h_k,
                h_v,
                hd,
                hd,
                d_conv,
                eps,
                0,
                0,
                self.dev1_gdn_q.dev_ptr(),
                self.dev1_gdn_k.dev_ptr(),
                self.dev1_gdn_v.dev_ptr(),
                conv_mid,
            )?;
        } else {
            kernels.qwen4_gdn_conv1d_silu_l2norm(
                &self.stream1,
                qkv_ptr,
                qkv_stride,
                gdn_w.conv1d.dev_ptr(),
                conv_live,
                n_tok,
                h_k,
                h_v,
                hd,
                hd,
                d_conv,
                eps,
                0,
                0,
                self.dev1_gdn_q.dev_ptr(),
                self.dev1_gdn_k.dev_ptr(),
                self.dev1_gdn_v.dev_ptr(),
            )?;
        }

        if ssm_mid0 != 0 && ssm_mid1 != 0 {
            kernels.qwen4_gdn_recurrence_gated_pp2(
                &self.stream1,
                self.dev1_gdn_q.dev_ptr(),
                self.dev1_gdn_k.dev_ptr(),
                self.dev1_gdn_v.dev_ptr(),
                g_buf,
                beta_buf,
                ssm_live,
                n_tok,
                h_k,
                h_v,
                hd,
                hd,
                0,
                0,
                self.dev1_gdn_out.dev_ptr(),
                z_ptr,
                z_stride,
                z_offset,
                gdn_w.ssm_norm.dev_ptr(),
                eps,
                self.dev1_gdn_done.dev_ptr(),
                ssm_mid0,
                ssm_mid1,
            )?;
        } else if pp_dst_only {
            kernels.qwen4_gdn_recurrence_gated_dst(
                &self.stream1,
                self.dev1_gdn_q.dev_ptr(),
                self.dev1_gdn_k.dev_ptr(),
                self.dev1_gdn_v.dev_ptr(),
                g_buf,
                beta_buf,
                ssm_live,
                n_tok,
                h_k,
                h_v,
                hd,
                hd,
                0,
                0,
                self.dev1_gdn_out.dev_ptr(),
                z_ptr,
                z_stride,
                z_offset,
                gdn_w.ssm_norm.dev_ptr(),
                eps,
                self.dev1_gdn_done.dev_ptr(),
                ssm_mid,
            )?;
        } else if ssm_mid != 0 {
            kernels.qwen4_gdn_recurrence_gated_pp(
                &self.stream1,
                self.dev1_gdn_q.dev_ptr(),
                self.dev1_gdn_k.dev_ptr(),
                self.dev1_gdn_v.dev_ptr(),
                g_buf,
                beta_buf,
                ssm_live,
                n_tok,
                h_k,
                h_v,
                hd,
                hd,
                0,
                0,
                self.dev1_gdn_out.dev_ptr(),
                z_ptr,
                z_stride,
                z_offset,
                gdn_w.ssm_norm.dev_ptr(),
                eps,
                self.dev1_gdn_done.dev_ptr(),
                ssm_mid,
            )?;
        } else if n_tok >= 64 && hd == 128 {
            kernels.qwen4_gdn_wy_prefill(
                &self.stream1,
                self.dev1_gdn_q.dev_ptr(),
                self.dev1_gdn_k.dev_ptr(),
                self.dev1_gdn_v.dev_ptr(),
                g_buf,
                beta_buf,
                ssm_live,
                n_tok,
                h_k,
                h_v,
                hd,
                hd,
                self.dev1_gdn_out.dev_ptr(),
            )?;
            kernels.qwen4_gdn_sigmoid_gated_rmsnorm(
                &self.stream1,
                self.dev1_gdn_out.dev_ptr(),
                z_ptr,
                z_stride,
                z_offset,
                gdn_w.ssm_norm.dev_ptr(),
                n_tok,
                h_v,
                hd,
                eps,
                self.dev1_gdn_out.dev_ptr(),
            )?;
        } else {
            kernels.qwen4_gdn_recurrence_gated(
                &self.stream1,
                self.dev1_gdn_q.dev_ptr(),
                self.dev1_gdn_k.dev_ptr(),
                self.dev1_gdn_v.dev_ptr(),
                g_buf,
                beta_buf,
                ssm_live,
                n_tok,
                h_k,
                h_v,
                hd,
                hd,
                0,
                0,
                self.dev1_gdn_out.dev_ptr(),
                z_ptr,
                z_stride,
                z_offset,
                gdn_w.ssm_norm.dev_ptr(),
                eps,
                self.dev1_gdn_done.dev_ptr(),
            )?;
        }

        gdn_w.ssm_out.encode_gemm(
            kernels,
            &self.stream1,
            self.dev1_gdn_out.dev_ptr(),
            n_tok,
            self.dev1_block_out.dev_ptr(),
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_dev1_qsa_single(
        &self,
        qsa_w: &Qwen4QsaWeights,
        cfg: &Qwen4Config,
        kernels: &CudaKernels,
        n_tok: u32,
        start_pos: u32,
        state_ptr1: u64,
        pos_mode: i32,
        dense_splits: u32,
        use_sparse_kernel: bool,
        max_blocks: u32,
        scores_ptr: u64,
        top_ptr: u64,
        kv_bits: Qwen4KvBits,
        compact_kv: bool,
        k_ptr: u64,
        ks_ptr: u64,
        v_ptr: u64,
        vs_ptr: u64,
        kr_ptr: u64,
        kp_ptr: u64,
        kpool: usize,
    ) -> Result<()> {
        let n_heads = cfg.n_heads as u32;
        let n_kv = cfg.n_kv_heads as u32;
        let hd = cfg.head_dim as u32;
        let rope_dim = cfg.rope_dim as u32;
        let rope_theta = cfg.rope_theta;
        let eps = cfg.rms_norm_eps;
        let attn_scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
        let kv_fmt = if compact_kv {
            kv_bits.ffi_fmt()
        } else {
            Qwen4KvBits::Fp16.ffi_fmt()
        };

        if let Some(qkv_w) = &qsa_w.attn_qkv {
            let q_dim = n_heads * hd;
            let kv_dim = n_kv * hd;
            let qkv_ptr = self.dev1_qsa_qkv.dev_ptr();
            qkv_w.encode_gemm(kernels, &self.stream1, self.dev1_cur.dev_ptr(), n_tok, qkv_ptr)?;
            q4a::qsa_kvwrite_paged_mrope(
                &self.stream1,
                qkv_ptr,
                qkv_ptr + (2 * q_dim as u64) * 4,
                qkv_ptr + ((2 * q_dim + kv_dim) as u64) * 4,
                qsa_w.attn_q_norm.dev_ptr(),
                qsa_w.attn_k_norm.dev_ptr(),
                k_ptr,
                ks_ptr,
                v_ptr,
                vs_ptr,
                kv_fmt,
                0,
                0,
                0,
                n_tok,
                n_heads,
                n_kv,
                hd,
                rope_dim,
                rope_theta,
                eps,
                start_pos,
                state_ptr1,
                pos_mode,
                0,
                0,
                self.dev1_qsa_q.dev_ptr(),
                self.dev1_qsa_gate.dev_ptr(),
                2 * q_dim + 2 * kv_dim,
                0,
                0,
                self.dev1_mrope_deltas.dev_ptr(),
            )?;
        } else {
            qsa_w.attn_q.encode_gemm(
                kernels,
                &self.stream1,
                self.dev1_cur.dev_ptr(),
                n_tok,
                self.dev1_qsa_q_full.dev_ptr(),
            )?;
            qsa_w.attn_k.encode_gemm(
                kernels,
                &self.stream1,
                self.dev1_cur.dev_ptr(),
                n_tok,
                self.dev1_qsa_k.dev_ptr(),
            )?;
            qsa_w.attn_v.encode_gemm(
                kernels,
                &self.stream1,
                self.dev1_cur.dev_ptr(),
                n_tok,
                self.dev1_qsa_v.dev_ptr(),
            )?;
            q4a::qsa_kvwrite_paged_mrope(
                &self.stream1,
                self.dev1_qsa_q_full.dev_ptr(),
                self.dev1_qsa_k.dev_ptr(),
                self.dev1_qsa_v.dev_ptr(),
                qsa_w.attn_q_norm.dev_ptr(),
                qsa_w.attn_k_norm.dev_ptr(),
                k_ptr,
                ks_ptr,
                v_ptr,
                vs_ptr,
                kv_fmt,
                0,
                0,
                0,
                n_tok,
                n_heads,
                n_kv,
                hd,
                rope_dim,
                rope_theta,
                eps,
                start_pos,
                state_ptr1,
                pos_mode,
                0,
                0,
                self.dev1_qsa_q.dev_ptr(),
                self.dev1_qsa_gate.dev_ptr(),
                0,
                0,
                0,
                self.dev1_mrope_deltas.dev_ptr(),
            )?;
        }

        let mut sparse_active = false;
        let kpool_u32 = kpool as u32;
        let n_top_pool = (cfg.indexer_top_k / kpool.max(1)).max(1) as u32;
        if let Some(idx_w) = &qsa_w.indexer {
            if kr_ptr != 0 && kp_ptr != 0 {
                idx_w.k_proj.encode_gemm(
                    kernels,
                    &self.stream1,
                    self.dev1_cur.dev_ptr(),
                    n_tok,
                    self.dev1_qsa_idx_k.dev_ptr(),
                )?;
                // Always maintain GPU 1's Lightning Indexer pool in compact FP16 ring+pool format
                // matching `k_pool_buf` (`n_blks * idx_hd * 2`) and `qsa_indexer_score_paged_mrope`!
                q4a::qsa_indexer_update_paged_mrope(
                    &self.stream1,
                    self.dev1_qsa_idx_k.dev_ptr(),
                    idx_w.k_norm.dev_ptr(),
                    kr_ptr,
                    kp_ptr,
                    0,
                    0,
                    0,
                    n_tok,
                    cfg.indexer_head_dim as u32,
                    kpool_u32,
                    rope_dim,
                    rope_theta,
                    eps,
                    start_pos,
                    state_ptr1,
                    pos_mode,
                    0,
                    0,
                    0,
                    0,
                    self.dev1_mrope_deltas.dev_ptr(),
                )?;
                if use_sparse_kernel {
                    idx_w.q_proj.encode_gemm(
                        kernels,
                        &self.stream1,
                        self.dev1_cur.dev_ptr(),
                        n_tok,
                        self.dev1_qsa_idx_q.dev_ptr(),
                    )?;
                    q4a::qsa_indexer_score_paged_mrope(
                        &self.stream1,
                        self.dev1_qsa_idx_q.dev_ptr(),
                        idx_w.q_norm.dev_ptr(),
                        kp_ptr,
                        0,
                        0,
                        0,
                        n_tok,
                        cfg.indexer_n_heads as u32,
                        cfg.indexer_head_dim as u32,
                        kpool_u32,
                        n_top_pool,
                        rope_dim,
                        rope_theta,
                        eps,
                        start_pos,
                        state_ptr1,
                        pos_mode,
                        0,
                        0,
                        max_blocks,
                        scores_ptr,
                        0,
                        0,
                        self.dev1_mrope_deltas.dev_ptr(),
                    )?;
                    q4a::qsa_indexer_select_topk(
                        &self.stream1,
                        scores_ptr,
                        n_tok,
                        kpool_u32,
                        n_top_pool,
                        max_blocks,
                        start_pos,
                        state_ptr1,
                        pos_mode,
                        0,
                        top_ptr,
                    )?;
                    sparse_active = true;
                }
            }
        }

        let sp_cap = ((64 * MAX_ATTN_SPLITS) / (n_tok as usize).max(1))
            .clamp(1, MAX_ATTN_SPLITS) as u32;
        let sp = if sparse_active || n_tok > 64 {
            1
        } else {
            dense_splits.clamp(1, sp_cap)
        };
        q4a::qsa_attn_gqa8_paged(
            &self.stream1,
            self.dev1_qsa_q.dev_ptr(),
            k_ptr,
            ks_ptr,
            v_ptr,
            vs_ptr,
            kv_fmt,
            0,
            0,
            0,
            if sparse_active { top_ptr } else { 0 },
            sparse_active,
            n_tok,
            n_heads,
            n_kv,
            hd,
            kpool_u32,
            n_top_pool,
            sp,
            attn_scale,
            start_pos,
            state_ptr1,
            pos_mode,
            0,
            0,
            0,
            self.dev1_part_o.dev_ptr(),
            self.dev1_part_ml.dev_ptr(),
            self.dev1_qsa_out.dev_ptr(),
            self.dev1_qsa_gate.dev_ptr(),
        )?;

        qsa_w.attn_output.encode_gemm(
            kernels,
            &self.stream1,
            self.dev1_qsa_out.dev_ptr(),
            n_tok,
            self.dev1_block_out.dev_ptr(),
        )?;
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Sublayer 1 (`TP=2` Attention: Continuous Batching `BatchQwen4Engine`)
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    pub fn init_batch_attn_state(
        &self,
        peer: &Qwen4TpPeer,
        cfg: &Qwen4Config,
        max_batch: usize,
        total_pages: usize,
        max_pages_per_slot: usize,
        kv_bits: Qwen4KvBits,
        gdn_bf16: bool,
    ) -> Result<()> {
        if !peer.symmetric_tp2 {
            return Ok(());
        }
        let mut dyn_st = self.dyn_state.borrow_mut();
        if dyn_st.batch.is_some() {
            return Ok(());
        }
        let bs = self.with_dev1(|| {
            let use_bf16 = gdn_bf16 && cfg.ssm_state_size == 128;
            let conv_slot_elems = cfg.ssm_conv_history() * cfg.ssm_conv_channels();
            let ssm_slot_elems = cfg.ssm_time_step_rank * cfg.ssm_state_size * cfg.ssm_state_size;
            let ssm_elem_bytes = if use_bf16 { 2 } else { 4 };
            let mut gdn_conv = Vec::with_capacity(peer.layers.len());
            let mut gdn_ssm = Vec::with_capacity(peer.layers.len());
            let mut qsa_layers = Vec::with_capacity(peer.layers.len());

            let total_toks = total_pages * Q4A_PAGE_TOKENS;
            let n_kv = cfg.n_kv_heads;
            let hd = cfg.head_dim;
            let (kv_data_bytes, kv_sc_bytes) = match kv_bits {
                Qwen4KvBits::Fp16 => (total_toks * n_kv * hd * 2, 0),
                Qwen4KvBits::Fp8 => (total_toks * n_kv * hd, total_toks * n_kv * (hd / 64) * 2),
                Qwen4KvBits::Nf4 => (
                    total_toks * n_kv * (hd / 2),
                    total_toks * n_kv * (hd / 64) * 2,
                ),
            };
            let alloc_qsa_layer = |kpool: usize| -> Result<TpPeerPagedQsaLayer> {
                let k_data = self
                    .dev1
                    .alloc_zeroed(kv_data_bytes.max(64), Some("q4b_tp1_k"))?;
                let v_data = self
                    .dev1
                    .alloc_zeroed(kv_data_bytes.max(64), Some("q4b_tp1_v"))?;
                let (k_scales, v_scales) = if kv_sc_bytes > 0 {
                    (
                        Some(
                            self.dev1
                                .alloc_zeroed(kv_sc_bytes.max(64), Some("q4b_tp1_ks"))?,
                        ),
                        Some(
                            self.dev1
                                .alloc_zeroed(kv_sc_bytes.max(64), Some("q4b_tp1_vs"))?,
                        ),
                    )
                } else {
                    (None, None)
                };
                let (k_raw_ring, k_pool_pages) = if kpool > 0 {
                    let idx_hd = cfg.indexer_head_dim;
                    let kpool_per_page = Q4A_PAGE_TOKENS / kpool;
                    (
                        Some(self.dev1.alloc_zeroed(
                            (max_batch * Q4A_KRAW_RING_CAP * idx_hd * 4).max(64),
                            Some("q4b_tp1_kraw"),
                        )?),
                        Some(self.dev1.alloc_zeroed(
                            (total_pages * kpool_per_page * idx_hd * 2).max(64),
                            Some("q4b_tp1_kpool"),
                        )?),
                    )
                } else {
                    (None, None)
                };
                Ok(TpPeerPagedQsaLayer {
                    compress_ratio: kpool,
                    k_data,
                    v_data,
                    k_scales,
                    v_scales,
                    k_raw_ring,
                    k_pool_pages,
                })
            };

            for (il, pl) in peer.layers.iter().enumerate() {
                match &pl.attn {
                    Some(Qwen4AttentionWeights::Gdn(_)) => {
                        gdn_conv.push(Some(self.dev1.alloc_zeroed(
                            (max_batch * conv_slot_elems * 4).max(16),
                            Some("q4b_tp1_gconv"),
                        )?));
                        gdn_ssm.push(Some(self.dev1.alloc_zeroed(
                            (max_batch * ssm_slot_elems * ssm_elem_bytes).max(16),
                            Some("q4b_tp1_gssm"),
                        )?));
                        qsa_layers.push(None);
                    }
                    Some(Qwen4AttentionWeights::Qsa(_)) => {
                        gdn_conv.push(None);
                        gdn_ssm.push(None);
                        qsa_layers.push(Some(alloc_qsa_layer(cfg.layers[il].compress_ratio)?));
                    }
                    None => {
                        gdn_conv.push(None);
                        gdn_ssm.push(None);
                        qsa_layers.push(None);
                    }
                }
            }
            let mtp_qsa = if peer
                .mtp_layer
                .as_ref()
                .is_some_and(|m| matches!(m.attn, Some(Qwen4AttentionWeights::Qsa(_))))
            {
                Some(alloc_qsa_layer(
                    cfg.layers[cfg.n_trunk_layers].compress_ratio,
                )?)
            } else {
                None
            };
            let pt_bytes = (max_batch * max_pages_per_slot * 4).max(64);
            let dev1_page_table = self.dev1.alloc_zeroed(pt_bytes, Some("q4b_tp1_pt"))?;
            let max_zero = (ssm_slot_elems * ssm_elem_bytes)
                .max(conv_slot_elems * 4)
                .max(Q4A_KRAW_RING_CAP * cfg.indexer_head_dim * 4)
                .max(256);
            let dev1_zero = self.dev1.alloc_zeroed(max_zero, Some("q4b_tp1_zero"))?;
            Ok(TpBatchAttnState {
                max_batch,
                total_pages,
                max_pages_per_slot,
                kv_bits,
                gdn_bf16: use_bf16,
                conv_slot_elems,
                ssm_slot_elems,
                ssm_elem_bytes,
                gdn_conv,
                gdn_ssm,
                chk_cap: 0,
                chk_conv: vec![None; peer.layers.len()],
                chk_ssm: vec![None; peer.layers.len()],
                qsa_layers,
                mtp_qsa,
                dev1_page_table,
                dev1_zero,
            })
        })?;
        let _ = bs.total_pages;
        dyn_st.batch = Some(bs);
        Ok(())
    }

    pub fn reset_batch_slot(&self, stream0: &CudaStream, slot: usize, idx_hd: usize) -> Result<()> {
        let dyn_st = self.dyn_state.borrow();
        let Some(ref bs) = dyn_st.batch else {
            return Ok(());
        };
        if slot >= bs.max_batch {
            return Ok(());
        }
        let cb = bs.conv_slot_elems * 4;
        let sb = bs.ssm_slot_elems * bs.ssm_elem_bytes;
        let rb = Q4A_KRAW_RING_CAP * idx_hd * 4;
        self.ev_go.record(stream0)?;
        self.with_dev1(|| {
            self.stream1.wait_event(&self.ev_go)?;
            for c in bs.gdn_conv.iter().flatten() {
                c.copy_d2d_async(slot * cb, bs.dev1_zero.dev_ptr(), cb, &self.stream1)?;
            }
            for s in bs.gdn_ssm.iter().flatten() {
                s.copy_d2d_async(slot * sb, bs.dev1_zero.dev_ptr(), sb, &self.stream1)?;
            }
            for ql in bs.qsa_layers.iter().flatten() {
                if let Some(ref ring) = ql.k_raw_ring {
                    ring.copy_d2d_async(slot * rb, bs.dev1_zero.dev_ptr(), rb, &self.stream1)?;
                }
            }
            if let Some(ref ml) = bs.mtp_qsa {
                if let Some(ref ring) = ml.k_raw_ring {
                    ring.copy_d2d_async(slot * rb, bs.dev1_zero.dev_ptr(), rb, &self.stream1)?;
                }
            }
            self.ev_done.record(&self.stream1)?;
            Ok(())
        })?;
        stream0.wait_event(&self.ev_done)?;
        Ok(())
    }

    pub fn rollback_batch_slot_checkpoint(
        &self,
        stream0: &CudaStream,
        slot: usize,
        chk_idx: usize,
    ) -> Result<()> {
        let dyn_st = self.dyn_state.borrow();
        let Some(ref bs) = dyn_st.batch else {
            return Ok(());
        };
        if bs.chk_cap == 0 || chk_idx >= bs.chk_cap {
            return Ok(());
        }
        let cb = bs.conv_slot_elems * 4;
        let sb = bs.ssm_slot_elems * bs.ssm_elem_bytes;
        self.ev_go.record(stream0)?;
        self.with_dev1(|| {
            self.stream1.wait_event(&self.ev_go)?;
            for il in 0..bs.gdn_conv.len() {
                if let (Some(dst_c), Some(src_c)) = (&bs.gdn_conv[il], &bs.chk_conv[il]) {
                    dst_c.copy_d2d_async(
                        slot * cb,
                        src_c.dev_ptr() + (chk_idx * cb) as u64,
                        cb,
                        &self.stream1,
                    )?;
                }
                if let (Some(dst_s), Some(src_s)) = (&bs.gdn_ssm[il], &bs.chk_ssm[il]) {
                    dst_s.copy_d2d_async(
                        slot * sb,
                        src_s.dev_ptr() + (chk_idx * sb) as u64,
                        sb,
                        &self.stream1,
                    )?;
                }
            }
            self.ev_done.record(&self.stream1)?;
            Ok(())
        })?;
        stream0.wait_event(&self.ev_done)?;
        Ok(())
    }

    /// Mirrors GPU 0's page table + per-step batch/ragged metadata onto GPU 1 once per forward pass!
    #[allow(clippy::too_many_arguments)]
    pub fn sync_batch_step_meta(
        &self,
        stream0: &CudaStream,
        page_table_dev0: u64,
        batch_pos_dev0: u64,
        batch_slots_dev0: u64,
        n_tok: u32,
        ragged_meta: Option<(u64, u64, u64, u32)>,
        need_chk: usize,
    ) -> Result<()> {
        let mut dyn_st = self.dyn_state.borrow_mut();
        let Some(ref mut bs) = dyn_st.batch else {
            return Ok(());
        };
        if need_chk > bs.chk_cap {
            let n_chk = need_chk.next_power_of_two().max(16);
            let cb = bs.conv_slot_elems * 4;
            let sb = bs.ssm_slot_elems * bs.ssm_elem_bytes;
            self.with_dev1(|| {
                self.stream1.synchronize()?;
                for il in 0..bs.gdn_conv.len() {
                    if bs.gdn_conv[il].is_some() {
                        bs.chk_conv[il] = Some(
                            self.dev1
                                .alloc_uninit((n_chk * cb).max(16), Some("q4b_tp1_chkc"))?,
                        );
                        bs.chk_ssm[il] = Some(
                            self.dev1
                                .alloc_uninit((n_chk * sb).max(16), Some("q4b_tp1_chks"))?,
                        );
                    }
                }
                bs.chk_cap = n_chk;
                Ok(())
            })?;
        }
        let Some(ref bs) = dyn_st.batch else {
            return Ok(());
        };
        let pt_bytes = bs.dev1_page_table.len();
        let nt = n_tok as usize;
        let pos_off = 0usize;
        let slots_off = align16(nt * 4);
        let seg_slots_off = slots_off + align16(nt * 4);
        let mut meta_bytes = 0usize;
        if batch_slots_dev0 != 0 {
            self.dev0_pack_in
                .copy_d2d_async(pos_off, batch_pos_dev0, nt * 4, stream0)?;
            self.dev0_pack_in
                .copy_d2d_async(slots_off, batch_slots_dev0, nt * 4, stream0)?;
            meta_bytes = seg_slots_off;
            if let Some((ss_ptr, so_ptr, sp_ptr, n_segs)) = ragged_meta {
                let ns = n_segs as usize;
                let seg_offs_off = seg_slots_off + align16(ns * 4);
                let seg_spos_off = seg_offs_off + align16((ns + 1) * 4);
                let end_off = seg_spos_off + align16(ns * 4);
                if end_off <= TP_META_MAX_BYTES {
                    self.dev0_pack_in
                        .copy_d2d_async(seg_slots_off, ss_ptr, ns * 4, stream0)?;
                    self.dev0_pack_in
                        .copy_d2d_async(seg_offs_off, so_ptr, (ns + 1) * 4, stream0)?;
                    self.dev0_pack_in
                        .copy_d2d_async(seg_spos_off, sp_ptr, ns * 4, stream0)?;
                    meta_bytes = end_off;
                }
            }
        }

        if !self.p2p_ok {
            let h_in = self.h_stage_in.as_ref().expect("host stage in");
            if page_table_dev0 != 0 {
                cuda_memcpy_d2h_raw_async(h_in.raw_ptr(), page_table_dev0, pt_bytes, stream0)?;
            }
            if meta_bytes > 0 {
                cuda_memcpy_d2h_raw_async(
                    h_in.raw_ptr() + align16(pt_bytes) as u64,
                    self.dev0_pack_in.dev_ptr(),
                    meta_bytes,
                    stream0,
                )?;
            }
        }
        self.ev_go.record(stream0)?;
        self.with_dev1(|| {
            self.stream1.wait_event(&self.ev_go)?;
            if self.p2p_ok {
                if page_table_dev0 != 0 {
                    cuda_memcpy_peer_async(
                        bs.dev1_page_table.dev_ptr(),
                        self.dev1_id,
                        page_table_dev0,
                        self.dev0_id,
                        pt_bytes,
                        &self.stream1,
                    )?;
                }
                if meta_bytes > 0 {
                    cuda_memcpy_peer_async(
                        self.dev1_meta.dev_ptr(),
                        self.dev1_id,
                        self.dev0_pack_in.dev_ptr(),
                        self.dev0_id,
                        meta_bytes,
                        &self.stream1,
                    )?;
                }
            } else {
                let h_in = self.h_stage_in.as_ref().expect("host stage in");
                if page_table_dev0 != 0 {
                    cuda_memcpy_h2d_raw_async(
                        bs.dev1_page_table.dev_ptr(),
                        h_in.raw_ptr(),
                        pt_bytes,
                        &self.stream1,
                    )?;
                }
                if meta_bytes > 0 {
                    cuda_memcpy_h2d_raw_async(
                        self.dev1_meta.dev_ptr(),
                        h_in.raw_ptr() + align16(pt_bytes) as u64,
                        meta_bytes,
                        &self.stream1,
                    )?;
                }
            }
            self.ev_done.record(&self.stream1)?;
            Ok(())
        })?;
        stream0.wait_event(&self.ev_done)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_batch_attn_start(
        &self,
        peer: &Qwen4TpPeer,
        layer_idx: Option<usize>,
        cfg: &Qwen4Config,
        kernels: &CudaKernels,
        stream0: &CudaStream,
        cur_ptr: u64,
        n_tok: u32,
        slot_single: Option<(usize, u32)>,
        n_ragged_segs: Option<u32>,
        spec_chk_k: u32,
        attn_splits: u32,
        n_dense: u32,
        max_blocks: u32,
        push_output: bool,
    ) -> Result<bool> {
        if !peer.symmetric_tp2 {
            return Ok(false);
        }
        let pl = match layer_idx {
            Some(il) => &peer.layers[il],
            None => match peer.mtp_layer.as_ref() {
                Some(m) => m,
                None => return Ok(false),
            },
        };
        let Some(ref attn_w) = pl.attn else {
            return Ok(false);
        };

        let used_ll16 = self.send_cur_and_meta_to_dev1(stream0, cur_ptr, n_tok, 0, 0)?;
        let nt = n_tok as usize;
        let is_batched = slot_single.is_none();
        let meta_base = self.dev1_meta.dev_ptr();
        let batch_pos1 = if is_batched { meta_base } else { 0 };
        let batch_slots1 = if is_batched {
            meta_base + align16(nt * 4) as u64
        } else {
            0
        };
        let ragged_ptrs = n_ragged_segs.map(|ns| {
            let ns_u = ns as usize;
            let ss = meta_base + (2 * align16(nt * 4)) as u64;
            let so = ss + align16(ns_u * 4) as u64;
            let sp = so + align16((ns_u + 1) * 4) as u64;
            (ss, so, sp, ns)
        });

        let mut dyn_st = self.dyn_state.borrow_mut();
        self.with_dev1(|| {
            let _ = self.recv_cur_and_meta_on_dev1(n_tok, 0, used_ll16)?;

            match attn_w {
                Qwen4AttentionWeights::Gdn(gdn_w) => {
                    let il = layer_idx.expect("MTP layer cannot be GDN");
                    let bs = dyn_st
                        .batch
                        .as_ref()
                        .ok_or_else(|| EngineError::Unsupported("TP2 batch GDN uninit".into()))?;
                    let gconv = bs.gdn_conv[il].as_ref().unwrap();
                    let gssm = bs.gdn_ssm[il].as_ref().unwrap();
                    let cb = bs.conv_slot_elems * 4;
                    let sb = bs.ssm_slot_elems * bs.ssm_elem_bytes;
                    let (conv_ptr, conv_stride, ssm_ptr, ssm_stride) = match slot_single {
                        Some((slot, _)) => (
                            gconv.dev_ptr() + (slot * cb) as u64,
                            0u64,
                            gssm.dev_ptr() + (slot * sb) as u64,
                            0u64,
                        ),
                        None => (
                            gconv.dev_ptr(),
                            bs.conv_slot_elems as u64,
                            gssm.dev_ptr(),
                            bs.ssm_slot_elems as u64,
                        ),
                    };
                    let chk_c = if spec_chk_k > 0 {
                        bs.chk_conv[il].as_ref().map_or(0, |b| b.dev_ptr())
                    } else {
                        0
                    };
                    let chk_s = if spec_chk_k > 0 {
                        bs.chk_ssm[il].as_ref().map_or(0, |b| b.dev_ptr())
                    } else {
                        0
                    };
                    self.encode_dev1_gdn_batch(
                        gdn_w,
                        cfg,
                        kernels,
                        n_tok,
                        conv_ptr,
                        conv_stride,
                        ssm_ptr,
                        ssm_stride,
                        bs.gdn_bf16,
                        batch_slots1,
                        ragged_ptrs,
                        chk_c,
                        chk_s,
                        spec_chk_k,
                    )?;
                }
                Qwen4AttentionWeights::Qsa(qsa_w) => {
                    let (kv_bits, max_pages, pt_ptr, kpool, kd_p, ks_p, vd_p, vs_p, kr_p, kp_p) = {
                        let bs = dyn_st.batch.as_ref().ok_or_else(|| {
                            EngineError::Unsupported("TP2 batch QSA uninit".into())
                        })?;
                        let ql = match layer_idx {
                            Some(il) => bs.qsa_layers[il].as_ref().unwrap(),
                            None => bs.mtp_qsa.as_ref().unwrap(),
                        };
                        (
                            bs.kv_bits,
                            bs.max_pages_per_slot as u32,
                            bs.dev1_page_table.dev_ptr(),
                            ql.compress_ratio,
                            ql.k_data.dev_ptr(),
                            ql.k_scales.as_ref().map_or(0, |b| b.dev_ptr()),
                            ql.v_data.dev_ptr(),
                            ql.v_scales.as_ref().map_or(0, |b| b.dev_ptr()),
                            ql.k_raw_ring.as_ref().map_or(0, |b| b.dev_ptr()),
                            ql.k_pool_pages.as_ref().map_or(0, |b| b.dev_ptr()),
                        )
                    };
                    let n_sparse = n_tok.saturating_sub(n_dense.min(n_tok));
                    let n_top = (cfg.indexer_top_k / kpool.max(1)).max(1);
                    let (sp, tp) = if n_sparse > 0 && max_blocks > 0 {
                        self.ensure_dev1_indexer_scratch(
                            &mut dyn_st,
                            n_sparse as usize,
                            max_blocks as usize,
                            n_top,
                        )?
                    } else {
                        (0, 0)
                    };
                    self.encode_dev1_qsa_batch(
                        qsa_w,
                        cfg,
                        kernels,
                        n_tok,
                        kv_bits,
                        pt_ptr,
                        max_pages,
                        slot_single,
                        batch_pos1,
                        batch_slots1,
                        ragged_ptrs,
                        attn_splits,
                        n_dense,
                        max_blocks,
                        sp,
                        tp,
                        kpool,
                        kd_p,
                        ks_p,
                        vd_p,
                        vs_p,
                        kr_p,
                        kp_p,
                        push_output,
                    )?;
                }
            }

            if push_output {
                self.push_dev1_partial_to_dev0(n_tok, used_ll16)?;
            } else {
                self.ev_done.record(&self.stream1)?;
            }
            Ok(())
        })?;
        if !push_output {
            stream0.wait_event(&self.ev_done)?;
        }
        Ok(push_output)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_dev1_gdn_batch(
        &self,
        gdn_w: &Qwen4GdnWeights,
        cfg: &Qwen4Config,
        kernels: &CudaKernels,
        n_tok: u32,
        conv_ptr: u64,
        conv_stride: u64,
        ssm_ptr: u64,
        ssm_stride: u64,
        gdn_bf16: bool,
        batch_slots1: u64,
        ragged: Option<(u64, u64, u64, u32)>,
        chk_conv: u64,
        chk_ssm: u64,
        chk_k: u32,
    ) -> Result<()> {
        let conv_ch = cfg.ssm_conv_channels() as u32;
        let val_dim = cfg.ssm_value_dim() as u32;
        let h_k = cfg.ssm_group_count as u32;
        let h_v = cfg.ssm_time_step_rank as u32;
        let hd = cfg.ssm_state_size as u32;
        let d_conv = cfg.ssm_conv_kernel as u32;
        let eps = cfg.rms_norm_eps;

        let qkv_buf = self.dev1_gdn_qkvz.dev_ptr();
        let (qkv_ptr, qkv_stride, z_ptr, z_stride, z_offset) = match &gdn_w.qkv_gate {
            Qwen4GdnQkvGate::Merged(w) => {
                w.encode_gemm(kernels, &self.stream1, self.dev1_cur.dev_ptr(), n_tok, qkv_buf)?;
                let stride = conv_ch + val_dim;
                (qkv_buf, stride, qkv_buf, stride, conv_ch)
            }
            Qwen4GdnQkvGate::Split { qkv, gate } => {
                let z_p = qkv_buf + ((n_tok as usize) * (conv_ch as usize) * 4) as u64;
                qkv.encode_gemm(kernels, &self.stream1, self.dev1_cur.dev_ptr(), n_tok, qkv_buf)?;
                gate.encode_gemm(kernels, &self.stream1, self.dev1_cur.dev_ptr(), n_tok, z_p)?;
                (qkv_buf, conv_ch, z_p, val_dim, 0)
            }
        };

        match &gdn_w.beta_alpha {
            Qwen4GdnBetaAlpha::Merged(w) => {
                w.encode_gemm(
                    kernels,
                    &self.stream1,
                    self.dev1_cur.dev_ptr(),
                    n_tok,
                    self.dev1_gdn_ba.dev_ptr(),
                )?;
                kernels.qwen4_gdn_beta_decay(
                    &self.stream1,
                    self.dev1_gdn_ba.dev_ptr(),
                    0,
                    gdn_w.dt_bias.dev_ptr(),
                    gdn_w.ssm_a.dev_ptr(),
                    n_tok,
                    h_v,
                    self.dev1_gdn_beta.dev_ptr(),
                    self.dev1_gdn_g.dev_ptr(),
                )?;
            }
            Qwen4GdnBetaAlpha::Split { beta, alpha } => {
                let b_raw = self.dev1_gdn_ba.dev_ptr();
                let a_raw = b_raw + ((n_tok as usize) * (h_v as usize) * 4) as u64;
                beta.encode_gemm(kernels, &self.stream1, self.dev1_cur.dev_ptr(), n_tok, b_raw)?;
                alpha.encode_gemm(kernels, &self.stream1, self.dev1_cur.dev_ptr(), n_tok, a_raw)?;
                kernels.qwen4_gdn_beta_decay(
                    &self.stream1,
                    b_raw,
                    a_raw,
                    gdn_w.dt_bias.dev_ptr(),
                    gdn_w.ssm_a.dev_ptr(),
                    n_tok,
                    h_v,
                    self.dev1_gdn_beta.dev_ptr(),
                    self.dev1_gdn_g.dev_ptr(),
                )?;
            }
        }

        if let Some((ss_ptr, so_ptr, _sp_ptr, n_segs)) = ragged {
            q4a::gdn_conv1d_silu_l2norm_ragged_chk(
                &self.stream1,
                qkv_ptr,
                qkv_stride,
                gdn_w.conv1d.dev_ptr(),
                conv_ptr,
                ss_ptr,
                so_ptr,
                n_segs,
                h_k,
                h_v,
                hd,
                hd,
                d_conv,
                eps,
                conv_stride,
                self.dev1_gdn_q.dev_ptr(),
                self.dev1_gdn_k.dev_ptr(),
                self.dev1_gdn_v.dev_ptr(),
                chk_conv,
                chk_k,
            )?;
            q4a::gdn_prefill_ragged_chk(
                &self.stream1,
                self.dev1_gdn_q.dev_ptr(),
                self.dev1_gdn_k.dev_ptr(),
                self.dev1_gdn_v.dev_ptr(),
                self.dev1_gdn_g.dev_ptr(),
                self.dev1_gdn_beta.dev_ptr(),
                ssm_ptr,
                gdn_bf16,
                ss_ptr,
                so_ptr,
                n_segs,
                n_tok,
                h_k,
                h_v,
                ssm_stride,
                self.dev1_gdn_out.dev_ptr(),
                z_ptr,
                z_stride,
                z_offset,
                gdn_w.ssm_norm.dev_ptr(),
                eps,
                chk_ssm,
                chk_k,
            )?;
        } else {
            kernels.qwen4_gdn_conv1d_silu_l2norm(
                &self.stream1,
                qkv_ptr,
                qkv_stride,
                gdn_w.conv1d.dev_ptr(),
                conv_ptr,
                n_tok,
                h_k,
                h_v,
                hd,
                hd,
                d_conv,
                eps,
                batch_slots1,
                conv_stride,
                self.dev1_gdn_q.dev_ptr(),
                self.dev1_gdn_k.dev_ptr(),
                self.dev1_gdn_v.dev_ptr(),
            )?;
            if gdn_bf16 && batch_slots1 == 0 {
                q4a::gdn_prefill_bf16(
                    &self.stream1,
                    self.dev1_gdn_q.dev_ptr(),
                    self.dev1_gdn_k.dev_ptr(),
                    self.dev1_gdn_v.dev_ptr(),
                    self.dev1_gdn_g.dev_ptr(),
                    self.dev1_gdn_beta.dev_ptr(),
                    ssm_ptr,
                    n_tok,
                    h_k,
                    h_v,
                    self.dev1_gdn_out.dev_ptr(),
                    z_ptr,
                    z_stride,
                    z_offset,
                    gdn_w.ssm_norm.dev_ptr(),
                    eps,
                )?;
            } else if gdn_bf16 {
                q4a::gdn_recurrence_bf16_batched(
                    &self.stream1,
                    self.dev1_gdn_q.dev_ptr(),
                    self.dev1_gdn_k.dev_ptr(),
                    self.dev1_gdn_v.dev_ptr(),
                    self.dev1_gdn_g.dev_ptr(),
                    self.dev1_gdn_beta.dev_ptr(),
                    ssm_ptr,
                    n_tok,
                    h_k,
                    h_v,
                    batch_slots1,
                    ssm_stride,
                    self.dev1_gdn_out.dev_ptr(),
                    z_ptr,
                    z_stride,
                    z_offset,
                    gdn_w.ssm_norm.dev_ptr(),
                    eps,
                )?;
            } else {
                kernels.qwen4_gdn_recurrence(
                    &self.stream1,
                    self.dev1_gdn_q.dev_ptr(),
                    self.dev1_gdn_k.dev_ptr(),
                    self.dev1_gdn_v.dev_ptr(),
                    self.dev1_gdn_g.dev_ptr(),
                    self.dev1_gdn_beta.dev_ptr(),
                    ssm_ptr,
                    n_tok,
                    h_k,
                    h_v,
                    hd,
                    hd,
                    batch_slots1,
                    ssm_stride,
                    self.dev1_gdn_out.dev_ptr(),
                )?;
                kernels.qwen4_gdn_sigmoid_gated_rmsnorm(
                    &self.stream1,
                    self.dev1_gdn_out.dev_ptr(),
                    z_ptr,
                    z_stride,
                    z_offset,
                    gdn_w.ssm_norm.dev_ptr(),
                    n_tok,
                    h_v,
                    hd,
                    eps,
                    self.dev1_gdn_out.dev_ptr(),
                )?;
            }
        }

        gdn_w.ssm_out.encode_gemm(
            kernels,
            &self.stream1,
            self.dev1_gdn_out.dev_ptr(),
            n_tok,
            self.dev1_block_out.dev_ptr(),
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_dev1_qsa_batch(
        &self,
        qsa_w: &Qwen4QsaWeights,
        cfg: &Qwen4Config,
        kernels: &CudaKernels,
        n_tok: u32,
        kv_bits: Qwen4KvBits,
        page_table1: u64,
        max_pages: u32,
        slot_single: Option<(usize, u32)>,
        batch_pos1: u64,
        batch_slots1: u64,
        ragged: Option<(u64, u64, u64, u32)>,
        attn_splits: u32,
        n_dense: u32,
        max_blocks: u32,
        scores_ptr: u64,
        top_ptr: u64,
        kpool: usize,
        kd_ptr: u64,
        ks_ptr: u64,
        vd_ptr: u64,
        vs_ptr: u64,
        kr_ptr: u64,
        kp_ptr: u64,
        run_attn_out: bool,
    ) -> Result<()> {
        let n_heads = cfg.n_heads as u32;
        let n_kv = cfg.n_kv_heads as u32;
        let hd = cfg.head_dim as u32;
        let rope_dim = cfg.rope_dim as u32;
        let rope_theta = cfg.rope_theta;
        let eps = cfg.rms_norm_eps;
        let attn_scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
        let kv_fmt = kv_bits.ffi_fmt();
        let (imm_slot, imm_start_pos) = match slot_single {
            Some((s, p)) => (s as u32, p),
            None => (0, 0),
        };

        if let Some(qkv_w) = &qsa_w.attn_qkv {
            let q_dim = n_heads * hd;
            let kv_dim = n_kv * hd;
            let qkv_ptr = self.dev1_qsa_qkv.dev_ptr();
            qkv_w.encode_gemm(kernels, &self.stream1, self.dev1_cur.dev_ptr(), n_tok, qkv_ptr)?;
            q4a::qsa_kvwrite_paged_mrope(
                &self.stream1,
                if run_attn_out { qkv_ptr } else { 0 },
                qkv_ptr + (2 * q_dim as u64) * 4,
                qkv_ptr + ((2 * q_dim + kv_dim) as u64) * 4,
                qsa_w.attn_q_norm.dev_ptr(),
                qsa_w.attn_k_norm.dev_ptr(),
                kd_ptr,
                ks_ptr,
                vd_ptr,
                vs_ptr,
                kv_fmt,
                page_table1,
                max_pages,
                imm_slot,
                n_tok,
                n_heads,
                n_kv,
                hd,
                rope_dim,
                rope_theta,
                eps,
                imm_start_pos,
                0,
                0,
                batch_pos1,
                batch_slots1,
                self.dev1_qsa_q.dev_ptr(),
                self.dev1_qsa_gate.dev_ptr(),
                2 * q_dim + 2 * kv_dim,
                0,
                0,
                self.dev1_mrope_deltas.dev_ptr(),
            )?;
        } else {
            if run_attn_out {
                qsa_w.attn_q.encode_gemm(
                    kernels,
                    &self.stream1,
                    self.dev1_cur.dev_ptr(),
                    n_tok,
                    self.dev1_qsa_q_full.dev_ptr(),
                )?;
            }
            qsa_w.attn_k.encode_gemm(
                kernels,
                &self.stream1,
                self.dev1_cur.dev_ptr(),
                n_tok,
                self.dev1_qsa_k.dev_ptr(),
            )?;
            qsa_w.attn_v.encode_gemm(
                kernels,
                &self.stream1,
                self.dev1_cur.dev_ptr(),
                n_tok,
                self.dev1_qsa_v.dev_ptr(),
            )?;
            q4a::qsa_kvwrite_paged_mrope(
                &self.stream1,
                if run_attn_out {
                    self.dev1_qsa_q_full.dev_ptr()
                } else {
                    0
                },
                self.dev1_qsa_k.dev_ptr(),
                self.dev1_qsa_v.dev_ptr(),
                qsa_w.attn_q_norm.dev_ptr(),
                qsa_w.attn_k_norm.dev_ptr(),
                kd_ptr,
                ks_ptr,
                vd_ptr,
                vs_ptr,
                kv_fmt,
                page_table1,
                max_pages,
                imm_slot,
                n_tok,
                n_heads,
                n_kv,
                hd,
                rope_dim,
                rope_theta,
                eps,
                imm_start_pos,
                0,
                0,
                batch_pos1,
                batch_slots1,
                self.dev1_qsa_q.dev_ptr(),
                self.dev1_qsa_gate.dev_ptr(),
                0,
                0,
                0,
                self.dev1_mrope_deltas.dev_ptr(),
            )?;
        }

        let kpool_u32 = kpool as u32;
        let n_top_pool = (cfg.indexer_top_k / kpool.max(1)).max(1) as u32;
        let n_dense_clamped = n_dense.min(n_tok);
        let n_sparse = n_tok - n_dense_clamped;

        if let Some(idx_w) = &qsa_w.indexer {
            if kr_ptr != 0 && kp_ptr != 0 {
                idx_w.k_proj.encode_gemm(
                    kernels,
                    &self.stream1,
                    self.dev1_cur.dev_ptr(),
                    n_tok,
                    self.dev1_qsa_idx_k.dev_ptr(),
                )?;
                if let Some((ss_ptr, so_ptr, sp_ptr, n_segs)) = ragged {
                    q4a::qsa_indexer_update_ragged_mrope(
                        &self.stream1,
                        self.dev1_qsa_idx_k.dev_ptr(),
                        idx_w.k_norm.dev_ptr(),
                        kr_ptr,
                        kp_ptr,
                        page_table1,
                        max_pages,
                        ss_ptr,
                        so_ptr,
                        sp_ptr,
                        n_segs,
                        cfg.indexer_head_dim as u32,
                        kpool_u32,
                        rope_dim,
                        rope_theta,
                        eps,
                        0,
                        0,
                        self.dev1_mrope_deltas.dev_ptr(),
                    )?;
                } else {
                    q4a::qsa_indexer_update_paged_mrope(
                        &self.stream1,
                        self.dev1_qsa_idx_k.dev_ptr(),
                        idx_w.k_norm.dev_ptr(),
                        kr_ptr,
                        kp_ptr,
                        page_table1,
                        max_pages,
                        imm_slot,
                        n_tok,
                        cfg.indexer_head_dim as u32,
                        kpool_u32,
                        rope_dim,
                        rope_theta,
                        eps,
                        imm_start_pos,
                        0,
                        0,
                        batch_pos1,
                        batch_slots1,
                        0,
                        0,
                        self.dev1_mrope_deltas.dev_ptr(),
                    )?;
                }
                if run_attn_out && n_sparse > 0 && max_blocks > 0 {
                    let cur_off = (n_dense_clamped as u64) * (cfg.hidden_size as u64) * 4;
                    let bp_off = if batch_pos1 != 0 {
                        batch_pos1 + (n_dense_clamped as u64) * 4
                    } else {
                        0
                    };
                    let bs_off = if batch_slots1 != 0 {
                        batch_slots1 + (n_dense_clamped as u64) * 4
                    } else {
                        0
                    };
                    idx_w.q_proj.encode_gemm(
                        kernels,
                        &self.stream1,
                        self.dev1_cur.dev_ptr() + cur_off,
                        n_sparse,
                        self.dev1_qsa_idx_q.dev_ptr(),
                    )?;
                    let sp_start_pos = if slot_single.is_some() {
                        imm_start_pos + n_dense_clamped
                    } else {
                        0
                    };
                    q4a::qsa_indexer_score_paged_mrope(
                        &self.stream1,
                        self.dev1_qsa_idx_q.dev_ptr(),
                        idx_w.q_norm.dev_ptr(),
                        kp_ptr,
                        page_table1,
                        max_pages,
                        imm_slot,
                        n_sparse,
                        cfg.indexer_n_heads as u32,
                        cfg.indexer_head_dim as u32,
                        kpool_u32,
                        n_top_pool,
                        rope_dim,
                        rope_theta,
                        eps,
                        sp_start_pos,
                        0,
                        0,
                        bp_off,
                        bs_off,
                        max_blocks,
                        scores_ptr,
                        0,
                        0,
                        self.dev1_mrope_deltas.dev_ptr(),
                    )?;
                    q4a::qsa_indexer_select_topk(
                        &self.stream1,
                        scores_ptr,
                        n_sparse,
                        kpool_u32,
                        n_top_pool,
                        max_blocks,
                        sp_start_pos,
                        0,
                        0,
                        bp_off,
                        top_ptr,
                    )?;
                }
            }
        }

        if !run_attn_out {
            return Ok(());
        }

        let q_row_bytes = ((n_heads * hd) as u64) * 4;
        if n_dense_clamped > 0 {
            let d_cap = ((64 * MAX_ATTN_SPLITS) / (n_dense_clamped as usize).max(1))
                .clamp(1, MAX_ATTN_SPLITS) as u32;
            let d_splits = if n_dense_clamped > 64 {
                1
            } else {
                attn_splits.clamp(1, d_cap)
            };
            let (po, pml) = if d_splits > 1 {
                (self.dev1_part_o.dev_ptr(), self.dev1_part_ml.dev_ptr())
            } else {
                (0, 0)
            };
            q4a::qsa_attn_gqa8_paged(
                &self.stream1,
                self.dev1_qsa_q.dev_ptr(),
                kd_ptr,
                ks_ptr,
                vd_ptr,
                vs_ptr,
                kv_fmt,
                page_table1,
                max_pages,
                imm_slot,
                0,
                false,
                n_dense_clamped,
                n_heads,
                n_kv,
                hd,
                kpool_u32,
                n_top_pool,
                d_splits,
                attn_scale,
                imm_start_pos,
                0,
                0,
                0,
                batch_pos1,
                batch_slots1,
                po,
                pml,
                self.dev1_qsa_out.dev_ptr(),
                self.dev1_qsa_gate.dev_ptr(),
            )?;
        }
        if n_sparse > 0 {
            let q_off = (n_dense_clamped as u64) * q_row_bytes;
            let bp_off = if batch_pos1 != 0 {
                batch_pos1 + (n_dense_clamped as u64) * 4
            } else {
                0
            };
            let bs_off = if batch_slots1 != 0 {
                batch_slots1 + (n_dense_clamped as u64) * 4
            } else {
                0
            };
            let sp_start_pos = if slot_single.is_some() {
                imm_start_pos + n_dense_clamped
            } else {
                0
            };
            let sp_cap = ((64 * MAX_ATTN_SPLITS) / (n_sparse as usize).max(1))
                .clamp(1, MAX_ATTN_SPLITS) as u32;
            let sp_splits = if n_sparse > 64 {
                1
            } else {
                attn_splits.clamp(1, sp_cap)
            };
            let (po, pml) = if sp_splits > 1 {
                (self.dev1_part_o.dev_ptr(), self.dev1_part_ml.dev_ptr())
            } else {
                (0, 0)
            };
            q4a::qsa_attn_gqa8_paged(
                &self.stream1,
                self.dev1_qsa_q.dev_ptr() + q_off,
                kd_ptr,
                ks_ptr,
                vd_ptr,
                vs_ptr,
                kv_fmt,
                page_table1,
                max_pages,
                imm_slot,
                top_ptr,
                true,
                n_sparse,
                n_heads,
                n_kv,
                hd,
                kpool_u32,
                n_top_pool,
                sp_splits,
                attn_scale,
                sp_start_pos,
                0,
                0,
                0,
                bp_off,
                bs_off,
                po,
                pml,
                self.dev1_qsa_out.dev_ptr() + q_off,
                self.dev1_qsa_gate.dev_ptr() + q_off,
            )?;
        }

        qsa_w.attn_output.encode_gemm(
            kernels,
            &self.stream1,
            self.dev1_qsa_out.dev_ptr(),
            n_tok,
            self.dev1_block_out.dev_ptr(),
        )?;
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Sublayer 2 (`EP=2` Routed MoE + `TP=2` Shared Expert)
    // -----------------------------------------------------------------------

    /// Router-free `4 KiB/tok` BF16 / `LL16` peer FFN dispatch: starts BEFORE GPU 0's router!
    /// GPU 1 runs its own replicated `2 MiB` router + `128` routed experts + `50%` Shared Expert
    /// shard and pushes ONE `[n_tok, d]` BF16 partial back to GPU 0!
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_ffn_peer_start(
        &self,
        peer: &Qwen4TpPeer,
        peer_layer: &Qwen4TpPeerLayer,
        cfg: &Qwen4Config,
        kernels: &CudaKernels,
        stream0: &CudaStream,
        x_ptr: u64,
        n_tok: u32,
    ) -> Result<bool> {
        let Some(ref router_w) = peer_layer.router else {
            return Ok(false);
        };
        let used_ll16 = self.send_cur_and_meta_to_dev1(stream0, x_ptr, n_tok, 0, 0)?;
        let d = self.d as u32;
        let n_exp = cfg.n_experts as u32;
        let top_k = self.top_k as u32;
        let moe_ff = cfg.expert_ff as u32;
        let sh_ff = cfg.shared_expert_ff as u32;

        self.with_dev1(|| {
            let _ = self.recv_cur_and_meta_on_dev1(n_tok, 0, used_ll16)?;

            // 1. Run replicated router locally on GPU 1 (`0` wait on GPU 0's router!).
            let mut routed = false;
            if let Qwen4MatrixWeight::F32 {
                view,
                n_rows,
                n_cols,
                ..
            } = router_w
            {
                if *n_rows == n_exp as usize && *n_cols == d as usize {
                    if n_tok == 1 {
                        routed = kernels.qwen4_router_gemv_topk_f32(
                            &self.stream1,
                            view.dev_ptr(),
                            n_exp,
                            d,
                            self.dev1_cur.dev_ptr(),
                            self.dev1_router_logits.dev_ptr(),
                            top_k,
                            self.dev1_topk_experts.dev_ptr(),
                            self.dev1_topk_weights.dev_ptr(),
                            self.dev1_router_done.dev_ptr(),
                        )?;
                    } else if (2..=16).contains(&n_tok) {
                        routed = kernels.qwen4_router_gemv_topk_f32_ntok(
                            &self.stream1,
                            view.dev_ptr(),
                            n_exp,
                            d,
                            self.dev1_cur.dev_ptr(),
                            n_tok,
                            self.dev1_router_logits.dev_ptr(),
                            top_k,
                            self.dev1_topk_experts.dev_ptr(),
                            self.dev1_topk_weights.dev_ptr(),
                            self.dev1_router_done.dev_ptr(),
                        )?;
                    }
                }
            }
            if !routed {
                router_w.encode_gemm(
                    kernels,
                    &self.stream1,
                    self.dev1_cur.dev_ptr(),
                    n_tok,
                    self.dev1_router_logits.dev_ptr(),
                )?;
                kernels.qwen4_router_softmax_topk(
                    &self.stream1,
                    self.dev1_router_logits.dev_ptr(),
                    n_tok,
                    n_exp,
                    top_k,
                    self.dev1_topk_experts.dev_ptr(),
                    self.dev1_topk_weights.dev_ptr(),
                )?;
            }

            // Shift `topk_experts` by `-peer.exp_offset` into `dev1_pack_in` (reusing fast kernel with `d = 0`!).
            let (exp_off, w_off, _) = Self::pack_layout(0, 0, self.top_k);
            q4a::p2p_pack_moe_in(
                &self.stream1,
                self.dev1_cur.dev_ptr(),
                self.dev1_topk_experts.dev_ptr(),
                self.dev1_topk_weights.dev_ptr(),
                n_tok,
                0,
                top_k,
                peer.exp_offset as i32,
                self.dev1_pack_in.dev_ptr(),
                exp_off as u32,
                (align16((n_tok as usize) * self.top_k * 4)) as u32,
            )?;
            let shifted_exp_ptr = self.dev1_pack_in.dev_ptr();

            // 2. Disjoint Routed Experts (`EP=2`) -> `dev1_block_out`.
            let g_view = peer_layer.gate_exps.as_moe_view()?;
            let u_view = peer_layer.up_exps.as_moe_view()?;
            let d_view = peer_layer.down_exps.as_moe_view()?;
            kernels.qwen4_moe_routed_forward(
                &self.stream1,
                shifted_exp_ptr,
                self.dev1_topk_weights.dev_ptr(),
                n_tok,
                top_k,
                peer.n_exp_local as u32,
                d,
                moe_ff,
                self.dev1_cur.dev_ptr(),
                g_view,
                u_view,
                d_view,
                self.dev1_moe_plan.dev_ptr(),
                self.dev1_moe_slot_inter.dev_ptr(),
                self.dev1_moe_slot_out.dev_ptr(),
                self.dev1_block_out.dev_ptr(),
            )?;

            // 3. Optional `50%` Shared Expert Shard (`TP=2`) -> accumulated directly into `dev1_block_out`!
            if let Some(ref sh) = peer_layer.shexp {
                if let (Some((g_qt, g_p0, g_p1)), Some((_, u_p0, u_p1)), Some((_, d_p0, d_p1))) = (
                    sh.gate.as_shexp_ptrs(),
                    sh.up.as_shexp_ptrs(),
                    sh.down.as_shexp_ptrs(),
                ) {
                    kernels.qwen4_shexp_swiglu_add(
                        &self.stream1,
                        self.dev1_cur.dev_ptr(),
                        sh.gate_inp.dev_ptr(),
                        g_qt,
                        g_p0,
                        g_p1,
                        u_p0,
                        u_p1,
                        d_p0,
                        d_p1,
                        d,
                        sh_ff,
                        n_tok,
                        self.dev1_shexp_inter.dev_ptr(),
                        self.dev1_block_out.dev_ptr(),
                    )?;
                }
            }

            self.push_dev1_partial_to_dev0(n_tok, used_ll16)?;
            let _ = w_off;
            Ok(())
        })?;
        Ok(true)
    }

    /// Legacy `EP=2`-only post-router dispatch fallback (used only when `peer_layer.router.is_none()`).
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_peer_start(
        &self,
        peer: &Qwen4TpPeer,
        peer_layer: &Qwen4TpPeerLayer,
        cfg: &Qwen4Config,
        kernels: &CudaKernels,
        stream0: &CudaStream,
        x_ptr: u64,
        topk_exp_ptr: u64,
        topk_w_ptr: u64,
        n_tok: u32,
    ) -> Result<()> {
        let nt = n_tok as usize;
        debug_assert!(nt <= self.max_tok);
        let (exp_off, w_off, pack_bytes) = Self::pack_layout(nt, self.d, self.top_k);
        let out_bytes = nt * self.d * 4;

        q4a::p2p_pack_moe_in(
            stream0,
            x_ptr,
            topk_exp_ptr,
            topk_w_ptr,
            n_tok,
            self.d as u32,
            self.top_k as u32,
            peer.exp_offset as i32,
            self.dev0_pack_in.dev_ptr(),
            exp_off as u32,
            w_off as u32,
        )?;
        if !self.p2p_ok {
            let h_in = self.h_stage_in.as_ref().expect("host stage in");
            cuda_memcpy_d2h_raw_async(
                h_in.raw_ptr(),
                self.dev0_pack_in.dev_ptr(),
                pack_bytes,
                stream0,
            )?;
        }
        self.ev_go.record(stream0)?;

        self.with_dev1(|| {
            self.stream1.wait_event(&self.ev_go)?;
            if self.p2p_ok {
                cuda_memcpy_peer_async(
                    self.dev1_pack_in.dev_ptr(),
                    self.dev1_id,
                    self.dev0_pack_in.dev_ptr(),
                    self.dev0_id,
                    pack_bytes,
                    &self.stream1,
                )?;
            } else {
                let h_in = self.h_stage_in.as_ref().expect("host stage in");
                cuda_memcpy_h2d_raw_async(
                    self.dev1_pack_in.dev_ptr(),
                    h_in.raw_ptr(),
                    pack_bytes,
                    &self.stream1,
                )?;
            }

            let d1_base = self.dev1_pack_in.dev_ptr();
            let g_view = peer_layer.gate_exps.as_moe_view()?;
            let u_view = peer_layer.up_exps.as_moe_view()?;
            let d_view = peer_layer.down_exps.as_moe_view()?;
            kernels.qwen4_moe_routed_forward(
                &self.stream1,
                d1_base + exp_off as u64,
                d1_base + w_off as u64,
                n_tok,
                self.top_k as u32,
                peer.n_exp_local as u32,
                self.d as u32,
                cfg.expert_ff as u32,
                d1_base,
                g_view,
                u_view,
                d_view,
                self.dev1_moe_plan.dev_ptr(),
                self.dev1_moe_slot_inter.dev_ptr(),
                self.dev1_moe_slot_out.dev_ptr(),
                self.dev1_block_out.dev_ptr(),
            )?;

            if self.p2p_ok {
                cuda_memcpy_peer_async(
                    self.dev0_recv_out.dev_ptr(),
                    self.dev0_id,
                    self.dev1_block_out.dev_ptr(),
                    self.dev1_id,
                    out_bytes,
                    &self.stream1,
                )?;
            } else {
                let h_out = self.h_stage_out.as_ref().expect("host stage out");
                cuda_memcpy_d2h_raw_async(
                    h_out.raw_ptr(),
                    self.dev1_block_out.dev_ptr(),
                    out_bytes,
                    &self.stream1,
                )?;
            }
            self.ev_done.record(&self.stream1)?;
            Ok(())
        })
    }

    pub fn dispatch_ffn_peer_finish(
        &self,
        stream0: &CudaStream,
        block_out_ptr: u64,
        n_tok: u32,
        used_bf16_ffn: bool,
    ) -> Result<()> {
        if used_bf16_ffn {
            let used_ll16 = self.ll16_on && n_tok <= 4;
            return self.finish_bf16_add_on_dev0(stream0, block_out_ptr, n_tok, used_ll16);
        }
        self.dispatch_peer_finish(stream0, block_out_ptr, n_tok)
    }

    pub fn dispatch_peer_finish(
        &self,
        stream0: &CudaStream,
        block_out_ptr: u64,
        n_tok: u32,
    ) -> Result<()> {
        let n_elems = (n_tok as usize) * self.d;
        stream0.wait_event(&self.ev_done)?;
        if !self.p2p_ok {
            let h_out = self.h_stage_out.as_ref().expect("host stage out");
            cuda_memcpy_h2d_raw_async(
                self.dev0_recv_out.dev_ptr(),
                h_out.raw_ptr(),
                n_elems * 4,
                stream0,
            )?;
        }
        q4a::vec_add_f32(
            stream0,
            block_out_ptr,
            self.dev0_recv_out.dev_ptr(),
            n_elems as u32,
        )?;
        Ok(())
    }
}
