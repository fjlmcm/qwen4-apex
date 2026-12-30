use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use loopy_core::{PleHasher, Qwen4Config};
use loopy_cuda::qwen4_apex::{
    self as q4a, Q4aDecideResult, Q4aDecideSpec, Q4aSampleParam, Q4A_KRAW_RING_CAP,
    Q4A_PAGE_TOKENS,
};
use loopy_cuda::{
    CudaBuffer, CudaDevice, CudaEvent, CudaGraphExec, CudaKernels, CudaStream, GraphCapture,
    PinnedHostBuffer, MAX_ATTN_SPLITS, MAX_VERIFY_TOKENS, MOE_PREFILL_MAX_PAIRS,
    QWEN4_MOE_PLAN_BYTES,
};

use crate::cuda::batch::{BatchEngineConfig, BatchRunStats, BatchStepOutput, BatchStreamOutput};
use crate::cuda::gemma4::{PrefillOutput, SamplingMode};
use crate::cuda::qwen4::{
    chunk_has_vision, exact_prefill_max_tokens, gather_ple_rows_parallel, overwrite_vision_embd,
    qwen4_fuse_gdn_ba_enabled,
    qwen4_fuse_gdn_conv_enabled, qwen4_fuse_gdn_norm_enabled, qwen4_fuse_hcup_enabled,
    qwen4_fuse_postnorm_enabled, qwen4_fuse_router_enabled, qwen4_hc_postnorm_down_mode,
    qwen4_merge_ple_kv_enabled, qwen4_merge_qkv_enabled,
};
use crate::cuda::qwen4_paged_kv::{
    Qwen4KvBits, Qwen4PagedQsaPool, Qwen4PrefixCache, Qwen4PrefixCacheTelemetry,
    Qwen4PrefixHitTier, Qwen4PrefixSnapshot,
};
use crate::cuda::qwen4_tp::{Qwen4TpPeer, Qwen4TpScratch};
use crate::cuda::qwen4_weights::{
    Qwen4AttentionWeights, Qwen4GdnBetaAlpha, Qwen4GdnQkvGate, Qwen4GdnWeights, Qwen4HcDownProj,
    Qwen4HcWeights, Qwen4MatrixWeight, Qwen4MoeWeights, Qwen4PleWeights, Qwen4QsaWeights,
    Qwen4Weights,
};
use crate::error::{EngineError, Result};
use crate::qwen4_mm::{
    build_qwen4_mrope_positions, build_qwen4_prefix_cache_key_spans, Qwen4ImageSpan,
    QWEN4_VIDEO_PAD_ID,
};
use crate::speculative::StopReason;

/// Maximum concurrent request slots supported by `BatchQwen4Engine` (`qwen4-apex`).
pub const QWEN4_MAX_BATCH_SEQS: usize = 128;

/// Chunk size (in tokens) for L2-warm LM-head logits + GPU sampling (`64 * 248320 * 4 = 60.6 MiB`,
/// fits inside RTX 5090's 96 MiB L2 cache so C=32/48/64 read the 540 MB LM-head weights only ONCE!).
const QWEN4_L2_LOGITS_CHUNK: usize = 64;

/// Dense QSA split count used for small-batch parity.
const QWEN4_DENSE_ATTN_SPLITS: u32 = 16;

/// Default `LOOPY_QWEN4_BATCH_EXACT=0` on production models (`hidden_size >= 1024`, including
/// Qwen4-35B `2048` and SenseNova-Decision-4B `2560`) uses 2-plane INT8 Tensor-Core
/// (`qwen4_mmq_x16`) and grouped Tensor-Core MoE (`n_tok >= 4`) across `C = 2..16`; synthetic
/// `< 1024`-dim unit-test fixtures keep exact SIMT GEMV parity unless overridden.
fn batch_exact_for_dim(hidden_size: usize) -> bool {
    static ENV_OPT: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    match *ENV_OPT.get_or_init(|| {
        std::env::var("LOOPY_QWEN4_BATCH_EXACT")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .map(|v| !matches!(v.trim(), "0" | "false" | "FALSE" | "no"))
    }) {
        Some(v) => v,
        None => hidden_size < 1024,
    }
}

fn env_flag(name: &str, default: bool) -> bool {
    match std::env::var(name) {
        Ok(v) if !v.trim().is_empty() => v.trim() != "0",
        _ => default,
    }
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(default)
}

fn env_f32(name: &str, default: f32) -> f32 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .unwrap_or(default)
}

/// Runtime options for `BatchQwen4Engine` (`qwen4-apex`).
#[derive(Clone, Debug)]
pub struct Qwen4BatchOptions {
    pub kv_bits: Qwen4KvBits,
    pub mega_pool: bool,
    pub max_ctx: usize,
    pub gdn_bf16: bool,
    pub prefix_cache_entries: usize,
    /// Tier-2 Host DRAM Prefix Cache capacity in GiB (`0.0` = disabled; `LOOPY_QWEN4_HOST_KV_GB`).
    pub host_kv_cache_gb: f32,
    /// Optional Tier-3 NVMe cold Prefix Cache directory (`LOOPY_QWEN4_NVME_KV_DIR`).
    pub nvme_kv_dir: Option<PathBuf>,
    /// Tier-3 NVMe cold Prefix Cache max disk budget in GiB (`LOOPY_QWEN4_NVME_KV_GB`, default `32.0`).
    pub nvme_kv_gb: f32,
}

impl Qwen4BatchOptions {
    /// Resolves options from explicit CLI overrides and `LOOPY_QWEN4_*` environment variables.
    pub fn resolve(
        device: &CudaDevice,
        max_ctx: usize,
        kv_bits_opt: Option<u8>,
        mega_pool_flag: bool,
    ) -> Result<Self> {
        let max_ctx = max_ctx.max(Q4A_PAGE_TOKENS);
        let kv_bits =
            Qwen4KvBits::resolve(kv_bits_opt, device.info().total_global_mem_bytes, max_ctx)?;
        let mega_pool = mega_pool_flag || env_flag("LOOPY_QWEN4_MEGA_POOL", false);
        let gdn_bf16 = env_flag("LOOPY_QWEN4_GDN_BF16", false);
        let prefix_cache_entries = env_usize("LOOPY_QWEN4_PREFIX_CACHE", 16);
        let host_kv_cache_gb = env_f32("LOOPY_QWEN4_HOST_KV_GB", 0.0).max(0.0);
        let nvme_kv_dir = std::env::var_os("LOOPY_QWEN4_NVME_KV_DIR")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        let nvme_kv_gb = env_f32("LOOPY_QWEN4_NVME_KV_GB", 32.0).max(0.5);
        Ok(Self {
            kv_bits,
            mega_pool,
            max_ctx,
            gdn_bf16,
            prefix_cache_entries,
            host_kv_cache_gb,
            nvme_kv_dir,
            nvme_kv_gb,
        })
    }

    /// Exact-parity defaults used by `BatchQwen4Engine::from_weights` (FP16 unless env overrides).
    pub fn default_compat(max_ctx: usize) -> Result<Self> {
        let kv_bits = match std::env::var("LOOPY_QWEN4_KV_BITS") {
            Ok(raw) if !raw.trim().is_empty() => {
                let b = raw.trim().parse::<u8>().map_err(|_| {
                    EngineError::InvalidArgument(format!("invalid LOOPY_QWEN4_KV_BITS='{raw}'"))
                })?;
                Qwen4KvBits::from_u8(b)?
            }
            _ => Qwen4KvBits::Fp16,
        };
        Ok(Self {
            kv_bits,
            mega_pool: env_flag("LOOPY_QWEN4_MEGA_POOL", false),
            max_ctx: max_ctx.max(Q4A_PAGE_TOKENS),
            gdn_bf16: env_flag("LOOPY_QWEN4_GDN_BF16", false),
            prefix_cache_entries: env_usize("LOOPY_QWEN4_PREFIX_CACHE", 8),
            host_kv_cache_gb: env_f32("LOOPY_QWEN4_HOST_KV_GB", 0.0).max(0.0),
            nvme_kv_dir: std::env::var_os("LOOPY_QWEN4_NVME_KV_DIR")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from),
            nvme_kv_gb: env_f32("LOOPY_QWEN4_NVME_KV_GB", 32.0).max(0.5),
        })
    }
}

/// Per-request input for `BatchQwen4Engine::decide_slots_batch`.
pub struct Qwen4DecideSlotInput<'a> {
    pub slot: usize,
    pub prompt: &'a [u32],
    pub vision_spans: &'a [Qwen4ImageSpan],
    pub radix_anchor: usize,
    pub spec: Q4aDecideSpec,
    pub allow_cascade: bool,
    pub rollback_tokens: usize,
}

struct FastNtokGemmGuard {
    prev: bool,
    prev_bx16: bool,
    prev_px: Option<i32>,
}

impl FastNtokGemmGuard {
    fn new(exact_override: Option<bool>) -> Self {
        let exact = exact_override.unwrap_or_else(|| batch_exact_for_dim(2048));
        Self {
            prev: CudaKernels::qwen4_set_ntok_exact(exact),
            prev_bx16: CudaKernels::qwen4_set_batch_x16(!exact),
            prev_px: if exact {
                None
            } else {
                Some(CudaKernels::qwen4_set_px_override(0))
            },
        }
    }

    #[inline]
    fn for_dim(hidden_size: usize) -> Self {
        Self::new(Some(batch_exact_for_dim(hidden_size)))
    }
}

impl Drop for FastNtokGemmGuard {
    fn drop(&mut self) {
        CudaKernels::qwen4_set_ntok_exact(self.prev);
        CudaKernels::qwen4_set_batch_x16(self.prev_bx16);
        if let Some(px) = self.prev_px {
            CudaKernels::qwen4_set_px_override(px);
        }
    }
}

struct BatchedGdnState {
    conv_state: Arc<CudaBuffer>,
    ssm_state: Arc<CudaBuffer>,
    conv_slot_elems: usize,
    ssm_slot_elems: usize,
    ssm_elem_bytes: usize,
    gdn_bf16: bool,
}

impl BatchedGdnState {
    fn alloc(
        device: &CudaDevice,
        cfg: &Qwen4Config,
        max_batch: usize,
        gdn_bf16: bool,
    ) -> Result<Self> {
        let use_bf16 = gdn_bf16 && cfg.ssm_state_size == 128;
        let conv_slot_elems = cfg.ssm_conv_history() * cfg.ssm_conv_channels();
        let ssm_slot_elems = cfg.ssm_time_step_rank * cfg.ssm_state_size * cfg.ssm_state_size;
        let ssm_elem_bytes = if use_bf16 { 2 } else { 4 };
        Ok(Self {
            conv_state: device.alloc_zeroed(
                (max_batch * conv_slot_elems * 4).max(16),
                Some("q4b_gdn_conv"),
            )?,
            ssm_state: device.alloc_zeroed(
                (max_batch * ssm_slot_elems * ssm_elem_bytes).max(16),
                Some(if use_bf16 {
                    "q4b_gdn_ssm_bf16"
                } else {
                    "q4b_gdn_ssm"
                }),
            )?,
            conv_slot_elems,
            ssm_slot_elems,
            ssm_elem_bytes,
            gdn_bf16: use_bf16,
        })
    }

    #[inline]
    fn conv_slot_bytes(&self) -> usize {
        self.conv_slot_elems * 4
    }

    #[inline]
    fn ssm_slot_bytes(&self) -> usize {
        self.ssm_slot_elems * self.ssm_elem_bytes
    }

    #[inline]
    fn vram_bytes(&self) -> usize {
        self.conv_state.len() + self.ssm_state.len()
    }
}

/// On-GPU D2D state backup for `<0.05 ms` System-1 -> System-2 `/v1/decide` cascade escalation.
struct CascadeSlotBackup {
    saved_len: usize,
    saved_history_len: usize,
    saved_mrope_delta: i32,
    gdn_convs: Vec<Arc<CudaBuffer>>,
    gdn_ssms: Vec<Arc<CudaBuffer>>,
    ple_convs: Vec<Arc<CudaBuffer>>,
    k_raw_rings: Vec<Arc<CudaBuffer>>,
}

#[derive(Clone, Copy)]
struct RaggedPrefillMeta {
    seg_slots_ptr: u64,
    seg_offsets_ptr: u64,
    seg_start_pos_ptr: u64,
    n_segs: u32,
}

fn packed_prefill_enabled() -> bool {
    // Enabled by default for `/v1/decide` & HTTP serve (zero env vars required!).
    // Disabled if user explicitly requests `LOOPY_QWEN4_PACKED_PREFILL=0` or `LOOPY_QWEN4_BATCH_EXACT=1`.
    env_flag("LOOPY_QWEN4_PACKED_PREFILL", true)
        && !std::env::var("LOOPY_QWEN4_BATCH_EXACT").is_ok_and(|v| v.trim() == "1")
}

fn packed_prefill_greedy_enabled(hidden_size: usize) -> bool {
    !batch_exact_for_dim(hidden_size) && env_flag("LOOPY_QWEN4_PACKED_PREFILL", true)
}

const QWEN4_BATCH_INDEXER_SUBTILE_TOK: usize = 64;

struct BatchQwen4Scratch {
    max_tok: usize,
    max_batch: usize,
    vocab_size: usize,
    mask_words: usize,
    tok_ids: Arc<CudaBuffer>,
    embd: Arc<CudaBuffer>,
    res_hc: Arc<CudaBuffer>,
    res_hc_alt: Arc<CudaBuffer>,
    hc_xn: Arc<CudaBuffer>,
    hc_lo_inject: Arc<CudaBuffer>,
    hc_lo: Arc<CudaBuffer>,
    hc_inject: Arc<CudaBuffer>,
    hc_gate: Arc<CudaBuffer>,
    cur: Arc<CudaBuffer>,
    block_out: Arc<CudaBuffer>,
    ple_emb: Option<Arc<CudaBuffer>>,
    ple_key: Option<Arc<CudaBuffer>>,
    ple_val: Option<Arc<CudaBuffer>>,
    ple_kv_out: Option<Arc<CudaBuffer>>,
    ple_gated: Option<Arc<CudaBuffer>>,
    ple_normed: Option<Arc<CudaBuffer>>,
    gdn_qkvz: Arc<CudaBuffer>,
    gdn_ba: Arc<CudaBuffer>,
    gdn_beta: Arc<CudaBuffer>,
    gdn_g: Arc<CudaBuffer>,
    gdn_q: Arc<CudaBuffer>,
    gdn_k: Arc<CudaBuffer>,
    gdn_v: Arc<CudaBuffer>,
    gdn_out: Arc<CudaBuffer>,
    gdn_done: Arc<CudaBuffer>,
    qsa_qkv: Arc<CudaBuffer>,
    qsa_q_full: Arc<CudaBuffer>,
    qsa_q: Arc<CudaBuffer>,
    qsa_gate: Arc<CudaBuffer>,
    qsa_k: Arc<CudaBuffer>,
    qsa_v: Arc<CudaBuffer>,
    qsa_attn_out: Arc<CudaBuffer>,
    qsa_idx_q: Arc<CudaBuffer>,
    qsa_idx_k: Arc<CudaBuffer>,
    qsa_block_scores: Option<Arc<CudaBuffer>>,
    qsa_block_scores_cap: usize,
    qsa_top_blocks: Option<Arc<CudaBuffer>>,
    qsa_top_blocks_cap: usize,
    attn_partial_o: Arc<CudaBuffer>,
    attn_partial_ml: Arc<CudaBuffer>,
    router_logits: Arc<CudaBuffer>,
    router_done: Arc<CudaBuffer>,
    topk_experts: Arc<CudaBuffer>,
    topk_weights: Arc<CudaBuffer>,
    moe_plan: Arc<CudaBuffer>,
    moe_slot_inter: Arc<CudaBuffer>,
    moe_slot_out: Arc<CudaBuffer>,
    shexp_inter: Arc<CudaBuffer>,
    argmax_partial_vals: Arc<CudaBuffer>,
    argmax_partial_idxs: Arc<CudaBuffer>,
    lmh_done: Arc<CudaBuffer>,
    lmh_x_norm: Arc<CudaBuffer>,
    lmh_lb_u32: Arc<CudaBuffer>,
    out_tokens: Arc<CudaBuffer>,
    logits: Option<Arc<CudaBuffer>>,
    logits_cap: usize,
    /// Fixed L2-warm logits slab `[32, vocab_size]` for GPU L2 batched sampling & `/v1/decide`.
    l2_logits: Option<Arc<CudaBuffer>>,
    sample_params_dev: Arc<CudaBuffer>,
    host_sample_params: PinnedHostBuffer,
    logit_masks_dev: Option<Arc<CudaBuffer>>,
    host_logit_masks: Option<PinnedHostBuffer>,
    hist_tokens_dev: Option<Arc<CudaBuffer>>,
    hist_tokens_cap: usize,
    host_hist_tokens: Option<PinnedHostBuffer>,
    /// Native `/v1/decide` gathered hidden vectors & GPU result buffers.
    decide_hidden_dev: Option<Arc<CudaBuffer>>,
    decide_specs_dev: Option<Arc<CudaBuffer>>,
    decide_results_dev: Option<Arc<CudaBuffer>>,
    host_decide_specs: Option<PinnedHostBuffer>,
    host_decide_results: Option<PinnedHostBuffer>,
    batch_slots: Arc<CudaBuffer>,
    batch_pos: Arc<CudaBuffer>,
    seg_slots_dev: Arc<CudaBuffer>,
    seg_offsets_dev: Arc<CudaBuffer>,
    seg_start_pos_dev: Arc<CudaBuffer>,
    host_tok_ids: PinnedHostBuffer,
    host_out_tokens: PinnedHostBuffer,
    host_ple: Option<PinnedHostBuffer>,
    host_batch_slots: PinnedHostBuffer,
    host_batch_pos: PinnedHostBuffer,
    host_seg_slots: PinnedHostBuffer,
    host_seg_offsets: PinnedHostBuffer,
    host_seg_start_pos: PinnedHostBuffer,
    ev_start: CudaEvent,
    ev_end: CudaEvent,
    tp: Option<Qwen4TpScratch>,
}

impl BatchQwen4Scratch {
    fn alloc(
        device: &CudaDevice,
        cfg: &Qwen4Config,
        max_tok: usize,
        max_batch: usize,
        tp_peer: Option<&Qwen4TpPeer>,
    ) -> Result<Self> {
        let max_tok = max_tok.max(max_batch).max(MAX_VERIFY_TOKENS);
        let d = cfg.hidden_size;
        let hc = cfg.hc_count;
        let hc_dim = cfg.hc_dim();
        let hc_lr = cfg.hc_low_rank;
        let conv_ch = cfg.ssm_conv_channels();
        let val_dim = cfg.ssm_value_dim();
        let key_dim = cfg.ssm_key_dim();
        let h_v = cfg.ssm_time_step_rank;
        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let idx_q_dim = cfg.indexer_n_heads * cfg.indexer_head_dim;
        let idx_k_dim = cfg.indexer_head_dim;
        let top_k = cfg.n_experts_used;
        let moe_pairs = (max_tok * top_k).min(MOE_PREFILL_MAX_PAIRS);
        let am_toks = max_batch
            .max(MAX_VERIFY_TOKENS)
            .max(16 + QWEN4_BATCH_SPEC_MAX_CHECKPOINTS)
            .max(128);
        let split_toks = MAX_VERIFY_TOKENS; // n_tok > 16 uses direct 1-pass attention (0 partial_o!)
        let mask_words = cfg.vocab_size.div_ceil(32);

        let (ple_emb, ple_key, ple_val, ple_kv_out, ple_gated, ple_normed, host_ple) =
            if cfg.has_ple() {
                let ple_dim = cfg.ple_dim();
                (
                    Some(device.alloc_uninit((max_tok * ple_dim * 4).max(16), Some("q4b_ple_emb"))?),
                    Some(device.alloc_uninit((max_tok * hc_dim * 4).max(16), Some("q4b_ple_key"))?),
                    Some(device.alloc_uninit((max_tok * d * 4).max(16), Some("q4b_ple_val"))?),
                    Some(device.alloc_uninit(
                        (max_tok * (hc_dim + d) * 4).max(16),
                        Some("q4b_ple_kv"),
                    )?),
                    Some(device.alloc_uninit(
                        (max_tok * hc_dim * 4).max(16),
                        Some("q4b_ple_gated"),
                    )?),
                    Some(device.alloc_uninit(
                        (max_tok * hc_dim * 4).max(16),
                        Some("q4b_ple_normed"),
                    )?),
                    Some(PinnedHostBuffer::alloc((max_tok * ple_dim * 4).max(64))?),
                )
            } else {
                (None, None, None, None, None, None, None)
            };

        let sp_bytes = (am_toks * std::mem::size_of::<Q4aSampleParam>()).max(64);
        Ok(Self {
            max_tok,
            max_batch,
            vocab_size: cfg.vocab_size,
            mask_words,
            tok_ids: device.alloc_uninit((max_tok * 4).max(16), Some("q4b_tok_ids"))?,
            embd: device.alloc_uninit((max_tok * d * 4).max(16), Some("q4b_embd"))?,
            res_hc: device.alloc_uninit((max_tok * hc_dim * 4).max(16), Some("q4b_res_hc"))?,
            res_hc_alt: device
                .alloc_uninit((max_tok * hc_dim * 4).max(16), Some("q4b_res_hc_alt"))?,
            hc_xn: device.alloc_uninit((max_tok * hc_dim * 4).max(16), Some("q4b_hc_xn"))?,
            hc_lo_inject: device
                .alloc_uninit((max_tok * (hc_lr + hc) * 4).max(16), Some("q4b_hc_li"))?,
            hc_lo: device.alloc_uninit((max_tok * hc_lr * 4).max(16), Some("q4b_hc_lo"))?,
            hc_inject: device.alloc_uninit((max_tok * hc * 4).max(16), Some("q4b_hc_inj"))?,
            hc_gate: device.alloc_uninit((max_tok * hc_dim * 4).max(16), Some("q4b_hc_gate"))?,
            cur: device.alloc_uninit((max_tok * d * 4).max(16), Some("q4b_cur"))?,
            block_out: device.alloc_uninit((max_tok * d * 4).max(16), Some("q4b_blk_out"))?,
            ple_emb,
            ple_key,
            ple_val,
            ple_kv_out,
            ple_gated,
            ple_normed,
            gdn_qkvz: device
                .alloc_uninit((max_tok * (conv_ch + val_dim) * 4).max(16), Some("q4b_gdn_qkvz"))?,
            gdn_ba: device.alloc_uninit((max_tok * 2 * h_v * 4).max(16), Some("q4b_gdn_ba"))?,
            gdn_beta: device.alloc_uninit((max_tok * h_v * 4).max(16), Some("q4b_gdn_beta"))?,
            gdn_g: device.alloc_uninit((max_tok * h_v * 4).max(16), Some("q4b_gdn_g"))?,
            gdn_q: device.alloc_uninit((max_tok * key_dim * 4).max(16), Some("q4b_gdn_q"))?,
            gdn_k: device.alloc_uninit((max_tok * key_dim * 4).max(16), Some("q4b_gdn_k"))?,
            gdn_v: device.alloc_uninit((max_tok * val_dim * 4).max(16), Some("q4b_gdn_v"))?,
            gdn_out: device.alloc_uninit((max_tok * val_dim * 4).max(16), Some("q4b_gdn_out"))?,
            gdn_done: device.alloc_zeroed((am_toks * h_v * 4).max(16), Some("q4b_gdn_done"))?,
            qsa_qkv: device.alloc_uninit(
                (max_tok * (2 * q_dim + 2 * kv_dim) * 4).max(16),
                Some("q4b_qsa_qkv"),
            )?,
            qsa_q_full: device
                .alloc_uninit((max_tok * 2 * q_dim * 4).max(16), Some("q4b_qsa_qf"))?,
            qsa_q: device.alloc_uninit((max_tok * q_dim * 4).max(16), Some("q4b_qsa_q"))?,
            qsa_gate: device.alloc_uninit((max_tok * q_dim * 4).max(16), Some("q4b_qsa_gate"))?,
            qsa_k: device.alloc_uninit((max_tok * kv_dim * 4).max(16), Some("q4b_qsa_k"))?,
            qsa_v: device.alloc_uninit((max_tok * kv_dim * 4).max(16), Some("q4b_qsa_v"))?,
            qsa_attn_out: device
                .alloc_uninit((max_tok * q_dim * 4).max(16), Some("q4b_qsa_out"))?,
            qsa_idx_q: device
                .alloc_uninit((max_tok * idx_q_dim * 4).max(16), Some("q4b_idx_q"))?,
            qsa_idx_k: device
                .alloc_uninit((max_tok * idx_k_dim * 4).max(16), Some("q4b_idx_k"))?,
            qsa_block_scores: None,
            qsa_block_scores_cap: 0,
            qsa_top_blocks: None,
            qsa_top_blocks_cap: 0,
            attn_partial_o: device.alloc_zeroed(
                (split_toks * MAX_ATTN_SPLITS * cfg.n_heads * cfg.value_dim * 4).max(16),
                Some("q4b_part_o"),
            )?,
            attn_partial_ml: device.alloc_zeroed(
                (split_toks * MAX_ATTN_SPLITS * cfg.n_heads * 2 * 4).max(16),
                Some("q4b_part_ml"),
            )?,
            router_logits: device
                .alloc_uninit((max_tok * cfg.n_experts * 4).max(16), Some("q4b_router"))?,
            router_done: device.alloc_zeroed(16, Some("q4b_router_done"))?,
            topk_experts: device
                .alloc_uninit((max_tok * top_k * 4).max(16), Some("q4b_topk_e"))?,
            topk_weights: device
                .alloc_uninit((max_tok * top_k * 4).max(16), Some("q4b_topk_w"))?,
            moe_plan: device.alloc_zeroed(QWEN4_MOE_PLAN_BYTES, Some("q4b_moe_plan"))?,
            moe_slot_inter: device.alloc_uninit(
                (moe_pairs * cfg.expert_ff)
                    .max(max_tok.min(16) * ((top_k + 1) * cfg.expert_ff + 1))
                    .max(4)
                    * 4,
                Some("q4b_moe_inter"),
            )?,
            moe_slot_out: device.alloc_uninit(
                (moe_pairs * d)
                    .max(max_tok.min(16) * (top_k + 1) * d)
                    .max(4)
                    * 4,
                Some("q4b_moe_out"),
            )?,
            shexp_inter: device
                .alloc_uninit((max_tok * cfg.shared_expert_ff * 4).max(16), Some("q4b_sh_inter"))?,
            argmax_partial_vals: device
                .alloc_zeroed((split_toks * 2048 * 4).max(16), Some("q4b_am_vals"))?,
            argmax_partial_idxs: device
                .alloc_zeroed((split_toks * 2048 * 4).max(16), Some("q4b_am_idxs"))?,
            lmh_done: device.alloc_zeroed(16, Some("q4b_lmh_done"))?,
            lmh_x_norm: device.alloc_uninit((am_toks * 4).max(16), Some("q4b_lmh_xnorm"))?,
            lmh_lb_u32: device.alloc_uninit((am_toks * 4).max(16), Some("q4b_lmh_lbu32"))?,
            out_tokens: device.alloc_zeroed((am_toks * 4).max(16), Some("q4b_out_toks"))?,
            logits: None,
            logits_cap: 0,
            l2_logits: None,
            sample_params_dev: device.alloc_zeroed(sp_bytes, Some("q4b_sample_params"))?,
            host_sample_params: PinnedHostBuffer::alloc(sp_bytes)?,
            logit_masks_dev: None,
            host_logit_masks: None,
            hist_tokens_dev: None,
            hist_tokens_cap: 0,
            host_hist_tokens: None,
            decide_hidden_dev: None,
            decide_specs_dev: None,
            decide_results_dev: None,
            host_decide_specs: None,
            host_decide_results: None,
            batch_slots: device.alloc_zeroed((max_tok * 4).max(16), Some("q4b_slots"))?,
            batch_pos: device.alloc_zeroed((max_tok * 4).max(16), Some("q4b_pos"))?,
            seg_slots_dev: device
                .alloc_zeroed(((max_batch + 1) * 4).max(16), Some("q4b_seg_slots"))?,
            seg_offsets_dev: device
                .alloc_zeroed(((max_batch + 1) * 4).max(16), Some("q4b_seg_offs"))?,
            seg_start_pos_dev: device
                .alloc_zeroed(((max_batch + 1) * 4).max(16), Some("q4b_seg_pos"))?,
            host_tok_ids: PinnedHostBuffer::alloc((max_tok * 4).max(64))?,
            host_out_tokens: PinnedHostBuffer::alloc((am_toks * 4).max(64))?,
            host_ple,
            host_batch_slots: PinnedHostBuffer::alloc((max_tok * 4).max(64))?,
            host_batch_pos: PinnedHostBuffer::alloc((max_tok * 4).max(64))?,
            host_seg_slots: PinnedHostBuffer::alloc(((max_batch + 1) * 4).max(64))?,
            host_seg_offsets: PinnedHostBuffer::alloc(((max_batch + 1) * 4).max(64))?,
            host_seg_start_pos: PinnedHostBuffer::alloc(((max_batch + 1) * 4).max(64))?,
            ev_start: CudaEvent::new()?,
            ev_end: CudaEvent::new()?,
            tp: match tp_peer {
                Some(peer) => Some(Qwen4TpScratch::new(device, peer, cfg, max_tok.max(am_toks))?),
                None => None,
            },
        })
    }

    fn ensure_logits(&mut self, device: &CudaDevice, needed_floats: usize) -> Result<u64> {
        if self.logits.is_none() || self.logits_cap < needed_floats {
            let cap = needed_floats.max(16);
            self.logits = Some(device.alloc_uninit(cap * 4, Some("q4b_logits"))?);
            self.logits_cap = cap;
        }
        Ok(self.logits.as_ref().unwrap().dev_ptr())
    }

    /// Fixed-address L2-warm logits slab (`>= 32 * vocab_size * 4` bytes so `C=2..8` spec verify never overruns!).
    fn ensure_l2_logits(&mut self, device: &CudaDevice) -> Result<(u64, bool)> {
        if self.l2_logits.is_none() {
            let rows = self.max_batch.max(32).clamp(1, QWEN4_L2_LOGITS_CHUNK);
            let bytes = (rows * self.vocab_size * 4).max(64);
            self.l2_logits = Some(device.alloc_uninit(bytes, Some("q4b_l2_logits"))?);
            return Ok((self.l2_logits.as_ref().unwrap().dev_ptr(), true));
        }
        Ok((self.l2_logits.as_ref().unwrap().dev_ptr(), false))
    }

    fn ensure_logit_masks(&mut self, device: &CudaDevice) -> Result<(u64, bool)> {
        if self.logit_masks_dev.is_none() {
            let rows = self
                .max_batch
                .max(16 + QWEN4_BATCH_SPEC_MAX_CHECKPOINTS)
                .max(128);
            let bytes = (rows * self.mask_words * 4).max(64);
            self.logit_masks_dev = Some(device.alloc_zeroed(bytes, Some("q4b_logit_masks"))?);
            self.host_logit_masks = Some(PinnedHostBuffer::alloc(bytes)?);
            return Ok((self.logit_masks_dev.as_ref().unwrap().dev_ptr(), true));
        }
        Ok((self.logit_masks_dev.as_ref().unwrap().dev_ptr(), false))
    }

    fn ensure_hist_tokens(
        &mut self,
        device: &CudaDevice,
        stream: &CudaStream,
        needed_u32: usize,
    ) -> Result<(u64, bool)> {
        if self.hist_tokens_dev.is_none() || self.hist_tokens_cap < needed_u32 {
            if self.hist_tokens_dev.is_some() {
                stream.synchronize()?;
            }
            let cap = needed_u32.max(self.max_batch * 256).next_power_of_two();
            self.hist_tokens_dev = Some(device.alloc_uninit(cap * 4, Some("q4b_hist_toks"))?);
            self.host_hist_tokens = Some(PinnedHostBuffer::alloc(cap * 4)?);
            self.hist_tokens_cap = cap;
            return Ok((self.hist_tokens_dev.as_ref().unwrap().dev_ptr(), true));
        }
        Ok((self.hist_tokens_dev.as_ref().unwrap().dev_ptr(), false))
    }

    fn ensure_decide_buffers(&mut self, device: &CudaDevice, d: usize) -> Result<()> {
        if self.decide_hidden_dev.is_none() {
            let n = self.max_batch.max(1);
            self.decide_hidden_dev =
                Some(device.alloc_uninit((n * d * 4).max(64), Some("q4b_dec_hid"))?);
            let spec_bytes = (n * std::mem::size_of::<Q4aDecideSpec>()).max(64);
            let res_bytes = (n * std::mem::size_of::<Q4aDecideResult>()).max(64);
            self.decide_specs_dev = Some(device.alloc_zeroed(spec_bytes, Some("q4b_dec_specs"))?);
            self.decide_results_dev = Some(device.alloc_zeroed(res_bytes, Some("q4b_dec_res"))?);
            self.host_decide_specs = Some(PinnedHostBuffer::alloc(spec_bytes)?);
            self.host_decide_results = Some(PinnedHostBuffer::alloc(res_bytes)?);
        }
        Ok(())
    }

    fn ensure_indexer_scratch_subtiled(
        &mut self,
        device: &CudaDevice,
        stream: &CudaStream,
        scores_tok: usize,
        top_tok: usize,
        max_blocks: usize,
        n_top_pool: usize,
    ) -> Result<(u64, u64, bool)> {
        let mut reallocated = false;
        let need_scores = scores_tok * max_blocks;
        if self.qsa_block_scores.is_none() || self.qsa_block_scores_cap < need_scores {
            if self.qsa_block_scores.is_some() {
                stream.synchronize()?;
            }
            let cap = need_scores.max(4096);
            self.qsa_block_scores = Some(device.alloc_uninit(cap * 4, Some("q4b_idx_scores"))?);
            self.qsa_block_scores_cap = cap;
            reallocated = true;
        }
        let need_top = top_tok * n_top_pool.max(1);
        if self.qsa_top_blocks.is_none() || self.qsa_top_blocks_cap < need_top {
            if self.qsa_top_blocks.is_some() {
                stream.synchronize()?;
            }
            let cap = need_top.max(1024);
            self.qsa_top_blocks = Some(device.alloc_uninit(cap * 4, Some("q4b_idx_top"))?);
            self.qsa_top_blocks_cap = cap;
            reallocated = true;
        }
        Ok((
            self.qsa_block_scores.as_ref().unwrap().dev_ptr(),
            self.qsa_top_blocks.as_ref().unwrap().dev_ptr(),
            reallocated,
        ))
    }

    fn ensure_indexer_scratch(
        &mut self,
        device: &CudaDevice,
        stream: &CudaStream,
        n_tok: usize,
        max_blocks: usize,
        n_top_pool: usize,
    ) -> Result<(u64, u64, bool)> {
        self.ensure_indexer_scratch_subtiled(device, stream, n_tok, n_tok, max_blocks, n_top_pool)
    }
}

/// Maximum concurrent slots eligible for `BatchQwen4Engine::step_batch_mtp` (`C = 2..=8`).
pub const QWEN4_BATCH_MTP_MAX_SLOTS: usize = 8;
/// Maximum speculative draft tokens per slot in `BatchQwen4Engine::step_batch_mtp` (`k = 1..=2`).
pub const QWEN4_BATCH_MTP_MAX_K: usize = 2;
/// Total in-kernel zero-replay checkpoints (`8 * 2 = 16`): supports `C=2 (k<=7)`, `C=3 (k<=5)`, `C=4 (k<=4)`, `C=5..8 (k<=2)`.
/// Maximum speculative checkpoints across all active slots in `step_batch_spec_verify` (`C <= 16, k <= 7`).
pub const QWEN4_BATCH_SPEC_MAX_CHECKPOINTS: usize = 16 * 7;

/// Output of one batched speculative MTP decode step (`C = 2..=8`, 1..=3 tokens/slot, bit-exact!).
#[derive(Clone, Debug)]
pub struct BatchMtpStepOutput {
    pub slot_tokens: Vec<(usize, Vec<u32>)>,
    pub total_drafted: usize,
    pub total_accepted: usize,
    pub gpu_ms: f64,
    pub wall_ms: f64,
}

/// Output of one generalized batched speculative verify step (`Batch DFlash2 C=2..=4`).
#[derive(Clone, Debug)]
pub struct BatchSpecVerifyOutput {
    pub slot_tokens: Vec<(usize, Vec<u32>)>,
    /// Starting sequence position of each slot BEFORE verify (for DFlash2 tap injection!).
    pub slot_verify_starts: Vec<(usize, usize)>,
    /// Flat token offset of each slot's segment in `dflash_taps` (`seg_i * stride`).
    pub slot_tap_offsets: Vec<(usize, usize)>,
    pub total_drafted: usize,
    pub total_accepted: usize,
    pub gpu_ms: f64,
    pub wall_ms: f64,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BatchMtpMode {
    Off,
    ForceOn,
    Auto,
}

fn batch_mtp_mode() -> BatchMtpMode {
    match std::env::var("LOOPY_QWEN4_BATCH_MTP") {
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "false" => BatchMtpMode::Off,
            "1" | "on" | "force" | "true" => BatchMtpMode::ForceOn,
            _ => BatchMtpMode::Auto,
        },
        Err(_) => BatchMtpMode::Auto,
    }
}

fn batch_mtp_enabled() -> bool {
    batch_mtp_mode() != BatchMtpMode::Off
}

#[derive(Clone, Copy, Debug, Default)]
struct ConcurrencyMtpStats {
    ema_plain_tps: f64,
    ema_mtp_tps: f64,
    plain_samples: u32,
    mtp_samples: u32,
    cooldown: u32,
    bypassed: bool,
}

/// Live adaptive Batch MTP controller: measures real `tok/s` of `step_batch_mtp` vs CUDA-graphed
/// `step_batch` per concurrency `C = 2..=8`, automatically bypassing Batch MTP on high-bandwidth
/// HBM cards / low-acceptance prose while keeping full `+15-24%` wins on bandwidth-bound cards!
struct AdaptiveBatchMtpController {
    mode: BatchMtpMode,
    per_c: [ConcurrencyMtpStats; QWEN4_BATCH_MTP_MAX_SLOTS + 1],
    total_drafted: u64,
    total_accepted: u64,
    mtp_steps: u64,
    bypasses: u64,
}

impl AdaptiveBatchMtpController {
    fn new(mode: BatchMtpMode) -> Self {
        Self {
            mode,
            per_c: [ConcurrencyMtpStats::default(); QWEN4_BATCH_MTP_MAX_SLOTS + 1],
            total_drafted: 0,
            total_accepted: 0,
            mtp_steps: 0,
            bypasses: 0,
        }
    }

    fn is_calibrating_plain(&self, n_active: usize) -> bool {
        self.mode == BatchMtpMode::Auto
            && (2..=QWEN4_BATCH_MTP_MAX_SLOTS).contains(&n_active)
            && self.per_c[n_active].plain_samples < 1
    }

    fn record_plain(&mut self, n_active: usize, wall_ms: f64, was_graph_capture: bool) {
        if was_graph_capture
            || !(2..=QWEN4_BATCH_MTP_MAX_SLOTS).contains(&n_active)
            || wall_ms <= 0.01
        {
            return;
        }
        let tps = (n_active as f64) / (wall_ms / 1000.0);
        let st = &mut self.per_c[n_active];
        st.plain_samples = st.plain_samples.saturating_add(1);
        st.ema_plain_tps = if st.ema_plain_tps <= 0.0 {
            tps
        } else {
            0.75 * st.ema_plain_tps + 0.25 * tps
        };
    }

    fn record_mtp(&mut self, n_active: usize, emitted: usize, drafted: usize, accepted: usize, wall_ms: f64) {
        self.total_drafted += drafted as u64;
        self.total_accepted += accepted as u64;
        self.mtp_steps += 1;
        if !(2..=QWEN4_BATCH_MTP_MAX_SLOTS).contains(&n_active) || wall_ms <= 0.01 {
            return;
        }
        let st = &mut self.per_c[n_active];
        st.mtp_samples = st.mtp_samples.saturating_add(1);
        // Sample 1 flushes pending calibration tokens + warms up MTP kernels; measure steady-state on >= 2!
        if st.mtp_samples >= 2 {
            let tps = (emitted as f64) / (wall_ms / 1000.0);
            st.ema_mtp_tps = if st.ema_mtp_tps <= 0.0 {
                tps
            } else {
                0.65 * st.ema_mtp_tps + 0.35 * tps
            };
        }
        // After 1 warmup + 3 clean MTP samples, if net tok/s lags plain CUDA-graphed decode,
        // enter 32-step bypass cooldown (re-probes on the next request batch once cooldown expires!).
        if self.mode == BatchMtpMode::Auto
            && st.plain_samples >= 1
            && st.mtp_samples >= 4
            && st.ema_plain_tps > 0.0
            && st.ema_mtp_tps < st.ema_plain_tps * 1.005
        {
            st.cooldown = 32;
            st.bypassed = true;
            st.mtp_samples = 0;
            st.ema_mtp_tps = 0.0;
        }
    }

    fn telemetry(&self) -> (u64, u64, u64, u64) {
        (self.total_drafted, self.total_accepted, self.mtp_steps, self.bypasses)
    }
}

/// Standalone lazily-allocated up-to-112-checkpoint in-kernel zero-replay GDN/PLE bank.
/// Shared by BOTH Layer-40 Batch MTP (`C=2..8, k<=2`) AND Batch DFlash2 (`C=2..16, C*k<=112`),
/// working seamlessly even when `--no-mtp` is enabled!
struct BatchSpecCheckpoints {
    cap_chk: usize,
    chk_gdn_ssm: Vec<Option<Arc<CudaBuffer>>>,
    chk_gdn_conv: Vec<Option<Arc<CudaBuffer>>>,
    chk_ple_conv: Vec<Option<Arc<CudaBuffer>>>,
}

impl BatchSpecCheckpoints {
    fn new(n_trunk_layers: usize) -> Self {
        Self {
            cap_chk: 0,
            chk_gdn_ssm: vec![None; n_trunk_layers],
            chk_gdn_conv: vec![None; n_trunk_layers],
            chk_ple_conv: vec![None; n_trunk_layers],
        }
    }

    fn ensure_allocated_for(
        &mut self,
        device: &CudaDevice,
        gdn_states: &[Option<BatchedGdnState>],
        ple_states: &[Option<Arc<CudaBuffer>>],
        ple_slot_bytes: usize,
        need_chk: usize,
    ) -> Result<()> {
        let target = need_chk.max(16).min(QWEN4_BATCH_SPEC_MAX_CHECKPOINTS);
        if self.cap_chk >= target {
            return Ok(());
        }
        let n_chk = target.next_power_of_two().min(QWEN4_BATCH_SPEC_MAX_CHECKPOINTS);
        for (il, gopt) in gdn_states.iter().enumerate() {
            if let Some(gdn) = gopt {
                self.chk_gdn_ssm[il] = Some(device.alloc_uninit(
                    (n_chk * gdn.ssm_slot_bytes()).max(16),
                    Some("q4b_spec_chk_ssm"),
                )?);
                self.chk_gdn_conv[il] = Some(device.alloc_uninit(
                    (n_chk * gdn.conv_slot_bytes()).max(16),
                    Some("q4b_spec_chk_conv"),
                )?);
            }
        }
        for (il, popt) in ple_states.iter().enumerate() {
            if popt.is_some() && ple_slot_bytes > 0 {
                self.chk_ple_conv[il] = Some(device.alloc_uninit(
                    (n_chk * ple_slot_bytes).max(16),
                    Some("q4b_spec_chk_ple"),
                )?);
            }
        }
        self.cap_chk = n_chk;
        Ok(())
    }

    fn ensure_allocated(
        &mut self,
        device: &CudaDevice,
        gdn_states: &[Option<BatchedGdnState>],
        ple_states: &[Option<Arc<CudaBuffer>>],
        ple_slot_bytes: usize,
    ) -> Result<()> {
        self.ensure_allocated_for(
            device,
            gdn_states,
            ple_states,
            ple_slot_bytes,
            QWEN4_BATCH_MTP_MAX_SLOTS * QWEN4_BATCH_MTP_MAX_K,
        )
    }
}

/// On-GPU state for `C = 2..=8` batched Layer-40 MTP speculative decoding.
struct BatchMtpState {
    /// Post-layer-39 `[max_batch, hc_dim]` F32 residual state of each slot's last committed token.
    slot_last_res_hc: Arc<CudaBuffer>,
    /// Up to 2 pending accepted-draft trunk hidden states per slot `[max_batch, 2, hc_dim]` F32.
    slot_pending_res_hc: Arc<CudaBuffer>,
    /// Up to 2 pending `(mtp_pos, token_id)` KV refresh entries per slot.
    slot_pending_toks: Vec<Vec<(usize, u32)>>,
    /// True iff `qsa_pool.mtp_layer` KV cache is populated through `slot_lens[slot] - 1`.
    slot_ready: Vec<bool>,
    /// Scratch `[max_mtp_tok, 2 * hc_dim]` F32 for `qwen4_mtp_eh_concat`.
    mtp_eh_concat: Arc<CudaBuffer>,
    /// Scratch `[max_mtp_tok, hc_dim]` F32 input hidden states for batched MTP layer.
    mtp_h_in: Arc<CudaBuffer>,
    /// Scratch `[QWEN4_BATCH_MTP_MAX_SLOTS, hc_dim]` F32 hidden states output by draft step 1 (`k=2`).
    mtp_h_draft: Arc<CudaBuffer>,
    /// Scratch `[QWEN4_BATCH_MTP_MAX_SLOTS * (QWEN4_BATCH_MTP_MAX_K + 1), hc_dim]` F32 post-layer-39 verify states.
    verify_res_hc: Arc<CudaBuffer>,
}

impl BatchMtpState {
    fn alloc_base(device: &CudaDevice, cfg: &Qwen4Config, max_batch: usize) -> Result<Self> {
        let hc_dim = cfg.hc_dim();
        let max_mtp_tok = (QWEN4_BATCH_MTP_MAX_SLOTS * (QWEN4_BATCH_MTP_MAX_K + 1)).max(32);
        Ok(Self {
            slot_last_res_hc: device.alloc_zeroed(max_batch * hc_dim * 4, Some("q4b_mtp_last_h"))?,
            slot_pending_res_hc: device.alloc_zeroed(
                max_batch * QWEN4_BATCH_MTP_MAX_K * hc_dim * 4,
                Some("q4b_mtp_pend_h"),
            )?,
            slot_pending_toks: vec![Vec::new(); max_batch],
            slot_ready: vec![false; max_batch],
            mtp_eh_concat: device.alloc_uninit(max_mtp_tok * 2 * hc_dim * 4, Some("q4b_mtp_eh"))?,
            mtp_h_in: device.alloc_uninit(max_mtp_tok * hc_dim * 4, Some("q4b_mtp_hin"))?,
            mtp_h_draft: device
                .alloc_uninit(QWEN4_BATCH_MTP_MAX_SLOTS * hc_dim * 4, Some("q4b_mtp_hdraft"))?,
            verify_res_hc: device.alloc_uninit(
                QWEN4_BATCH_MTP_MAX_SLOTS * (QWEN4_BATCH_MTP_MAX_K + 1) * hc_dim * 4,
                Some("q4b_mtp_vh"),
            )?,
        })
    }
}

/// Concurrent multi-stream CUDA batch engine for Qwen4-35B-A3B (`qwen4-apex`).
///
/// Features:
/// - CoW-Paged Quantized QSA KV Pool (`FP16` / `FP8_64` / `NF4_64` + `--mega-pool`)
/// - Compact `16`-token `k_raw` circular ring (`80 KiB/slot` instead of `5.12 GiB` @ 1M) + `FP16` `k_pool`
/// - Optional `BF16` GDN recurrent state (`LOOPY_QWEN4_GDN_BF16=1`, halving GDN VRAM & HBM traffic)
/// - Up to `128` concurrent slots with CUDA Graph capture across ALL `C = 1..=128`
/// - GPU L2 multinomial / top-k / top-p / min-p / penalty / JSON-Schema bitmask sampling
/// - CoW + GDN Prefix Cache (`Qwen4PrefixCache`) & Native `0-Decode` `/v1/decide` engine with `<0.05 ms` System-2 cascade
pub struct BatchQwen4Engine {
    weights: Arc<Qwen4Weights>,
    device: CudaDevice,
    stream: CudaStream,
    kernels: CudaKernels,
    config: BatchEngineConfig,
    options: Qwen4BatchOptions,
    max_batch: usize,
    ple_hasher: Option<PleHasher>,
    ple_hist: Option<Arc<CudaBuffer>>,
    ple_hist_slot_elems: usize,
    ple_slot_elems: usize,
    ple_states: Vec<Option<Arc<CudaBuffer>>>,
    gdn_states: Vec<Option<BatchedGdnState>>,
    qsa_pool: Qwen4PagedQsaPool,
    prefix_cache: Qwen4PrefixCache,
    cascade_backups: HashMap<usize, CascadeSlotBackup>,
    zero_template: Arc<CudaBuffer>,
    slot_history: Vec<Vec<u32>>,
    slot_lens: Vec<usize>,
    last_prefill_chunk_len: usize,
    scratch: BatchQwen4Scratch,
    /// Graph key: `(n_active, n_dense, splits_and_mb_key, lm_mode)`
    batch_graphs: HashMap<(usize, usize, usize, u8), CudaGraphExec>,
    warmed_up: bool,
    /// 3D Interleaved M-RoPE (`sections = [11, 11, 10]`) coordinate table `[prompt_len * 3] i32`
    /// active during single-slot multimodal prefill (`mrope_pos_len = 0` otherwise).
    mrope_pos_3d: Option<Arc<CudaBuffer>>,
    mrope_pos_cap: usize,
    mrope_pos_len: u32,
    /// Fixed-address per-slot M-RoPE decode offset `[max_batch] i32` (graph-safe across C=1..128!).
    slot_mrope_deltas: Arc<CudaBuffer>,
    slot_mrope_deltas_host: Vec<i32>,
    /// Optional `C = 2..=8` Batched Layer-40 MTP speculative decoding state.
    batch_mtp: Option<BatchMtpState>,
    /// Standalone 16-checkpoint zero-replay bank shared by Batch MTP & Batch DFlash2 (`C=2..=4`).
    spec_chk: BatchSpecCheckpoints,
    /// Adaptive Batch MTP controller (auto-throttles on high-bandwidth HBM / low-acceptance prose).
    adaptive_mtp: AdaptiveBatchMtpController,
    last_plain_was_capture: bool,
    /// Optional per-layer hidden-state tap buffers for Batch DFlash2 (`C = 2..=4`).
    dflash_tap_layers: Vec<usize>,
    dflash_taps: Option<Vec<Arc<CudaBuffer>>>,
    dflash_taps_cap_tok: usize,
}

impl BatchQwen4Engine {
    pub fn from_weights(weights: Arc<Qwen4Weights>, config: BatchEngineConfig) -> Result<Self> {
        let max_ctx = config.initial_full_kv_capacity.max(16_384);
        let opts = Qwen4BatchOptions::default_compat(max_ctx)?;
        Self::from_weights_with_options(weights, config, opts)
    }

    pub fn from_weights_with_options(
        weights: Arc<Qwen4Weights>,
        config: BatchEngineConfig,
        options: Qwen4BatchOptions,
    ) -> Result<Self> {
        let device = weights.device().clone();
        let stream = CudaStream::new()?;
        let kernels = CudaKernels::new();
        let cfg = weights.config();
        if cfg.n_experts == 0
            || cfg.n_experts > 256
            || cfg.n_experts_used == 0
            || cfg.n_experts_used > 32
            || cfg.n_experts_used > cfg.n_experts
        {
            return Err(EngineError::Unsupported(format!(
                "qwen4 batched CUDA: {} experts with top {} exceeds kernel limits (256 and 32)",
                cfg.n_experts, cfg.n_experts_used
            )));
        }

        let max_batch = config.max_batch.clamp(1, QWEN4_MAX_BATCH_SEQS);
        let max_ctx = options
            .max_ctx
            .max(config.initial_full_kv_capacity)
            .max(Q4A_PAGE_TOKENS);
        let max_moe_tok = (MOE_PREFILL_MAX_PAIRS / cfg.n_experts_used.max(1)).max(1);
        let max_prefill_chunk = config
            .max_prefill_chunk
            .clamp(MAX_VERIFY_TOKENS, 2048)
            .min(max_moe_tok.max(MAX_VERIFY_TOKENS))
            .max(max_batch);

        let ple_hasher = if cfg.has_ple() {
            Some(PleHasher::from_config(cfg)?)
        } else {
            None
        };
        let ple_slot_elems = cfg.ple_conv_history() * cfg.hc_dim();
        let gdn_conv_bytes = cfg.ssm_conv_history() * cfg.ssm_conv_channels() * 4;
        let gdn_ssm_elem_bytes = if options.gdn_bf16 && cfg.ssm_state_size == 128 {
            2
        } else {
            4
        };
        let gdn_ssm_bytes =
            cfg.ssm_time_step_rank * cfg.ssm_state_size * cfg.ssm_state_size * gdn_ssm_elem_bytes;
        let max_zero_bytes = gdn_ssm_bytes
            .max(gdn_conv_bytes)
            .max(ple_slot_elems * 4)
            .max(Q4A_KRAW_RING_CAP * cfg.indexer_head_dim * 4)
            .max(16);
        let zero_template = device.alloc_zeroed(max_zero_bytes, Some("q4b_zero_tpl"))?;

        let mut ple_states = Vec::with_capacity(cfg.n_trunk_layers);
        let mut gdn_states = Vec::with_capacity(cfg.n_trunk_layers);
        for lcfg in cfg.layers.iter().take(cfg.n_trunk_layers) {
            if lcfg.has_ple {
                ple_states.push(Some(device.alloc_zeroed(
                    (max_batch * ple_slot_elems * 4).max(16),
                    Some("q4b_ple_conv"),
                )?));
            } else {
                ple_states.push(None);
            }
            if lcfg.is_recurrent {
                gdn_states.push(Some(BatchedGdnState::alloc(
                    &device,
                    cfg,
                    max_batch,
                    options.gdn_bf16,
                )?));
            } else {
                gdn_states.push(None);
            }
        }

        let scratch = BatchQwen4Scratch::alloc(
            &device,
            cfg,
            max_prefill_chunk,
            max_batch,
            weights.tp_peer(),
        )?;

        // Allocate PLE history buffer sized modestly (grows on demand so 1M ctx doesn't waste VRAM at C=128).
        let ple_hist_slot_elems = config.initial_full_kv_capacity.clamp(512, 8192);
        let ple_hist = if cfg.has_ple() && weights.ple_gpu().is_some() {
            Some(device.alloc_zeroed(
                (max_batch * ple_hist_slot_elems * 4).max(16),
                Some("q4b_ple_hist"),
            )?)
        } else {
            None
        };

        // Reserve ~2.0 GiB true free VRAM headroom (`cudaMemGetInfo`) for CUDA Graph allocations,
        // 96 MiB MMQ graph scratch, and 60.6 MiB L2 logits slab so `--mega-pool` never OOMs.
        let reserve_bytes = env_usize("LOOPY_QWEN4_VRAM_RESERVE_MIB", 2048) * 1024 * 1024;
        let init_per_slot_pages = config
            .initial_full_kv_capacity
            .max(Q4A_PAGE_TOKENS)
            .div_ceil(Q4A_PAGE_TOKENS);
        let min_pages = (max_batch * init_per_slot_pages).max(max_ctx.div_ceil(Q4A_PAGE_TOKENS));
        let with_mtp = weights.has_mtp() && batch_mtp_enabled() && max_batch >= 2;
        let qsa_pool = Qwen4PagedQsaPool::alloc_with_mtp(
            &device,
            cfg,
            max_batch,
            max_ctx,
            options.kv_bits,
            options.mega_pool,
            min_pages,
            reserve_bytes,
            with_mtp,
        )?;
        let batch_mtp = if with_mtp && qsa_pool.mtp_layer.is_some() {
            BatchMtpState::alloc_base(&device, cfg, max_batch).ok()
        } else {
            None
        };
        let host_budget_bytes = if options.host_kv_cache_gb > 0.0 {
            (options.host_kv_cache_gb as f64 * (1024.0 * 1024.0 * 1024.0)) as usize
        } else {
            0
        };
        let nvme_budget_bytes = (options.nvme_kv_gb as f64 * (1024.0 * 1024.0 * 1024.0)) as u64;
        let page_payload_bytes = qsa_pool.page_payload_bytes();
        let gdn_total_bytes: usize = gdn_states
            .iter()
            .flatten()
            .map(|g| g.conv_slot_bytes() + g.ssm_slot_bytes())
            .sum();
        let nvme_fp: u64 = ((cfg.n_trunk_layers as u64) << 48)
            ^ ((cfg.hidden_size as u64) << 32)
            ^ ((options.kv_bits.bits() as u64) << 24)
            ^ ((u64::from(options.gdn_bf16)) << 20)
            ^ ((page_payload_bytes as u64).wrapping_mul(0x9e37_79b9))
            ^ ((gdn_total_bytes as u64).wrapping_mul(0x85eb_ca6b));
        let eff_prefix_entries = if weights.tp_peer().is_some_and(|p| p.symmetric_tp2) {
            0
        } else {
            options.prefix_cache_entries
        };
        let prefix_cache = Qwen4PrefixCache::new_tiered(
            eff_prefix_entries,
            host_budget_bytes,
            options.nvme_kv_dir.clone(),
            nvme_budget_bytes,
            page_payload_bytes,
            nvme_fp,
        );
        if let (Some(peer), Some(tp_s)) = (weights.tp_peer(), scratch.tp.as_ref()) {
            tp_s.init_batch_attn_state(
                peer,
                cfg,
                max_batch,
                qsa_pool.total_pages,
                qsa_pool.max_pages_per_slot,
                options.kv_bits,
                options.gdn_bf16,
            )?;
        }
        let slot_mrope_deltas = device.alloc_zeroed((max_batch * 4).max(16), Some("q4b_mrope_deltas"))?;
        let spec_chk = BatchSpecCheckpoints::new(cfg.n_trunk_layers);
        let adaptive_mtp = AdaptiveBatchMtpController::new(batch_mtp_mode());

        let mut eff_opts = options;
        eff_opts.max_ctx = max_ctx;

        Ok(Self {
            weights,
            device,
            stream,
            kernels,
            config,
            options: eff_opts,
            max_batch,
            ple_hasher,
            ple_hist,
            ple_hist_slot_elems,
            ple_slot_elems,
            ple_states,
            gdn_states,
            qsa_pool,
            prefix_cache,
            cascade_backups: HashMap::new(),
            zero_template,
            slot_history: (0..max_batch).map(|_| Vec::new()).collect(),
            slot_lens: vec![0usize; max_batch],
            last_prefill_chunk_len: 1,
            scratch,
            batch_graphs: HashMap::new(),
            warmed_up: false,
            mrope_pos_3d: None,
            mrope_pos_cap: 0,
            mrope_pos_len: 0,
            slot_mrope_deltas,
            slot_mrope_deltas_host: vec![0i32; max_batch],
            batch_mtp,
            spec_chk,
            adaptive_mtp,
            last_plain_was_capture: false,
            dflash_tap_layers: Vec::new(),
            dflash_taps: None,
            dflash_taps_cap_tok: 0,
        })
    }

    #[inline]
    fn mrope_args(&self) -> (u64, u32, u64) {
        let pos_ptr = if self.mrope_pos_len > 0 {
            self.mrope_pos_3d.as_ref().map_or(0, |b| b.dev_ptr())
        } else {
            0
        };
        (pos_ptr, self.mrope_pos_len, self.slot_mrope_deltas.dev_ptr())
    }

    fn set_slot_mrope_state(
        &mut self,
        slot: usize,
        pos_3d: &[i32],
        prompt_len: usize,
        delta: i32,
    ) -> Result<()> {
        if self.mrope_pos_cap < prompt_len {
            let cap = prompt_len.max(2048).next_power_of_two();
            self.mrope_pos_3d = Some(
                self.device
                    .alloc_uninit(cap * 3 * std::mem::size_of::<i32>(), Some("q4b_mrope_pos3d"))?,
            );
            self.mrope_pos_cap = cap;
        }
        if let Some(buf) = self.mrope_pos_3d.as_ref() {
            buf.upload_pod_async(&self.stream, pos_3d)?;
        }
        self.slot_mrope_deltas_host[slot] = delta;
        self.slot_mrope_deltas
            .upload_range_async(&self.stream, slot * 4, &delta.to_le_bytes())?;
        self.mrope_pos_len = prompt_len as u32;
        Ok(())
    }

    pub fn weights(&self) -> &Arc<Qwen4Weights> {
        &self.weights
    }

    pub fn max_batch(&self) -> usize {
        self.max_batch
    }

    pub fn max_ctx(&self) -> usize {
        self.options.max_ctx
    }

    pub fn kv_bits(&self) -> Qwen4KvBits {
        self.qsa_pool.kv_bits
    }

    pub fn gdn_bf16(&self) -> bool {
        self.gdn_states
            .iter()
            .flatten()
            .next()
            .is_some_and(|g| g.gdn_bf16)
    }

    pub fn physical_kv_tokens(&self) -> usize {
        self.qsa_pool.physical_kv_tokens()
    }

    pub fn total_pages(&self) -> usize {
        self.qsa_pool.total_pages
    }

    pub fn free_pages(&self) -> usize {
        self.qsa_pool.free_page_count()
    }

    pub fn kv_and_state_vram_bytes(&self) -> usize {
        let gdn_b: usize = self
            .gdn_states
            .iter()
            .flatten()
            .map(BatchedGdnState::vram_bytes)
            .sum();
        let ple_b: usize = self.ple_states.iter().flatten().map(|b| b.len()).sum();
        self.qsa_pool.vram_bytes() + gdn_b + ple_b
    }

    pub fn slot_len(&self, slot: usize) -> usize {
        self.slot_lens.get(slot).copied().unwrap_or(0)
    }

    /// Returns true if `C = 2..=8` Batched Layer-40 MTP speculative decoding is available.
    pub fn has_batch_mtp(&self) -> bool {
        self.batch_mtp.is_some() && self.weights.mtp.is_some() && self.qsa_pool.mtp_layer.is_some()
    }

    /// Returns true if every slot in `active` has Layer-40 MTP KV state ready for `step_batch_mtp`.
    pub fn can_batch_mtp(&self, active: &[(usize, u32)]) -> bool {
        let Some(bm) = self.batch_mtp.as_ref() else {
            return false;
        };
        if active.len() < 2
            || active.len() > QWEN4_BATCH_MTP_MAX_SLOTS
            || self.weights.mtp.is_none()
            || self.qsa_pool.mtp_layer.is_none()
        {
            return false;
        }
        active.iter().all(|&(slot, _)| {
            slot < self.max_batch && bm.slot_ready[slot] && self.slot_lens[slot] >= 1
        })
    }

    pub fn warmup(&mut self) -> Result<()> {
        let _fast_gemm = FastNtokGemmGuard::for_dim(self.weights.config().hidden_size);
        if !self.warmed_up {
            self.kernels.qwen4_quant_warmup(&self.stream)?;
            self.kernels.prefill_warmup(&self.stream)?;
            self.stream.synchronize()?;
            self.warmed_up = true;
        }
        Ok(())
    }

    pub fn reset_slot(&mut self, slot: usize) -> Result<()> {
        if slot >= self.max_batch {
            return Err(EngineError::InvalidArgument(format!(
                "slot {slot} out of range (max_batch={})",
                self.max_batch
            )));
        }
        let ple_bytes = self.ple_slot_elems * 4;
        for ple in self.ple_states.iter().flatten() {
            if ple_bytes > 0 {
                ple.copy_d2d_async(
                    slot * ple_bytes,
                    self.zero_template.dev_ptr(),
                    ple_bytes,
                    &self.stream,
                )?;
            }
        }
        for gdn in self.gdn_states.iter().flatten() {
            let conv_bytes = gdn.conv_slot_bytes();
            let ssm_bytes = gdn.ssm_slot_bytes();
            gdn.conv_state.copy_d2d_async(
                slot * conv_bytes,
                self.zero_template.dev_ptr(),
                conv_bytes,
                &self.stream,
            )?;
            gdn.ssm_state.copy_d2d_async(
                slot * ssm_bytes,
                self.zero_template.dev_ptr(),
                ssm_bytes,
                &self.stream,
            )?;
        }
        let ring_bytes = Q4A_KRAW_RING_CAP * self.weights.config().indexer_head_dim * 4;
        for layer in self.qsa_pool.layers.iter().flatten() {
            if let Some(ring) = &layer.k_raw_ring {
                ring.copy_d2d_async(
                    slot * ring_bytes,
                    self.zero_template.dev_ptr(),
                    ring_bytes,
                    &self.stream,
                )?;
            }
        }
        if let Some(ml) = &self.qsa_pool.mtp_layer {
            if let Some(ring) = &ml.k_raw_ring {
                ring.copy_d2d_async(
                    slot * ring_bytes,
                    self.zero_template.dev_ptr(),
                    ring_bytes,
                    &self.stream,
                )?;
            }
        }
        if let Some(bm) = self.batch_mtp.as_mut() {
            bm.slot_ready[slot] = false;
            bm.slot_pending_toks[slot].clear();
        }
        self.qsa_pool.release_slot(slot);
        self.cascade_backups.remove(&slot);
        self.slot_history[slot].clear();
        self.slot_lens[slot] = 0;
        self.slot_mrope_deltas_host[slot] = 0;
        self.slot_mrope_deltas.copy_d2d_async(
            slot * 4,
            self.zero_template.dev_ptr(),
            4,
            &self.stream,
        )?;
        if let Some(tp_s) = self.scratch.tp.as_ref() {
            tp_s.reset_batch_slot(&self.stream, slot, self.weights.config().indexer_head_dim)?;
        }
        Ok(())
    }

    fn ensure_scratch_capacity(&mut self, needed: usize) -> Result<()> {
        if self.scratch.max_tok < needed {
            let max_moe_tok =
                (MOE_PREFILL_MAX_PAIRS / self.weights.config().n_experts_used.max(1)).max(1);
            let target = needed.min(max_moe_tok);
            if target < needed {
                return Err(EngineError::InvalidArgument(format!(
                    "batch scratch size {needed} exceeds MOE_PREFILL_MAX_PAIRS limit ({max_moe_tok})"
                )));
            }
            self.stream.synchronize()?;
            let mut prev_tp = self.scratch.tp.take();
            if let (Some(peer), Some(ref mut tp_s)) = (self.weights.tp_peer(), prev_tp.as_mut()) {
                tp_s.ensure_capacity(&self.device, peer, self.weights.config(), target)?;
            }
            self.scratch = BatchQwen4Scratch::alloc(
                &self.device,
                self.weights.config(),
                target,
                self.max_batch,
                if prev_tp.is_some() {
                    None
                } else {
                    self.weights.tp_peer()
                },
            )?;
            if prev_tp.is_some() {
                self.scratch.tp = prev_tp;
            }
            self.ensure_dflash_taps_capacity(target)?;
            self.batch_graphs.clear();
        }
        Ok(())
    }

    pub fn clear_prefix_cache(&mut self) {
        self.prefix_cache.clear(&mut self.qsa_pool);
    }

    pub fn prefix_cache_stats(&self) -> (u64, u64, u64) {
        (
            self.prefix_cache.hits,
            self.prefix_cache.misses,
            self.prefix_cache.saved_prefill_tokens,
        )
    }

    pub fn prefix_cache_telemetry(&self) -> Qwen4PrefixCacheTelemetry {
        self.prefix_cache.telemetry()
    }

    pub fn stream(&self) -> &CudaStream {
        &self.stream
    }

    /// Enables capturing per-layer attention-input hidden states (`[n_tok, hidden_size]`)
    /// at `capture_layers` for Batch DFlash2 (`C = 2..=4`) context injection.
    pub fn enable_dflash_taps(&mut self, capture_layers: &[usize]) -> Result<()> {
        if self.dflash_tap_layers.as_slice() == capture_layers && self.dflash_taps.is_some() {
            return Ok(());
        }
        self.stream.synchronize()?;
        self.dflash_tap_layers = capture_layers.to_vec();
        self.dflash_taps = None;
        self.dflash_taps_cap_tok = 0;
        self.ensure_dflash_taps_capacity(self.scratch.max_tok)?;
        self.batch_graphs.clear();
        Ok(())
    }

    fn ensure_dflash_taps_capacity(&mut self, n_tok: usize) -> Result<()> {
        if self.dflash_tap_layers.is_empty() {
            return Ok(());
        }
        if self.dflash_taps.is_some() && self.dflash_taps_cap_tok >= n_tok {
            return Ok(());
        }
        let cap = n_tok.max(self.scratch.max_tok).max(64);
        let bytes = cap * self.weights.config().hidden_size * 4;
        let mut bufs = Vec::with_capacity(self.dflash_tap_layers.len());
        for i in 0..self.dflash_tap_layers.len() {
            bufs.push(
                self.device
                    .alloc_uninit(bytes.max(64), Some(&format!("q4b_dflash_tap_{i}")))?,
            );
        }
        self.dflash_taps = Some(bufs);
        self.dflash_taps_cap_tok = cap;
        Ok(())
    }

    pub fn dflash_tap_ptrs(&self) -> Result<Vec<u64>> {
        let Some(ref bufs) = self.dflash_taps else {
            return Err(EngineError::InvalidArgument(
                "BatchQwen4Engine DFlash2 taps not enabled".into(),
            ));
        };
        Ok(bufs.iter().map(|b| b.dev_ptr()).collect())
    }

    pub fn should_use_adaptive_batch_mtp(&mut self, active: &[(usize, u32)]) -> bool {
        if !self.has_batch_mtp() {
            return false;
        }
        let n_active = active.len();
        if !(2..=QWEN4_BATCH_MTP_MAX_SLOTS).contains(&n_active) {
            return false;
        }
        match self.adaptive_mtp.mode {
            BatchMtpMode::Off => false,
            BatchMtpMode::ForceOn => self.can_batch_mtp(active),
            BatchMtpMode::Auto => {
                if self.adaptive_mtp.per_c[n_active].cooldown > 0 {
                    self.adaptive_mtp.per_c[n_active].cooldown -= 1;
                    self.adaptive_mtp.bypasses += 1;
                    return false;
                }
                if !self.can_batch_mtp(active) {
                    if self.adaptive_mtp.per_c[n_active].bypassed {
                        self.adaptive_mtp.bypasses += 1;
                    }
                    return false;
                }
                if self.adaptive_mtp.per_c[n_active].plain_samples < 1 {
                    return false;
                }
                self.adaptive_mtp.per_c[n_active].bypassed = false;
                true
            }
        }
    }

    pub fn record_plain_batch_step(&mut self, n_active: usize, wall_ms: f64) {
        self.adaptive_mtp
            .record_plain(n_active, wall_ms, self.last_plain_was_capture);
    }

    pub fn record_mtp_batch_step(
        &mut self,
        n_active: usize,
        emitted: usize,
        drafted: usize,
        accepted: usize,
        wall_ms: f64,
    ) {
        self.adaptive_mtp
            .record_mtp(n_active, emitted, drafted, accepted, wall_ms);
    }

    pub fn batch_mtp_telemetry(&self) -> (u64, u64, u64, u64) {
        self.adaptive_mtp.telemetry()
    }

    /// Attempts to restore the longest cached exact prefix of `prompt` into empty `slot`.
    /// Returns the number of restored prefix tokens (`0` on miss).
    pub fn match_prefix_cache(&mut self, slot: usize, prompt: &[u32]) -> Result<usize> {
        self.match_prefix_cache_keyed(slot, prompt, prompt.len())
    }

    /// Like `match_prefix_cache`, but caps the matched prefix at `max_prefix_len`.
    pub fn match_prefix_cache_up_to(
        &mut self,
        slot: usize,
        prompt: &[u32],
        max_prefix_len: usize,
    ) -> Result<usize> {
        self.match_prefix_cache_keyed(slot, prompt, max_prefix_len)
    }

    /// Content-hash-aware multimodal & pure-text Radix Prefix Cache match/restore.
    /// `cache_key` matches against `Qwen4PrefixSnapshot::tokens` (with virtual MSB=1 keys for
    /// image/video spans) while restoring `snap.real_tokens` into PLE history and `snap.mrope_delta`
    /// into `slot_mrope_deltas[slot]`.
    pub fn match_prefix_cache_keyed(
        &mut self,
        slot: usize,
        cache_key: &[u32],
        max_prefix_len: usize,
    ) -> Result<usize> {
        if !self.prefix_cache.is_enabled() {
            return Ok(0);
        }
        let Some((idx, hit_tier)) = self.prefix_cache.find_longest_match_tiered(
            &mut self.qsa_pool,
            &self.stream,
            cache_key,
            max_prefix_len,
        ) else {
            self.prefix_cache.misses += 1;
            return Ok(0);
        };
        let matched = self.prefix_cache.get(idx).unwrap().tokens.len();
        self.ensure_ple_hist_capacity(matched + 64)?;
        let snap = self.prefix_cache.get(idx).unwrap();

        // 1. Bind CoW-shared QSA pages (0 bytes copied!).
        self.qsa_pool.bind_shared_pages(slot, &snap.qsa_pages);

        // 2. Restore compact 16-tok k_raw rings (80 KiB total across 10 layers!).
        let ring_bytes = Q4A_KRAW_RING_CAP * self.weights.config().indexer_head_dim * 4;
        let mut r_idx = 0usize;
        for layer in self.qsa_pool.layers.iter().flatten() {
            if let Some(ring) = &layer.k_raw_ring {
                if let Some(bytes) = snap.k_raw_rings.get(r_idx) {
                    ring.upload_range_async(&self.stream, slot * ring_bytes, bytes)?;
                }
                r_idx += 1;
            }
        }

        // 3. Restore GDN conv + ssm states (30 layers).
        let mut g_idx = 0usize;
        for gdn in self.gdn_states.iter().flatten() {
            if let Some(cb) = snap.gdn_convs.get(g_idx) {
                gdn.conv_state
                    .upload_range_async(&self.stream, slot * gdn.conv_slot_bytes(), cb)?;
            }
            if let Some(sb) = snap.gdn_ssms.get(g_idx) {
                gdn.ssm_state
                    .upload_range_async(&self.stream, slot * gdn.ssm_slot_bytes(), sb)?;
            }
            g_idx += 1;
        }

        // 4. Restore PLE conv states.
        let ple_bytes = self.ple_slot_elems * 4;
        let mut p_idx = 0usize;
        for ple in self.ple_states.iter().flatten() {
            if let Some(pb) = snap.ple_convs.get(p_idx) {
                ple.upload_range_async(&self.stream, slot * ple_bytes, pb)?;
            }
            p_idx += 1;
        }

        // 5. Restore real slot token history, device PLE history, and 3D M-RoPE delta.
        let real_toks = if snap.real_tokens.len() == matched {
            &snap.real_tokens
        } else {
            &snap.tokens
        };
        let restored_delta = snap.mrope_delta;
        self.slot_history[slot].clear();
        self.slot_history[slot].extend_from_slice(real_toks);
        self.slot_lens[slot] = matched;
        if let Some(hist) = self.ple_hist.as_ref() {
            let bytes = unsafe {
                std::slice::from_raw_parts(real_toks.as_ptr() as *const u8, matched * 4)
            };
            hist.upload_range_async(&self.stream, slot * self.ple_hist_slot_elems * 4, bytes)?;
        }
        self.slot_mrope_deltas_host[slot] = restored_delta;
        self.slot_mrope_deltas
            .upload_range_async(&self.stream, slot * 4, &restored_delta.to_le_bytes())?;
        self.qsa_pool.sync_page_table_async(&self.stream)?;
        self.stream.synchronize()?;

        self.prefix_cache.hits += 1;
        match hit_tier {
            Qwen4PrefixHitTier::Vram => self.prefix_cache.vram_hits += 1,
            Qwen4PrefixHitTier::HostDram => self.prefix_cache.host_hits += 1,
            Qwen4PrefixHitTier::Nvme => self.prefix_cache.nvme_hits += 1,
        }
        self.prefix_cache.saved_prefill_tokens += matched as u64;
        Ok(matched)
    }

    /// Snapshots `slot`'s current state (`self.slot_lens[slot] == prefix_tokens.len()`) into the
    /// LRU prefix cache so subsequent requests sharing `prefix_tokens` skip re-prefill.
    pub fn save_prefix_cache(&mut self, slot: usize, prefix_tokens: &[u32]) -> Result<()> {
        self.save_prefix_cache_keyed(slot, prefix_tokens, prefix_tokens)
    }

    /// Snapshots `slot`'s current state (pure-text OR multimodal) keyed by `cache_key` while
    /// storing `self.slot_history[slot]` (`real_tokens`) and `self.slot_mrope_deltas_host[slot]`.
    pub fn save_prefix_cache_keyed(
        &mut self,
        slot: usize,
        cache_key: &[u32],
        real_tokens: &[u32],
    ) -> Result<()> {
        if !self.prefix_cache.is_enabled()
            || cache_key.len() < 16
            || self.slot_lens[slot] != cache_key.len()
            || self.prefix_cache.has_exact(cache_key)
        {
            return Ok(());
        }
        let ring_bytes = Q4A_KRAW_RING_CAP * self.weights.config().indexer_head_dim * 4;
        let mut k_raw_rings = Vec::new();
        for layer in self.qsa_pool.layers.iter().flatten() {
            if let Some(ring) = &layer.k_raw_ring {
                let mut buf = vec![0u8; ring_bytes];
                ring.download_range_sync(&self.stream, slot * ring_bytes, &mut buf)?;
                k_raw_rings.push(buf);
            }
        }
        let mut gdn_convs = Vec::new();
        let mut gdn_ssms = Vec::new();
        for gdn in self.gdn_states.iter().flatten() {
            let mut cb = vec![0u8; gdn.conv_slot_bytes()];
            gdn.conv_state
                .download_range_sync(&self.stream, slot * gdn.conv_slot_bytes(), &mut cb)?;
            let mut sb = vec![0u8; gdn.ssm_slot_bytes()];
            gdn.ssm_state
                .download_range_sync(&self.stream, slot * gdn.ssm_slot_bytes(), &mut sb)?;
            gdn_convs.push(cb);
            gdn_ssms.push(sb);
        }
        let ple_bytes = self.ple_slot_elems * 4;
        let mut ple_convs = Vec::new();
        for ple in self.ple_states.iter().flatten() {
            let mut pb = vec![0u8; ple_bytes];
            ple.download_range_sync(&self.stream, slot * ple_bytes, &mut pb)?;
            ple_convs.push(pb);
        }

        let stored_real = if self.slot_history[slot].len() == cache_key.len() {
            self.slot_history[slot].clone()
        } else {
            real_tokens.to_vec()
        };
        let snap = Qwen4PrefixSnapshot {
            tokens: cache_key.to_vec(),
            real_tokens: stored_real,
            mrope_delta: self.slot_mrope_deltas_host[slot],
            qsa_pages: self.qsa_pool.slot_page_ids(slot).to_vec(),
            k_raw_rings,
            gdn_convs,
            gdn_ssms,
            ple_convs,
        };
        self.prefix_cache
            .insert_tiered(&mut self.qsa_pool, Some(&self.stream), snap);
        Ok(())
    }

    fn save_cascade_backup(&mut self, slot: usize) -> Result<()> {
        let ring_bytes = Q4A_KRAW_RING_CAP * self.weights.config().indexer_head_dim * 4;
        let ple_bytes = self.ple_slot_elems * 4;
        let saved_len = self.slot_lens[slot];
        let saved_history_len = self.slot_history[slot].len();
        let saved_mrope_delta = self.slot_mrope_deltas_host[slot];

        let entry = self.cascade_backups.entry(slot);
        let backup = match entry {
            std::collections::hash_map::Entry::Occupied(o) => o.into_mut(),
            std::collections::hash_map::Entry::Vacant(v) => {
                let mut gdn_convs = Vec::new();
                let mut gdn_ssms = Vec::new();
                for gdn in self.gdn_states.iter().flatten() {
                    gdn_convs.push(
                        self.device
                            .alloc_uninit(gdn.conv_slot_bytes().max(16), Some("q4b_cas_gc"))?,
                    );
                    gdn_ssms.push(
                        self.device
                            .alloc_uninit(gdn.ssm_slot_bytes().max(16), Some("q4b_cas_gs"))?,
                    );
                }
                let mut ple_convs = Vec::new();
                for _ in self.ple_states.iter().flatten() {
                    ple_convs.push(
                        self.device
                            .alloc_uninit(ple_bytes.max(16), Some("q4b_cas_ple"))?,
                    );
                }
                let mut k_raw_rings = Vec::new();
                for layer in self.qsa_pool.layers.iter().flatten() {
                    if layer.k_raw_ring.is_some() {
                        k_raw_rings.push(
                            self.device
                                .alloc_uninit(ring_bytes.max(16), Some("q4b_cas_kr"))?,
                        );
                    }
                }
                v.insert(CascadeSlotBackup {
                    saved_len,
                    saved_history_len,
                    saved_mrope_delta,
                    gdn_convs,
                    gdn_ssms,
                    ple_convs,
                    k_raw_rings,
                })
            }
        };
        backup.saved_len = saved_len;
        backup.saved_history_len = saved_history_len;
        backup.saved_mrope_delta = saved_mrope_delta;

        for (i, gdn) in self.gdn_states.iter().flatten().enumerate() {
            backup.gdn_convs[i].copy_d2d_async(
                0,
                gdn.conv_state.dev_ptr() + (slot * gdn.conv_slot_bytes()) as u64,
                gdn.conv_slot_bytes(),
                &self.stream,
            )?;
            backup.gdn_ssms[i].copy_d2d_async(
                0,
                gdn.ssm_state.dev_ptr() + (slot * gdn.ssm_slot_bytes()) as u64,
                gdn.ssm_slot_bytes(),
                &self.stream,
            )?;
        }
        for (i, ple) in self.ple_states.iter().flatten().enumerate() {
            backup.ple_convs[i].copy_d2d_async(
                0,
                ple.dev_ptr() + (slot * ple_bytes) as u64,
                ple_bytes,
                &self.stream,
            )?;
        }
        let mut r_idx = 0usize;
        for layer in self.qsa_pool.layers.iter().flatten() {
            if let Some(ring) = &layer.k_raw_ring {
                backup.k_raw_rings[r_idx].copy_d2d_async(
                    0,
                    ring.dev_ptr() + (slot * ring_bytes) as u64,
                    ring_bytes,
                    &self.stream,
                )?;
                r_idx += 1;
            }
        }
        Ok(())
    }

    /// Restores the `<0.05 ms` on-GPU D2D cascade backup saved right before `<think></think>`,
    /// allowing `slot` to immediately begin System-2 reasoning decode with zero re-prefill.
    pub fn restore_cascade_backup(&mut self, slot: usize) -> Result<()> {
        let Some(backup) = self.cascade_backups.remove(&slot) else {
            return Err(EngineError::InvalidArgument(format!(
                "no cascade backup present for slot {slot}"
            )));
        };
        let ring_bytes = Q4A_KRAW_RING_CAP * self.weights.config().indexer_head_dim * 4;
        let ple_bytes = self.ple_slot_elems * 4;

        for (i, gdn) in self.gdn_states.iter().flatten().enumerate() {
            gdn.conv_state.copy_d2d_async(
                slot * gdn.conv_slot_bytes(),
                backup.gdn_convs[i].dev_ptr(),
                gdn.conv_slot_bytes(),
                &self.stream,
            )?;
            gdn.ssm_state.copy_d2d_async(
                slot * gdn.ssm_slot_bytes(),
                backup.gdn_ssms[i].dev_ptr(),
                gdn.ssm_slot_bytes(),
                &self.stream,
            )?;
        }
        for (i, ple) in self.ple_states.iter().flatten().enumerate() {
            ple.copy_d2d_async(
                slot * ple_bytes,
                backup.ple_convs[i].dev_ptr(),
                ple_bytes,
                &self.stream,
            )?;
        }
        let mut r_idx = 0usize;
        for layer in self.qsa_pool.layers.iter().flatten() {
            if let Some(ring) = &layer.k_raw_ring {
                ring.copy_d2d_async(
                    slot * ring_bytes,
                    backup.k_raw_rings[r_idx].dev_ptr(),
                    ring_bytes,
                    &self.stream,
                )?;
                r_idx += 1;
            }
        }
        self.qsa_pool.trim_slot_to_len(slot, backup.saved_len);
        self.qsa_pool.sync_page_table_async(&self.stream)?;
        self.slot_lens[slot] = backup.saved_len;
        self.slot_history[slot].truncate(backup.saved_history_len);
        self.slot_mrope_deltas_host[slot] = backup.saved_mrope_delta;
        self.slot_mrope_deltas.upload_range_async(
            &self.stream,
            slot * 4,
            &backup.saved_mrope_delta.to_le_bytes(),
        )?;
        Ok(())
    }

    pub fn clear_cascade_backup(&mut self, slot: usize) {
        self.cascade_backups.remove(&slot);
    }

    fn ensure_ple_hist_capacity(&mut self, needed: usize) -> Result<()> {
        if let Some(old_hist) = self.ple_hist.as_ref() {
            if self.ple_hist_slot_elems < needed {
                let next_cap = needed.max(self.ple_hist_slot_elems * 2);
                let next_hist = self.device.alloc_zeroed(
                    (self.max_batch * next_cap * 4).max(16),
                    Some("q4b_ple_hist"),
                )?;
                for (s, &slen) in self.slot_lens.iter().enumerate().take(self.max_batch) {
                    let copy_len = slen.min(self.ple_hist_slot_elems);
                    if copy_len > 0 {
                        next_hist.copy_d2d_async(
                            s * next_cap * 4,
                            old_hist.dev_ptr() + (s * self.ple_hist_slot_elems * 4) as u64,
                            copy_len * 4,
                            &self.stream,
                        )?;
                    }
                }
                self.stream.synchronize()?;
                self.ple_hist = Some(next_hist);
                self.ple_hist_slot_elems = next_cap;
                self.batch_graphs.clear();
            }
        }
        Ok(())
    }

    #[inline]
    fn kpool(&self) -> usize {
        self.weights
            .config()
            .layers
            .iter()
            .find(|l| !l.is_recurrent)
            .map(|l| l.compress_ratio)
            .unwrap_or(0)
    }

    #[inline]
    fn batch_bucket_for_pos(&self, max_pos: usize) -> usize {
        let kpool = self.kpool();
        let cfg = self.weights.config();
        if kpool > 0 && (max_pos + 1) / kpool > cfg.indexer_top_k / kpool {
            3
        } else if max_pos <= 256 {
            0
        } else if max_pos <= 1024 {
            1
        } else {
            2
        }
    }

    #[inline]
    fn attn_splits_for_toks(n_tok: usize, bucket: usize) -> u32 {
        if bucket == 0 || n_tok > 64 {
            return 1;
        }
        let cap = ((MAX_VERIFY_TOKENS * MAX_ATTN_SPLITS) / n_tok.max(1)).clamp(1, MAX_ATTN_SPLITS) as u32;
        let target = if n_tok <= 1 {
            QWEN4_DENSE_ATTN_SPLITS
        } else if n_tok <= 16 {
            if bucket >= 2 { 8 } else { 4 }
        } else if n_tok <= 32 {
            if bucket >= 2 { 4 } else { 2 }
        } else {
            if bucket >= 2 { 2 } else { 1 }
        };
        target.min(cap).max(1)
    }

    // -----------------------------------------------------------------------
    // Shared layer encoders
    // -----------------------------------------------------------------------

    fn encode_embed(
        weights: &Qwen4Weights,
        kernels: &CudaKernels,
        stream: &CudaStream,
        tok_ids: u64,
        n_tok: u32,
        out_embd: u64,
    ) -> Result<()> {
        let cfg = weights.config();
        let vocab = cfg.vocab_size as u32;
        let d = cfg.hidden_size as u32;
        match &weights.token_embd {
            Qwen4MatrixWeight::Q8_0(p) => kernels.embed_lookup_q8_0(
                stream,
                p.qs.dev_ptr(),
                p.scales.dev_ptr(),
                vocab,
                d,
                tok_ids,
                n_tok,
                0,
                0,
                false,
                out_embd,
            )?,
            Qwen4MatrixWeight::Q6_K(p) => kernels.embed_q6k(
                stream,
                p.as_view(),
                tok_ids,
                n_tok,
                0,
                0,
                false,
                1.0,
                out_embd,
            )?,
            _ => {
                let (qt, view) = weights.token_embd_raw.as_ref().ok_or_else(|| {
                    EngineError::Unsupported("missing raw token_embd fallback".into())
                })?;
                kernels.embed_raw(
                    stream,
                    *qt,
                    view.dev_ptr(),
                    vocab,
                    d,
                    tok_ids,
                    n_tok,
                    0,
                    false,
                    1.0,
                    out_embd,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_hc_pre_mix(
        hc_w: &Qwen4HcWeights,
        cfg: &Qwen4Config,
        kernels: &CudaKernels,
        stream: &CudaStream,
        scratch: &BatchQwen4Scratch,
        res_hc_ptr: u64,
        res_hc_out_ptr: u64,
        in_inject_ptr: u64,
        out_inject_ptr: u64,
        n_tok: u32,
        want_inject: bool,
        fuse_post: bool,
    ) -> Result<bool> {
        let hc = cfg.hc_count as u32;
        let d = cfg.hidden_size as u32;
        let hc_lr = cfg.hc_low_rank as u32;
        let eps = cfg.rms_norm_eps;

        let try_fused_hcup = |lo_stride: u32, inj_ptr: u64| -> Result<bool> {
            if !qwen4_fuse_hcup_enabled() {
                return Ok(false);
            }
            let Qwen4MatrixWeight::Q8_0(up) = &hc_w.up else {
                return Ok(false);
            };
            if up.n_rows != (hc * d) as usize || up.n_cols != hc_lr as usize {
                return Ok(false);
            }
            if n_tok == 1 {
                Ok(kernels.qwen4_hc_up_collapse_q8_0(
                    stream,
                    up.qs.dev_ptr(),
                    up.scales.dev_ptr(),
                    hc,
                    d,
                    hc_lr,
                    scratch.hc_lo_inject.dev_ptr(),
                    inj_ptr,
                    scratch.hc_xn.dev_ptr(),
                    scratch.cur.dev_ptr(),
                )?)
            } else if n_tok <= 16 {
                Ok(kernels.qwen4_hc_up_collapse_q8_0_ntok(
                    stream,
                    up.qs.dev_ptr(),
                    up.scales.dev_ptr(),
                    hc,
                    d,
                    hc_lr,
                    lo_stride,
                    scratch.hc_lo_inject.dev_ptr(),
                    n_tok,
                    inj_ptr,
                    scratch.hc_xn.dev_ptr(),
                    scratch.cur.dev_ptr(),
                )?)
            } else {
                Ok(false)
            }
        };

        let pn_mode = qwen4_hc_postnorm_down_mode();
        let can_flip = !fuse_post || (res_hc_out_ptr != 0 && res_hc_out_ptr != res_hc_ptr);
        if pn_mode > 0 && can_flip && (1..=4).contains(&n_tok) && hc == 4 && d == 2048 {
            let down_match = match &hc_w.down_proj {
                Qwen4HcDownProj::Merged(Qwen4MatrixWeight::Q8_0(w)) if w.n_cols == 8192 => {
                    Some((w, hc_lr + hc, if want_inject { out_inject_ptr } else { 0 }))
                }
                Qwen4HcDownProj::Split {
                    down: Qwen4MatrixWeight::Q8_0(w),
                    inject,
                } if (!want_inject || inject.is_none()) && w.n_cols == 8192 => {
                    Some((w, hc_lr, 0))
                }
                _ => None,
            };
            if let Some((down_w, lo_stride, inj_ptr)) = down_match {
                if kernels.qwen4_hc_postnorm_down_q8_0(
                    stream,
                    res_hc_ptr,
                    res_hc_out_ptr,
                    scratch.block_out.dev_ptr(),
                    in_inject_ptr,
                    hc_w.norm.dev_ptr(),
                    down_w.qs.dev_ptr(),
                    down_w.scales.dev_ptr(),
                    down_w.n_rows as u32,
                    n_tok,
                    hc,
                    d,
                    eps,
                    u32::from(fuse_post),
                    scratch.hc_xn.dev_ptr(),
                    scratch.hc_lo_inject.dev_ptr(),
                    pn_mode,
                )? {
                    if try_fused_hcup(lo_stride, inj_ptr)? {
                        return Ok(fuse_post);
                    }
                    kernels.qwen4_hc_silu_scale_split(
                        stream,
                        scratch.hc_lo_inject.dev_ptr(),
                        n_tok,
                        hc,
                        hc_lr,
                        scratch.hc_lo.dev_ptr(),
                        inj_ptr,
                    )?;
                    hc_w.up.encode_gemm(
                        kernels,
                        stream,
                        scratch.hc_lo.dev_ptr(),
                        n_tok,
                        scratch.hc_gate.dev_ptr(),
                    )?;
                    kernels.qwen4_hc_gate_collapse(
                        stream,
                        scratch.hc_xn.dev_ptr(),
                        scratch.hc_gate.dev_ptr(),
                        n_tok,
                        hc,
                        d,
                        scratch.cur.dev_ptr(),
                    )?;
                    return Ok(fuse_post);
                }
            }
        }

        if fuse_post {
            kernels.qwen4_hc_post_combine_rmsnorm(
                stream,
                res_hc_ptr,
                scratch.block_out.dev_ptr(),
                in_inject_ptr,
                hc_w.norm.dev_ptr(),
                n_tok,
                hc,
                d,
                eps,
                scratch.hc_xn.dev_ptr(),
            )?;
        } else {
            kernels.qwen4_grouped_rmsnorm(
                stream,
                res_hc_ptr,
                hc_w.norm.dev_ptr(),
                n_tok,
                hc,
                d,
                eps,
                scratch.hc_xn.dev_ptr(),
            )?;
        }

        match &hc_w.down_proj {
            Qwen4HcDownProj::Merged(w) => {
                w.encode_gemm(
                    kernels,
                    stream,
                    scratch.hc_xn.dev_ptr(),
                    n_tok,
                    scratch.hc_lo_inject.dev_ptr(),
                )?;
                let inj_ptr = if want_inject { out_inject_ptr } else { 0 };
                if try_fused_hcup(hc_lr + hc, inj_ptr)? {
                    return Ok(false);
                }
                kernels.qwen4_hc_silu_scale_split(
                    stream,
                    scratch.hc_lo_inject.dev_ptr(),
                    n_tok,
                    hc,
                    hc_lr,
                    scratch.hc_lo.dev_ptr(),
                    inj_ptr,
                )?;
            }
            Qwen4HcDownProj::Split { down, inject } => {
                down.encode_gemm(
                    kernels,
                    stream,
                    scratch.hc_xn.dev_ptr(),
                    n_tok,
                    scratch.hc_lo_inject.dev_ptr(),
                )?;
                if (!want_inject || inject.is_none()) && try_fused_hcup(hc_lr, 0)? {
                    return Ok(false);
                }
                kernels.qwen4_hc_silu_scale_split(
                    stream,
                    scratch.hc_lo_inject.dev_ptr(),
                    n_tok,
                    hc,
                    hc_lr,
                    scratch.hc_lo.dev_ptr(),
                    0,
                )?;
                if want_inject {
                    if let Some(inj_w) = inject {
                        inj_w.encode_gemm(
                            kernels,
                            stream,
                            scratch.hc_xn.dev_ptr(),
                            n_tok,
                            scratch.hc_lo_inject.dev_ptr(),
                        )?;
                        kernels.qwen4_hc_silu_scale_split(
                            stream,
                            scratch.hc_lo_inject.dev_ptr(),
                            n_tok,
                            hc,
                            0,
                            0,
                            out_inject_ptr,
                        )?;
                    }
                }
            }
        }

        hc_w.up.encode_gemm(
            kernels,
            stream,
            scratch.hc_lo.dev_ptr(),
            n_tok,
            scratch.hc_gate.dev_ptr(),
        )?;
        kernels.qwen4_hc_gate_collapse(
            stream,
            scratch.hc_xn.dev_ptr(),
            scratch.hc_gate.dev_ptr(),
            n_tok,
            hc,
            d,
            scratch.cur.dev_ptr(),
        )?;
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_moe(
        moe_w: &Qwen4MoeWeights,
        cfg: &Qwen4Config,
        kernels: &CudaKernels,
        stream: &CudaStream,
        scratch: &BatchQwen4Scratch,
        tp_peer: Option<&Qwen4TpPeer>,
        n_tok: u32,
    ) -> Result<()> {
        let d = cfg.hidden_size as u32;
        let n_exp = cfg.n_experts as u32;
        let top_k = cfg.n_experts_used as u32;
        let moe_ff = cfg.expert_ff as u32;
        let sh_ff = cfg.shared_expert_ff as u32;

        let mut peer_dispatched = false;
        let mut peer_bf16 = false;
        if let (Some(peer), Some(tp_s), Some(pl)) =
            (tp_peer, scratch.tp.as_ref(), moe_w.tp_peer_layer.as_ref())
        {
            if pl.router.is_some() {
                peer_dispatched = tp_s.dispatch_ffn_peer_start(
                    peer,
                    pl,
                    cfg,
                    kernels,
                    stream,
                    scratch.cur.dev_ptr(),
                    n_tok,
                )?;
                peer_bf16 = peer_dispatched;
            }
        }

        let mut routed = false;
        if qwen4_fuse_router_enabled() {
            if let Qwen4MatrixWeight::F32 {
                view,
                n_rows,
                n_cols,
                ..
            } = &moe_w.router
            {
                if *n_rows == n_exp as usize && *n_cols == d as usize {
                    if n_tok == 1 {
                        routed = kernels.qwen4_router_gemv_topk_f32(
                            stream,
                            view.dev_ptr(),
                            n_exp,
                            d,
                            scratch.cur.dev_ptr(),
                            scratch.router_logits.dev_ptr(),
                            top_k,
                            scratch.topk_experts.dev_ptr(),
                            scratch.topk_weights.dev_ptr(),
                            scratch.router_done.dev_ptr(),
                        )?;
                    } else if (2..=16).contains(&n_tok) {
                        routed = kernels.qwen4_router_gemv_topk_f32_ntok(
                            stream,
                            view.dev_ptr(),
                            n_exp,
                            d,
                            scratch.cur.dev_ptr(),
                            n_tok,
                            scratch.router_logits.dev_ptr(),
                            top_k,
                            scratch.topk_experts.dev_ptr(),
                            scratch.topk_weights.dev_ptr(),
                            scratch.router_done.dev_ptr(),
                        )?;
                    }
                }
            }
        }
        if !routed {
            moe_w.router.encode_gemm(
                kernels,
                stream,
                scratch.cur.dev_ptr(),
                n_tok,
                scratch.router_logits.dev_ptr(),
            )?;
            kernels.qwen4_router_softmax_topk(
                stream,
                scratch.router_logits.dev_ptr(),
                n_tok,
                n_exp,
                top_k,
                scratch.topk_experts.dev_ptr(),
                scratch.topk_weights.dev_ptr(),
            )?;
        }

        let (g_qt, g_p0, g_p1) = moe_w.shexp_gate.as_shexp_ptrs().ok_or_else(|| {
            EngineError::Unsupported(format!(
                "Qwen4 shexp gate requires Q8_0/Q4_0, got {:?}",
                moe_w.shexp_gate.qtype()
            ))
        })?;
        let (_, u_p0, u_p1) = moe_w.shexp_up.as_shexp_ptrs().ok_or_else(|| {
            EngineError::Unsupported(format!(
                "Qwen4 shexp up requires Q8_0/Q4_0, got {:?}",
                moe_w.shexp_up.qtype()
            ))
        })?;
        let (_, d_p0, d_p1) = moe_w.shexp_down.as_shexp_ptrs().ok_or_else(|| {
            EngineError::Unsupported(format!(
                "Qwen4 shexp down requires Q8_0/Q4_0, got {:?}",
                moe_w.shexp_down.qtype()
            ))
        })?;

        if !peer_dispatched {
            if let (Some(peer), Some(tp_s), Some(pl)) =
                (tp_peer, scratch.tp.as_ref(), moe_w.tp_peer_layer.as_ref())
            {
                tp_s.dispatch_peer_start(
                    peer,
                    pl,
                    cfg,
                    kernels,
                    stream,
                    scratch.cur.dev_ptr(),
                    scratch.topk_experts.dev_ptr(),
                    scratch.topk_weights.dev_ptr(),
                    n_tok,
                )?;
                peer_dispatched = true;
            }
        }
        let local_n_exp = moe_w.local_n_experts as u32;

        let tc_moe_from_4 = !batch_exact_for_dim(cfg.hidden_size)
            && env_flag("LOOPY_QWEN4_BATCH_TC_MOE", true)
            && n_tok >= 4;
        let can_fuse_shexp = sh_ff == moe_ff && !tc_moe_from_4;

        let mut fused = if can_fuse_shexp && (5..=16).contains(&n_tok) {
            kernels.qwen4_moe_shexp_fused_batched(
                stream,
                scratch.topk_experts.dev_ptr(),
                scratch.topk_weights.dev_ptr(),
                n_tok,
                top_k,
                local_n_exp,
                d,
                moe_ff,
                scratch.cur.dev_ptr(),
                moe_w.gate_exps.as_moe_view()?,
                moe_w.up_exps.as_moe_view()?,
                moe_w.down_exps.as_moe_view()?,
                moe_w.shexp_gate_inp.dev_ptr(),
                g_qt,
                (g_p0, g_p1),
                (u_p0, u_p1),
                (d_p0, d_p1),
                sh_ff,
                scratch.moe_slot_inter.dev_ptr(),
                scratch.moe_slot_out.dev_ptr(),
                scratch.block_out.dev_ptr(),
                scratch.moe_plan.dev_ptr(),
            )?
        } else {
            false
        };
        if !fused && can_fuse_shexp && n_tok <= 16 {
            fused = kernels.qwen4_moe_shexp_fused(
                stream,
                scratch.topk_experts.dev_ptr(),
                scratch.topk_weights.dev_ptr(),
                n_tok,
                top_k,
                local_n_exp,
                d,
                moe_ff,
                scratch.cur.dev_ptr(),
                moe_w.gate_exps.as_moe_view()?,
                moe_w.up_exps.as_moe_view()?,
                moe_w.down_exps.as_moe_view()?,
                moe_w.shexp_gate_inp.dev_ptr(),
                g_qt,
                (g_p0, g_p1),
                (u_p0, u_p1),
                (d_p0, d_p1),
                sh_ff,
                scratch.moe_slot_inter.dev_ptr(),
                scratch.block_out.dev_ptr(),
            )?;
        }
        if !fused {
            // n_tok > 16 (C = 17..128 & prefill): graph-safe Tensor-Core qwen4_mmq + qwen4_mmq_x16!
            kernels.qwen4_moe_routed_forward(
                stream,
                scratch.topk_experts.dev_ptr(),
                scratch.topk_weights.dev_ptr(),
                n_tok,
                top_k,
                local_n_exp,
                d,
                moe_ff,
                scratch.cur.dev_ptr(),
                moe_w.gate_exps.as_moe_view()?,
                moe_w.up_exps.as_moe_view()?,
                moe_w.down_exps.as_moe_view()?,
                scratch.moe_plan.dev_ptr(),
                scratch.moe_slot_inter.dev_ptr(),
                scratch.moe_slot_out.dev_ptr(),
                scratch.block_out.dev_ptr(),
            )?;

            kernels.qwen4_shexp_swiglu_add(
                stream,
                scratch.cur.dev_ptr(),
                moe_w.shexp_gate_inp.dev_ptr(),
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
                scratch.shexp_inter.dev_ptr(),
                scratch.block_out.dev_ptr(),
            )?;
        }
        if peer_dispatched {
            scratch.tp.as_ref().unwrap().dispatch_ffn_peer_finish(
                stream,
                scratch.block_out.dev_ptr(),
                n_tok,
                peer_bf16,
            )?;
        }
        Ok(())
    }

    fn encode_lm_head_argmax(
        weights: &Qwen4Weights,
        kernels: &CudaKernels,
        stream: &CudaStream,
        scratch: &BatchQwen4Scratch,
        cur_ptr: u64,
        n_tok: u32,
    ) -> Result<()> {
        match weights.lm_head() {
            Qwen4MatrixWeight::Q6_K(p) => kernels.lm_head_q6k_argmax(
                stream,
                p.as_view(),
                cur_ptr,
                n_tok,
                scratch.argmax_partial_vals.dev_ptr(),
                scratch.argmax_partial_idxs.dev_ptr(),
                scratch.out_tokens.dev_ptr(),
                0,
                false,
            )?,
            Qwen4MatrixWeight::Q8_0(p) => {
                if let (true, Some(bp4)) = (
                    super::qwen4_weights::lmh_exact_prune_enabled()
                        && (1..=16).contains(&n_tok)
                        && p.n_cols == 2048,
                    weights.lm_head_bp4.as_ref(),
                ) {
                    let seed_ptr = if n_tok > 1 {
                        scratch.tok_ids.dev_ptr()
                    } else {
                        0
                    };
                    kernels.lm_head_q8_0_argmax_prune4(
                        stream,
                        p.qs.dev_ptr(),
                        p.scales.dev_ptr(),
                        bp4.w_hi.dev_ptr(),
                        bp4.r_norm.dev_ptr(),
                        p.n_rows as u32,
                        p.n_cols as u32,
                        cur_ptr,
                        n_tok,
                        seed_ptr,
                        scratch.lmh_x_norm.dev_ptr(),
                        scratch.lmh_lb_u32.dev_ptr(),
                        scratch.argmax_partial_vals.dev_ptr(),
                        scratch.argmax_partial_idxs.dev_ptr(),
                        scratch.out_tokens.dev_ptr(),
                        0,
                        false,
                        scratch.lmh_done.dev_ptr(),
                    )?;
                } else {
                    kernels.lm_head_q8_0_argmax_fused(
                        stream,
                        p.qs.dev_ptr(),
                        p.scales.dev_ptr(),
                        p.n_rows as u32,
                        p.n_cols as u32,
                        cur_ptr,
                        n_tok,
                        scratch.argmax_partial_vals.dev_ptr(),
                        scratch.argmax_partial_idxs.dev_ptr(),
                        scratch.out_tokens.dev_ptr(),
                        0,
                        false,
                        scratch.lmh_done.dev_ptr(),
                    )?;
                }
            }
            _ => {
                let (qt, view) = weights.output_weight_raw.as_ref().ok_or_else(|| {
                    EngineError::Unsupported("missing raw lm_head fallback".into())
                })?;
                let cfg = weights.config();
                kernels.lm_head_raw_argmax(
                    stream,
                    *qt,
                    view.dev_ptr(),
                    cfg.vocab_size as u32,
                    cfg.hidden_size as u32,
                    cur_ptr,
                    n_tok,
                    scratch.argmax_partial_vals.dev_ptr(),
                    scratch.argmax_partial_idxs.dev_ptr(),
                    scratch.out_tokens.dev_ptr(),
                    0,
                    false,
                )?;
            }
        }
        Ok(())
    }

    fn encode_lm_head_logits_slice(
        weights: &Qwen4Weights,
        kernels: &CudaKernels,
        stream: &CudaStream,
        cur_ptr: u64,
        n_tok: u32,
        logits_ptr: u64,
    ) -> Result<()> {
        let cfg = weights.config();
        match weights.lm_head() {
            Qwen4MatrixWeight::Q6_K(p) => kernels.lm_head_q6k_logits(
                stream,
                p.as_view(),
                cur_ptr,
                n_tok,
                0.0,
                logits_ptr,
            )?,
            Qwen4MatrixWeight::Q8_0(p) => kernels.lm_head_q8_0_logits(
                stream,
                p.qs.dev_ptr(),
                p.scales.dev_ptr(),
                p.n_rows as u32,
                p.n_cols as u32,
                cur_ptr,
                n_tok,
                logits_ptr,
            )?,
            _ => {
                let (qt, view) = weights.output_weight_raw.as_ref().ok_or_else(|| {
                    EngineError::Unsupported("missing raw lm_head fallback".into())
                })?;
                kernels.lm_head_raw_logits(
                    stream,
                    *qt,
                    view.dev_ptr(),
                    cfg.vocab_size as u32,
                    cfg.hidden_size as u32,
                    cur_ptr,
                    n_tok,
                    0.0,
                    logits_ptr,
                )?;
            }
        }
        Ok(())
    }

    /// Chunked L2-warm Tensor-Core LM Head + GPU L2 Sampling (`32`-token slabs, 0 PCIe logit copy!).
    #[allow(clippy::too_many_arguments)]
    fn encode_lm_head_l2_sampled(
        weights: &Qwen4Weights,
        kernels: &CudaKernels,
        stream: &CudaStream,
        cur_ptr: u64,
        n_tok: usize,
        l2_logits_ptr: u64,
        params_ptr: u64,
        masks_ptr: u64,
        mask_stride: u32,
        hist_ptr: u64,
        out_tokens_ptr: u64,
    ) -> Result<()> {
        let cfg = weights.config();
        let d_bytes = (cfg.hidden_size * 4) as u64;
        let sp_bytes = std::mem::size_of::<Q4aSampleParam>() as u64;
        let vocab = cfg.vocab_size as u32;

        let mut off = 0usize;
        while off < n_tok {
            let chunk = (n_tok - off).min(32);
            let sub_cur = cur_ptr + (off as u64) * d_bytes;
            let sub_params = if params_ptr != 0 {
                params_ptr + (off as u64) * sp_bytes
            } else {
                0
            };
            let sub_out = out_tokens_ptr + (off as u64) * 4;
            Self::encode_lm_head_logits_slice(
                weights,
                kernels,
                stream,
                sub_cur,
                chunk as u32,
                l2_logits_ptr,
            )?;
            q4a::sample_logits(
                stream,
                l2_logits_ptr,
                chunk as u32,
                vocab,
                sub_params,
                masks_ptr,
                mask_stride,
                hist_ptr,
                sub_out,
            )?;
            off += chunk;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_layers(
        &self,
        n_tok: u32,
        slot_single: Option<(usize, u32)>,
        attn_splits: u32,
        n_dense: u32,
        max_blocks: u32,
        block_scores_ptr: u64,
        top_blocks_ptr: u64,
    ) -> Result<()> {
        self.encode_layers_with_mode(
            n_tok,
            slot_single,
            None,
            attn_splits,
            n_dense,
            max_blocks,
            block_scores_ptr,
            top_blocks_ptr,
            &[],
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_layers_with_mode(
        &self,
        n_tok: u32,
        slot_single: Option<(usize, u32)>,
        ragged: Option<RaggedPrefillMeta>,
        attn_splits: u32,
        n_dense: u32,
        max_blocks: u32,
        block_scores_ptr: u64,
        top_blocks_ptr: u64,
        vision_spans: &[Qwen4ImageSpan],
    ) -> Result<()> {
        self.encode_layers_with_mode_packed_vis_chk(
            n_tok,
            slot_single,
            ragged,
            attn_splits,
            n_dense,
            max_blocks,
            block_scores_ptr,
            top_blocks_ptr,
            vision_spans,
            &[],
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_layers_with_mode_packed_vis(
        &self,
        n_tok: u32,
        slot_single: Option<(usize, u32)>,
        ragged: Option<RaggedPrefillMeta>,
        attn_splits: u32,
        n_dense: u32,
        max_blocks: u32,
        block_scores_ptr: u64,
        top_blocks_ptr: u64,
        vision_spans: &[Qwen4ImageSpan],
        packed_vis_patches: &[(usize, &[f32])],
    ) -> Result<()> {
        self.encode_layers_with_mode_packed_vis_chk(
            n_tok,
            slot_single,
            ragged,
            attn_splits,
            n_dense,
            max_blocks,
            block_scores_ptr,
            top_blocks_ptr,
            vision_spans,
            packed_vis_patches,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_layers_with_mode_packed_vis_chk(
        &self,
        n_tok: u32,
        slot_single: Option<(usize, u32)>,
        ragged: Option<RaggedPrefillMeta>,
        attn_splits: u32,
        n_dense: u32,
        max_blocks: u32,
        block_scores_ptr: u64,
        top_blocks_ptr: u64,
        vision_spans: &[Qwen4ImageSpan],
        packed_vis_patches: &[(usize, &[f32])],
        spec_chk_k: u32,
    ) -> Result<()> {
        let cfg = self.weights.config();
        let hc = cfg.hc_count as u32;
        let d = cfg.hidden_size as u32;
        let is_batched = slot_single.is_none();
        let is_batched_decode = is_batched && ragged.is_none();
        let batch_slots_ptr = if is_batched {
            self.scratch.batch_slots.dev_ptr()
        } else {
            0
        };
        let tp_n_ragged_segs = ragged.map(|r| r.n_segs);
        if let (Some(peer), Some(tp_s)) = (self.weights.tp_peer(), self.scratch.tp.as_ref()) {
            if peer.symmetric_tp2 {
                let ragged_meta = ragged.map(|r| {
                    (
                        r.seg_slots_ptr,
                        r.seg_offsets_ptr,
                        r.seg_start_pos_ptr,
                        r.n_segs,
                    )
                });
                let need_chk = if spec_chk_k > 0 {
                    (ragged.map_or(self.max_batch, |r| r.n_segs as usize)) * (spec_chk_k as usize)
                } else {
                    0
                };
                tp_s.sync_batch_step_meta(
                    &self.stream,
                    self.qsa_pool.page_table_ptr(),
                    if is_batched {
                        self.scratch.batch_pos.dev_ptr()
                    } else {
                        0
                    },
                    batch_slots_ptr,
                    n_tok,
                    ragged_meta,
                    need_chk,
                )?;
            }
        }

        let has_single_vis = slot_single
            .is_some_and(|(_, start_pos)| chunk_has_vision(start_pos as usize, n_tok as usize, vision_spans));
        let has_vis = has_single_vis || !packed_vis_patches.is_empty();
        if !has_vis {
            if let Qwen4MatrixWeight::Q8_0(p) = &self.weights.token_embd {
                self.kernels.qwen4_embed_lookup_hc_init_q8_0(
                    &self.stream,
                    p.qs.dev_ptr(),
                    p.scales.dev_ptr(),
                    cfg.vocab_size as u32,
                    d,
                    self.scratch.tok_ids.dev_ptr(),
                    n_tok,
                    0,
                    0,
                    false,
                    self.scratch.embd.dev_ptr(),
                    hc,
                    self.scratch.res_hc.dev_ptr(),
                )?;
            } else {
                Self::encode_embed(
                    &self.weights,
                    &self.kernels,
                    &self.stream,
                    self.scratch.tok_ids.dev_ptr(),
                    n_tok,
                    self.scratch.embd.dev_ptr(),
                )?;
                self.kernels.qwen4_hc_init(
                    &self.stream,
                    self.scratch.embd.dev_ptr(),
                    n_tok,
                    hc,
                    d,
                    self.scratch.res_hc.dev_ptr(),
                )?;
            }
        } else {
            Self::encode_embed(
                &self.weights,
                &self.kernels,
                &self.stream,
                self.scratch.tok_ids.dev_ptr(),
                n_tok,
                self.scratch.embd.dev_ptr(),
            )?;
            if !packed_vis_patches.is_empty() {
                for &(dst_tok, src_f32) in packed_vis_patches {
                    let src_bytes = unsafe {
                        std::slice::from_raw_parts(
                            src_f32.as_ptr() as *const u8,
                            src_f32.len() * std::mem::size_of::<f32>(),
                        )
                    };
                    self.scratch.embd.upload_range_async(
                        &self.stream,
                        dst_tok * (d as usize) * std::mem::size_of::<f32>(),
                        src_bytes,
                    )?;
                }
            } else if let Some((_, start_pos)) = slot_single {
                overwrite_vision_embd(
                    &self.stream,
                    &self.scratch.embd,
                    start_pos as usize,
                    n_tok as usize,
                    d as usize,
                    vision_spans,
                )?;
            }
            self.kernels.qwen4_hc_init(
                &self.stream,
                self.scratch.embd.dev_ptr(),
                n_tok,
                hc,
                d,
                self.scratch.res_hc.dev_ptr(),
            )?;
        }

        if is_batched_decode {
            if let (Some(pg), Some(hist), Some(hasher), Some(ple_emb)) = (
                self.weights.ple_gpu(),
                self.ple_hist.as_ref(),
                self.ple_hasher.as_ref(),
                self.scratch.ple_emb.as_ref(),
            ) {
                self.kernels.qwen4_ple_gather_batched(
                    &self.stream,
                    pg.table_dev,
                    pg.ggml_type,
                    pg.row_bytes,
                    pg.n_rows,
                    hasher.head_dim() as u32,
                    hasher.n_heads() as u32,
                    hasher.heads_per_ngram as u32,
                    hasher.ngram_size as u32,
                    hasher.eos_token_id,
                    pg.params.dev_ptr(),
                    hist.dev_ptr(),
                    self.ple_hist_slot_elems as u64,
                    self.scratch.batch_pos.dev_ptr(),
                    self.scratch.batch_slots.dev_ptr(),
                    self.scratch.tok_ids.dev_ptr(),
                    n_tok,
                    pg.scale,
                    ple_emb.dev_ptr(),
                )?;
            }
        }

        let base_res_ptr = self.scratch.res_hc.dev_ptr();
        let alt_res_ptr = self.scratch.res_hc_alt.dev_ptr();
        let other_res = |p: u64| if p == base_res_ptr { alt_res_ptr } else { base_res_ptr };
        let mut active_res_ptr = base_res_ptr;
        let fuse_post = qwen4_fuse_postnorm_enabled();
        let mut pending_post = false;

        for (il, lw) in self.weights.trunk_layers.iter().enumerate() {
            if let Some(ple_w) = &lw.ple {
                if active_res_ptr != base_res_ptr {
                    self.scratch.res_hc.copy_d2d_async(
                        0,
                        active_res_ptr,
                        (n_tok as usize) * cfg.hc_dim() * 4,
                        &self.stream,
                    )?;
                    active_res_ptr = base_res_ptr;
                }
                if pending_post {
                    self.kernels.qwen4_hc_post_combine(
                        &self.stream,
                        active_res_ptr,
                        self.scratch.block_out.dev_ptr(),
                        self.scratch.hc_inject.dev_ptr(),
                        n_tok,
                        hc,
                        d,
                    )?;
                    pending_post = false;
                }
                let ple_buf = self.ple_states[il].as_ref().unwrap();
                let (ple_state_ptr, stride) = match slot_single {
                    Some((slot, _)) => (
                        ple_buf.dev_ptr() + (slot * self.ple_slot_elems * 4) as u64,
                        0u64,
                    ),
                    None => (ple_buf.dev_ptr(), self.ple_slot_elems as u64),
                };
                let ple_chk_ptr = if spec_chk_k > 0 {
                    self.spec_chk.chk_ple_conv[il]
                        .as_ref()
                        .map_or(0, |b| b.dev_ptr())
                } else {
                    0
                };
                Self::encode_ple_layer(
                    ple_w,
                    ple_state_ptr,
                    batch_slots_ptr,
                    stride,
                    ragged,
                    ple_chk_ptr,
                    spec_chk_k,
                    cfg,
                    &self.kernels,
                    &self.stream,
                    &self.scratch,
                    n_tok,
                )?;
            }

            let attn_out_ptr = other_res(active_res_ptr);
            if Self::encode_hc_pre_mix(
                &lw.hc_attn,
                cfg,
                &self.kernels,
                &self.stream,
                &self.scratch,
                active_res_ptr,
                attn_out_ptr,
                self.scratch.hc_inject.dev_ptr(),
                self.scratch.hc_inject.dev_ptr(),
                n_tok,
                true,
                pending_post,
            )? {
                active_res_ptr = attn_out_ptr;
            }
            pending_post = false;
            if let Some(ref taps) = self.dflash_taps {
                if (n_tok as usize) <= self.dflash_taps_cap_tok {
                    if let Some(ti) = self.dflash_tap_layers.iter().position(|&l| l == il) {
                        taps[ti].copy_d2d_async(
                            0,
                            self.scratch.cur.dev_ptr(),
                            (n_tok as usize) * (d as usize) * 4,
                            &self.stream,
                        )?;
                    }
                }
            }

            let tp_attn_dispatched = if let (Some(peer), Some(tp_s)) =
                (self.weights.tp_peer(), self.scratch.tp.as_ref())
            {
                if peer.symmetric_tp2 {
                    tp_s.dispatch_batch_attn_start(
                        peer,
                        Some(il),
                        cfg,
                        &self.kernels,
                        &self.stream,
                        self.scratch.cur.dev_ptr(),
                        n_tok,
                        slot_single,
                        tp_n_ragged_segs,
                        spec_chk_k,
                        attn_splits,
                        n_dense,
                        max_blocks,
                        true,
                    )?
                } else {
                    false
                }
            } else {
                false
            };

            match &lw.attn {
                Qwen4AttentionWeights::Gdn(gdn_w) => {
                    let gdn_st = self.gdn_states[il].as_ref().unwrap();
                    let (conv_ptr, conv_stride, ssm_ptr, ssm_stride) = match slot_single {
                        Some((slot, _)) => (
                            gdn_st.conv_state.dev_ptr() + (slot * gdn_st.conv_slot_bytes()) as u64,
                            0u64,
                            gdn_st.ssm_state.dev_ptr() + (slot * gdn_st.ssm_slot_bytes()) as u64,
                            0u64,
                        ),
                        None => (
                            gdn_st.conv_state.dev_ptr(),
                            gdn_st.conv_slot_elems as u64,
                            gdn_st.ssm_state.dev_ptr(),
                            gdn_st.ssm_slot_elems as u64,
                        ),
                    };
                    let (gdn_chk_conv, gdn_chk_ssm) = if spec_chk_k > 0 {
                        (
                            self.spec_chk.chk_gdn_conv[il]
                                .as_ref()
                                .map_or(0, |b| b.dev_ptr()),
                            self.spec_chk.chk_gdn_ssm[il]
                                .as_ref()
                                .map_or(0, |b| b.dev_ptr()),
                        )
                    } else {
                        (0, 0)
                    };
                    Self::encode_gdn_layer(
                        gdn_w,
                        conv_ptr,
                        conv_stride,
                        ssm_ptr,
                        ssm_stride,
                        gdn_st.gdn_bf16,
                        batch_slots_ptr,
                        ragged,
                        gdn_chk_conv,
                        gdn_chk_ssm,
                        spec_chk_k,
                        cfg,
                        &self.kernels,
                        &self.stream,
                        &self.scratch,
                        n_tok,
                    )?;
                }
                Qwen4AttentionWeights::Qsa(qsa_w) => {
                    let layer_bufs = self.qsa_pool.layers[il].as_ref().unwrap();
                    let (mrope_pos_3d, mrope_pos_len, slot_mrope_deltas) = self.mrope_args();
                    Self::encode_qsa_layer(
                        qsa_w,
                        layer_bufs,
                        self.qsa_pool.kv_bits,
                        self.qsa_pool.page_table_ptr(),
                        self.qsa_pool.max_pages_per_slot as u32,
                        slot_single,
                        ragged,
                        attn_splits,
                        n_dense,
                        max_blocks,
                        block_scores_ptr,
                        top_blocks_ptr,
                        cfg,
                        &self.kernels,
                        &self.stream,
                        &self.scratch,
                        n_tok,
                        mrope_pos_3d,
                        mrope_pos_len,
                        slot_mrope_deltas,
                    )?;
                }
            }
            if tp_attn_dispatched {
                self.scratch
                    .tp
                    .as_ref()
                    .unwrap()
                    .dispatch_attn_peer_finish(
                        &self.stream,
                        self.scratch.block_out.dev_ptr(),
                        n_tok,
                    )?;
            }

            if fuse_post {
                pending_post = true;
            } else {
                self.kernels.qwen4_hc_post_combine(
                    &self.stream,
                    active_res_ptr,
                    self.scratch.block_out.dev_ptr(),
                    self.scratch.hc_inject.dev_ptr(),
                    n_tok,
                    hc,
                    d,
                )?;
            }

            let next_has_ple = self
                .weights
                .trunk_layers
                .get(il + 1)
                .is_some_and(|next| next.ple.is_some());
            let ffn_out_ptr = if next_has_ple {
                if active_res_ptr == base_res_ptr {
                    0
                } else {
                    base_res_ptr
                }
            } else {
                other_res(active_res_ptr)
            };
            if Self::encode_hc_pre_mix(
                &lw.hc_ffn,
                cfg,
                &self.kernels,
                &self.stream,
                &self.scratch,
                active_res_ptr,
                ffn_out_ptr,
                self.scratch.hc_inject.dev_ptr(),
                self.scratch.hc_inject.dev_ptr(),
                n_tok,
                true,
                pending_post,
            )? {
                active_res_ptr = ffn_out_ptr;
            }
            pending_post = false;

            Self::encode_moe(
                &lw.moe,
                cfg,
                &self.kernels,
                &self.stream,
                &self.scratch,
                self.weights.tp_peer(),
                n_tok,
            )?;

            if fuse_post {
                pending_post = true;
            } else {
                self.kernels.qwen4_hc_post_combine(
                    &self.stream,
                    active_res_ptr,
                    self.scratch.block_out.dev_ptr(),
                    self.scratch.hc_inject.dev_ptr(),
                    n_tok,
                    hc,
                    d,
                )?;
            }
        }

        let final_out_ptr = other_res(active_res_ptr);
        if Self::encode_hc_pre_mix(
            &self.weights.output_hc,
            cfg,
            &self.kernels,
            &self.stream,
            &self.scratch,
            active_res_ptr,
            final_out_ptr,
            self.scratch.hc_inject.dev_ptr(),
            self.scratch.hc_inject.dev_ptr(),
            n_tok,
            false,
            pending_post,
        )? {
            active_res_ptr = final_out_ptr;
        }
        if active_res_ptr != base_res_ptr {
            self.scratch.res_hc.copy_d2d_async(
                0,
                active_res_ptr,
                (n_tok as usize) * cfg.hc_dim() * 4,
                &self.stream,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_ple_layer(
        ple_w: &Qwen4PleWeights,
        ple_state_ptr: u64,
        batch_slots_ptr: u64,
        batch_state_stride: u64,
        ragged: Option<RaggedPrefillMeta>,
        chk_state_ptr: u64,
        chk_k: u32,
        cfg: &Qwen4Config,
        kernels: &CudaKernels,
        stream: &CudaStream,
        scratch: &BatchQwen4Scratch,
        n_tok: u32,
    ) -> Result<()> {
        let hc = cfg.hc_count as u32;
        let d = cfg.hidden_size as u32;
        let hc_dim = cfg.hc_dim() as u32;
        let ple_emb = scratch.ple_emb.as_ref().unwrap().dev_ptr();
        let ple_key = scratch.ple_key.as_ref().unwrap().dev_ptr();
        let ple_val = scratch.ple_val.as_ref().unwrap().dev_ptr();
        let ple_gated = scratch.ple_gated.as_ref().unwrap().dev_ptr();
        let ple_normed = scratch.ple_normed.as_ref().unwrap().dev_ptr();

        let (key_ptr, val_ptr, kv_stride) = match (
            qwen4_merge_ple_kv_enabled(),
            &ple_w.ple_kv,
            &scratch.ple_kv_out,
        ) {
            (true, Some(kv_w), Some(kv_buf)) => {
                let p = kv_buf.dev_ptr();
                kv_w.encode_gemm(kernels, stream, ple_emb, n_tok, p)?;
                (p, p + ((hc_dim as usize) * 4) as u64, hc_dim + d)
            }
            _ => {
                ple_w
                    .ple_key
                    .encode_gemm(kernels, stream, ple_emb, n_tok, ple_key)?;
                ple_w
                    .ple_value
                    .encode_gemm(kernels, stream, ple_emb, n_tok, ple_val)?;
                (ple_key, ple_val, 0u32)
            }
        };
        if kv_stride > 0 {
            kernels.qwen4_ple_gate_norm_strided(
                stream,
                key_ptr,
                val_ptr,
                scratch.res_hc.dev_ptr(),
                ple_w.norm_key.dev_ptr(),
                ple_w.norm_query.dev_ptr(),
                ple_w.norm_conv.dev_ptr(),
                n_tok,
                hc,
                d,
                kv_stride,
                cfg.rms_norm_eps,
                ple_gated,
                ple_normed,
            )?;
        } else {
            kernels.qwen4_ple_gate_norm(
                stream,
                key_ptr,
                val_ptr,
                scratch.res_hc.dev_ptr(),
                ple_w.norm_key.dev_ptr(),
                ple_w.norm_query.dev_ptr(),
                ple_w.norm_conv.dev_ptr(),
                n_tok,
                hc,
                d,
                cfg.rms_norm_eps,
                ple_gated,
                ple_normed,
            )?;
        }
        if let Some(rm) = ragged {
            q4a::ple_dilated_conv1d_add_ragged_chk(
                stream,
                ple_normed,
                ple_gated,
                ple_w.conv1d_f16.dev_ptr(),
                ple_state_ptr,
                rm.seg_slots_ptr,
                rm.seg_offsets_ptr,
                rm.n_segs,
                hc_dim,
                cfg.ple_conv_kernel as u32,
                cfg.ple_conv_dilation() as u32,
                batch_state_stride,
                scratch.res_hc.dev_ptr(),
                chk_state_ptr,
                chk_k,
            )?;
        } else {
            kernels.qwen4_ple_dilated_conv1d_add(
                stream,
                ple_normed,
                ple_gated,
                ple_w.conv1d_f16.dev_ptr(),
                ple_state_ptr,
                n_tok,
                hc_dim,
                cfg.ple_conv_kernel as u32,
                cfg.ple_conv_dilation() as u32,
                batch_slots_ptr,
                batch_state_stride,
                scratch.res_hc.dev_ptr(),
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_gdn_layer(
        gdn_w: &Qwen4GdnWeights,
        conv_ptr: u64,
        conv_stride: u64,
        ssm_ptr: u64,
        ssm_stride: u64,
        gdn_bf16: bool,
        batch_slots_ptr: u64,
        ragged: Option<RaggedPrefillMeta>,
        chk_conv_ptr: u64,
        chk_ssm_ptr: u64,
        chk_k: u32,
        cfg: &Qwen4Config,
        kernels: &CudaKernels,
        stream: &CudaStream,
        scratch: &BatchQwen4Scratch,
        n_tok: u32,
    ) -> Result<()> {
        let conv_ch = cfg.ssm_conv_channels() as u32;
        let val_dim = cfg.ssm_value_dim() as u32;
        let h_k = cfg.ssm_group_count as u32;
        let h_v = cfg.ssm_time_step_rank as u32;
        let hd = cfg.ssm_state_size as u32;
        let d_conv = cfg.ssm_conv_kernel as u32;
        let eps = cfg.rms_norm_eps;

        let (qkv_ptr, qkv_stride, z_ptr, z_stride, z_offset) = match &gdn_w.qkv_gate {
            Qwen4GdnQkvGate::Merged(w) => {
                w.encode_gemm(
                    kernels,
                    stream,
                    scratch.cur.dev_ptr(),
                    n_tok,
                    scratch.gdn_qkvz.dev_ptr(),
                )?;
                let stride = conv_ch + val_dim;
                (
                    scratch.gdn_qkvz.dev_ptr(),
                    stride,
                    scratch.gdn_qkvz.dev_ptr(),
                    stride,
                    conv_ch,
                )
            }
            Qwen4GdnQkvGate::Split { qkv, gate } => {
                let qkv_p = scratch.gdn_qkvz.dev_ptr();
                let z_p = qkv_p + ((n_tok as usize) * (conv_ch as usize) * 4) as u64;
                qkv.encode_gemm(kernels, stream, scratch.cur.dev_ptr(), n_tok, qkv_p)?;
                gate.encode_gemm(kernels, stream, scratch.cur.dev_ptr(), n_tok, z_p)?;
                (qkv_p, conv_ch, z_p, val_dim, 0)
            }
        };

        let fuse_conv_ba: Option<(u64, u32, u32)> = match &gdn_w.beta_alpha {
            Qwen4GdnBetaAlpha::Merged(Qwen4MatrixWeight::F32 {
                view,
                n_rows,
                n_cols,
                ..
            }) if ragged.is_none()
                && hd == 128
                && qwen4_fuse_gdn_ba_enabled()
                && qwen4_fuse_gdn_conv_enabled()
                && ((batch_slots_ptr != 0 && (1..=16).contains(&n_tok))
                    || (batch_slots_ptr == 0 && (n_tok == 1 || (2..=8).contains(&n_tok)))) =>
            {
                Some((view.dev_ptr(), *n_rows as u32, *n_cols as u32))
            }
            _ => None,
        };

        let mut conv_done = false;
        let mut ba_raw_ready = false;
        let mut ba_processed_in_conv = false;
        if let Some((ba_w, ba_rows, ba_cols)) = fuse_conv_ba {
            if batch_slots_ptr != 0 {
                conv_done = kernels.qwen4_gdn_conv1d_ba_batched(
                    stream,
                    qkv_ptr,
                    qkv_stride,
                    gdn_w.conv1d.dev_ptr(),
                    conv_ptr,
                    batch_slots_ptr,
                    conv_stride,
                    n_tok,
                    h_k,
                    h_v,
                    hd,
                    hd,
                    d_conv,
                    eps,
                    scratch.gdn_q.dev_ptr(),
                    scratch.gdn_k.dev_ptr(),
                    scratch.gdn_v.dev_ptr(),
                    ba_w,
                    ba_rows,
                    ba_cols,
                    scratch.cur.dev_ptr(),
                    gdn_w.dt_bias.dev_ptr(),
                    gdn_w.ssm_a.dev_ptr(),
                    scratch.gdn_beta.dev_ptr(),
                    scratch.gdn_g.dev_ptr(),
                )?;
                ba_processed_in_conv = conv_done;
            } else if n_tok == 1 && !gdn_bf16 {
                conv_done = kernels.qwen4_gdn_conv1d_ba_1tok(
                    stream,
                    qkv_ptr,
                    gdn_w.conv1d.dev_ptr(),
                    conv_ptr,
                    h_k,
                    h_v,
                    hd,
                    hd,
                    d_conv,
                    eps,
                    scratch.gdn_q.dev_ptr(),
                    scratch.gdn_k.dev_ptr(),
                    scratch.gdn_v.dev_ptr(),
                    ba_w,
                    ba_rows,
                    ba_cols,
                    scratch.cur.dev_ptr(),
                    scratch.gdn_ba.dev_ptr(),
                )?;
                ba_raw_ready = conv_done;
            } else if n_tok > 1 {
                conv_done = kernels.qwen4_gdn_conv1d_ba_ntok(
                    stream,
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
                    scratch.gdn_q.dev_ptr(),
                    scratch.gdn_k.dev_ptr(),
                    scratch.gdn_v.dev_ptr(),
                    ba_w,
                    ba_rows,
                    ba_cols,
                    scratch.cur.dev_ptr(),
                    gdn_w.dt_bias.dev_ptr(),
                    gdn_w.ssm_a.dev_ptr(),
                    scratch.gdn_beta.dev_ptr(),
                    scratch.gdn_g.dev_ptr(),
                )?;
                ba_processed_in_conv = conv_done;
            }
        }

        let (ba_ptr, alpha_ptr) = match &gdn_w.beta_alpha {
            Qwen4GdnBetaAlpha::Merged(_) if ba_raw_ready || ba_processed_in_conv => {
                (scratch.gdn_ba.dev_ptr(), 0u64)
            }
            Qwen4GdnBetaAlpha::Merged(w) => {
                w.encode_gemm(
                    kernels,
                    stream,
                    scratch.cur.dev_ptr(),
                    n_tok,
                    scratch.gdn_ba.dev_ptr(),
                )?;
                (scratch.gdn_ba.dev_ptr(), 0u64)
            }
            Qwen4GdnBetaAlpha::Split { beta, alpha } => {
                let b_p = scratch.gdn_ba.dev_ptr();
                let a_p = b_p + ((n_tok as usize) * (h_v as usize) * 4) as u64;
                beta.encode_gemm(kernels, stream, scratch.cur.dev_ptr(), n_tok, b_p)?;
                alpha.encode_gemm(kernels, stream, scratch.cur.dev_ptr(), n_tok, a_p)?;
                (b_p, a_p)
            }
        };

        let fuse_1tok_ba = !gdn_bf16
            && batch_slots_ptr == 0
            && n_tok == 1
            && alpha_ptr == 0
            && hd == 128
            && qwen4_fuse_gdn_ba_enabled();
        if !fuse_1tok_ba && !ba_processed_in_conv {
            kernels.qwen4_gdn_beta_decay(
                stream,
                ba_ptr,
                alpha_ptr,
                gdn_w.dt_bias.dev_ptr(),
                gdn_w.ssm_a.dev_ptr(),
                n_tok,
                h_v,
                scratch.gdn_beta.dev_ptr(),
                scratch.gdn_g.dev_ptr(),
            )?;
        }

        if !conv_done {
            if let Some(rm) = ragged {
                q4a::gdn_conv1d_silu_l2norm_ragged_chk(
                    stream,
                    qkv_ptr,
                    qkv_stride,
                    gdn_w.conv1d.dev_ptr(),
                    conv_ptr,
                    rm.seg_slots_ptr,
                    rm.seg_offsets_ptr,
                    rm.n_segs,
                    h_k,
                    h_v,
                    hd,
                    hd,
                    d_conv,
                    eps,
                    conv_stride,
                    scratch.gdn_q.dev_ptr(),
                    scratch.gdn_k.dev_ptr(),
                    scratch.gdn_v.dev_ptr(),
                    chk_conv_ptr,
                    chk_k,
                )?;
            } else {
                kernels.qwen4_gdn_conv1d_silu_l2norm(
                    stream,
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
                    batch_slots_ptr,
                    conv_stride,
                    scratch.gdn_q.dev_ptr(),
                    scratch.gdn_k.dev_ptr(),
                    scratch.gdn_v.dev_ptr(),
                )?;
            }
        }

        if let Some(rm) = ragged {
            q4a::gdn_prefill_ragged_chk(
                stream,
                scratch.gdn_q.dev_ptr(),
                scratch.gdn_k.dev_ptr(),
                scratch.gdn_v.dev_ptr(),
                scratch.gdn_g.dev_ptr(),
                scratch.gdn_beta.dev_ptr(),
                ssm_ptr,
                gdn_bf16,
                rm.seg_slots_ptr,
                rm.seg_offsets_ptr,
                rm.n_segs,
                n_tok,
                h_k,
                h_v,
                ssm_stride,
                scratch.gdn_out.dev_ptr(),
                z_ptr,
                z_stride,
                z_offset,
                gdn_w.ssm_norm.dev_ptr(),
                eps,
                chk_ssm_ptr,
                chk_k,
            )?;
        } else if gdn_bf16 {
            // BF16 recurrent state storage + FP32 register compute (2x less VRAM & HBM BW!).
            if batch_slots_ptr != 0 {
                q4a::gdn_recurrence_bf16_batched(
                    stream,
                    scratch.gdn_q.dev_ptr(),
                    scratch.gdn_k.dev_ptr(),
                    scratch.gdn_v.dev_ptr(),
                    scratch.gdn_g.dev_ptr(),
                    scratch.gdn_beta.dev_ptr(),
                    ssm_ptr,
                    n_tok,
                    h_k,
                    h_v,
                    batch_slots_ptr,
                    ssm_stride,
                    scratch.gdn_out.dev_ptr(),
                    z_ptr,
                    z_stride,
                    z_offset,
                    gdn_w.ssm_norm.dev_ptr(),
                    eps,
                )?;
            } else {
                q4a::gdn_prefill_bf16(
                    stream,
                    scratch.gdn_q.dev_ptr(),
                    scratch.gdn_k.dev_ptr(),
                    scratch.gdn_v.dev_ptr(),
                    scratch.gdn_g.dev_ptr(),
                    scratch.gdn_beta.dev_ptr(),
                    ssm_ptr,
                    n_tok,
                    h_k,
                    h_v,
                    scratch.gdn_out.dev_ptr(),
                    z_ptr,
                    z_stride,
                    z_offset,
                    gdn_w.ssm_norm.dev_ptr(),
                    eps,
                )?;
            }
        } else {
            let fuse_gdn_norm = qwen4_fuse_gdn_norm_enabled() && hd <= 256;
            if fuse_gdn_norm {
                if fuse_1tok_ba {
                    kernels.qwen4_gdn_recurrence_1tok_ba_gated(
                        stream,
                        scratch.gdn_q.dev_ptr(),
                        scratch.gdn_k.dev_ptr(),
                        scratch.gdn_v.dev_ptr(),
                        ba_ptr,
                        gdn_w.dt_bias.dev_ptr(),
                        gdn_w.ssm_a.dev_ptr(),
                        ssm_ptr,
                        h_k,
                        h_v,
                        hd,
                        scratch.gdn_out.dev_ptr(),
                        z_ptr,
                        z_stride,
                        z_offset,
                        gdn_w.ssm_norm.dev_ptr(),
                        eps,
                        scratch.gdn_done.dev_ptr(),
                    )?;
                } else {
                    kernels.qwen4_gdn_recurrence_gated(
                        stream,
                        scratch.gdn_q.dev_ptr(),
                        scratch.gdn_k.dev_ptr(),
                        scratch.gdn_v.dev_ptr(),
                        scratch.gdn_g.dev_ptr(),
                        scratch.gdn_beta.dev_ptr(),
                        ssm_ptr,
                        n_tok,
                        h_k,
                        h_v,
                        hd,
                        hd,
                        batch_slots_ptr,
                        ssm_stride,
                        scratch.gdn_out.dev_ptr(),
                        z_ptr,
                        z_stride,
                        z_offset,
                        gdn_w.ssm_norm.dev_ptr(),
                        eps,
                        scratch.gdn_done.dev_ptr(),
                    )?;
                }
            } else {
                kernels.qwen4_gdn_recurrence(
                    stream,
                    scratch.gdn_q.dev_ptr(),
                    scratch.gdn_k.dev_ptr(),
                    scratch.gdn_v.dev_ptr(),
                    scratch.gdn_g.dev_ptr(),
                    scratch.gdn_beta.dev_ptr(),
                    ssm_ptr,
                    n_tok,
                    h_k,
                    h_v,
                    hd,
                    hd,
                    batch_slots_ptr,
                    ssm_stride,
                    scratch.gdn_out.dev_ptr(),
                )?;
                kernels.qwen4_gdn_sigmoid_gated_rmsnorm(
                    stream,
                    scratch.gdn_out.dev_ptr(),
                    z_ptr,
                    z_stride,
                    z_offset,
                    gdn_w.ssm_norm.dev_ptr(),
                    n_tok,
                    h_v,
                    hd,
                    eps,
                    scratch.gdn_out.dev_ptr(),
                )?;
            }
        }

        gdn_w.ssm_out.encode_gemm(
            kernels,
            stream,
            scratch.gdn_out.dev_ptr(),
            n_tok,
            scratch.block_out.dev_ptr(),
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_qsa_layer(
        qsa_w: &Qwen4QsaWeights,
        layer_bufs: &crate::cuda::qwen4_paged_kv::Qwen4PagedLayerBuffers,
        kv_bits: Qwen4KvBits,
        page_table_ptr: u64,
        max_pages: u32,
        slot_single: Option<(usize, u32)>,
        ragged: Option<RaggedPrefillMeta>,
        attn_splits: u32,
        n_dense: u32,
        max_blocks: u32,
        block_scores_ptr: u64,
        top_blocks_ptr: u64,
        cfg: &Qwen4Config,
        kernels: &CudaKernels,
        stream: &CudaStream,
        scratch: &BatchQwen4Scratch,
        n_tok: u32,
        mrope_pos_3d: u64,
        mrope_pos_len: u32,
        slot_mrope_deltas: u64,
    ) -> Result<()> {
        let n_heads = cfg.n_heads as u32;
        let n_kv = cfg.n_kv_heads as u32;
        let hd = cfg.head_dim as u32;
        let vd = cfg.value_dim as u32;
        let rope_dim = cfg.rope_dim as u32;
        let rope_theta = cfg.rope_theta;
        let eps = cfg.rms_norm_eps;
        let attn_scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
        let kv_fmt = kv_bits.ffi_fmt();

        let (imm_slot, imm_start_pos, batch_pos_ptr, batch_slots_ptr) = match slot_single {
            Some((slot, start_pos)) => (slot as u32, start_pos, 0u64, 0u64),
            None => (
                0u32,
                0u32,
                scratch.batch_pos.dev_ptr(),
                scratch.batch_slots.dev_ptr(),
            ),
        };

        // Merged attn_qkv unlocked for ALL n_tok = 1..2048!
        if qwen4_merge_qkv_enabled() && hd == vd {
            if let Some(qkv_w) = &qsa_w.attn_qkv {
                let q_dim = n_heads * hd;
                let kv_dim = n_kv * hd;
                let qkv_ptr = scratch.qsa_qkv.dev_ptr();
                qkv_w.encode_gemm(kernels, stream, scratch.cur.dev_ptr(), n_tok, qkv_ptr)?;
                q4a::qsa_kvwrite_paged_mrope(
                    stream,
                    qkv_ptr,
                    qkv_ptr + (2 * q_dim as u64) * 4,
                    qkv_ptr + ((2 * q_dim + kv_dim) as u64) * 4,
                    qsa_w.attn_q_norm.dev_ptr(),
                    qsa_w.attn_k_norm.dev_ptr(),
                    layer_bufs.k_data.dev_ptr(),
                    layer_bufs.k_scales_ptr(),
                    layer_bufs.v_data.dev_ptr(),
                    layer_bufs.v_scales_ptr(),
                    kv_fmt,
                    page_table_ptr,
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
                    batch_pos_ptr,
                    batch_slots_ptr,
                    scratch.qsa_q.dev_ptr(),
                    scratch.qsa_gate.dev_ptr(),
                    2 * q_dim + 2 * kv_dim,
                    mrope_pos_3d,
                    mrope_pos_len,
                    slot_mrope_deltas,
                )?;
            } else {
                qsa_w.attn_q.encode_gemm(
                    kernels,
                    stream,
                    scratch.cur.dev_ptr(),
                    n_tok,
                    scratch.qsa_q_full.dev_ptr(),
                )?;
                qsa_w.attn_k.encode_gemm(
                    kernels,
                    stream,
                    scratch.cur.dev_ptr(),
                    n_tok,
                    scratch.qsa_k.dev_ptr(),
                )?;
                qsa_w.attn_v.encode_gemm(
                    kernels,
                    stream,
                    scratch.cur.dev_ptr(),
                    n_tok,
                    scratch.qsa_v.dev_ptr(),
                )?;
                q4a::qsa_kvwrite_paged_mrope(
                    stream,
                    scratch.qsa_q_full.dev_ptr(),
                    scratch.qsa_k.dev_ptr(),
                    scratch.qsa_v.dev_ptr(),
                    qsa_w.attn_q_norm.dev_ptr(),
                    qsa_w.attn_k_norm.dev_ptr(),
                    layer_bufs.k_data.dev_ptr(),
                    layer_bufs.k_scales_ptr(),
                    layer_bufs.v_data.dev_ptr(),
                    layer_bufs.v_scales_ptr(),
                    kv_fmt,
                    page_table_ptr,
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
                    batch_pos_ptr,
                    batch_slots_ptr,
                    scratch.qsa_q.dev_ptr(),
                    scratch.qsa_gate.dev_ptr(),
                    0,
                    mrope_pos_3d,
                    mrope_pos_len,
                    slot_mrope_deltas,
                )?;
            }
        } else {
            qsa_w.attn_q.encode_gemm(
                kernels,
                stream,
                scratch.cur.dev_ptr(),
                n_tok,
                scratch.qsa_q_full.dev_ptr(),
            )?;
            qsa_w.attn_k.encode_gemm(
                kernels,
                stream,
                scratch.cur.dev_ptr(),
                n_tok,
                scratch.qsa_k.dev_ptr(),
            )?;
            qsa_w.attn_v.encode_gemm(
                kernels,
                stream,
                scratch.cur.dev_ptr(),
                n_tok,
                scratch.qsa_v.dev_ptr(),
            )?;
            q4a::qsa_kvwrite_paged_mrope(
                stream,
                scratch.qsa_q_full.dev_ptr(),
                scratch.qsa_k.dev_ptr(),
                scratch.qsa_v.dev_ptr(),
                qsa_w.attn_q_norm.dev_ptr(),
                qsa_w.attn_k_norm.dev_ptr(),
                layer_bufs.k_data.dev_ptr(),
                layer_bufs.k_scales_ptr(),
                layer_bufs.v_data.dev_ptr(),
                layer_bufs.v_scales_ptr(),
                kv_fmt,
                page_table_ptr,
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
                batch_pos_ptr,
                batch_slots_ptr,
                scratch.qsa_q.dev_ptr(),
                scratch.qsa_gate.dev_ptr(),
                0,
                mrope_pos_3d,
                mrope_pos_len,
                slot_mrope_deltas,
            )?;
        }

        // Compact 16-tok k_raw ring + FP16 paged k_pool update & sparse attention.
        let n_dense_clamped = n_dense.min(n_tok);
        let n_sparse = n_tok - n_dense_clamped;
        if let Some(idx_w) = &qsa_w.indexer {
            if let (Some(k_raw_ring), Some(k_pool_pages)) =
                (&layer_bufs.k_raw_ring, &layer_bufs.k_pool_pages)
            {
                let kpool = layer_bufs.compress_ratio as u32;
                let n_top_pool = (cfg.indexer_top_k / layer_bufs.compress_ratio.max(1)).max(1) as u32;

                idx_w.k_proj.encode_gemm(
                    kernels,
                    stream,
                    scratch.cur.dev_ptr(),
                    n_tok,
                    scratch.qsa_idx_k.dev_ptr(),
                )?;
                if let Some(rm) = ragged {
                    q4a::qsa_indexer_update_ragged_mrope(
                        stream,
                        scratch.qsa_idx_k.dev_ptr(),
                        idx_w.k_norm.dev_ptr(),
                        k_raw_ring.dev_ptr(),
                        k_pool_pages.dev_ptr(),
                        page_table_ptr,
                        max_pages,
                        rm.seg_slots_ptr,
                        rm.seg_offsets_ptr,
                        rm.seg_start_pos_ptr,
                        rm.n_segs,
                        cfg.indexer_head_dim as u32,
                        kpool,
                        rope_dim,
                        rope_theta,
                        eps,
                        mrope_pos_3d,
                        mrope_pos_len,
                        slot_mrope_deltas,
                    )?;
                } else {
                    q4a::qsa_indexer_update_paged_mrope(
                        stream,
                        scratch.qsa_idx_k.dev_ptr(),
                        idx_w.k_norm.dev_ptr(),
                        k_raw_ring.dev_ptr(),
                        k_pool_pages.dev_ptr(),
                        page_table_ptr,
                        max_pages,
                        imm_slot,
                        n_tok,
                        cfg.indexer_head_dim as u32,
                        kpool,
                        rope_dim,
                        rope_theta,
                        eps,
                        imm_start_pos,
                        0,
                        0,
                        batch_pos_ptr,
                        batch_slots_ptr,
                        mrope_pos_3d,
                        mrope_pos_len,
                        slot_mrope_deltas,
                    )?;
                }

                if n_sparse > 0 {
                    let off = n_dense_clamped as u64;
                    let tok_f32 = |base: u64, dim: u32| base + off * (dim as u64) * 4;
                    let sub_u32 = |p: u64| if p == 0 { 0 } else { p + off * 4 };
                    let sp_start_pos = if slot_single.is_some() {
                        imm_start_pos + n_dense_clamped
                    } else {
                        0
                    };
                    let (sp_mrope_pos_3d, sp_mrope_pos_len) =
                        if mrope_pos_3d != 0 && (mrope_pos_len & q4a::Q4A_MROPE_BY_TOK_FLAG) != 0 {
                            let rem = (mrope_pos_len & 0x7FFF_FFFF)
                                .saturating_sub(n_dense_clamped);
                            (
                                mrope_pos_3d + (n_dense_clamped as u64) * 12,
                                rem | q4a::Q4A_MROPE_BY_TOK_FLAG,
                            )
                        } else {
                            (mrope_pos_3d, mrope_pos_len)
                        };

                    idx_w.q_proj.encode_gemm(
                        kernels,
                        stream,
                        tok_f32(scratch.cur.dev_ptr(), cfg.hidden_size as u32),
                        n_sparse,
                        scratch.qsa_idx_q.dev_ptr(),
                    )?;
                    let sub_cap = QWEN4_BATCH_INDEXER_SUBTILE_TOK as u32;
                    if slot_single.is_some() && max_blocks > 4096 && n_sparse > sub_cap {
                        let idx_q_stride = (cfg.indexer_n_heads * cfg.indexer_head_dim * 4) as u64;
                        let top_stride = (n_top_pool as u64) * 4;
                        let mut sub_off = 0u32;
                        while sub_off < n_sparse {
                            let sub_len = (n_sparse - sub_off).min(sub_cap);
                            q4a::qsa_indexer_score_paged_mrope(
                                stream,
                                scratch.qsa_idx_q.dev_ptr() + (sub_off as u64) * idx_q_stride,
                                idx_w.q_norm.dev_ptr(),
                                k_pool_pages.dev_ptr(),
                                page_table_ptr,
                                max_pages,
                                imm_slot,
                                sub_len,
                                cfg.indexer_n_heads as u32,
                                cfg.indexer_head_dim as u32,
                                kpool,
                                n_top_pool,
                                rope_dim,
                                rope_theta,
                                eps,
                                sp_start_pos + sub_off,
                                0,
                                0,
                                0,
                                0,
                                max_blocks,
                                block_scores_ptr,
                                sp_mrope_pos_3d,
                                sp_mrope_pos_len,
                                slot_mrope_deltas,
                            )?;
                            q4a::qsa_indexer_select_topk(
                                stream,
                                block_scores_ptr,
                                sub_len,
                                kpool,
                                n_top_pool,
                                max_blocks,
                                sp_start_pos + sub_off,
                                0,
                                0,
                                0,
                                top_blocks_ptr + (sub_off as u64) * top_stride,
                            )?;
                            sub_off += sub_len;
                        }
                    } else {
                        q4a::qsa_indexer_score_paged_mrope(
                            stream,
                            scratch.qsa_idx_q.dev_ptr(),
                            idx_w.q_norm.dev_ptr(),
                            k_pool_pages.dev_ptr(),
                            page_table_ptr,
                            max_pages,
                            imm_slot,
                            n_sparse,
                            cfg.indexer_n_heads as u32,
                            cfg.indexer_head_dim as u32,
                            kpool,
                            n_top_pool,
                            rope_dim,
                            rope_theta,
                            eps,
                            sp_start_pos,
                            0,
                            0,
                            sub_u32(batch_pos_ptr),
                            sub_u32(batch_slots_ptr),
                            max_blocks,
                            block_scores_ptr,
                            sp_mrope_pos_3d,
                            sp_mrope_pos_len,
                            slot_mrope_deltas,
                        )?;
                        q4a::qsa_indexer_select_topk(
                            stream,
                            block_scores_ptr,
                            n_sparse,
                            kpool,
                            n_top_pool,
                            max_blocks,
                            sp_start_pos,
                            0,
                            0,
                            sub_u32(batch_pos_ptr),
                            top_blocks_ptr,
                        )?;
                    }
                    let sp_cap = ((MAX_VERIFY_TOKENS * MAX_ATTN_SPLITS) / (n_sparse as usize).max(1))
                        .clamp(1, MAX_ATTN_SPLITS) as u32;
                    let sp_splits = if n_sparse > 64 {
                        1
                    } else {
                        attn_splits.clamp(1, sp_cap)
                    };
                    let (po, pml) = if sp_splits > 1 {
                        (
                            scratch.attn_partial_o.dev_ptr(),
                            scratch.attn_partial_ml.dev_ptr(),
                        )
                    } else {
                        (0, 0)
                    };
                    q4a::qsa_attn_gqa8_paged(
                        stream,
                        tok_f32(scratch.qsa_q.dev_ptr(), n_heads * hd),
                        layer_bufs.k_data.dev_ptr(),
                        layer_bufs.k_scales_ptr(),
                        layer_bufs.v_data.dev_ptr(),
                        layer_bufs.v_scales_ptr(),
                        kv_fmt,
                        page_table_ptr,
                        max_pages,
                        imm_slot,
                        top_blocks_ptr,
                        true,
                        n_sparse,
                        n_heads,
                        n_kv,
                        hd,
                        kpool,
                        n_top_pool,
                        sp_splits,
                        attn_scale,
                        sp_start_pos,
                        0,
                        0,
                        0,
                        sub_u32(batch_pos_ptr),
                        sub_u32(batch_slots_ptr),
                        po,
                        pml,
                        tok_f32(scratch.qsa_attn_out.dev_ptr(), n_heads * vd),
                        tok_f32(scratch.qsa_gate.dev_ptr(), n_heads * vd),
                    )?;
                }
            }
        }

        if n_dense_clamped > 0 {
            let d_cap = ((MAX_VERIFY_TOKENS * MAX_ATTN_SPLITS) / (n_dense_clamped as usize).max(1))
                .clamp(1, MAX_ATTN_SPLITS) as u32;
            let d_splits = if n_dense_clamped > 64 {
                1
            } else {
                attn_splits.clamp(1, d_cap)
            };
            let (po, pml) = if d_splits > 1 {
                (
                    scratch.attn_partial_o.dev_ptr(),
                    scratch.attn_partial_ml.dev_ptr(),
                )
            } else {
                (0, 0)
            };
            q4a::qsa_attn_gqa8_paged(
                stream,
                scratch.qsa_q.dev_ptr(),
                layer_bufs.k_data.dev_ptr(),
                layer_bufs.k_scales_ptr(),
                layer_bufs.v_data.dev_ptr(),
                layer_bufs.v_scales_ptr(),
                kv_fmt,
                page_table_ptr,
                max_pages,
                imm_slot,
                0,
                false,
                n_dense_clamped,
                n_heads,
                n_kv,
                hd,
                0,
                0,
                d_splits,
                attn_scale,
                imm_start_pos,
                0,
                0,
                0,
                batch_pos_ptr,
                batch_slots_ptr,
                po,
                pml,
                scratch.qsa_attn_out.dev_ptr(),
                scratch.qsa_gate.dev_ptr(),
            )?;
        }

        qsa_w.attn_output.encode_gemm(
            kernels,
            stream,
            scratch.qsa_attn_out.dev_ptr(),
            n_tok,
            scratch.block_out.dev_ptr(),
        )?;
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Prefill Helpers (Prefix-Cache Aware, Headless, Greedy, Logits, GPU-Sampled)
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn prefill_slot_internal(
        &mut self,
        slot: usize,
        tokens: &[u32],
        vision_spans: &[Qwen4ImageSpan],
        start_pos: usize,
        chunk_size: usize,
        run_head: bool,
        sampling_mode: SamplingMode,
        gpu_sample: Option<(Q4aSampleParam, Option<&[u32]>, &[u32])>,
    ) -> Result<PrefillOutput> {
        let _fast_gemm = FastNtokGemmGuard::for_dim(self.weights.config().hidden_size);
        if tokens.is_empty() {
            return Err(EngineError::InvalidArgument(
                "prefill_slot requires >= 1 token".into(),
            ));
        }
        if slot >= self.max_batch {
            return Err(EngineError::InvalidArgument(format!(
                "slot {slot} out of range (max_batch={})",
                self.max_batch
            )));
        }
        self.warmup()?;
        if start_pos == 0 {
            self.reset_slot(slot)?;
        } else if self.slot_lens[slot] != start_pos {
            return Err(EngineError::InvalidArgument(format!(
                "prefill_slot_at start_pos={start_pos} != slot_len={}",
                self.slot_lens[slot]
            )));
        }

        let total_end = start_pos + tokens.len();
        self.ensure_ple_hist_capacity(total_end + 64)?;
        self.qsa_pool
            .ensure_slot_writable(&self.stream, slot, start_pos, total_end)?;
        self.qsa_pool.sync_page_table_async(&self.stream)?;

        if !vision_spans.is_empty() {
            let (pos_3d, delta) = build_qwen4_mrope_positions(total_end, vision_spans);
            self.set_slot_mrope_state(slot, &pos_3d, total_end, delta)?;
        }

        let wall_start = Instant::now();
        let cfg = self.weights.config().clone();
        let max_moe_tok = (MOE_PREFILL_MAX_PAIRS / cfg.n_experts_used.max(1)).max(1);
        let mut eff_chunk = chunk_size
            .clamp(1, self.scratch.max_tok)
            .min(max_moe_tok);
        if start_pos == 0 && batch_exact_for_dim(cfg.hidden_size) && tokens.len() <= exact_prefill_max_tokens() {
            eff_chunk = eff_chunk.min(MAX_VERIFY_TOKENS);
        }
        let kpool = self.kpool();
        let dense_limit = if kpool > 0 {
            cfg.indexer_top_k + kpool - 1
        } else {
            usize::MAX
        };

        let ple_mapped_buf: Option<Vec<u32>> = if !vision_spans.is_empty()
            && tokens.iter().any(|&t| t == QWEN4_VIDEO_PAD_ID)
        {
            Some(
                tokens
                    .iter()
                    .map(|&t| {
                        if t == QWEN4_VIDEO_PAD_ID {
                            cfg.ple_image_token_id
                        } else {
                            t
                        }
                    })
                    .collect(),
            )
        } else {
            None
        };
        let eff_tokens: &[u32] = ple_mapped_buf.as_deref().unwrap_or(tokens);
        self.slot_history[slot].extend_from_slice(eff_tokens);

        let mut total_gpu_ms = 0.0f64;
        let mut first_token = 0u32;
        let mut last_logits = None;
        let h2d_done_ev = CudaEvent::new()?;
        let mut h2d_pending = false;
        let mut timing_open = false;

        let mut offset = 0usize;
        while offset < tokens.len() {
            let chunk_len = (tokens.len() - offset).min(eff_chunk);
            self.last_prefill_chunk_len = chunk_len;
            let chunk = &eff_tokens[offset..offset + chunk_len];
            let abs_pos = start_pos + offset;
            let is_last_chunk = offset + chunk_len == tokens.len();
            let end_pos = abs_pos + chunk_len - 1;
            let use_sparse = kpool > 0 && (end_pos + 1) > dense_limit;

            let (max_blocks, scores_ptr, top_ptr) = if use_sparse {
                let n_top = (cfg.indexer_top_k / kpool).max(1);
                let mb = ((end_pos + 1) / kpool + 1)
                    .max(n_top + 1)
                    .max(64)
                    .next_power_of_two();
                let scores_tok = if mb > 4096 {
                    chunk_len.min(QWEN4_BATCH_INDEXER_SUBTILE_TOK)
                } else {
                    chunk_len
                };
                let (sp, tp, reallocated) = self.scratch.ensure_indexer_scratch_subtiled(
                    &self.device,
                    &self.stream,
                    scores_tok,
                    chunk_len,
                    mb,
                    n_top,
                )?;
                if reallocated {
                    self.batch_graphs.clear();
                }
                (mb as u32, sp, tp)
            } else {
                (0, 0, 0)
            };

        if h2d_pending {
                h2d_done_ev.synchronize()?;
                h2d_pending = false;
            }
            self.scratch.host_tok_ids.write_pod(chunk)?;
            self.scratch.tok_ids.upload_from_pinned_async(
                &self.stream,
                &self.scratch.host_tok_ids,
                chunk_len * 4,
            )?;

            if let (Some(pg), Some(hist), Some(hasher), Some(ple_emb)) = (
                self.weights.ple_gpu(),
                self.ple_hist.as_ref(),
                self.ple_hasher.as_ref(),
                self.scratch.ple_emb.as_ref(),
            ) {
                hist.copy_d2d_async(
                    (slot * self.ple_hist_slot_elems + abs_pos) * 4,
                    self.scratch.tok_ids.dev_ptr(),
                    chunk_len * 4,
                    &self.stream,
                )?;
                self.kernels.qwen4_ple_gather(
                    &self.stream,
                    pg.table_dev,
                    pg.ggml_type,
                    pg.row_bytes,
                    pg.n_rows,
                    hasher.head_dim() as u32,
                    hasher.n_heads() as u32,
                    hasher.heads_per_ngram as u32,
                    hasher.ngram_size as u32,
                    hasher.eos_token_id,
                    pg.params.dev_ptr(),
                    hist.dev_ptr() + (slot * self.ple_hist_slot_elems * 4) as u64,
                    0,
                    abs_pos as u32,
                    chunk_len as u32,
                    pg.scale,
                    ple_emb.dev_ptr(),
                )?;
            } else if let Some(hasher) = &self.ple_hasher {
                let ple_dim = hasher.output_dim();
                let host_buf = self.scratch.host_ple.as_mut().unwrap();
                let dev_buf = self.scratch.ple_emb.as_ref().unwrap();
                let elems = chunk_len * ple_dim;
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(host_buf.raw_mut_ptr() as *mut f32, elems)
                };
                gather_ple_rows_parallel(
                    hasher,
                    self.weights.gguf(),
                    &self.slot_history[slot],
                    abs_pos,
                    chunk_len,
                    dst,
                )?;
                dev_buf.upload_from_pinned_async(&self.stream, host_buf, elems * 4)?;
            }
            if !is_last_chunk {
                h2d_done_ev.record(&self.stream)?;
                h2d_pending = true;
            }

            let attn_splits = if chunk_len <= 16 && end_pos > 256 {
                Self::attn_splits_for_toks(chunk_len, self.batch_bucket_for_pos(end_pos))
            } else {
                1
            };

            if !timing_open {
                self.scratch.ev_start.record(&self.stream)?;
                timing_open = true;
            }
            self.encode_layers_with_mode(
                chunk_len as u32,
                Some((slot, abs_pos as u32)),
                None,
                attn_splits,
                if use_sparse { 0 } else { chunk_len as u32 },
                max_blocks,
                scores_ptr,
                top_ptr,
                vision_spans,
            )?;

            if is_last_chunk && run_head {
                let last_cur_ptr =
                    self.scratch.cur.dev_ptr() + ((chunk_len - 1) * cfg.hidden_size * 4) as u64;
                if let Some((mut sp, mask_opt, hist_slice)) = gpu_sample {
                    let (l2_ptr, _) = self.scratch.ensure_l2_logits(&self.device)?;
                    let mask_ptr = if let Some(mask_words) = mask_opt {
                        let (mp, re) = self.scratch.ensure_logit_masks(&self.device)?;
                        if re {
                            self.batch_graphs.clear();
                        }
                        let dst = self.scratch.host_logit_masks.as_mut().unwrap();
                        let copy_w = mask_words.len().min(self.scratch.mask_words);
                        dst.write_pod(&mask_words[..copy_w])?;
                        self.scratch
                            .logit_masks_dev
                            .as_ref()
                            .unwrap()
                            .upload_from_pinned_async(&self.stream, dst, copy_w * 4)?;
                        sp.mask_row = 0;
                        mp
                    } else {
                        sp.mask_row = -1;
                        0
                    };
                    let hist_ptr = if !hist_slice.is_empty()
                        && (sp.rep_penalty != 1.0
                            || sp.freq_penalty != 0.0
                            || sp.pres_penalty != 0.0)
                    {
                        let (hp, re) = self.scratch.ensure_hist_tokens(
                            &self.device,
                            &self.stream,
                            hist_slice.len(),
                        )?;
                        if re {
                            self.batch_graphs.clear();
                        }
                        let hd = self.scratch.host_hist_tokens.as_mut().unwrap();
                        hd.write_pod(hist_slice)?;
                        self.scratch
                            .hist_tokens_dev
                            .as_ref()
                            .unwrap()
                            .upload_from_pinned_async(&self.stream, hd, hist_slice.len() * 4)?;
                        sp.hist_offset = 0;
                        sp.hist_len = hist_slice.len() as u32;
                        hp
                    } else {
                        sp.hist_offset = 0;
                        sp.hist_len = 0;
                        0
                    };
                    self.scratch.host_sample_params.write_pod(&[sp])?;
                    self.scratch.sample_params_dev.upload_from_pinned_async(
                        &self.stream,
                        &self.scratch.host_sample_params,
                        std::mem::size_of::<Q4aSampleParam>(),
                    )?;
                    Self::encode_lm_head_l2_sampled(
                        &self.weights,
                        &self.kernels,
                        &self.stream,
                        last_cur_ptr,
                        1,
                        l2_ptr,
                        self.scratch.sample_params_dev.dev_ptr(),
                        mask_ptr,
                        self.scratch.mask_words as u32,
                        hist_ptr,
                        self.scratch.out_tokens.dev_ptr(),
                    )?;
                    self.scratch.out_tokens.download_to_pinned_async(
                        &self.stream,
                        &mut self.scratch.host_out_tokens,
                        4,
                    )?;
                } else {
                    match sampling_mode {
                        SamplingMode::Greedy => {
                            Self::encode_lm_head_argmax(
                                &self.weights,
                                &self.kernels,
                                &self.stream,
                                &self.scratch,
                                last_cur_ptr,
                                1,
                            )?;
                            self.scratch.out_tokens.download_to_pinned_async(
                                &self.stream,
                                &mut self.scratch.host_out_tokens,
                                4,
                            )?;
                        }
                        SamplingMode::Logits => {
                            let logits_ptr =
                                self.scratch.ensure_logits(&self.device, cfg.vocab_size)?;
                            Self::encode_lm_head_logits_slice(
                                &self.weights,
                                &self.kernels,
                                &self.stream,
                                last_cur_ptr,
                                1,
                                logits_ptr,
                            )?;
                        }
                    }
                }
            }

            if is_last_chunk {
                self.scratch.ev_end.record(&self.stream)?;
                self.stream.synchronize()?;
                total_gpu_ms +=
                    CudaEvent::elapsed_ms(&self.scratch.ev_start, &self.scratch.ev_end)?;
                timing_open = false;
                h2d_pending = false;

                if run_head {
                    if gpu_sample.is_some() || matches!(sampling_mode, SamplingMode::Greedy) {
                        first_token = self.scratch.host_out_tokens.read_pod::<u32>()?;
                    } else {
                        let v = self
                            .scratch
                            .logits
                            .as_ref()
                            .unwrap()
                            .read_f32(&self.stream, cfg.vocab_size)?;
                        first_token = loopy_core::greedy_argmax(&v);
                        last_logits = Some(v);
                    }
                }
            }

            // Populate Layer-40 MTP KV cache + slot_last_res_hc for pure-text chat prefills!
            if run_head && vision_spans.is_empty() && self.has_batch_mtp() && total_end <= 16_384 {
                if h2d_pending {
                    h2d_done_ev.synchronize()?;
                    h2d_pending = false;
                }
                self.populate_mtp_from_single_chunk(slot, abs_pos, chunk)?;
            } else if let Some(bm) = self.batch_mtp.as_mut() {
                bm.slot_ready[slot] = false;
                bm.slot_pending_toks[slot].clear();
            }

            offset += chunk_len;
        }

        self.mrope_pos_len = 0;
        self.slot_lens[slot] = total_end;
        let wall_ms = wall_start.elapsed().as_secs_f64() * 1000.0;
        let eff_gb_s = if total_gpu_ms > 0.0 {
            (tokens.len() as f64) * (self.weights.active_bytes_per_token() as f64)
                / (total_gpu_ms * 1e6)
        } else {
            0.0
        };

        Ok(PrefillOutput {
            next_token_id: first_token,
            logits: last_logits,
            prompt_tokens: tokens.len(),
            gpu_ms: total_gpu_ms,
            wall_ms,
            eff_gb_s,
        })
    }

    pub fn prefill_slot(
        &mut self,
        slot: usize,
        tokens: &[u32],
        chunk_size: usize,
        sampling_mode: SamplingMode,
    ) -> Result<PrefillOutput> {
        self.prefill_slot_internal(slot, tokens, &[], 0, chunk_size, true, sampling_mode, None)
    }

    pub fn prefill_slot_at(
        &mut self,
        slot: usize,
        tokens: &[u32],
        start_pos: usize,
        chunk_size: usize,
        sampling_mode: SamplingMode,
    ) -> Result<PrefillOutput> {
        self.prefill_slot_internal(
            slot,
            tokens,
            &[],
            start_pos,
            chunk_size,
            true,
            sampling_mode,
            None,
        )
    }

    /// Prefills a multimodal prompt (or post-prefix-cache suffix) into `slot` starting at
    /// `start_pos` with Qwen4 ViT embeddings and exact 3D Interleaved M-RoPE (`sections = [11, 11, 10]`).
    pub fn prefill_slot_vision_at(
        &mut self,
        slot: usize,
        tokens: &[u32],
        vision_spans: &[Qwen4ImageSpan],
        start_pos: usize,
        chunk_size: usize,
        sampling_mode: SamplingMode,
    ) -> Result<PrefillOutput> {
        self.prefill_slot_internal(
            slot,
            tokens,
            vision_spans,
            start_pos,
            chunk_size,
            true,
            sampling_mode,
            None,
        )
    }

    /// Prefills a suffix into `slot` starting at `start_pos` WITHOUT running the LM Head (used for
    /// prefix caching and `/v1/decide` batched LM Head!).
    pub fn prefill_slot_no_head_at(
        &mut self,
        slot: usize,
        tokens: &[u32],
        start_pos: usize,
        chunk_size: usize,
    ) -> Result<()> {
        let _ = self.prefill_slot_internal(
            slot,
            tokens,
            &[],
            start_pos,
            chunk_size,
            false,
            SamplingMode::Greedy,
            None,
        )?;
        Ok(())
    }

    /// Prefills a multimodal suffix into `slot` starting at `start_pos` WITHOUT running the LM Head.
    pub fn prefill_slot_vision_no_head_at(
        &mut self,
        slot: usize,
        tokens: &[u32],
        vision_spans: &[Qwen4ImageSpan],
        start_pos: usize,
        chunk_size: usize,
    ) -> Result<()> {
        let _ = self.prefill_slot_internal(
            slot,
            tokens,
            vision_spans,
            start_pos,
            chunk_size,
            false,
            SamplingMode::Greedy,
            None,
        )?;
        Ok(())
    }

    /// Prefills `tokens` starting at `start_pos` and samples the first token directly in GPU L2
    /// (supports `temp > 0`, `top_k`, `top_p`, `min_p`, penalties, and `json_schema` bitmasks!).
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_slot_sampled_at(
        &mut self,
        slot: usize,
        tokens: &[u32],
        start_pos: usize,
        chunk_size: usize,
        param: Q4aSampleParam,
        mask: Option<&[u32]>,
        hist_tokens: &[u32],
    ) -> Result<PrefillOutput> {
        self.prefill_slot_internal(
            slot,
            tokens,
            &[],
            start_pos,
            chunk_size,
            true,
            SamplingMode::Greedy,
            Some((param, mask, hist_tokens)),
        )
    }

    /// Multimodal variant of `prefill_slot_sampled_at` with Qwen4 ViT embeddings + 3D M-RoPE.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_slot_vision_sampled_at(
        &mut self,
        slot: usize,
        tokens: &[u32],
        vision_spans: &[Qwen4ImageSpan],
        start_pos: usize,
        chunk_size: usize,
        param: Q4aSampleParam,
        mask: Option<&[u32]>,
        hist_tokens: &[u32],
    ) -> Result<PrefillOutput> {
        self.prefill_slot_internal(
            slot,
            tokens,
            vision_spans,
            start_pos,
            chunk_size,
            true,
            SamplingMode::Greedy,
            Some((param, mask, hist_tokens)),
        )
    }

    // -----------------------------------------------------------------------
    // Packed Ragged Batch Prefill (`prefill_slots_packed`)
    // Packs B concurrent multi-token requests into ONE 40-layer forward pass,
    // amortizing 21.17 GiB MoE+Dense weight reads across all B requests!
    // -----------------------------------------------------------------------

    /// Prefills multiple distinct slots in packed ragged waves of up to `chunk_size` total tokens.
    /// Every request `i` has its KV/GDN/PLE state advanced and its final token hidden state written
    /// into `scratch.decide_hidden_dev[i]` (layout `[n_req, d]`).
    fn prefill_slots_packed_core(
        &mut self,
        reqs: &[(usize, &[u32], usize)],
        chunk_size: usize,
        capture_final_hidden: bool,
    ) -> Result<()> {
        let vis_reqs: Vec<(usize, &[u32], &[Qwen4ImageSpan], usize)> = reqs
            .iter()
            .map(|&(slot, toks, start_pos)| (slot, toks, &[][..], start_pos))
            .collect();
        self.prefill_slots_packed_vision_core(&vis_reqs, chunk_size, capture_final_hidden)
    }

    /// Unified Packed Ragged Batch Prefill supporting BOTH pure-text AND multimodal (3D Interleaved
    /// M-RoPE + visual embeddings) requests in the same Tensor-Core waves!
    /// Amortizes 40-layer MoE+Dense weight reads across all `N` concurrent images/videos/chats.
    fn prefill_slots_packed_vision_core(
        &mut self,
        reqs: &[(usize, &[u32], &[Qwen4ImageSpan], usize)],
        chunk_size: usize,
        capture_final_hidden: bool,
    ) -> Result<()> {
        self.prefill_slots_packed_vision_core_ext(reqs, chunk_size, capture_final_hidden, false)
    }

    fn prefill_slots_packed_vision_core_ext(
        &mut self,
        reqs: &[(usize, &[u32], &[Qwen4ImageSpan], usize)],
        chunk_size: usize,
        capture_final_hidden: bool,
        populate_mtp: bool,
    ) -> Result<()> {
        let _fast_gemm = FastNtokGemmGuard::for_dim(self.weights.config().hidden_size);
        if reqs.is_empty() {
            return Ok(());
        }
        let n_req = reqs.len();
        if n_req > self.max_batch {
            return Err(EngineError::InvalidArgument(format!(
                "packed prefill batch {n_req} exceeds max_batch={}",
                self.max_batch
            )));
        }
        self.warmup()?;
        let cfg = self.weights.config().clone();
        let d = cfg.hidden_size;
        let d_bytes = d * 4;
        if capture_final_hidden {
            self.scratch.ensure_decide_buffers(&self.device, d)?;
        }

        let mut max_end = 0usize;
        let mut any_vision_req = false;
        let mut req_mrope_3d: Vec<Option<Vec<i32>>> = Vec::with_capacity(n_req);
        let mut req_eff_tokens: Vec<Option<Vec<u32>>> = Vec::with_capacity(n_req);
        let mut deltas_dirty = false;

        for &(slot, tokens, vision_spans, start_pos) in reqs {
            if tokens.is_empty() {
                return Err(EngineError::InvalidArgument(
                    "prefill_slots_packed requires >= 1 token per slice".into(),
                ));
            }
            if slot >= self.max_batch {
                return Err(EngineError::InvalidArgument(format!(
                    "slot {slot} out of range (max_batch={})",
                    self.max_batch
                )));
            }
            if start_pos == 0 {
                self.reset_slot(slot)?;
            } else if self.slot_lens[slot] != start_pos {
                return Err(EngineError::InvalidArgument(format!(
                    "packed prefill start_pos={start_pos} != slot_len={} for slot {slot}",
                    self.slot_lens[slot]
                )));
            }
            let total_end = start_pos + tokens.len();
            max_end = max_end.max(total_end);

            if !vision_spans.is_empty() {
                any_vision_req = true;
                let (pos_3d, delta) = build_qwen4_mrope_positions(total_end, vision_spans);
                if self.slot_mrope_deltas_host[slot] != delta {
                    self.slot_mrope_deltas_host[slot] = delta;
                    deltas_dirty = true;
                }
                req_mrope_3d.push(Some(pos_3d));
                if tokens.contains(&QWEN4_VIDEO_PAD_ID) {
                    req_eff_tokens.push(Some(
                        tokens
                            .iter()
                            .map(|&t| {
                                if t == QWEN4_VIDEO_PAD_ID {
                                    cfg.ple_image_token_id
                                } else {
                                    t
                                }
                            })
                            .collect(),
                    ));
                } else {
                    req_eff_tokens.push(None);
                }
            } else {
                req_mrope_3d.push(None);
                req_eff_tokens.push(None);
            }
        }

        if deltas_dirty {
            self.slot_mrope_deltas
                .upload_pod_async(&self.stream, &self.slot_mrope_deltas_host)?;
        }

        self.ensure_ple_hist_capacity(max_end + 64)?;
        for (req_i, &(slot, tokens, _, start_pos)) in reqs.iter().enumerate() {
            let eff = req_eff_tokens[req_i].as_deref().unwrap_or(tokens);
            self.qsa_pool
                .ensure_slot_writable(&self.stream, slot, start_pos, start_pos + eff.len())?;
            self.slot_history[slot].extend_from_slice(eff);
        }
        self.qsa_pool.sync_page_table_async(&self.stream)?;

        let max_moe_tok = (MOE_PREFILL_MAX_PAIRS / cfg.n_experts_used.max(1)).max(1);
        let eff_chunk = chunk_size
            .clamp(1, self.scratch.max_tok)
            .min(max_moe_tok);
        let kpool = self.kpool();
        let dense_limit = if kpool > 0 {
            cfg.indexer_top_k + kpool - 1
        } else {
            usize::MAX
        };

        let mut cursors = vec![0usize; n_req];
        let mut wave_idx = 0usize;

        let mut flat_toks: Vec<u32> = Vec::with_capacity(eff_chunk);
        let mut flat_slots: Vec<u32> = Vec::with_capacity(eff_chunk);
        let mut flat_pos: Vec<u32> = Vec::with_capacity(eff_chunk);
        let mut flat_mrope_3d: Vec<i32> = Vec::with_capacity(if any_vision_req { eff_chunk * 3 } else { 0 });
        let mut seg_slots: Vec<u32> = Vec::with_capacity(n_req);
        let mut seg_offsets: Vec<u32> = Vec::with_capacity(n_req + 1);
        let mut seg_start_pos: Vec<u32> = Vec::with_capacity(n_req);
        // (req_idx, slot, abs_pos, tok_off, seg_len, finished)
        let mut wave_segs: Vec<(usize, usize, usize, usize, usize, bool)> =
            Vec::with_capacity(n_req);

        loop {
            flat_toks.clear();
            flat_slots.clear();
            flat_pos.clear();
            flat_mrope_3d.clear();
            seg_slots.clear();
            seg_offsets.clear();
            seg_start_pos.clear();
            wave_segs.clear();

            let mut wave_toks = 0usize;
            for (req_i, &(slot, tokens, _, start_pos)) in reqs.iter().enumerate() {
                let eff = req_eff_tokens[req_i].as_deref().unwrap_or(tokens);
                if cursors[req_i] >= eff.len() {
                    continue;
                }
                let rem = eff.len() - cursors[req_i];
                let budget = eff_chunk - wave_toks;
                if budget == 0 {
                    break;
                }
                let abs_pos = start_pos + cursors[req_i];
                // Keep split multimodal segments aligned to kpool=4 so blk_start stays within this wave.
                let take = if rem > budget && any_vision_req && kpool > 1 && budget >= kpool {
                    let rem_mod = (abs_pos + budget) % kpool;
                    if budget > rem_mod {
                        budget - rem_mod
                    } else {
                        budget
                    }
                } else {
                    rem.min(budget)
                };
                if take == 0 {
                    break;
                }
                let slice = &eff[cursors[req_i]..cursors[req_i] + take];
                seg_slots.push(slot as u32);
                seg_offsets.push(wave_toks as u32);
                seg_start_pos.push(abs_pos as u32);
                flat_toks.extend_from_slice(slice);
                for dt in 0..take {
                    flat_slots.push(slot as u32);
                    flat_pos.push((abs_pos + dt) as u32);
                }
                cursors[req_i] += take;
                let finished = cursors[req_i] == eff.len();
                wave_segs.push((req_i, slot, abs_pos, wave_toks, take, finished));
                wave_toks += take;
            }
            if wave_toks == 0 {
                break;
            }
            seg_offsets.push(wave_toks as u32);

            if wave_idx > 0 {
                // Ensure previous wave finished reading pinned host staging buffers before reuse.
                self.stream.synchronize()?;
            }
            wave_idx += 1;

            let n_segs = wave_segs.len();
            let single_seg = (n_segs == 1).then(|| (wave_segs[0].1, wave_segs[0].2 as u32));

            let mut wave_max_end = 0usize;
            for &(_, _, abs_pos, _, take, _) in &wave_segs {
                wave_max_end = wave_max_end.max(abs_pos + take);
            }
            let use_sparse = kpool > 0 && wave_max_end > dense_limit;
            let (max_blocks, scores_ptr, top_ptr) = if use_sparse {
                let n_top = (cfg.indexer_top_k / kpool).max(1);
                let mb = (wave_max_end / kpool + 1)
                    .max(n_top + 1)
                    .max(64)
                    .next_power_of_two();
                let scores_tok = if single_seg.is_some() && mb > 4096 {
                    wave_toks.min(QWEN4_BATCH_INDEXER_SUBTILE_TOK)
                } else {
                    wave_toks
                };
                let (sp, tp, reallocated) = self.scratch.ensure_indexer_scratch_subtiled(
                    &self.device,
                    &self.stream,
                    scores_tok,
                    wave_toks,
                    mb,
                    n_top,
                )?;
                if reallocated {
                    self.batch_graphs.clear();
                }
                (mb as u32, sp, tp)
            } else {
                (0, 0, 0)
            };

            self.scratch.host_tok_ids.write_pod(&flat_toks)?;
            self.scratch.tok_ids.upload_from_pinned_async(
                &self.stream,
                &self.scratch.host_tok_ids,
                wave_toks * 4,
            )?;

            // Collect packed vision embedding patches & per-wave 3D M-RoPE coordinates if any
            // segment in this wave belongs to a multimodal request.
            let mut packed_vis_patches: Vec<(usize, &[f32])> = Vec::new();
            let wave_has_mrope = any_vision_req
                && wave_segs
                    .iter()
                    .any(|&(req_i, _, _, _, _, _)| req_mrope_3d[req_i].is_some());
            if wave_has_mrope {
                for &(req_i, slot, abs_pos, tok_off, take, _) in &wave_segs {
                    let vis_spans = reqs[req_i].2;
                    if !vis_spans.is_empty() {
                        let seg_end = abs_pos + take;
                        for sp in vis_spans {
                            let sp_start = sp.token_offset;
                            let sp_end = sp.token_offset + sp.n_tokens;
                            let ov_lo = abs_pos.max(sp_start);
                            let ov_hi = seg_end.min(sp_end);
                            if ov_lo < ov_hi {
                                let src_tok = ov_lo - sp_start;
                                let dst_wave_tok = tok_off + (ov_lo - abs_pos);
                                let n_copy = ov_hi - ov_lo;
                                packed_vis_patches.push((
                                    dst_wave_tok,
                                    &sp.embeds[src_tok * d..(src_tok + n_copy) * d],
                                ));
                            }
                        }
                    }
                    if let Some(pos_3d) = req_mrope_3d[req_i].as_ref() {
                        flat_mrope_3d
                            .extend_from_slice(&pos_3d[abs_pos * 3..(abs_pos + take) * 3]);
                    } else {
                        let delta = self.slot_mrope_deltas_host[slot];
                        for dt in 0..take {
                            let p = ((abs_pos + dt) as i32 + delta).max(0);
                            flat_mrope_3d.push(p);
                            flat_mrope_3d.push(p);
                            flat_mrope_3d.push(p);
                        }
                    }
                }
                if self.mrope_pos_cap < wave_toks {
                    let cap = wave_toks.max(2048).next_power_of_two();
                    self.mrope_pos_3d = Some(self.device.alloc_uninit(
                        cap * 3 * std::mem::size_of::<i32>(),
                        Some("q4b_mrope_pos3d"),
                    )?);
                    self.mrope_pos_cap = cap;
                }
                if let Some(buf) = self.mrope_pos_3d.as_ref() {
                    buf.upload_pod_async(&self.stream, &flat_mrope_3d)?;
                }
                self.mrope_pos_len = (wave_toks as u32) | q4a::Q4A_MROPE_BY_TOK_FLAG;
            } else {
                self.mrope_pos_len = 0;
            }

            let ragged = if single_seg.is_none() {
                self.scratch.host_batch_slots.write_pod(&flat_slots)?;
                self.scratch.batch_slots.upload_from_pinned_async(
                    &self.stream,
                    &self.scratch.host_batch_slots,
                    wave_toks * 4,
                )?;
                self.scratch.host_batch_pos.write_pod(&flat_pos)?;
                self.scratch.batch_pos.upload_from_pinned_async(
                    &self.stream,
                    &self.scratch.host_batch_pos,
                    wave_toks * 4,
                )?;
                self.scratch.host_seg_slots.write_pod(&seg_slots)?;
                self.scratch.seg_slots_dev.upload_from_pinned_async(
                    &self.stream,
                    &self.scratch.host_seg_slots,
                    n_segs * 4,
                )?;
                self.scratch.host_seg_offsets.write_pod(&seg_offsets)?;
                self.scratch.seg_offsets_dev.upload_from_pinned_async(
                    &self.stream,
                    &self.scratch.host_seg_offsets,
                    (n_segs + 1) * 4,
                )?;
                self.scratch.host_seg_start_pos.write_pod(&seg_start_pos)?;
                self.scratch.seg_start_pos_dev.upload_from_pinned_async(
                    &self.stream,
                    &self.scratch.host_seg_start_pos,
                    n_segs * 4,
                )?;
                Some(RaggedPrefillMeta {
                    seg_slots_ptr: self.scratch.seg_slots_dev.dev_ptr(),
                    seg_offsets_ptr: self.scratch.seg_offsets_dev.dev_ptr(),
                    seg_start_pos_ptr: self.scratch.seg_start_pos_dev.dev_ptr(),
                    n_segs: n_segs as u32,
                })
            } else {
                None
            };

            // Gather PLE embeddings per segment into contiguous scratch.ple_emb[tok_off..].
            if let (Some(pg), Some(hist), Some(hasher), Some(ple_emb)) = (
                self.weights.ple_gpu(),
                self.ple_hist.as_ref(),
                self.ple_hasher.as_ref(),
                self.scratch.ple_emb.as_ref(),
            ) {
                let ple_dim = hasher.output_dim();
                for &(_, slot, abs_pos, tok_off, take, _) in &wave_segs {
                    hist.copy_d2d_async(
                        (slot * self.ple_hist_slot_elems + abs_pos) * 4,
                        self.scratch.tok_ids.dev_ptr() + (tok_off * 4) as u64,
                        take * 4,
                        &self.stream,
                    )?;
                    self.kernels.qwen4_ple_gather(
                        &self.stream,
                        pg.table_dev,
                        pg.ggml_type,
                        pg.row_bytes,
                        pg.n_rows,
                        hasher.head_dim() as u32,
                        hasher.n_heads() as u32,
                        hasher.heads_per_ngram as u32,
                        hasher.ngram_size as u32,
                        hasher.eos_token_id,
                        pg.params.dev_ptr(),
                        hist.dev_ptr() + (slot * self.ple_hist_slot_elems * 4) as u64,
                        0,
                        abs_pos as u32,
                        take as u32,
                        pg.scale,
                        ple_emb.dev_ptr() + (tok_off * ple_dim * 4) as u64,
                    )?;
                }
            } else if let Some(hasher) = &self.ple_hasher {
                let ple_dim = hasher.output_dim();
                let host_buf = self.scratch.host_ple.as_mut().unwrap();
                let dev_buf = self.scratch.ple_emb.as_ref().unwrap();
                let total_elems = wave_toks * ple_dim;
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(host_buf.raw_mut_ptr() as *mut f32, total_elems)
                };
                for &(_, slot, abs_pos, tok_off, take, _) in &wave_segs {
                    gather_ple_rows_parallel(
                        hasher,
                        self.weights.gguf(),
                        &self.slot_history[slot],
                        abs_pos,
                        take,
                        &mut dst[tok_off * ple_dim..(tok_off + take) * ple_dim],
                    )?;
                }
                dev_buf.upload_from_pinned_async(&self.stream, host_buf, total_elems * 4)?;
            }

            let attn_splits = if wave_toks <= 16 && wave_max_end > 256 {
                Self::attn_splits_for_toks(
                    wave_toks,
                    self.batch_bucket_for_pos(wave_max_end.saturating_sub(1)),
                )
            } else {
                1
            };

            self.encode_layers_with_mode_packed_vis(
                wave_toks as u32,
                single_seg,
                ragged,
                attn_splits,
                if use_sparse { 0 } else { wave_toks as u32 },
                max_blocks,
                scores_ptr,
                top_ptr,
                &[],
                &packed_vis_patches,
            )?;

            if capture_final_hidden {
                let hid_buf = self.scratch.decide_hidden_dev.as_ref().unwrap();
                for &(req_i, _, _, tok_off, take, finished) in &wave_segs {
                    if finished {
                        let src_cur =
                            self.scratch.cur.dev_ptr() + ((tok_off + take - 1) * d_bytes) as u64;
                        hid_buf.copy_d2d_async(req_i * d_bytes, src_cur, d_bytes, &self.stream)?;
                    }
                }
            }

            for &(_, slot, abs_pos, _, take, _) in &wave_segs {
                self.slot_lens[slot] = abs_pos + take;
            }
            if populate_mtp && !any_vision_req && self.has_batch_mtp() && max_end <= 16_384 {
                self.populate_mtp_from_packed_wave(&wave_segs, &flat_toks)?;
            } else if let Some(bm) = self.batch_mtp.as_mut() {
                for &(_, slot, _, _, _, _) in &wave_segs {
                    bm.slot_ready[slot] = false;
                    bm.slot_pending_toks[slot].clear();
                }
            }
            self.last_prefill_chunk_len = wave_toks;
        }
        self.mrope_pos_len = 0;
        Ok(())
    }

    /// Packed ragged batch prefill + ONE batched GPU L2 sampling / greedy LM Head across all `N`
    /// admitted pure-text OR multimodal slots! Supports mixed greedy, `temp > 0`, and `json_schema`!
    pub fn prefill_slots_packed_vision_sampled(
        &mut self,
        reqs: &[(usize, &[u32], &[Qwen4ImageSpan], usize)],
        params: &[Q4aSampleParam],
        masks: &[Option<&[u32]>],
        chunk_size: usize,
    ) -> Result<Vec<u32>> {
        if reqs.is_empty() {
            return Ok(Vec::new());
        }
        let n_req = reqs.len();
        if params.len() != n_req || masks.len() != n_req {
            return Err(EngineError::InvalidArgument(
                "prefill_slots_packed_vision_sampled: params/masks len mismatch".into(),
            ));
        }
        self.prefill_slots_packed_vision_core_ext(reqs, chunk_size, true, true)?;
        let (l2_ptr, _) = self.scratch.ensure_l2_logits(&self.device)?;

        let any_mask = masks.iter().any(Option::is_some);
        let mut params_adj = params.to_vec();
        let mask_ptr = if any_mask {
            let (mp, re) = self.scratch.ensure_logit_masks(&self.device)?;
            if re {
                self.batch_graphs.clear();
            }
            let mw = self.scratch.mask_words;
            let dst = unsafe {
                std::slice::from_raw_parts_mut(
                    self.scratch
                        .host_logit_masks
                        .as_mut()
                        .unwrap()
                        .raw_mut_ptr() as *mut u32,
                    n_req * mw,
                )
            };
            for (i, mopt) in masks.iter().enumerate() {
                if let Some(mwords) = mopt {
                    let row = &mut dst[i * mw..(i + 1) * mw];
                    let cw = mwords.len().min(mw);
                    row[..cw].copy_from_slice(&mwords[..cw]);
                    if cw < mw {
                        row[cw..].fill(0);
                    }
                    params_adj[i].mask_row = i as i32;
                } else {
                    params_adj[i].mask_row = -1;
                }
            }
            self.scratch
                .logit_masks_dev
                .as_ref()
                .unwrap()
                .upload_from_pinned_async(
                    &self.stream,
                    self.scratch.host_logit_masks.as_ref().unwrap(),
                    n_req * mw * 4,
                )?;
            mp
        } else {
            for p in &mut params_adj {
                p.mask_row = -1;
            }
            0
        };

        self.scratch.host_sample_params.write_pod(&params_adj)?;
        self.scratch.sample_params_dev.upload_from_pinned_async(
            &self.stream,
            &self.scratch.host_sample_params,
            n_req * std::mem::size_of::<Q4aSampleParam>(),
        )?;
        let hid_ptr = self.scratch.decide_hidden_dev.as_ref().unwrap().dev_ptr();
        Self::encode_lm_head_l2_sampled(
            &self.weights,
            &self.kernels,
            &self.stream,
            hid_ptr,
            n_req,
            l2_ptr,
            self.scratch.sample_params_dev.dev_ptr(),
            mask_ptr,
            self.scratch.mask_words as u32,
            0,
            self.scratch.out_tokens.dev_ptr(),
        )?;
        self.scratch.out_tokens.download_to_pinned_async(
            &self.stream,
            &mut self.scratch.host_out_tokens,
            n_req * 4,
        )?;
        self.stream.synchronize()?;
        Ok(self.scratch.host_out_tokens.read_pod_vec::<u32>(n_req)?)
    }

    /// True Interleaved Chunked Prefill: advances ONE packed ragged wave across `1..=N` prefilling
    /// slots (`total chunk tokens <= max_chunk_budget`), sampling first tokens ONLY for slots with
    /// `is_final == true`. Returns `(slot, Option<first_tok>, tap_tok_off, chunk_len)` per request so
    /// the scheduler can interleave decode steps between long-prompt chunks AND prime Batch DFlash2!
    pub fn prefill_slots_chunk_step(
        &mut self,
        reqs: &[(usize, &[u32], &[Qwen4ImageSpan], usize, bool)],
        params: &[Q4aSampleParam],
        masks: &[Option<&[u32]>],
    ) -> Result<Vec<(usize, Option<u32>, usize, usize)>> {
        if reqs.is_empty() {
            return Ok(Vec::new());
        }
        let n_req = reqs.len();
        if params.len() != n_req || masks.len() != n_req {
            return Err(EngineError::InvalidArgument(
                "prefill_slots_chunk_step: params/masks len mismatch".into(),
            ));
        }
        let total_toks: usize = reqs.iter().map(|r| r.1.len()).sum();
        if !self.dflash_tap_layers.is_empty() {
            self.ensure_dflash_taps_capacity(total_toks)?;
        }
        let core_reqs: Vec<(usize, &[u32], &[Qwen4ImageSpan], usize)> = reqs
            .iter()
            .map(|&(slot, toks, spans, start_pos, _)| (slot, toks, spans, start_pos))
            .collect();
        let any_final = reqs.iter().any(|r| r.4);
        self.prefill_slots_packed_vision_core_ext(
            &core_reqs,
            total_toks.max(1),
            any_final,
            true,
        )?;

        let mut tap_offs = Vec::with_capacity(n_req);
        let mut cur_off = 0usize;
        for r in reqs {
            tap_offs.push((r.0, cur_off, r.1.len()));
            cur_off += r.1.len();
        }

        if !any_final {
            self.stream.synchronize()?;
            return Ok(tap_offs
                .into_iter()
                .map(|(slot, off, len)| (slot, None, off, len))
                .collect());
        }

        let (l2_ptr, _) = self.scratch.ensure_l2_logits(&self.device)?;
        let any_mask = masks.iter().enumerate().any(|(i, m)| reqs[i].4 && m.is_some());
        let mut params_adj = params.to_vec();
        let mask_ptr = if any_mask {
            let (mp, re) = self.scratch.ensure_logit_masks(&self.device)?;
            if re {
                self.batch_graphs.clear();
            }
            let mw = self.scratch.mask_words;
            let dst = unsafe {
                std::slice::from_raw_parts_mut(
                    self.scratch
                        .host_logit_masks
                        .as_mut()
                        .unwrap()
                        .raw_mut_ptr() as *mut u32,
                    n_req * mw,
                )
            };
            for (i, mopt) in masks.iter().enumerate() {
                if reqs[i].4 {
                    if let Some(mwords) = mopt {
                        let row = &mut dst[i * mw..(i + 1) * mw];
                        let cw = mwords.len().min(mw);
                        row[..cw].copy_from_slice(&mwords[..cw]);
                        if cw < mw {
                            row[cw..].fill(0);
                        }
                        params_adj[i].mask_row = i as i32;
                    } else {
                        params_adj[i].mask_row = -1;
                    }
                } else {
                    params_adj[i].mask_row = -1;
                }
            }
            self.scratch
                .logit_masks_dev
                .as_ref()
                .unwrap()
                .upload_from_pinned_async(
                    &self.stream,
                    self.scratch.host_logit_masks.as_ref().unwrap(),
                    n_req * mw * 4,
                )?;
            mp
        } else {
            for p in &mut params_adj {
                p.mask_row = -1;
            }
            0
        };

        self.scratch.host_sample_params.write_pod(&params_adj)?;
        self.scratch.sample_params_dev.upload_from_pinned_async(
            &self.stream,
            &self.scratch.host_sample_params,
            n_req * std::mem::size_of::<Q4aSampleParam>(),
        )?;
        let hid_ptr = self.scratch.decide_hidden_dev.as_ref().unwrap().dev_ptr();
        Self::encode_lm_head_l2_sampled(
            &self.weights,
            &self.kernels,
            &self.stream,
            hid_ptr,
            n_req,
            l2_ptr,
            self.scratch.sample_params_dev.dev_ptr(),
            mask_ptr,
            self.scratch.mask_words as u32,
            0,
            self.scratch.out_tokens.dev_ptr(),
        )?;
        self.scratch.out_tokens.download_to_pinned_async(
            &self.stream,
            &mut self.scratch.host_out_tokens,
            n_req * 4,
        )?;
        self.stream.synchronize()?;
        let sampled = self.scratch.host_out_tokens.read_pod_vec::<u32>(n_req)?;
        Ok(tap_offs
            .into_iter()
            .enumerate()
            .map(|(i, (slot, off, len))| {
                (slot, if reqs[i].4 { Some(sampled[i]) } else { None }, off, len)
            })
            .collect())
    }

    /// Packed ragged batch prefill + ONE batched GPU L2 sampling / greedy LM Head across all `N`
    /// admitted pure-text slots!
    pub fn prefill_slots_packed_sampled(
        &mut self,
        reqs: &[(usize, &[u32], usize)],
        params: &[Q4aSampleParam],
        masks: &[Option<&[u32]>],
        chunk_size: usize,
    ) -> Result<Vec<u32>> {
        let vis_reqs: Vec<(usize, &[u32], &[Qwen4ImageSpan], usize)> = reqs
            .iter()
            .map(|&(slot, toks, start_pos)| (slot, toks, &[][..], start_pos))
            .collect();
        self.prefill_slots_packed_vision_sampled(&vis_reqs, params, masks, chunk_size)
    }

    /// Packed ragged batch prefill + ONE batched greedy LM Head across all `N` slots.
    pub fn prefill_slots_packed_greedy(
        &mut self,
        reqs: &[(usize, &[u32], usize)],
        chunk_size: usize,
    ) -> Result<Vec<u32>> {
        if reqs.is_empty() {
            return Ok(Vec::new());
        }
        let n_req = reqs.len();
        self.prefill_slots_packed_core(reqs, chunk_size, true)?;
        let hid_ptr = self.scratch.decide_hidden_dev.as_ref().unwrap().dev_ptr();
        if n_req <= 16 {
            Self::encode_lm_head_argmax(
                &self.weights,
                &self.kernels,
                &self.stream,
                &self.scratch,
                hid_ptr,
                n_req as u32,
            )?;
        } else {
            let (l2_ptr, _) = self.scratch.ensure_l2_logits(&self.device)?;
            Self::encode_lm_head_l2_sampled(
                &self.weights,
                &self.kernels,
                &self.stream,
                hid_ptr,
                n_req,
                l2_ptr,
                0,
                0,
                0,
                0,
                self.scratch.out_tokens.dev_ptr(),
            )?;
        }
        self.scratch.out_tokens.download_to_pinned_async(
            &self.stream,
            &mut self.scratch.host_out_tokens,
            n_req * 4,
        )?;
        self.stream.synchronize()?;
        Ok(self.scratch.host_out_tokens.read_pod_vec::<u32>(n_req)?)
    }

    // -----------------------------------------------------------------------
    // Native `0-Decode` Decision Engine (`POST /v1/decide`)
    // -----------------------------------------------------------------------

    /// Evaluates a batch of `0-Decode` decision requests in parallel:
    /// 1. Coalesced CoW + GDN Prefix Cache lookup (cold leader prefills shared system rubric ONCE).
    /// 2. Packed Ragged Batch Prefill of all `N` user payloads in ONE 40-layer Tensor-Core pass
    ///    (with a `<0.05 ms` D2D cascade backup right before `<think></think>` when enabled).
    /// 3. ONE batched Tensor-Core `LM Head` + exact `248,320`-vocab GPU `LogSumExp` / entropy /
    ///    margin calibration (`q4a::decide_probs`).
    pub fn decide_slots_batch(
        &mut self,
        inputs: &[Qwen4DecideSlotInput<'_>],
    ) -> Result<Vec<(Q4aDecideResult, usize)>> {
        if inputs.is_empty() {
            return Ok(Vec::new());
        }
        let _fast_gemm = FastNtokGemmGuard::for_dim(self.weights.config().hidden_size);
        let n_req = inputs.len();
        if n_req > self.max_batch {
            return Err(EngineError::InvalidArgument(format!(
                "decide batch {n_req} exceeds max_batch={}",
                self.max_batch
            )));
        }
        self.warmup()?;
        let cfg = self.weights.config().clone();
        let d = cfg.hidden_size;
        let d_bytes = d * 4;
        self.scratch.ensure_decide_buffers(&self.device, d)?;
        let (l2_ptr, _) = self.scratch.ensure_l2_logits(&self.device)?;

        let decide_hidden_ptr = self.scratch.decide_hidden_dev.as_ref().unwrap().dev_ptr();
        let mut cached_lens = vec![0usize; n_req];
        let mut cursors = vec![0usize; n_req];
        let mut specs_vec = Vec::with_capacity(n_req);

        // Phase 0: Content-Hash Multimodal & Text Radix Prefix Cache lookup + cold-leader rubric fill.
        for (i, inp) in inputs.iter().enumerate() {
            let slot = inp.slot;
            if inp.prompt.is_empty() {
                return Err(EngineError::InvalidArgument(format!(
                    "decide request {i} has empty prompt"
                )));
            }
            self.reset_slot(slot)?;
            let first_vision_tok = inp
                .vision_spans
                .iter()
                .map(|s| s.token_offset)
                .min()
                .unwrap_or(inp.prompt.len())
                .min(inp.prompt.len());
            let max_match = if inp.allow_cascade && inp.rollback_tokens > 0 {
                inp.prompt.len().saturating_sub(inp.rollback_tokens)
            } else {
                inp.prompt.len().saturating_sub(1)
            };
            let cache_key = if inp.vision_spans.is_empty() {
                None
            } else {
                Some(build_qwen4_prefix_cache_key_spans(
                    inp.prompt,
                    inp.vision_spans,
                ))
            };
            let key_slice = cache_key.as_deref().unwrap_or(inp.prompt);
            let mut cursor = self.match_prefix_cache_keyed(slot, key_slice, max_match)?;
            cached_lens[i] = cursor;

            let safe_limit = max_match.min(first_vision_tok);
            let eff_anchor = inp.radix_anchor.min(safe_limit);
            if cursor == 0 && eff_anchor >= 32 && self.prefix_cache.is_enabled() {
                self.prefill_slot_no_head_at(slot, &inp.prompt[..eff_anchor], 0, 1024)?;
                self.save_prefix_cache(slot, &inp.prompt[..eff_anchor])?;
                cursor = eff_anchor;
            }
            cursors[i] = cursor;
            specs_vec.push(inp.spec);
        }

        let any_cascade = inputs.iter().any(|inp| {
            inp.allow_cascade
                && inp.rollback_tokens > 0
                && inp.rollback_tokens < inp.prompt.len()
        });

        if n_req >= 2 && packed_prefill_enabled() {
            if any_cascade {
                // Phase 1: Pack ALL pre-rollback segments (BOTH text AND multimodal 3D M-RoPE!)
                // into ONE ragged Tensor-Core pass, then snapshot `<0.05 ms` cascade backup.
                let mut stage1_reqs: Vec<(usize, &[u32], &[Qwen4ImageSpan], usize)> = Vec::new();
                let mut cascade_slots: Vec<usize> = Vec::new();
                for (i, inp) in inputs.iter().enumerate() {
                    let is_cascade = inp.allow_cascade
                        && inp.rollback_tokens > 0
                        && inp.rollback_tokens < inp.prompt.len();
                    if is_cascade {
                        let split_at = inp.prompt.len() - inp.rollback_tokens;
                        if cursors[i] < split_at {
                            stage1_reqs.push((
                                inp.slot,
                                &inp.prompt[cursors[i]..split_at],
                                inp.vision_spans,
                                cursors[i],
                            ));
                            cursors[i] = split_at;
                        }
                        cascade_slots.push(inp.slot);
                    }
                }
                if !stage1_reqs.is_empty() {
                    self.prefill_slots_packed_vision_core(&stage1_reqs, 1024, false)?;
                }
                for slot in cascade_slots {
                    self.save_cascade_backup(slot)?;
                }
            }

            // Phase 2 (or single-phase when !any_cascade): Pack ALL `n_req` remaining payloads
            // (images, videos, AND text!) into ONE ragged 40-layer Tensor-Core pass, writing every
            // request's final hidden state directly into `decide_hidden_dev[i]`!
            let mut stage2_reqs: Vec<(usize, &[u32], &[Qwen4ImageSpan], usize)> =
                Vec::with_capacity(n_req);
            for (i, inp) in inputs.iter().enumerate() {
                let c = cursors[i].min(inp.prompt.len().saturating_sub(1));
                stage2_reqs.push((inp.slot, &inp.prompt[c..], inp.vision_spans, c));
            }
            self.prefill_slots_packed_vision_core(&stage2_reqs, 1024, true)?;
        } else {
            // Single-request or BATCH_EXACT=1 serial path (supports both text and multimodal!).
            for (i, inp) in inputs.iter().enumerate() {
                let slot = inp.slot;
                let mut cursor = cursors[i];
                if inp.allow_cascade
                    && inp.rollback_tokens > 0
                    && inp.rollback_tokens < inp.prompt.len()
                {
                    let split_at = inp.prompt.len() - inp.rollback_tokens;
                    if cursor < split_at {
                        if !inp.vision_spans.is_empty() {
                            self.prefill_slot_vision_no_head_at(
                                slot,
                                &inp.prompt[cursor..split_at],
                                inp.vision_spans,
                                cursor,
                                1024,
                            )?;
                        } else {
                            self.prefill_slot_no_head_at(
                                slot,
                                &inp.prompt[cursor..split_at],
                                cursor,
                                1024,
                            )?;
                        }
                        cursor = split_at;
                    }
                    self.save_cascade_backup(slot)?;
                    self.prefill_slot_no_head_at(slot, &inp.prompt[cursor..], cursor, 1024)?;
                } else if cursor < inp.prompt.len() {
                    if !inp.vision_spans.is_empty() {
                        self.prefill_slot_vision_no_head_at(
                            slot,
                            &inp.prompt[cursor..],
                            inp.vision_spans,
                            cursor,
                            1024,
                        )?;
                    } else {
                        self.prefill_slot_no_head_at(slot, &inp.prompt[cursor..], cursor, 1024)?;
                    }
                }
                let last_chunk_len = self.last_prefill_chunk_len.max(1);
                let src_last_cur =
                    self.scratch.cur.dev_ptr() + ((last_chunk_len - 1) * d_bytes) as u64;
                self.scratch
                    .decide_hidden_dev
                    .as_ref()
                    .unwrap()
                    .copy_d2d_async(i * d_bytes, src_last_cur, d_bytes, &self.stream)?;
            }
        }

        // Upload decision specs and run batched Tensor-Core LM Head + exact 248K LogSumExp in L2-warm chunks!
        let host_specs = self.scratch.host_decide_specs.as_mut().unwrap();
        host_specs.write_pod(&specs_vec)?;
        let specs_bytes = n_req * std::mem::size_of::<Q4aDecideSpec>();
        self.scratch
            .decide_specs_dev
            .as_ref()
            .unwrap()
            .upload_from_pinned_async(&self.stream, host_specs, specs_bytes)?;

        let specs_dev_ptr = self.scratch.decide_specs_dev.as_ref().unwrap().dev_ptr();
        let results_dev_ptr = self.scratch.decide_results_dev.as_ref().unwrap().dev_ptr();
        let spec_sz = std::mem::size_of::<Q4aDecideSpec>() as u64;
        let res_sz = std::mem::size_of::<Q4aDecideResult>() as u64;

        let mut off = 0usize;
        while off < n_req {
            let chunk = (n_req - off).min(QWEN4_L2_LOGITS_CHUNK);
            Self::encode_lm_head_logits_slice(
                &self.weights,
                &self.kernels,
                &self.stream,
                decide_hidden_ptr + (off * d_bytes) as u64,
                chunk as u32,
                l2_ptr,
            )?;
            q4a::decide_probs(
                &self.stream,
                l2_ptr,
                specs_dev_ptr + (off as u64) * spec_sz,
                results_dev_ptr + (off as u64) * res_sz,
                chunk as u32,
                cfg.vocab_size as u32,
            )?;
            off += chunk;
        }

        let res_bytes = n_req * std::mem::size_of::<Q4aDecideResult>();
        self.scratch
            .decide_results_dev
            .as_ref()
            .unwrap()
            .download_to_pinned_async(
                &self.stream,
                self.scratch.host_decide_results.as_mut().unwrap(),
                res_bytes,
            )?;
        self.stream.synchronize()?;

        let results = self
            .scratch
            .host_decide_results
            .as_ref()
            .unwrap()
            .read_pod_vec::<Q4aDecideResult>(n_req)?;
        Ok(results.into_iter().zip(cached_lens).collect())
    }

    // -----------------------------------------------------------------------
    // Batched Continuous Decode (`C = 1..=128`, CUDA Graphs + GPU L2 Sampling)
    // -----------------------------------------------------------------------

    #[allow(clippy::type_complexity)]
    fn prepare_batch_step(
        &mut self,
        active: &[(usize, u32)],
    ) -> Result<(Vec<usize>, usize, u32, usize, u32, u64, u64)> {
        let n_active = active.len();
        let mut max_pos = 0usize;
        for &(slot, _) in active {
            if slot >= self.max_batch {
                return Err(EngineError::InvalidArgument(format!(
                    "slot {slot} out of range (max_batch={})",
                    self.max_batch
                )));
            }
            let pos = self.slot_lens[slot];
            max_pos = max_pos.max(pos);
            self.qsa_pool
                .ensure_slot_writable(&self.stream, slot, pos, pos + 1)?;
        }
        self.ensure_ple_hist_capacity(max_pos + 32)?;
        self.qsa_pool.sync_page_table_async(&self.stream)?;

        let exact = batch_exact_for_dim(self.weights.config().hidden_size);
        let bucket = self.batch_bucket_for_pos(max_pos);
        let slot_sparse = |pos: usize| -> bool {
            if exact {
                self.batch_bucket_for_pos(pos) == 3
            } else {
                bucket == 3
            }
        };
        let mut order: Vec<usize> = (0..n_active).collect();
        if exact {
            order.sort_by_key(|&i| slot_sparse(self.slot_lens[active[i].0]));
        }
        let n_dense = order
            .iter()
            .filter(|&&i| !slot_sparse(self.slot_lens[active[i].0]))
            .count();
        let use_sparse = n_dense < n_active;

        let mut tok_ids = Vec::with_capacity(n_active);
        let mut slots_u32 = Vec::with_capacity(n_active);
        let mut pos_u32 = Vec::with_capacity(n_active);
        for &i in &order {
            let (slot, tok) = active[i];
            let pos = self.slot_lens[slot];
            tok_ids.push(tok);
            slots_u32.push(slot as u32);
            pos_u32.push(pos as u32);
            self.slot_history[slot].push(tok);
        }

        self.scratch.host_tok_ids.write_pod(&tok_ids)?;
        self.scratch.tok_ids.upload_from_pinned_async(
            &self.stream,
            &self.scratch.host_tok_ids,
            n_active * 4,
        )?;
        self.scratch.host_batch_slots.write_pod(&slots_u32)?;
        self.scratch.batch_slots.upload_from_pinned_async(
            &self.stream,
            &self.scratch.host_batch_slots,
            n_active * 4,
        )?;
        self.scratch.host_batch_pos.write_pod(&pos_u32)?;
        self.scratch.batch_pos.upload_from_pinned_async(
            &self.stream,
            &self.scratch.host_batch_pos,
            n_active * 4,
        )?;

        if self.ple_hist.is_none() || self.weights.ple_gpu().is_none() {
            if let Some(hasher) = &self.ple_hasher {
                let ple_dim = hasher.output_dim();
                let host_buf = self.scratch.host_ple.as_mut().unwrap();
                let dev_buf = self.scratch.ple_emb.as_ref().unwrap();
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(
                        host_buf.raw_mut_ptr() as *mut f32,
                        n_active * ple_dim,
                    )
                };
                for (b, &i) in order.iter().enumerate() {
                    let slot = active[i].0;
                    let pos = self.slot_lens[slot];
                    hasher.gather_ple_rows_f32(
                        self.weights.gguf(),
                        &self.slot_history[slot],
                        pos,
                        1,
                        &mut dst[b * ple_dim..(b + 1) * ple_dim],
                    )?;
                }
                dev_buf.upload_from_pinned_async(&self.stream, host_buf, n_active * ple_dim * 4)?;
            }
        }

        let attn_splits = Self::attn_splits_for_toks(n_active, bucket);
        let (max_blocks, scores_ptr, top_ptr, mb_key) = if use_sparse {
            let cfg = self.weights.config();
            let kpool = self.kpool().max(1);
            let n_top = (cfg.indexer_top_k / kpool).max(1);
            let mb = ((max_pos + 1) / kpool + 1)
                .max(n_top + 1)
                .max(64)
                .next_power_of_two();
            let (sp, tp, reallocated) = self.scratch.ensure_indexer_scratch(
                &self.device,
                &self.stream,
                n_active - n_dense,
                mb,
                n_top,
            )?;
            if reallocated {
                self.batch_graphs.clear();
            }
            (mb as u32, sp, tp, mb.trailing_zeros() as usize)
        } else {
            (0, 0, 0, 0)
        };
        let splits_and_mb_key = ((attn_splits as usize) << 6) | mb_key;

        Ok((
            order,
            n_dense,
            attn_splits,
            splits_and_mb_key,
            max_blocks,
            scores_ptr,
            top_ptr,
        ))
    }

    /// Runs one greedy batched decode step across `active` slots (`C = 1..=128`, CUDA-Graph captured!).
    pub fn step_batch(&mut self, active: &[(usize, u32)]) -> Result<BatchStepOutput> {
        let _fast_gemm = FastNtokGemmGuard::for_dim(self.weights.config().hidden_size);
        let n_active = active.len();
        if n_active == 0 {
            return Ok(BatchStepOutput {
                slot_tokens: Vec::new(),
                gpu_ms: 0.0,
                wall_ms: 0.0,
            });
        }
        if n_active > self.max_batch {
            return Err(EngineError::InvalidArgument(format!(
                "active batch {n_active} exceeds max_batch={}",
                self.max_batch
            )));
        }

        let wall_start = Instant::now();
        self.warmup()?;

        let (order, n_dense, attn_splits, splits_key, max_blocks, scores_ptr, top_ptr) =
            self.prepare_batch_step(active)?;

        let l2_ptr = if n_active > 16 {
            let (p, re) = self.scratch.ensure_l2_logits(&self.device)?;
            if re {
                self.batch_graphs.clear();
            }
            p
        } else {
            0
        };

        self.scratch.ev_start.record(&self.stream)?;
        let key = (n_active, n_dense, splits_key, 0u8);
        let captured_graph = !self.batch_graphs.contains_key(&key);
        self.last_plain_was_capture = captured_graph;
        if captured_graph {
            GraphCapture::begin(&self.stream)?;
            let res = (|| -> Result<()> {
                self.encode_layers(
                    n_active as u32,
                    None,
                    attn_splits,
                    n_dense as u32,
                    max_blocks,
                    scores_ptr,
                    top_ptr,
                )?;
                if n_active <= 16 {
                    Self::encode_lm_head_argmax(
                        &self.weights,
                        &self.kernels,
                        &self.stream,
                        &self.scratch,
                        self.scratch.cur.dev_ptr(),
                        n_active as u32,
                    )?;
                } else {
                    Self::encode_lm_head_l2_sampled(
                        &self.weights,
                        &self.kernels,
                        &self.stream,
                        self.scratch.cur.dev_ptr(),
                        n_active,
                        l2_ptr,
                        0,
                        0,
                        0,
                        0,
                        self.scratch.out_tokens.dev_ptr(),
                    )?;
                }
                Ok(())
            })();
            match res {
                Ok(()) => {
                    let exec = GraphCapture::end_instantiate(&self.stream)?;
                    self.batch_graphs.insert(key, exec);
                }
                Err(e) => {
                    let _ = GraphCapture::end_instantiate(&self.stream);
                    return Err(e);
                }
            }
        }
        self.batch_graphs.get(&key).unwrap().launch(&self.stream)?;

        self.scratch.out_tokens.download_to_pinned_async(
            &self.stream,
            &mut self.scratch.host_out_tokens,
            n_active * 4,
        )?;
        self.scratch.ev_end.record(&self.stream)?;
        self.stream.synchronize()?;

        let gpu_ms = CudaEvent::elapsed_ms(&self.scratch.ev_start, &self.scratch.ev_end)?;
        let out_toks = self.scratch.host_out_tokens.read_pod_vec::<u32>(n_active)?;
        let mut by_input = vec![0u32; n_active];
        let mut row_of_input = vec![0usize; n_active];
        for (b, &i) in order.iter().enumerate() {
            by_input[i] = out_toks[b];
            row_of_input[i] = b;
        }
        let preserve_mtp = self.adaptive_mtp.is_calibrating_plain(n_active);
        let hc_bytes = self.weights.config().hc_dim() * 4;
        let mut copied_mtp = false;
        let mut slot_tokens = Vec::with_capacity(n_active);
        for (i, &(slot, tok_in)) in active.iter().enumerate() {
            let old_len = self.slot_lens[slot];
            self.slot_lens[slot] = old_len + 1;
            if let Some(bm) = self.batch_mtp.as_mut() {
                if preserve_mtp
                    && bm.slot_ready[slot]
                    && old_len >= 1
                    && bm.slot_pending_toks[slot].len() < QWEN4_BATCH_MTP_MAX_K
                {
                    let j = bm.slot_pending_toks[slot].len();
                    let dst_off = (slot * QWEN4_BATCH_MTP_MAX_K + j) * hc_bytes;
                    let last_src = bm.slot_last_res_hc.dev_ptr() + (slot * hc_bytes) as u64;
                    bm.slot_pending_res_hc
                        .copy_d2d_async(dst_off, last_src, hc_bytes, &self.stream)?;
                    bm.slot_pending_toks[slot].push((old_len - 1, tok_in));
                    let new_src =
                        self.scratch.res_hc.dev_ptr() + (row_of_input[i] * hc_bytes) as u64;
                    bm.slot_last_res_hc
                        .copy_d2d_async(slot * hc_bytes, new_src, hc_bytes, &self.stream)?;
                    copied_mtp = true;
                } else {
                    bm.slot_ready[slot] = false;
                    bm.slot_pending_toks[slot].clear();
                }
            }
            slot_tokens.push((slot, by_input[i]));
        }
        if copied_mtp {
            self.stream.synchronize()?;
        }

        Ok(BatchStepOutput {
            slot_tokens,
            gpu_ms,
            wall_ms: wall_start.elapsed().as_secs_f64() * 1000.0,
        })
    }

    // -----------------------------------------------------------------------
    // Batched Layer-40 MTP Speculative Decode (`C = 2..=8`, Zero-Replay Checkpoints!)
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn encode_mtp_layer_batch(
        &mut self,
        n_tok: u32,
        h_in_ptr: u64,
        tok_ids_ptr: u64,
        slot_single: Option<(usize, u32)>,
        ragged: Option<RaggedPrefillMeta>,
        max_pos: usize,
        run_head: bool,
    ) -> Result<()> {
        let _mtp = self
            .weights
            .mtp
            .as_ref()
            .ok_or_else(|| EngineError::Unsupported("missing MTP weights".into()))?;
        let mtp_layer_bufs = self
            .qsa_pool
            .mtp_layer
            .as_ref()
            .ok_or_else(|| EngineError::Unsupported("missing MTP paged KV pool".into()))?;
        let eh_concat = self
            .batch_mtp
            .as_ref()
            .ok_or_else(|| EngineError::Unsupported("missing batch MTP state".into()))?
            .mtp_eh_concat
            .dev_ptr();
        let cfg = self.weights.config().clone();
        let hc = cfg.hc_count as u32;
        let d = cfg.hidden_size as u32;

        let kpool = mtp_layer_bufs.compress_ratio;
        let dense_limit = if kpool > 0 {
            cfg.indexer_top_k + kpool - 1
        } else {
            usize::MAX
        };
        let use_sparse = kpool > 0 && (max_pos + 1) > dense_limit;
        let (max_blocks, scores_ptr, top_ptr) = if use_sparse {
            let n_top = (cfg.indexer_top_k / kpool).max(1);
            let mb = ((max_pos + 1) / kpool + 1)
                .max(n_top + 1)
                .max(64)
                .next_power_of_two();
            let (sp, tp, reallocated) = self.scratch.ensure_indexer_scratch(
                &self.device,
                &self.stream,
                n_tok as usize,
                mb,
                n_top,
            )?;
            if reallocated {
                self.batch_graphs.clear();
            }
            (mb as u32, sp, tp)
        } else {
            (0, 0, 0)
        };
        let attn_splits = if n_tok <= 16 && max_pos > 256 {
            Self::attn_splits_for_toks(n_tok as usize, self.batch_bucket_for_pos(max_pos))
        } else {
            1
        };

        let mtp = self.weights.mtp.as_ref().unwrap();
        let mtp_layer_bufs = self.qsa_pool.mtp_layer.as_ref().unwrap();

        Self::encode_embed(
            &self.weights,
            &self.kernels,
            &self.stream,
            tok_ids_ptr,
            n_tok,
            self.scratch.embd.dev_ptr(),
        )?;
        self.kernels.qwen4_mtp_eh_concat(
            &self.stream,
            self.scratch.embd.dev_ptr(),
            h_in_ptr,
            mtp.enorm.dev_ptr(),
            mtp.hnorm.dev_ptr(),
            n_tok,
            hc,
            d,
            cfg.rms_norm_eps,
            eh_concat,
        )?;
        mtp.eh_proj.encode_gemm(
            &self.kernels,
            &self.stream,
            eh_concat,
            n_tok * hc,
            self.scratch.res_hc.dev_ptr(),
        )?;

        let base_res_ptr = self.scratch.res_hc.dev_ptr();
        let alt_res_ptr = self.scratch.res_hc_alt.dev_ptr();
        let mut active_res_ptr = base_res_ptr;
        let other_res = |p: u64| if p == base_res_ptr { alt_res_ptr } else { base_res_ptr };

        let attn_out_ptr = other_res(active_res_ptr);
        if Self::encode_hc_pre_mix(
            &mtp.layer.hc_attn,
            &cfg,
            &self.kernels,
            &self.stream,
            &self.scratch,
            active_res_ptr,
            attn_out_ptr,
            self.scratch.hc_inject.dev_ptr(),
            self.scratch.hc_inject.dev_ptr(),
            n_tok,
            true,
            false,
        )? {
            active_res_ptr = attn_out_ptr;
        }

        let Qwen4AttentionWeights::Qsa(qsa_w) = &mtp.layer.attn else {
            return Err(EngineError::Unsupported("MTP layer must use QSA".into()));
        };
        let tp_mtp_attn = if let (Some(peer), Some(tp_s)) =
            (self.weights.tp_peer(), self.scratch.tp.as_ref())
        {
            if peer.symmetric_tp2 {
                let is_batched = slot_single.is_none();
                let ragged_meta = ragged.map(|r| {
                    (
                        r.seg_slots_ptr,
                        r.seg_offsets_ptr,
                        r.seg_start_pos_ptr,
                        r.n_segs,
                    )
                });
                tp_s.sync_batch_step_meta(
                    &self.stream,
                    self.qsa_pool.page_table_ptr(),
                    if is_batched {
                        self.scratch.batch_pos.dev_ptr()
                    } else {
                        0
                    },
                    if is_batched {
                        self.scratch.batch_slots.dev_ptr()
                    } else {
                        0
                    },
                    n_tok,
                    ragged_meta,
                    0,
                )?;
                tp_s.dispatch_batch_attn_start(
                    peer,
                    None,
                    &cfg,
                    &self.kernels,
                    &self.stream,
                    self.scratch.cur.dev_ptr(),
                    n_tok,
                    slot_single,
                    ragged.map(|r| r.n_segs),
                    0,
                    attn_splits,
                    if use_sparse { 0 } else { n_tok },
                    max_blocks,
                    run_head,
                )?
            } else {
                false
            }
        } else {
            false
        };
        Self::encode_qsa_layer(
            qsa_w,
            mtp_layer_bufs,
            self.qsa_pool.kv_bits,
            self.qsa_pool.page_table_ptr(),
            self.qsa_pool.max_pages_per_slot as u32,
            slot_single,
            ragged,
            attn_splits,
            if use_sparse { 0 } else { n_tok },
            max_blocks,
            scores_ptr,
            top_ptr,
            &cfg,
            &self.kernels,
            &self.stream,
            &self.scratch,
            n_tok,
            0,
            0,
            self.slot_mrope_deltas.dev_ptr(),
        )?;
        if tp_mtp_attn {
            self.scratch
                .tp
                .as_ref()
                .unwrap()
                .dispatch_attn_peer_finish(&self.stream, self.scratch.block_out.dev_ptr(), n_tok)?;
        }

        if !run_head {
            return Ok(());
        }

        let fuse_post = qwen4_fuse_postnorm_enabled();
        let mut pending_post = false;
        if fuse_post {
            pending_post = true;
        } else {
            self.kernels.qwen4_hc_post_combine(
                &self.stream,
                active_res_ptr,
                self.scratch.block_out.dev_ptr(),
                self.scratch.hc_inject.dev_ptr(),
                n_tok,
                hc,
                d,
            )?;
        }

        let ffn_out_ptr = other_res(active_res_ptr);
        if Self::encode_hc_pre_mix(
            &mtp.layer.hc_ffn,
            &cfg,
            &self.kernels,
            &self.stream,
            &self.scratch,
            active_res_ptr,
            ffn_out_ptr,
            self.scratch.hc_inject.dev_ptr(),
            self.scratch.hc_inject.dev_ptr(),
            n_tok,
            true,
            pending_post,
        )? {
            active_res_ptr = ffn_out_ptr;
        }
        pending_post = false;

        Self::encode_moe(
            &mtp.layer.moe,
            &cfg,
            &self.kernels,
            &self.stream,
            &self.scratch,
            self.weights.tp_peer(),
            n_tok,
        )?;
        if fuse_post {
            pending_post = true;
        } else {
            self.kernels.qwen4_hc_post_combine(
                &self.stream,
                active_res_ptr,
                self.scratch.block_out.dev_ptr(),
                self.scratch.hc_inject.dev_ptr(),
                n_tok,
                hc,
                d,
            )?;
        }

        let head_out_ptr = other_res(active_res_ptr);
        if Self::encode_hc_pre_mix(
            &mtp.hc_head,
            &cfg,
            &self.kernels,
            &self.stream,
            &self.scratch,
            active_res_ptr,
            head_out_ptr,
            self.scratch.hc_inject.dev_ptr(),
            self.scratch.hc_inject.dev_ptr(),
            n_tok,
            false,
            pending_post,
        )? {
            active_res_ptr = head_out_ptr;
        }
        if active_res_ptr != base_res_ptr {
            self.scratch.res_hc.copy_d2d_async(
                0,
                active_res_ptr,
                (n_tok as usize) * cfg.hc_dim() * 4,
                &self.stream,
            )?;
        }
        Ok(())
    }

    fn populate_mtp_from_single_chunk(
        &mut self,
        slot: usize,
        abs_pos: usize,
        chunk: &[u32],
    ) -> Result<()> {
        if chunk.is_empty() || self.batch_mtp.is_none() {
            return Ok(());
        }
        let hc_bytes = self.weights.config().hc_dim() * 4;
        let max_sub = (QWEN4_BATCH_MTP_MAX_SLOTS * (QWEN4_BATCH_MTP_MAX_K + 1)).max(32);

        // Snapshot scratch.res_hc (overwrite-protected because encode_mtp_layer_batch uses res_hc!)
        // Process in sub-batches of up to `max_sub` tokens.
        let chunk_len = chunk.len();
        let saved_res = self
            .device
            .alloc_uninit(chunk_len * hc_bytes, Some("q4b_mtp_pf_h"))?;
        saved_res.copy_d2d_async(
            0,
            self.scratch.res_hc.dev_ptr(),
            chunk_len * hc_bytes,
            &self.stream,
        )?;

        let prev_h_ptr = self.batch_mtp.as_ref().unwrap().slot_last_res_hc.dev_ptr()
            + (slot * hc_bytes) as u64;
        let mtp_h_in = Arc::clone(&self.batch_mtp.as_ref().unwrap().mtp_h_in);

        let mut pairs_done = 0usize;
        let total_pairs = if abs_pos == 0 {
            chunk_len.saturating_sub(1)
        } else {
            chunk_len
        };
        while pairs_done < total_pairs {
            let take = (total_pairs - pairs_done).min(max_sub);
            let mut toks_sub = Vec::with_capacity(take);
            let sub_start_pos = if abs_pos == 0 {
                pairs_done
            } else {
                abs_pos - 1 + pairs_done
            };
            for k in 0..take {
                let p = pairs_done + k;
                let (src_ptr, tok_id) = if abs_pos == 0 {
                    (saved_res.dev_ptr() + (p * hc_bytes) as u64, chunk[p + 1])
                } else if p == 0 {
                    (prev_h_ptr, chunk[0])
                } else {
                    (saved_res.dev_ptr() + ((p - 1) * hc_bytes) as u64, chunk[p])
                };
                mtp_h_in.copy_d2d_async(k * hc_bytes, src_ptr, hc_bytes, &self.stream)?;
                toks_sub.push(tok_id);
            }
            self.scratch.host_tok_ids.write_pod(&toks_sub)?;
            self.scratch.tok_ids.upload_from_pinned_async(
                &self.stream,
                &self.scratch.host_tok_ids,
                take * 4,
            )?;
            self.encode_mtp_layer_batch(
                take as u32,
                mtp_h_in.dev_ptr(),
                self.scratch.tok_ids.dev_ptr(),
                Some((slot, sub_start_pos as u32)),
                None,
                sub_start_pos + take - 1,
                false,
            )?;
            self.stream.synchronize()?;
            pairs_done += take;
        }

        let bm = self.batch_mtp.as_mut().unwrap();
        bm.slot_last_res_hc.copy_d2d_async(
            slot * hc_bytes,
            saved_res.dev_ptr() + ((chunk_len - 1) * hc_bytes) as u64,
            hc_bytes,
            &self.stream,
        )?;
        bm.slot_ready[slot] = true;
        bm.slot_pending_toks[slot].clear();
        self.stream.synchronize()?;
        Ok(())
    }

    fn populate_mtp_from_packed_wave(
        &mut self,
        wave_segs: &[(usize, usize, usize, usize, usize, bool)],
        flat_toks: &[u32],
    ) -> Result<()> {
        if wave_segs.is_empty() || self.batch_mtp.is_none() {
            return Ok(());
        }
        let hc_bytes = self.weights.config().hc_dim() * 4;
        let max_sub = (QWEN4_BATCH_MTP_MAX_SLOTS * (QWEN4_BATCH_MTP_MAX_K + 1)).max(32);
        let saved_res = self
            .device
            .alloc_uninit(flat_toks.len() * hc_bytes, Some("q4b_mtp_pfw_h"))?;
        saved_res.copy_d2d_async(
            0,
            self.scratch.res_hc.dev_ptr(),
            flat_toks.len() * hc_bytes,
            &self.stream,
        )?;
        let mtp_h_in = Arc::clone(&self.batch_mtp.as_ref().unwrap().mtp_h_in);

        for &(_, slot, abs_pos, tok_off, take, _) in wave_segs {
            let chunk = &flat_toks[tok_off..tok_off + take];
            let prev_h_ptr = self.batch_mtp.as_ref().unwrap().slot_last_res_hc.dev_ptr()
                + (slot * hc_bytes) as u64;
            let total_pairs = if abs_pos == 0 {
                take.saturating_sub(1)
            } else {
                take
            };
            let mut pairs_done = 0usize;
            while pairs_done < total_pairs {
                let sub_take = (total_pairs - pairs_done).min(max_sub);
                let mut toks_sub = Vec::with_capacity(sub_take);
                let sub_start_pos = if abs_pos == 0 {
                    pairs_done
                } else {
                    abs_pos - 1 + pairs_done
                };
                for k in 0..sub_take {
                    let p = pairs_done + k;
                    let (src_ptr, tok_id) = if abs_pos == 0 {
                        (
                            saved_res.dev_ptr() + ((tok_off + p) * hc_bytes) as u64,
                            chunk[p + 1],
                        )
                    } else if p == 0 {
                        (prev_h_ptr, chunk[0])
                    } else {
                        (
                            saved_res.dev_ptr() + ((tok_off + p - 1) * hc_bytes) as u64,
                            chunk[p],
                        )
                    };
                    mtp_h_in.copy_d2d_async(k * hc_bytes, src_ptr, hc_bytes, &self.stream)?;
                    toks_sub.push(tok_id);
                }
                self.scratch.host_tok_ids.write_pod(&toks_sub)?;
                self.scratch.tok_ids.upload_from_pinned_async(
                    &self.stream,
                    &self.scratch.host_tok_ids,
                    sub_take * 4,
                )?;
                self.encode_mtp_layer_batch(
                    sub_take as u32,
                    mtp_h_in.dev_ptr(),
                    self.scratch.tok_ids.dev_ptr(),
                    Some((slot, sub_start_pos as u32)),
                    None,
                    sub_start_pos + sub_take - 1,
                    false,
                )?;
                self.stream.synchronize()?;
                pairs_done += sub_take;
            }
            let bm = self.batch_mtp.as_mut().unwrap();
            bm.slot_last_res_hc.copy_d2d_async(
                slot * hc_bytes,
                saved_res.dev_ptr() + ((tok_off + take - 1) * hc_bytes) as u64,
                hc_bytes,
                &self.stream,
            )?;
            bm.slot_ready[slot] = true;
            bm.slot_pending_toks[slot].clear();
        }
        self.stream.synchronize()?;
        Ok(())
    }

    /// Runs ONE lossless batched Layer-40 MTP speculative decode step across `C = 2..=8` slots,
    /// verifying `C * (k_draft + 1)` tokens in ONE packed ragged trunk pass with zero-replay
    /// in-kernel GDN/PLE checkpoints (`k_draft = 1..=2`, emitting `1..=3` bit-exact tokens/slot!).
    pub fn step_batch_mtp(
        &mut self,
        active: &[(usize, u32)],
        k_draft: usize,
    ) -> Result<BatchMtpStepOutput> {
        let wall_start = Instant::now();
        let n_active = active.len();
        if n_active == 0 {
            return Ok(BatchMtpStepOutput {
                slot_tokens: Vec::new(),
                total_drafted: 0,
                total_accepted: 0,
                gpu_ms: 0.0,
                wall_ms: 0.0,
            });
        }
        let k_draft = k_draft.clamp(1, QWEN4_BATCH_MTP_MAX_K);
        if !self.can_batch_mtp(active) {
            let out = self.step_batch(active)?;
            return Ok(BatchMtpStepOutput {
                slot_tokens: out
                    .slot_tokens
                    .into_iter()
                    .map(|(s, t)| (s, vec![t]))
                    .collect(),
                total_drafted: 0,
                total_accepted: 0,
                gpu_ms: out.gpu_ms,
                wall_ms: out.wall_ms,
            });
        }

        let _fast_gemm = FastNtokGemmGuard::for_dim(self.weights.config().hidden_size);
        self.warmup()?;
        let cfg = self.weights.config().clone();
        let d = cfg.hidden_size;
        let d_bytes = d * 4;
        let hc_bytes = cfg.hc_dim() * 4;
        let stride = k_draft + 1;

        let ple_slot_bytes = self.ple_slot_elems * 4;
        self.spec_chk.ensure_allocated(
            &self.device,
            &self.gdn_states,
            &self.ple_states,
            ple_slot_bytes,
        )?;

        let mut max_end = 0usize;
        for &(slot, _) in active {
            let pos = self.slot_lens[slot];
            let end = pos + stride + 1;
            max_end = max_end.max(end);
            self.qsa_pool
                .ensure_slot_writable(&self.stream, slot, pos, end)?;
        }
        self.ensure_ple_hist_capacity(max_end + 32)?;
        self.qsa_pool.sync_page_table_async(&self.stream)?;
        self.scratch.ensure_decide_buffers(&self.device, d)?;

        self.scratch.ev_start.record(&self.stream)?;

        // ---- Step A: Packed MTP KV refresh (for previous accepted drafts) + Draft d1 ----
        let mut mtp_toks: Vec<u32> = Vec::with_capacity(n_active * 3);
        let mut mtp_slots: Vec<u32> = Vec::with_capacity(n_active * 3);
        let mut mtp_pos: Vec<u32> = Vec::with_capacity(n_active * 3);
        let mut mtp_seg_slots: Vec<u32> = Vec::with_capacity(n_active);
        let mut mtp_seg_offs: Vec<u32> = Vec::with_capacity(n_active + 1);
        let mut mtp_seg_start: Vec<u32> = Vec::with_capacity(n_active);
        let mut draft_row_idx: Vec<usize> = Vec::with_capacity(n_active);

        let mtp_h_in = Arc::clone(&self.batch_mtp.as_ref().unwrap().mtp_h_in);
        let slot_last_h = Arc::clone(&self.batch_mtp.as_ref().unwrap().slot_last_res_hc);
        let slot_pend_h = Arc::clone(&self.batch_mtp.as_ref().unwrap().slot_pending_res_hc);
        let mut mtp_max_pos = 0usize;
        let mut any_multi_mtp = false;

        for &(slot, tok0) in active {
            let pend = self.batch_mtp.as_ref().unwrap().slot_pending_toks[slot].clone();
            let seg_off = mtp_toks.len();
            let draft_pos = self.slot_lens[slot] - 1;
            let start_p = pend.first().map_or(draft_pos, |&(p, _)| p);
            mtp_seg_slots.push(slot as u32);
            mtp_seg_offs.push(seg_off as u32);
            mtp_seg_start.push(start_p as u32);
            if !pend.is_empty() {
                any_multi_mtp = true;
            }
            for (j, &(p_pos, p_tok)) in pend.iter().enumerate() {
                let row = mtp_toks.len();
                let src_off = (slot * QWEN4_BATCH_MTP_MAX_K + j) * hc_bytes;
                mtp_h_in.copy_d2d_async(
                    row * hc_bytes,
                    slot_pend_h.dev_ptr() + src_off as u64,
                    hc_bytes,
                    &self.stream,
                )?;
                mtp_toks.push(p_tok);
                mtp_slots.push(slot as u32);
                mtp_pos.push(p_pos as u32);
                mtp_max_pos = mtp_max_pos.max(p_pos);
            }
            let d_row = mtp_toks.len();
            mtp_h_in.copy_d2d_async(
                d_row * hc_bytes,
                slot_last_h.dev_ptr() + (slot * hc_bytes) as u64,
                hc_bytes,
                &self.stream,
            )?;
            mtp_toks.push(tok0);
            mtp_slots.push(slot as u32);
            mtp_pos.push(draft_pos as u32);
            mtp_max_pos = mtp_max_pos.max(draft_pos);
            draft_row_idx.push(d_row);
        }
        mtp_seg_offs.push(mtp_toks.len() as u32);
        let n_mtp_a = mtp_toks.len();

        self.scratch.host_tok_ids.write_pod(&mtp_toks)?;
        self.scratch.tok_ids.upload_from_pinned_async(
            &self.stream,
            &self.scratch.host_tok_ids,
            n_mtp_a * 4,
        )?;
        self.scratch.host_batch_slots.write_pod(&mtp_slots)?;
        self.scratch.batch_slots.upload_from_pinned_async(
            &self.stream,
            &self.scratch.host_batch_slots,
            n_mtp_a * 4,
        )?;
        self.scratch.host_batch_pos.write_pod(&mtp_pos)?;
        self.scratch.batch_pos.upload_from_pinned_async(
            &self.stream,
            &self.scratch.host_batch_pos,
            n_mtp_a * 4,
        )?;
        let mtp_ragged = if any_multi_mtp {
            self.scratch.host_seg_slots.write_pod(&mtp_seg_slots)?;
            self.scratch.seg_slots_dev.upload_from_pinned_async(
                &self.stream,
                &self.scratch.host_seg_slots,
                n_active * 4,
            )?;
            self.scratch.host_seg_offsets.write_pod(&mtp_seg_offs)?;
            self.scratch.seg_offsets_dev.upload_from_pinned_async(
                &self.stream,
                &self.scratch.host_seg_offsets,
                (n_active + 1) * 4,
            )?;
            self.scratch.host_seg_start_pos.write_pod(&mtp_seg_start)?;
            self.scratch.seg_start_pos_dev.upload_from_pinned_async(
                &self.stream,
                &self.scratch.host_seg_start_pos,
                n_active * 4,
            )?;
            Some(RaggedPrefillMeta {
                seg_slots_ptr: self.scratch.seg_slots_dev.dev_ptr(),
                seg_offsets_ptr: self.scratch.seg_offsets_dev.dev_ptr(),
                seg_start_pos_ptr: self.scratch.seg_start_pos_dev.dev_ptr(),
                n_segs: n_active as u32,
            })
        } else {
            None
        };

        self.encode_mtp_layer_batch(
            n_mtp_a as u32,
            mtp_h_in.dev_ptr(),
            self.scratch.tok_ids.dev_ptr(),
            None,
            mtp_ragged,
            mtp_max_pos,
            true,
        )?;

        let draft_cur_ptr = if any_multi_mtp {
            let dst = self.scratch.decide_hidden_dev.as_ref().unwrap();
            for (i, &r) in draft_row_idx.iter().enumerate() {
                dst.copy_d2d_async(
                    i * d_bytes,
                    self.scratch.cur.dev_ptr() + (r * d_bytes) as u64,
                    d_bytes,
                    &self.stream,
                )?;
            }
            dst.dev_ptr()
        } else {
            self.scratch.cur.dev_ptr()
        };
        if k_draft >= 2 {
            let h_draft = Arc::clone(&self.batch_mtp.as_ref().unwrap().mtp_h_draft);
            for (i, &r) in draft_row_idx.iter().enumerate() {
                h_draft.copy_d2d_async(
                    i * hc_bytes,
                    self.scratch.res_hc.dev_ptr() + (r * hc_bytes) as u64,
                    hc_bytes,
                    &self.stream,
                )?;
            }
        }
        Self::encode_lm_head_argmax(
            &self.weights,
            &self.kernels,
            &self.stream,
            &self.scratch,
            draft_cur_ptr,
            n_active as u32,
        )?;
        self.scratch.out_tokens.download_to_pinned_async(
            &self.stream,
            &mut self.scratch.host_out_tokens,
            n_active * 4,
        )?;
        self.stream.synchronize()?;
        let d1_toks = self.scratch.host_out_tokens.read_pod_vec::<u32>(n_active)?;

        // ---- Step B (optional k_draft == 2): Draft d2 from (h_mtp1, d1) ----
        let d2_toks = if k_draft >= 2 {
            let mut slots2 = Vec::with_capacity(n_active);
            let mut pos2 = Vec::with_capacity(n_active);
            let mut mp2 = 0usize;
            for &(slot, _) in active {
                let p = self.slot_lens[slot];
                slots2.push(slot as u32);
                pos2.push(p as u32);
                mp2 = mp2.max(p);
            }
            self.scratch.host_tok_ids.write_pod(&d1_toks)?;
            self.scratch.tok_ids.upload_from_pinned_async(
                &self.stream,
                &self.scratch.host_tok_ids,
                n_active * 4,
            )?;
            self.scratch.host_batch_slots.write_pod(&slots2)?;
            self.scratch.batch_slots.upload_from_pinned_async(
                &self.stream,
                &self.scratch.host_batch_slots,
                n_active * 4,
            )?;
            self.scratch.host_batch_pos.write_pod(&pos2)?;
            self.scratch.batch_pos.upload_from_pinned_async(
                &self.stream,
                &self.scratch.host_batch_pos,
                n_active * 4,
            )?;
            let h_draft_ptr = self.batch_mtp.as_ref().unwrap().mtp_h_draft.dev_ptr();
            self.encode_mtp_layer_batch(
                n_active as u32,
                h_draft_ptr,
                self.scratch.tok_ids.dev_ptr(),
                None,
                None,
                mp2,
                true,
            )?;
            Self::encode_lm_head_argmax(
                &self.weights,
                &self.kernels,
                &self.stream,
                &self.scratch,
                self.scratch.cur.dev_ptr(),
                n_active as u32,
            )?;
            self.scratch.out_tokens.download_to_pinned_async(
                &self.stream,
                &mut self.scratch.host_out_tokens,
                n_active * 4,
            )?;
            self.stream.synchronize()?;
            self.scratch.host_out_tokens.read_pod_vec::<u32>(n_active)?
        } else {
            Vec::new()
        };

        // ---- Step C: Packed Ragged Trunk Verify of C * (k_draft + 1) tokens WITH in-kernel checkpoints! ----
        let n_ver = n_active * stride;
        let mut flat_toks = Vec::with_capacity(n_ver);
        let mut flat_slots = Vec::with_capacity(n_ver);
        let mut flat_pos = Vec::with_capacity(n_ver);
        let mut seg_slots = Vec::with_capacity(n_active);
        let mut seg_offs = Vec::with_capacity(n_active + 1);
        let mut seg_start = Vec::with_capacity(n_active);
        let mut ver_max_end = 0usize;

        for (i, &(slot, tok0)) in active.iter().enumerate() {
            let p0 = self.slot_lens[slot];
            seg_slots.push(slot as u32);
            seg_offs.push((i * stride) as u32);
            seg_start.push(p0 as u32);
            flat_toks.push(tok0);
            flat_slots.push(slot as u32);
            flat_pos.push(p0 as u32);
            self.slot_history[slot].push(tok0);

            flat_toks.push(d1_toks[i]);
            flat_slots.push(slot as u32);
            flat_pos.push((p0 + 1) as u32);
            self.slot_history[slot].push(d1_toks[i]);

            if k_draft >= 2 {
                flat_toks.push(d2_toks[i]);
                flat_slots.push(slot as u32);
                flat_pos.push((p0 + 2) as u32);
                self.slot_history[slot].push(d2_toks[i]);
            }
            ver_max_end = ver_max_end.max(p0 + stride);
        }
        seg_offs.push(n_ver as u32);

        self.scratch.host_tok_ids.write_pod(&flat_toks)?;
        self.scratch.tok_ids.upload_from_pinned_async(
            &self.stream,
            &self.scratch.host_tok_ids,
            n_ver * 4,
        )?;
        self.scratch.host_batch_slots.write_pod(&flat_slots)?;
        self.scratch.batch_slots.upload_from_pinned_async(
            &self.stream,
            &self.scratch.host_batch_slots,
            n_ver * 4,
        )?;
        self.scratch.host_batch_pos.write_pod(&flat_pos)?;
        self.scratch.batch_pos.upload_from_pinned_async(
            &self.stream,
            &self.scratch.host_batch_pos,
            n_ver * 4,
        )?;
        self.scratch.host_seg_slots.write_pod(&seg_slots)?;
        self.scratch.seg_slots_dev.upload_from_pinned_async(
            &self.stream,
            &self.scratch.host_seg_slots,
            n_active * 4,
        )?;
        self.scratch.host_seg_offsets.write_pod(&seg_offs)?;
        self.scratch.seg_offsets_dev.upload_from_pinned_async(
            &self.stream,
            &self.scratch.host_seg_offsets,
            (n_active + 1) * 4,
        )?;
        self.scratch.host_seg_start_pos.write_pod(&seg_start)?;
        self.scratch.seg_start_pos_dev.upload_from_pinned_async(
            &self.stream,
            &self.scratch.host_seg_start_pos,
            n_active * 4,
        )?;

        if let (Some(pg), Some(hist), Some(hasher), Some(ple_emb)) = (
            self.weights.ple_gpu(),
            self.ple_hist.as_ref(),
            self.ple_hasher.as_ref(),
            self.scratch.ple_emb.as_ref(),
        ) {
            let ple_dim = hasher.output_dim();
            for (i, &(slot, _)) in active.iter().enumerate() {
                let p0 = self.slot_lens[slot];
                let tok_off = i * stride;
                hist.copy_d2d_async(
                    (slot * self.ple_hist_slot_elems + p0) * 4,
                    self.scratch.tok_ids.dev_ptr() + (tok_off * 4) as u64,
                    stride * 4,
                    &self.stream,
                )?;
                self.kernels.qwen4_ple_gather(
                    &self.stream,
                    pg.table_dev,
                    pg.ggml_type,
                    pg.row_bytes,
                    pg.n_rows,
                    hasher.head_dim() as u32,
                    hasher.n_heads() as u32,
                    hasher.heads_per_ngram as u32,
                    hasher.ngram_size as u32,
                    hasher.eos_token_id,
                    pg.params.dev_ptr(),
                    hist.dev_ptr() + (slot * self.ple_hist_slot_elems * 4) as u64,
                    0,
                    p0 as u32,
                    stride as u32,
                    pg.scale,
                    ple_emb.dev_ptr() + (tok_off * ple_dim * 4) as u64,
                )?;
            }
        } else if let Some(hasher) = &self.ple_hasher {
            let ple_dim = hasher.output_dim();
            let host_buf = self.scratch.host_ple.as_mut().unwrap();
            let dev_buf = self.scratch.ple_emb.as_ref().unwrap();
            let total_elems = n_ver * ple_dim;
            let dst = unsafe {
                std::slice::from_raw_parts_mut(host_buf.raw_mut_ptr() as *mut f32, total_elems)
            };
            for (i, &(slot, _)) in active.iter().enumerate() {
                let p0 = self.slot_lens[slot];
                let tok_off = i * stride;
                gather_ple_rows_parallel(
                    hasher,
                    self.weights.gguf(),
                    &self.slot_history[slot],
                    p0,
                    stride,
                    &mut dst[tok_off * ple_dim..(tok_off + stride) * ple_dim],
                )?;
            }
            dev_buf.upload_from_pinned_async(&self.stream, host_buf, total_elems * 4)?;
        }

        let kpool = self.kpool();
        let dense_limit = if kpool > 0 {
            cfg.indexer_top_k + kpool - 1
        } else {
            usize::MAX
        };
        let use_sparse = kpool > 0 && ver_max_end > dense_limit;
        let (max_blocks, scores_ptr, top_ptr) = if use_sparse {
            let n_top = (cfg.indexer_top_k / kpool).max(1);
            let mb = (ver_max_end / kpool + 1)
                .max(n_top + 1)
                .max(64)
                .next_power_of_two();
            let (sp, tp, reallocated) = self.scratch.ensure_indexer_scratch(
                &self.device,
                &self.stream,
                n_ver,
                mb,
                n_top,
            )?;
            if reallocated {
                self.batch_graphs.clear();
            }
            (mb as u32, sp, tp)
        } else {
            (0, 0, 0)
        };
        let attn_splits = if n_ver <= 16 && ver_max_end > 256 {
            Self::attn_splits_for_toks(
                n_ver,
                self.batch_bucket_for_pos(ver_max_end.saturating_sub(1)),
            )
        } else {
            1
        };

        let ragged_ver = RaggedPrefillMeta {
            seg_slots_ptr: self.scratch.seg_slots_dev.dev_ptr(),
            seg_offsets_ptr: self.scratch.seg_offsets_dev.dev_ptr(),
            seg_start_pos_ptr: self.scratch.seg_start_pos_dev.dev_ptr(),
            n_segs: n_active as u32,
        };
        self.encode_layers_with_mode_packed_vis_chk(
            n_ver as u32,
            None,
            Some(ragged_ver),
            attn_splits,
            if use_sparse { 0 } else { n_ver as u32 },
            max_blocks,
            scores_ptr,
            top_ptr,
            &[],
            &[],
            k_draft as u32,
        )?;

        let verify_res_hc = Arc::clone(&self.batch_mtp.as_ref().unwrap().verify_res_hc);
        verify_res_hc.copy_d2d_async(
            0,
            self.scratch.res_hc.dev_ptr(),
            n_ver * hc_bytes,
            &self.stream,
        )?;

        if n_ver <= 16 {
            Self::encode_lm_head_argmax(
                &self.weights,
                &self.kernels,
                &self.stream,
                &self.scratch,
                self.scratch.cur.dev_ptr(),
                n_ver as u32,
            )?;
        } else {
            let (l2_ptr, _) = self.scratch.ensure_l2_logits(&self.device)?;
            Self::encode_lm_head_l2_sampled(
                &self.weights,
                &self.kernels,
                &self.stream,
                self.scratch.cur.dev_ptr(),
                n_ver,
                l2_ptr,
                0,
                0,
                0,
                0,
                self.scratch.out_tokens.dev_ptr(),
            )?;
        }
        self.scratch.out_tokens.download_to_pinned_async(
            &self.stream,
            &mut self.scratch.host_out_tokens,
            n_ver * 4,
        )?;
        self.stream.synchronize()?;
        let target_toks = self.scratch.host_out_tokens.read_pod_vec::<u32>(n_ver)?;

        // ---- Step D: Per-Slot Exact Acceptance + 0.02 ms Zero-Replay Checkpoint Rollback! ----
        let mut slot_tokens: Vec<(usize, Vec<u32>)> = Vec::with_capacity(n_active);
        let mut total_accepted = 0usize;

        for (seg_i, &(slot, _)) in active.iter().enumerate() {
            let base = seg_i * stride;
            let old_len = self.slot_lens[slot];
            let y0 = target_toks[base];
            let mut accepted = vec![y0];
            let mut n_draft_acc = 0usize;
            if y0 == d1_toks[seg_i] {
                n_draft_acc = 1;
                let y1 = target_toks[base + 1];
                accepted.push(y1);
                if k_draft >= 2 && y1 == d2_toks[seg_i] {
                    n_draft_acc = 2;
                    accepted.push(target_toks[base + 2]);
                }
            }
            total_accepted += n_draft_acc;
            let n_committed = 1 + n_draft_acc;

            // Zero-replay D2D checkpoint restore ONLY for slots that rejected >= 1 draft!
            if n_draft_acc < k_draft {
                let chk_idx = seg_i * k_draft + n_draft_acc;
                for (il, gdn_opt) in self.gdn_states.iter().enumerate() {
                    if let Some(gdn) = gdn_opt {
                        let cb = gdn.conv_slot_bytes();
                        let sb = gdn.ssm_slot_bytes();
                        let c_src = self.spec_chk.chk_gdn_conv[il].as_ref().unwrap().dev_ptr()
                            + (chk_idx * cb) as u64;
                        let s_src = self.spec_chk.chk_gdn_ssm[il].as_ref().unwrap().dev_ptr()
                            + (chk_idx * sb) as u64;
                        gdn.conv_state
                            .copy_d2d_async(slot * cb, c_src, cb, &self.stream)?;
                        gdn.ssm_state
                            .copy_d2d_async(slot * sb, s_src, sb, &self.stream)?;
                    }
                }
                for (il, ple_opt) in self.ple_states.iter().enumerate() {
                    if let Some(ple) = ple_opt {
                        if ple_slot_bytes > 0 {
                            let p_src = self.spec_chk.chk_ple_conv[il].as_ref().unwrap().dev_ptr()
                                + (chk_idx * ple_slot_bytes) as u64;
                            ple.copy_d2d_async(
                                slot * ple_slot_bytes,
                                p_src,
                                ple_slot_bytes,
                                &self.stream,
                            )?;
                        }
                    }
                }
                if let Some(tp_s) = self.scratch.tp.as_ref() {
                    tp_s.rollback_batch_slot_checkpoint(&self.stream, slot, chk_idx)?;
                }
            }

            // Truncate slot_history back to exact committed length.
            self.slot_history[slot].truncate(old_len + n_committed);
            self.slot_lens[slot] = old_len + n_committed;

            // Update slot_last_res_hc & queue pending MTP KV refreshes for any accepted drafts!
            let bm = self.batch_mtp.as_mut().unwrap();
            bm.slot_last_res_hc.copy_d2d_async(
                slot * hc_bytes,
                verify_res_hc.dev_ptr() + ((base + n_committed - 1) * hc_bytes) as u64,
                hc_bytes,
                &self.stream,
            )?;
            bm.slot_pending_toks[slot].clear();
            for j in 0..n_draft_acc {
                let dst_off = (slot * QWEN4_BATCH_MTP_MAX_K + j) * hc_bytes;
                bm.slot_pending_res_hc.copy_d2d_async(
                    dst_off,
                    verify_res_hc.dev_ptr() + ((base + j) * hc_bytes) as u64,
                    hc_bytes,
                    &self.stream,
                )?;
                let d_tok = if j == 0 {
                    d1_toks[seg_i]
                } else {
                    d2_toks[seg_i]
                };
                bm.slot_pending_toks[slot].push((old_len + j, d_tok));
            }
            slot_tokens.push((slot, accepted));
        }

        self.scratch.ev_end.record(&self.stream)?;
        self.stream.synchronize()?;
        let gpu_ms = CudaEvent::elapsed_ms(&self.scratch.ev_start, &self.scratch.ev_end)?;

        Ok(BatchMtpStepOutput {
            slot_tokens,
            total_drafted: n_active * k_draft,
            total_accepted,
            gpu_ms,
            wall_ms: wall_start.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// Generalized ragged multi-slot speculative verification (`Batch DFlash2 C = 2..=16`) using
    /// variable-`k_i` (`0..=7`) per-slot ragged verification and in-kernel GDN/PLE checkpoints
    /// (`C * max_k <= QWEN4_BATCH_SPEC_MAX_CHECKPOINTS`)! Zero `min_k` straggler truncation:
    /// high-confidence slots verify up to `7` drafts while low-confidence slots verify `0..=2`
    /// drafts in the same Tensor-Core ragged pass!
    pub fn step_batch_spec_verify(
        &mut self,
        active: &[(usize, u32, Vec<u32>)],
        per_slot_masks: Option<&[Vec<Option<&[u32]>>]>,
    ) -> Result<BatchSpecVerifyOutput> {
        let wall_start = Instant::now();
        let n_active = active.len();
        if n_active == 0 {
            return Ok(BatchSpecVerifyOutput {
                slot_tokens: Vec::new(),
                slot_verify_starts: Vec::new(),
                slot_tap_offsets: Vec::new(),
                total_drafted: 0,
                total_accepted: 0,
                gpu_ms: 0.0,
                wall_ms: 0.0,
            });
        }
        let max_k = active.iter().map(|a| a.2.len()).max().unwrap_or(0);
        let total_drafted: usize = active.iter().map(|a| a.2.len()).sum();
        if max_k == 0 || n_active * max_k > QWEN4_BATCH_SPEC_MAX_CHECKPOINTS {
            return Err(EngineError::InvalidArgument(format!(
                "step_batch_spec_verify: invalid n_active={n_active}, max_k={max_k} (max C*max_k={QWEN4_BATCH_SPEC_MAX_CHECKPOINTS})"
            )));
        }

        let _fast_gemm = FastNtokGemmGuard::for_dim(self.weights.config().hidden_size);
        self.warmup()?;
        let cfg = self.weights.config().clone();
        let n_ver = n_active + total_drafted;
        let ple_slot_bytes = self.ple_slot_elems * 4;
        self.spec_chk.ensure_allocated_for(
            &self.device,
            &self.gdn_states,
            &self.ple_states,
            ple_slot_bytes,
            n_active * max_k,
        )?;
        self.ensure_scratch_capacity(n_ver)?;
        if !self.dflash_tap_layers.is_empty() {
            self.ensure_dflash_taps_capacity(n_ver)?;
        }

        let mut max_end = 0usize;
        for &(slot, _, ref drafts) in active {
            let seg_len = 1 + drafts.len();
            let pos = self.slot_lens[slot];
            let end = pos + seg_len + 1;
            max_end = max_end.max(end);
            self.qsa_pool
                .ensure_slot_writable(&self.stream, slot, pos, end)?;
        }
        self.ensure_ple_hist_capacity(max_end + 32)?;
        self.qsa_pool.sync_page_table_async(&self.stream)?;
        self.scratch.ev_start.record(&self.stream)?;

        let mut flat_toks = Vec::with_capacity(n_ver);
        let mut flat_slots = Vec::with_capacity(n_ver);
        let mut flat_pos = Vec::with_capacity(n_ver);
        let mut seg_slots = Vec::with_capacity(n_active);
        let mut seg_offs = Vec::with_capacity(n_active + 1);
        let mut seg_start = Vec::with_capacity(n_active);
        let mut ver_max_end = 0usize;
        let mut slot_verify_starts = Vec::with_capacity(n_active);
        let mut slot_tap_offsets = Vec::with_capacity(n_active);

        for (slot, tok0, drafts) in active.iter() {
            let slot = *slot;
            let p0 = self.slot_lens[slot];
            let tok_off = flat_toks.len();
            let seg_len = 1 + drafts.len();
            slot_verify_starts.push((slot, p0));
            slot_tap_offsets.push((slot, tok_off));
            seg_slots.push(slot as u32);
            seg_offs.push(tok_off as u32);
            seg_start.push(p0 as u32);

            flat_toks.push(*tok0);
            flat_slots.push(slot as u32);
            flat_pos.push(p0 as u32);
            self.slot_history[slot].push(*tok0);
            for (j, &dt) in drafts.iter().enumerate() {
                flat_toks.push(dt);
                flat_slots.push(slot as u32);
                flat_pos.push((p0 + 1 + j) as u32);
                self.slot_history[slot].push(dt);
            }
            ver_max_end = ver_max_end.max(p0 + seg_len);
        }
        seg_offs.push(n_ver as u32);

        self.scratch.host_tok_ids.write_pod(&flat_toks)?;
        self.scratch.tok_ids.upload_from_pinned_async(
            &self.stream,
            &self.scratch.host_tok_ids,
            n_ver * 4,
        )?;
        self.scratch.host_batch_slots.write_pod(&flat_slots)?;
        self.scratch.batch_slots.upload_from_pinned_async(
            &self.stream,
            &self.scratch.host_batch_slots,
            n_ver * 4,
        )?;
        self.scratch.host_batch_pos.write_pod(&flat_pos)?;
        self.scratch.batch_pos.upload_from_pinned_async(
            &self.stream,
            &self.scratch.host_batch_pos,
            n_ver * 4,
        )?;
        self.scratch.host_seg_slots.write_pod(&seg_slots)?;
        self.scratch.seg_slots_dev.upload_from_pinned_async(
            &self.stream,
            &self.scratch.host_seg_slots,
            n_active * 4,
        )?;
        self.scratch.host_seg_offsets.write_pod(&seg_offs)?;
        self.scratch.seg_offsets_dev.upload_from_pinned_async(
            &self.stream,
            &self.scratch.host_seg_offsets,
            (n_active + 1) * 4,
        )?;
        self.scratch.host_seg_start_pos.write_pod(&seg_start)?;
        self.scratch.seg_start_pos_dev.upload_from_pinned_async(
            &self.stream,
            &self.scratch.host_seg_start_pos,
            n_active * 4,
        )?;

        if let (Some(pg), Some(hist), Some(hasher), Some(ple_emb)) = (
            self.weights.ple_gpu(),
            self.ple_hist.as_ref(),
            self.ple_hasher.as_ref(),
            self.scratch.ple_emb.as_ref(),
        ) {
            let ple_dim = hasher.output_dim();
            for (i, &(slot, _, ref drafts)) in active.iter().enumerate() {
                let p0 = self.slot_lens[slot];
                let tok_off = seg_offs[i] as usize;
                let seg_len = 1 + drafts.len();
                hist.copy_d2d_async(
                    (slot * self.ple_hist_slot_elems + p0) * 4,
                    self.scratch.tok_ids.dev_ptr() + (tok_off * 4) as u64,
                    seg_len * 4,
                    &self.stream,
                )?;
                self.kernels.qwen4_ple_gather(
                    &self.stream,
                    pg.table_dev,
                    pg.ggml_type,
                    pg.row_bytes,
                    pg.n_rows,
                    hasher.head_dim() as u32,
                    hasher.n_heads() as u32,
                    hasher.heads_per_ngram as u32,
                    hasher.ngram_size as u32,
                    hasher.eos_token_id,
                    pg.params.dev_ptr(),
                    hist.dev_ptr() + (slot * self.ple_hist_slot_elems * 4) as u64,
                    0,
                    p0 as u32,
                    seg_len as u32,
                    pg.scale,
                    ple_emb.dev_ptr() + (tok_off * ple_dim * 4) as u64,
                )?;
            }
        } else if let Some(hasher) = &self.ple_hasher {
            let ple_dim = hasher.output_dim();
            let host_buf = self.scratch.host_ple.as_mut().unwrap();
            let dev_buf = self.scratch.ple_emb.as_ref().unwrap();
            let total_elems = n_ver * ple_dim;
            let dst = unsafe {
                std::slice::from_raw_parts_mut(host_buf.raw_mut_ptr() as *mut f32, total_elems)
            };
            for (i, &(slot, _, ref drafts)) in active.iter().enumerate() {
                let p0 = self.slot_lens[slot];
                let tok_off = seg_offs[i] as usize;
                let seg_len = 1 + drafts.len();
                gather_ple_rows_parallel(
                    hasher,
                    self.weights.gguf(),
                    &self.slot_history[slot],
                    p0,
                    seg_len,
                    &mut dst[tok_off * ple_dim..(tok_off + seg_len) * ple_dim],
                )?;
            }
            dev_buf.upload_from_pinned_async(&self.stream, host_buf, total_elems * 4)?;
        }

        let kpool = self.kpool();
        let dense_limit = if kpool > 0 {
            cfg.indexer_top_k + kpool - 1
        } else {
            usize::MAX
        };
        let use_sparse = kpool > 0 && ver_max_end > dense_limit;
        let (max_blocks, scores_ptr, top_ptr) = if use_sparse {
            let n_top = (cfg.indexer_top_k / kpool).max(1);
            let mb = (ver_max_end / kpool + 1)
                .max(n_top + 1)
                .max(64)
                .next_power_of_two();
            let (sp, tp, reallocated) = self.scratch.ensure_indexer_scratch(
                &self.device,
                &self.stream,
                n_ver,
                mb,
                n_top,
            )?;
            if reallocated {
                self.batch_graphs.clear();
            }
            (mb as u32, sp, tp)
        } else {
            (0, 0, 0)
        };
        let attn_splits = if n_ver <= 16 && ver_max_end > 256 {
            Self::attn_splits_for_toks(
                n_ver,
                self.batch_bucket_for_pos(ver_max_end.saturating_sub(1)),
            )
        } else {
            1
        };

        let ragged_ver = RaggedPrefillMeta {
            seg_slots_ptr: self.scratch.seg_slots_dev.dev_ptr(),
            seg_offsets_ptr: self.scratch.seg_offsets_dev.dev_ptr(),
            seg_start_pos_ptr: self.scratch.seg_start_pos_dev.dev_ptr(),
            n_segs: n_active as u32,
        };
        self.encode_layers_with_mode_packed_vis_chk(
            n_ver as u32,
            None,
            Some(ragged_ver),
            attn_splits,
            if use_sparse { 0 } else { n_ver as u32 },
            max_blocks,
            scores_ptr,
            top_ptr,
            &[],
            &[],
            max_k as u32,
        )?;

        let any_mask = per_slot_masks.is_some_and(|ms| {
            ms.iter()
                .any(|slot_ms| slot_ms.iter().any(Option::is_some))
        });
        if any_mask {
            let masks_in = per_slot_masks.unwrap();
            let (l2_ptr, _) = self.scratch.ensure_l2_logits(&self.device)?;
            let (mp, re) = self.scratch.ensure_logit_masks(&self.device)?;
            if re {
                self.batch_graphs.clear();
            }
            let mw = self.scratch.mask_words;
            let mut params = vec![Q4aSampleParam::default(); n_ver];
            let dst = unsafe {
                std::slice::from_raw_parts_mut(
                    self.scratch
                        .host_logit_masks
                        .as_mut()
                        .unwrap()
                        .raw_mut_ptr() as *mut u32,
                    n_ver * mw,
                )
            };
            for (seg_i, (_, _, ref drafts)) in active.iter().enumerate() {
                let base_row = seg_offs[seg_i] as usize;
                let seg_len = 1 + drafts.len();
                for j in 0..seg_len {
                    let row_i = base_row + j;
                    if let Some(mwords) = masks_in.get(seg_i).and_then(|v| v.get(j)).copied().flatten()
                    {
                        let row = &mut dst[row_i * mw..(row_i + 1) * mw];
                        let cw = mwords.len().min(mw);
                        row[..cw].copy_from_slice(&mwords[..cw]);
                        if cw < mw {
                            row[cw..].fill(0);
                        }
                        params[row_i].mask_row = row_i as i32;
                    } else {
                        params[row_i].mask_row = -1;
                    }
                }
            }
            self.scratch
                .logit_masks_dev
                .as_ref()
                .unwrap()
                .upload_from_pinned_async(
                    &self.stream,
                    self.scratch.host_logit_masks.as_ref().unwrap(),
                    n_ver * mw * 4,
                )?;
            self.scratch.host_sample_params.write_pod(&params)?;
            self.scratch.sample_params_dev.upload_from_pinned_async(
                &self.stream,
                &self.scratch.host_sample_params,
                n_ver * std::mem::size_of::<Q4aSampleParam>(),
            )?;
            Self::encode_lm_head_l2_sampled(
                &self.weights,
                &self.kernels,
                &self.stream,
                self.scratch.cur.dev_ptr(),
                n_ver,
                l2_ptr,
                self.scratch.sample_params_dev.dev_ptr(),
                mp,
                mw as u32,
                0,
                self.scratch.out_tokens.dev_ptr(),
            )?;
        } else if n_ver <= 16 {
            Self::encode_lm_head_argmax(
                &self.weights,
                &self.kernels,
                &self.stream,
                &self.scratch,
                self.scratch.cur.dev_ptr(),
                n_ver as u32,
            )?;
        } else {
            let (l2_ptr, _) = self.scratch.ensure_l2_logits(&self.device)?;
            Self::encode_lm_head_l2_sampled(
                &self.weights,
                &self.kernels,
                &self.stream,
                self.scratch.cur.dev_ptr(),
                n_ver,
                l2_ptr,
                0,
                0,
                0,
                0,
                self.scratch.out_tokens.dev_ptr(),
            )?;
        }
        self.scratch.out_tokens.download_to_pinned_async(
            &self.stream,
            &mut self.scratch.host_out_tokens,
            n_ver * 4,
        )?;
        self.stream.synchronize()?;
        let target_toks = self.scratch.host_out_tokens.read_pod_vec::<u32>(n_ver)?;

        let mut slot_tokens: Vec<(usize, Vec<u32>)> = Vec::with_capacity(n_active);
        let mut total_accepted = 0usize;
        for (seg_i, (slot, _, drafts)) in active.iter().enumerate() {
            let slot = *slot;
            let k_slot = drafts.len();
            let base = seg_offs[seg_i] as usize;
            let old_len = self.slot_lens[slot];
            let mut accepted_toks = Vec::with_capacity(1 + k_slot);
            let mut n_draft_acc = 0usize;
            for j in 0..k_slot {
                let y = target_toks[base + j];
                accepted_toks.push(y);
                if y == drafts[j] {
                    n_draft_acc += 1;
                } else {
                    break;
                }
            }
            if n_draft_acc == k_slot {
                accepted_toks.push(target_toks[base + k_slot]);
            }
            total_accepted += n_draft_acc;
            let n_committed = 1 + n_draft_acc;

            if n_draft_acc < k_slot {
                let chk_idx = seg_i * max_k + n_draft_acc;
                for (il, gdn_opt) in self.gdn_states.iter().enumerate() {
                    if let Some(gdn) = gdn_opt {
                        let cb = gdn.conv_slot_bytes();
                        let sb = gdn.ssm_slot_bytes();
                        let c_src = self.spec_chk.chk_gdn_conv[il].as_ref().unwrap().dev_ptr()
                            + (chk_idx * cb) as u64;
                        let s_src = self.spec_chk.chk_gdn_ssm[il].as_ref().unwrap().dev_ptr()
                            + (chk_idx * sb) as u64;
                        gdn.conv_state
                            .copy_d2d_async(slot * cb, c_src, cb, &self.stream)?;
                        gdn.ssm_state
                            .copy_d2d_async(slot * sb, s_src, sb, &self.stream)?;
                    }
                }
                for (il, ple_opt) in self.ple_states.iter().enumerate() {
                    if let Some(ple) = ple_opt {
                        if ple_slot_bytes > 0 {
                            let p_src = self.spec_chk.chk_ple_conv[il].as_ref().unwrap().dev_ptr()
                                + (chk_idx * ple_slot_bytes) as u64;
                            ple.copy_d2d_async(
                                slot * ple_slot_bytes,
                                p_src,
                                ple_slot_bytes,
                                &self.stream,
                            )?;
                        }
                    }
                }
                if let Some(tp_s) = self.scratch.tp.as_ref() {
                    tp_s.rollback_batch_slot_checkpoint(&self.stream, slot, chk_idx)?;
                }
            }

            self.slot_history[slot].truncate(old_len + n_committed);
            self.slot_lens[slot] = old_len + n_committed;
            if let Some(bm) = self.batch_mtp.as_mut() {
                bm.slot_ready[slot] = false;
                bm.slot_pending_toks[slot].clear();
            }
            slot_tokens.push((slot, accepted_toks));
        }

        self.scratch.ev_end.record(&self.stream)?;
        self.stream.synchronize()?;
        let gpu_ms = CudaEvent::elapsed_ms(&self.scratch.ev_start, &self.scratch.ev_end)?;

        Ok(BatchSpecVerifyOutput {
            slot_tokens,
            slot_verify_starts,
            slot_tap_offsets,
            total_drafted,
            total_accepted,
            gpu_ms,
            wall_ms: wall_start.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// Runs one GPU-L2-sampled batched decode step across `active` slots (`C = 1..=128`, CUDA-Graph captured!).
    ///
    /// Supports mixed greedy + `temp > 0` (`top_k` / `top_p` / `min_p`), repetition/frequency/presence
    /// penalties, and per-slot `JSON Schema` GPU bitmasks with ZERO PCIe logit transfer (`4 B/slot` D2H!).
    pub fn step_batch_sampled(
        &mut self,
        active: &[(usize, u32)],
        params: &[Q4aSampleParam],
        masks: &[Option<&[u32]>],
        histories: &[&[u32]],
    ) -> Result<BatchStepOutput> {
        let _fast_gemm = FastNtokGemmGuard::for_dim(self.weights.config().hidden_size);
        let n_active = active.len();
        if n_active == 0 {
            return Ok(BatchStepOutput {
                slot_tokens: Vec::new(),
                gpu_ms: 0.0,
                wall_ms: 0.0,
            });
        }
        if n_active > self.max_batch || params.len() != n_active {
            return Err(EngineError::InvalidArgument(format!(
                "step_batch_sampled: n_active={n_active}, params={}, max_batch={}",
                params.len(),
                self.max_batch
            )));
        }

        let wall_start = Instant::now();
        self.warmup()?;

        let (order, n_dense, attn_splits, splits_key, max_blocks, scores_ptr, top_ptr) =
            self.prepare_batch_step(active)?;
        let (l2_ptr, re_l2) = self.scratch.ensure_l2_logits(&self.device)?;
        if re_l2 {
            self.batch_graphs.clear();
        }

        // Reorder params, bitmasks, and penalty histories to match `order` (dense slots first!).
        let any_mask = masks.iter().any(Option::is_some);
        let mut any_pen = false;
        let mut flat_hist: Vec<u32> = Vec::new();
        let mut ordered_params = Vec::with_capacity(n_active);

        let masks_ptr = if any_mask {
            let (mp, re_m) = self.scratch.ensure_logit_masks(&self.device)?;
            if re_m {
                self.batch_graphs.clear();
            }
            let mw = self.scratch.mask_words;
            let host_m = self.scratch.host_logit_masks.as_mut().unwrap();
            let dst_u32 = unsafe {
                std::slice::from_raw_parts_mut(host_m.raw_mut_ptr() as *mut u32, n_active * mw)
            };
            let mut next_mask_row = 0i32;
            for &i in &order {
                let mut sp = params[i];
                if let Some(m) = masks.get(i).and_then(|o| *o) {
                    let row_dst = &mut dst_u32[(next_mask_row as usize) * mw
                        ..(next_mask_row as usize + 1) * mw];
                    let cw = m.len().min(mw);
                    row_dst[..cw].copy_from_slice(&m[..cw]);
                    if cw < mw {
                        row_dst[cw..].fill(0);
                    }
                    sp.mask_row = next_mask_row;
                    next_mask_row += 1;
                } else {
                    sp.mask_row = -1;
                }
                if sp.rep_penalty != 1.0 || sp.freq_penalty != 0.0 || sp.pres_penalty != 0.0 {
                    if let Some(h) = histories.get(i) {
                        if !h.is_empty() {
                            any_pen = true;
                            let tail = if h.len() > 512 { &h[h.len() - 512..] } else { *h };
                            sp.hist_offset = flat_hist.len() as u32;
                            sp.hist_len = tail.len() as u32;
                            flat_hist.extend_from_slice(tail);
                        } else {
                            sp.hist_offset = 0;
                            sp.hist_len = 0;
                        }
                    }
                } else {
                    sp.hist_offset = 0;
                    sp.hist_len = 0;
                }
                ordered_params.push(sp);
            }
            if next_mask_row > 0 {
                self.scratch
                    .logit_masks_dev
                    .as_ref()
                    .unwrap()
                    .upload_from_pinned_async(
                        &self.stream,
                        self.scratch.host_logit_masks.as_ref().unwrap(),
                        (next_mask_row as usize) * mw * 4,
                    )?;
            }
            mp
        } else {
            for &i in &order {
                let mut sp = params[i];
                sp.mask_row = -1;
                if sp.rep_penalty != 1.0 || sp.freq_penalty != 0.0 || sp.pres_penalty != 0.0 {
                    if let Some(h) = histories.get(i) {
                        if !h.is_empty() {
                            any_pen = true;
                            let tail = if h.len() > 512 { &h[h.len() - 512..] } else { *h };
                            sp.hist_offset = flat_hist.len() as u32;
                            sp.hist_len = tail.len() as u32;
                            flat_hist.extend_from_slice(tail);
                        } else {
                            sp.hist_offset = 0;
                            sp.hist_len = 0;
                        }
                    }
                } else {
                    sp.hist_offset = 0;
                    sp.hist_len = 0;
                }
                ordered_params.push(sp);
            }
            0u64
        };

        let hist_ptr = if any_pen && !flat_hist.is_empty() {
            let (hp, re_h) =
                self.scratch
                    .ensure_hist_tokens(&self.device, &self.stream, flat_hist.len())?;
            if re_h {
                self.batch_graphs.clear();
            }
            let hh = self.scratch.host_hist_tokens.as_mut().unwrap();
            hh.write_pod(&flat_hist)?;
            self.scratch
                .hist_tokens_dev
                .as_ref()
                .unwrap()
                .upload_from_pinned_async(&self.stream, hh, flat_hist.len() * 4)?;
            hp
        } else {
            0u64
        };

        self.scratch.host_sample_params.write_pod(&ordered_params)?;
        self.scratch.sample_params_dev.upload_from_pinned_async(
            &self.stream,
            &self.scratch.host_sample_params,
            n_active * std::mem::size_of::<Q4aSampleParam>(),
        )?;

        let lm_mode = 1u8 | (u8::from(any_mask) << 1) | (u8::from(hist_ptr != 0) << 2);
        let key = (n_active, n_dense, splits_key, lm_mode);

        self.scratch.ev_start.record(&self.stream)?;
        if !self.batch_graphs.contains_key(&key) {
            GraphCapture::begin(&self.stream)?;
            let res = (|| -> Result<()> {
                self.encode_layers(
                    n_active as u32,
                    None,
                    attn_splits,
                    n_dense as u32,
                    max_blocks,
                    scores_ptr,
                    top_ptr,
                )?;
                Self::encode_lm_head_l2_sampled(
                    &self.weights,
                    &self.kernels,
                    &self.stream,
                    self.scratch.cur.dev_ptr(),
                    n_active,
                    l2_ptr,
                    self.scratch.sample_params_dev.dev_ptr(),
                    masks_ptr,
                    self.scratch.mask_words as u32,
                    hist_ptr,
                    self.scratch.out_tokens.dev_ptr(),
                )?;
                Ok(())
            })();
            match res {
                Ok(()) => {
                    let exec = GraphCapture::end_instantiate(&self.stream)?;
                    self.batch_graphs.insert(key, exec);
                }
                Err(e) => {
                    let _ = GraphCapture::end_instantiate(&self.stream);
                    return Err(e);
                }
            }
        }
        self.batch_graphs.get(&key).unwrap().launch(&self.stream)?;

        self.scratch.out_tokens.download_to_pinned_async(
            &self.stream,
            &mut self.scratch.host_out_tokens,
            n_active * 4,
        )?;
        self.scratch.ev_end.record(&self.stream)?;
        self.stream.synchronize()?;

        let gpu_ms = CudaEvent::elapsed_ms(&self.scratch.ev_start, &self.scratch.ev_end)?;
        let out_toks = self.scratch.host_out_tokens.read_pod_vec::<u32>(n_active)?;
        let mut by_input = vec![0u32; n_active];
        let mut row_of_input = vec![0usize; n_active];
        for (b, &i) in order.iter().enumerate() {
            by_input[i] = out_toks[b];
            row_of_input[i] = b;
        }
        let preserve_mtp = self.adaptive_mtp.is_calibrating_plain(n_active);
        let hc_bytes = self.weights.config().hc_dim() * 4;
        let mut copied_mtp = false;
        let mut slot_tokens = Vec::with_capacity(n_active);
        for (i, &(slot, tok_in)) in active.iter().enumerate() {
            let old_len = self.slot_lens[slot];
            self.slot_lens[slot] = old_len + 1;
            if let Some(bm) = self.batch_mtp.as_mut() {
                if preserve_mtp
                    && bm.slot_ready[slot]
                    && old_len >= 1
                    && bm.slot_pending_toks[slot].len() < QWEN4_BATCH_MTP_MAX_K
                {
                    let j = bm.slot_pending_toks[slot].len();
                    let dst_off = (slot * QWEN4_BATCH_MTP_MAX_K + j) * hc_bytes;
                    let last_src = bm.slot_last_res_hc.dev_ptr() + (slot * hc_bytes) as u64;
                    bm.slot_pending_res_hc
                        .copy_d2d_async(dst_off, last_src, hc_bytes, &self.stream)?;
                    bm.slot_pending_toks[slot].push((old_len - 1, tok_in));
                    let new_src =
                        self.scratch.res_hc.dev_ptr() + (row_of_input[i] * hc_bytes) as u64;
                    bm.slot_last_res_hc
                        .copy_d2d_async(slot * hc_bytes, new_src, hc_bytes, &self.stream)?;
                    copied_mtp = true;
                } else {
                    bm.slot_ready[slot] = false;
                    bm.slot_pending_toks[slot].clear();
                }
            }
            slot_tokens.push((slot, by_input[i]));
        }
        if copied_mtp {
            self.stream.synchronize()?;
        }

        Ok(BatchStepOutput {
            slot_tokens,
            gpu_ms,
            wall_ms: wall_start.elapsed().as_secs_f64() * 1000.0,
        })
    }

    #[allow(clippy::type_complexity)]
    pub fn step_batch_logits(
        &mut self,
        active: &[(usize, u32)],
    ) -> Result<(Vec<(usize, Vec<f32>)>, f64, f64)> {
        let _fast_gemm = FastNtokGemmGuard::for_dim(self.weights.config().hidden_size);
        let n_active = active.len();
        if n_active == 0 {
            return Ok((Vec::new(), 0.0, 0.0));
        }
        if n_active > self.max_batch {
            return Err(EngineError::InvalidArgument(format!(
                "active batch {n_active} exceeds max_batch={}",
                self.max_batch
            )));
        }

        let wall_start = Instant::now();
        self.warmup()?;

        let vocab_size = self.weights.config().vocab_size;
        let (order, n_dense, attn_splits, _splits_key, max_blocks, scores_ptr, top_ptr) =
            self.prepare_batch_step(active)?;
        let logits_ptr = self.scratch.ensure_logits(&self.device, n_active * vocab_size)?;

        self.scratch.ev_start.record(&self.stream)?;
        self.encode_layers(
            n_active as u32,
            None,
            attn_splits,
            n_dense as u32,
            max_blocks,
            scores_ptr,
            top_ptr,
        )?;
        Self::encode_lm_head_logits_slice(
            &self.weights,
            &self.kernels,
            &self.stream,
            self.scratch.cur.dev_ptr(),
            n_active as u32,
            logits_ptr,
        )?;
        self.scratch.ev_end.record(&self.stream)?;
        self.stream.synchronize()?;

        let gpu_ms = CudaEvent::elapsed_ms(&self.scratch.ev_start, &self.scratch.ev_end)?;
        let flat = self
            .scratch
            .logits
            .as_ref()
            .unwrap()
            .read_f32(&self.stream, n_active * vocab_size)?;
        let mut by_input: Vec<Vec<f32>> = vec![Vec::new(); n_active];
        for (b, &i) in order.iter().enumerate() {
            by_input[i] = flat[b * vocab_size..(b + 1) * vocab_size].to_vec();
        }
        let mut out = Vec::with_capacity(n_active);
        for (i, &(slot, _)) in active.iter().enumerate() {
            self.slot_lens[slot] += 1;
            out.push((slot, std::mem::take(&mut by_input[i])));
        }

        Ok((out, gpu_ms, wall_start.elapsed().as_secs_f64() * 1000.0))
    }

    pub fn generate_batch_greedy(
        &mut self,
        prompts: &[&[u32]],
        max_tokens: usize,
        eos_token_id: Option<u32>,
        stop_token_ids: &[u32],
        chunk_size: usize,
    ) -> Result<BatchRunStats> {
        if max_tokens == 0 {
            return Err(EngineError::InvalidArgument(
                "generate_batch_greedy requires max_tokens >= 1".into(),
            ));
        }
        for (i, p) in prompts.iter().enumerate() {
            if p.is_empty() {
                return Err(EngineError::InvalidArgument(format!("prompt {i} is empty")));
            }
        }
        let n_req = prompts.len();
        if n_req == 0 {
            return Ok(BatchRunStats {
                streams: Vec::new(),
                prefill_wall_ms: 0.0,
                decode_wall_ms: 0.0,
                decode_gpu_ms: 0.0,
                total_generated: 0,
                decode_tokens: 0,
                agg_decode_tok_per_sec: 0.0,
            });
        }

        let eff_chunk = if chunk_size == 0 {
            self.config.max_prefill_chunk
        } else {
            chunk_size
        };

        let is_stop = |tok: u32| -> Option<StopReason> {
            if eos_token_id == Some(tok) {
                Some(StopReason::Eos)
            } else if stop_token_ids.contains(&tok) {
                Some(StopReason::Stop)
            } else {
                None
            }
        };

        let mut streams: Vec<BatchStreamOutput> = (0..n_req)
            .map(|i| BatchStreamOutput {
                request_index: i,
                slot: i % self.max_batch,
                prompt_tokens: prompts[i].len(),
                generated: Vec::with_capacity(max_tokens),
                ttft_ms: 0.0,
                finished: false,
                stop_reason: StopReason::Length,
            })
            .collect();

        let sjf = env_flag("LOOPY_QWEN4_BATCH_SJF", true);
        let mut admit_order: Vec<usize> = (0..n_req).collect();
        if sjf {
            admit_order.sort_by_key(|&i| prompts[i].len());
        }
        let mut next_req = 0usize;
        let mut active: Vec<(usize, usize, u32)> = Vec::with_capacity(self.max_batch);
        let mut free_slots: Vec<usize> = (0..self.max_batch).rev().collect();

        let mut prefill_wall_ms = 0.0f64;
        let mut decode_wall_ms = 0.0f64;
        let mut decode_gpu_ms = 0.0f64;
        let mut decode_tokens = 0usize;

        let run_start = Instant::now();

        let use_packed = packed_prefill_greedy_enabled(self.weights.config().hidden_size);
        loop {
            if use_packed && next_req < n_req && !free_slots.is_empty() {
                let mut admitted: Vec<(usize, usize)> = Vec::new();
                while next_req < n_req && !free_slots.is_empty() {
                    let slot = free_slots.pop().unwrap();
                    let req_idx = admit_order[next_req];
                    next_req += 1;
                    admitted.push((slot, req_idx));
                }
                let t_pf = Instant::now();
                let first_toks = if admitted.len() >= 2 {
                    let reqs: Vec<(usize, &[u32], usize)> = admitted
                        .iter()
                        .map(|&(slot, req_idx)| (slot, prompts[req_idx], 0usize))
                        .collect();
                    self.prefill_slots_packed_greedy(&reqs, eff_chunk)?
                } else {
                    let (slot, req_idx) = admitted[0];
                    vec![
                        self.prefill_slot(slot, prompts[req_idx], eff_chunk, SamplingMode::Greedy)?
                            .next_token_id,
                    ]
                };
                prefill_wall_ms += t_pf.elapsed().as_secs_f64() * 1000.0;
                let ttft_now = run_start.elapsed().as_secs_f64() * 1000.0;

                for (&(slot, req_idx), first_tok) in admitted.iter().zip(first_toks.into_iter()) {
                    let st = &mut streams[req_idx];
                    st.slot = slot;
                    st.ttft_ms = ttft_now;
                    if let Some(reason) = is_stop(first_tok) {
                        st.finished = true;
                        st.stop_reason = reason;
                        let _ = self.reset_slot(slot);
                        free_slots.push(slot);
                    } else {
                        st.generated.push(first_tok);
                        if st.generated.len() >= max_tokens {
                            st.finished = true;
                            st.stop_reason = StopReason::Length;
                            let _ = self.reset_slot(slot);
                            free_slots.push(slot);
                        } else {
                            active.push((slot, req_idx, first_tok));
                        }
                    }
                }
            } else {
                while next_req < n_req && !free_slots.is_empty() {
                    let slot = free_slots.pop().unwrap();
                    let req_idx = admit_order[next_req];
                    next_req += 1;

                    let t_pf = Instant::now();
                    let pf =
                        self.prefill_slot(slot, prompts[req_idx], eff_chunk, SamplingMode::Greedy)?;
                    prefill_wall_ms += t_pf.elapsed().as_secs_f64() * 1000.0;

                    let st = &mut streams[req_idx];
                    st.slot = slot;
                    st.ttft_ms = run_start.elapsed().as_secs_f64() * 1000.0;

                    let first_tok = pf.next_token_id;
                    if let Some(reason) = is_stop(first_tok) {
                        st.finished = true;
                        st.stop_reason = reason;
                        let _ = self.reset_slot(slot);
                        free_slots.push(slot);
                    } else {
                        st.generated.push(first_tok);
                        if st.generated.len() >= max_tokens {
                            st.finished = true;
                            st.stop_reason = StopReason::Length;
                            let _ = self.reset_slot(slot);
                            free_slots.push(slot);
                        } else {
                            active.push((slot, req_idx, first_tok));
                        }
                    }
                }
            }

            if active.is_empty() {
                break;
            }

            let step_in: Vec<(usize, u32)> = active.iter().map(|&(s, _, tok)| (s, tok)).collect();
            let step_out = self.step_batch(&step_in)?;
            decode_wall_ms += step_out.wall_ms;
            decode_gpu_ms += step_out.gpu_ms;
            decode_tokens += step_out.slot_tokens.len();

            let mut next_active = Vec::with_capacity(active.len());
            for (i, &(slot, req_idx, _)) in active.iter().enumerate() {
                let next_tok = step_out.slot_tokens[i].1;
                let st = &mut streams[req_idx];
                if let Some(reason) = is_stop(next_tok) {
                    st.finished = true;
                    st.stop_reason = reason;
                    let _ = self.reset_slot(slot);
                    free_slots.push(slot);
                } else {
                    st.generated.push(next_tok);
                    if st.generated.len() >= max_tokens {
                        st.finished = true;
                        st.stop_reason = StopReason::Length;
                        let _ = self.reset_slot(slot);
                        free_slots.push(slot);
                    } else {
                        next_active.push((slot, req_idx, next_tok));
                    }
                }
            }
            active = next_active;
        }

        let total_generated: usize = streams.iter().map(|s| s.generated.len()).sum();
        let agg_decode_tok_per_sec = if decode_wall_ms > 0.0 {
            (decode_tokens as f64) / (decode_wall_ms / 1000.0)
        } else {
            0.0
        };

        Ok(BatchRunStats {
            streams,
            prefill_wall_ms,
            decode_wall_ms,
            decode_gpu_ms,
            total_generated,
            decode_tokens,
            agg_decode_tok_per_sec,
        })
    }
}
