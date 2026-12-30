//! DFlash2 speculative block drafter for Qwen4-35B-A3B on CUDA.
//!
//! Uses `RadixArk/Qwen4-35B-A3B-Dflash2` (5 layers, grouped dynamic causal convs,
//! causal sliding-window GQA, shortlist target LM head, bilinear rank-256 selector)
//! together with a prompt/output `SuffixDrafter` hybrid and expected-throughput
//! window selection.
//!
//! Greedy output matches `SpecMode::Off` token for token: every drafted token is
//! verified through `CudaQwen4Engine::forward_verify_with_replay` + `commit_verify_replay`.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use loopy_core::{
    trim_draft_len_unbiased_collision, LmsBurstController, SamLookup, Sampler, SamplingParams,
};
use loopy_cuda::inkling2_dspark::{
    self as kd, DsBaseArgs, DsGemvArgs, DsMat, DsNormArgs, DsSeg, DsStep, DS_FMT_BF16,
    DS_FMT_NVFP4, DS_FMT_Q8_0, DS_MAX_TOK,
};
use loopy_cuda::qwen4_dflash::{
    self as q4df, Q4DfAttnArgs, Q4DfConvArgs, Q4DfCtxStoreArgs, Q4DfEmbedArgs, Q4DfSampleInput,
    Q4DfSelectArgs, Q4DfSelectSampledArgs, Q4DfTapConcatArgs, Q4DF_ATTN_SPLITS, Q4DF_MAX_LAYERS,
    Q4DF_MAX_TAPS, Q4DF_SELECTOR_RANK, Q4DF_TOPK_CTAS, Q4DF_TOP_K,
};
use loopy_cuda::{
    CudaBuffer, CudaDevice, CudaEvent, CudaGraphExec, CudaStream, GraphCapture,
    MappedPinnedBuffer, PinnedHostBuffer,
};
use loopy_gguf::{DFlash2Config, SafetensorsFile};

use crate::cuda::gemma4::SamplingMode;
use crate::cuda::qwen4::{CudaQwen4Engine, SpecDraftDist, MAX_WIDE_VERIFY_TOKENS};
use crate::error::{EngineError, Result};
use crate::qwen4_mm::Qwen4ImageSpan;
use crate::speculative::{GenerateConfig, GenerationOutput, SpecMode, SpecStats, StopReason};

const DEFAULT_DFLASH_SHORTLIST: usize = 49_152;
const DEFAULT_DFLASH_EXTRA_ROWS: usize = 4_096;
const DEFAULT_DFLASH_RING_CAP: usize = 16_384;
const Q4DF_GEMV_SPLIT_K: u32 = 4;

fn q4df_gemv_split_k() -> u32 {
    static SPLIT: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *SPLIT.get_or_init(|| {
        env_usize("LOOPY_Q4DF_GEMV_SPLIT_K")
            .map(|v| (v as u32).clamp(1, Q4DF_GEMV_SPLIT_K))
            .unwrap_or(Q4DF_GEMV_SPLIT_K)
    })
}

fn env_usize(name: &str) -> Option<usize> {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
}

fn env_f32(name: &str) -> Option<f32> {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
}

fn env_flag(name: &str, default: bool) -> bool {
    match std::env::var(name) {
        Ok(v) if !v.trim().is_empty() => v.trim() != "0",
        _ => default,
    }
}

fn env_string(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|v| v.trim().to_ascii_lowercase())
        .filter(|v| !v.is_empty())
}

#[derive(Clone, Debug)]
pub struct Q4DFlashOptions {
    pub shortlist: usize,
    pub extra_rows: usize,
    pub ring_cap: usize,
    pub use_graph: bool,
    pub fmt: String,
    pub debug_select: bool,
    /// Pin `CandidateSelector` `pred_cb` + `succ_cb` (`254 MiB`) in device-mapped host RAM
    /// (`cudaHostAllocMapped`) instead of GPU VRAM (`None` = auto-enable on `<= 25 GiB` GPUs).
    pub host_selector: Option<bool>,
}

impl Default for Q4DFlashOptions {
    fn default() -> Self {
        Self::from_env()
    }
}

impl Q4DFlashOptions {
    pub fn from_env() -> Self {
        let host_selector = match std::env::var("LOOPY_QWEN4_HOST_SELECTOR") {
            Ok(v) if !v.trim().is_empty() => Some(v.trim() != "0" && !v.trim().eq_ignore_ascii_case("false")),
            _ => None,
        };
        Self {
            shortlist: env_usize("LOOPY_QWEN4_DFLASH_SHORTLIST").unwrap_or(DEFAULT_DFLASH_SHORTLIST),
            extra_rows: DEFAULT_DFLASH_EXTRA_ROWS,
            ring_cap: env_usize("LOOPY_QWEN4_DFLASH_RING_CAP")
                .unwrap_or(DEFAULT_DFLASH_RING_CAP)
                .next_power_of_two(),
            use_graph: env_flag("LOOPY_QWEN4_DFLASH_GRAPH", true),
            fmt: env_string("LOOPY_QWEN4_DFLASH_FMT").unwrap_or_else(|| "nvfp4".to_string()),
            debug_select: false,
            host_selector,
        }
    }
}

struct Q4DfLayer {
    input_ln: u64,
    post_attn_ln: u64,
    attn_conv_proj: DsMat,
    attn_conv_base_s0: u64,
    attn_conv_base_s1: u64,
    q_proj: DsMat,
    k_proj: DsMat,
    v_proj: DsMat,
    o_proj: DsMat,
    q_norm: u64,
    k_norm: u64,
    mlp_conv_proj: DsMat,
    mlp_conv_base_s0: u64,
    mlp_conv_base_s1: u64,
    gate_proj: DsMat,
    up_proj: DsMat,
    down_proj: DsMat,
    ctx_k: u64,
    ctx_v: u64,
}

struct Uploader<'a> {
    device: &'a CudaDevice,
    sf: &'a SafetensorsFile,
    stream: CudaStream,
    fmt: String,
    owned: Vec<Arc<CudaBuffer>>,
    bytes: u64,
}

impl<'a> Uploader<'a> {
    fn new(device: &'a CudaDevice, sf: &'a SafetensorsFile, fmt: &str) -> Result<Self> {
        Ok(Self {
            device,
            sf,
            stream: CudaStream::new()?,
            fmt: fmt.to_string(),
            owned: Vec::new(),
            bytes: 0,
        })
    }

    fn alloc(&mut self, bytes: usize, label: &str) -> Result<Arc<CudaBuffer>> {
        let buf = self.device.alloc_uninit(bytes.max(16) + 64, Some(label))?;
        self.bytes += buf.len() as u64;
        self.owned.push(Arc::clone(&buf));
        Ok(buf)
    }

    fn upload_bytes(&mut self, data: &[u8], label: &str) -> Result<u64> {
        let buf = self.alloc(data.len(), label)?;
        if !data.is_empty() {
            buf.upload_sync(&self.stream, data)?;
        }
        Ok(buf.dev_ptr())
    }

    fn upload_f32(&mut self, data: &[f32], label: &str) -> Result<u64> {
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data))
        };
        self.upload_bytes(bytes, label)
    }

    fn vec_bf16_f32(&mut self, name: &str, expected_shape: &[usize]) -> Result<u64> {
        let data = self.sf.read_bf16_as_f32(name, expected_shape)?;
        self.upload_f32(&data, name)
    }

    fn mat_bf16(&mut self, name: &str, rows: usize, cols: usize) -> Result<DsMat> {
        let raw = self.sf.require_bf16(name, &[rows, cols])?;
        if self.fmt == "bf16" {
            let ptr = self.upload_bytes(raw, name)?;
            return Ok(DsMat {
                qs: ptr,
                scales: 0,
                fmt: DS_FMT_BF16,
                n_rows: rows as u32,
                n_cols: cols as u32,
                pad: 0,
            });
        }
        let tmp = self.device.alloc_uninit(raw.len().max(16) + 64, Some(name))?;
        tmp.upload_sync(&self.stream, raw)?;
        let src = DsMat {
            qs: tmp.dev_ptr(),
            scales: 0,
            fmt: DS_FMT_BF16,
            n_rows: rows as u32,
            n_cols: cols as u32,
            pad: 0,
        };
        let out = self.convert_mat(&src, name)?;
        drop(tmp);
        Ok(out)
    }

    fn convert_mat(&mut self, src: &DsMat, label: &str) -> Result<DsMat> {
        let rows = src.n_rows as usize;
        let cols = src.n_cols as usize;
        if self.fmt == "nvfp4" && cols % 64 == 0 {
            if src.fmt == DS_FMT_NVFP4 {
                return Ok(*src);
            }
            let n_blocks = rows * cols / 64;
            let qs = self.alloc(n_blocks * 32, label)?;
            let scales = self.alloc(n_blocks * 4, label)?;
            kd::mat_to_nvfp4(&self.stream, src, qs.dev_ptr(), scales.dev_ptr())?;
            self.stream.synchronize()?;
            return Ok(DsMat {
                qs: qs.dev_ptr(),
                scales: scales.dev_ptr(),
                fmt: DS_FMT_NVFP4,
                n_rows: src.n_rows,
                n_cols: src.n_cols,
                pad: 0,
            });
        }
        if self.fmt == "q8_0" && cols % 32 == 0 {
            if src.fmt == DS_FMT_Q8_0 {
                return Ok(*src);
            }
            let n_blocks = rows * cols / 32;
            let qs = self.alloc(n_blocks * 32, label)?;
            let scales = self.alloc(n_blocks * 2, label)?;
            kd::mat_to_q8_0(&self.stream, src, qs.dev_ptr(), scales.dev_ptr())?;
            self.stream.synchronize()?;
            return Ok(DsMat {
                qs: qs.dev_ptr(),
                scales: scales.dev_ptr(),
                fmt: DS_FMT_Q8_0,
                n_rows: src.n_rows,
                n_cols: src.n_cols,
                pad: 0,
            });
        }
        Ok(*src)
    }
}

#[derive(Debug, Clone)]
pub struct Q4DFlashDebugOut {
    pub hidden: Vec<f32>,
    pub cand_ids: Vec<u32>,
    pub unary: Vec<f32>,
    pub scores: Vec<f32>,
    pub tokens: Vec<u32>,
    pub confs: Vec<f32>,
}

/// Maximum concurrent batch slots eligible for Batch DFlash2 (`C = 2..=16`).
pub const QWEN4_BATCH_DFLASH_MAX_SLOTS: usize = 16;
const BATCH_DFLASH_RING_CAP: usize = 1024;

/// Selects per-slot ragged speculative draft lengths `keep[0..n_slots]` under a global
/// verify-token cap `max_verify_tokens` (`T_verify`, including the `n_slots` mandatory anchors)
/// using `select_nth_unstable_by` over monotonic cumulative survival probabilities
/// `P_i[j] = (\prod_{m <= j} conf_i[m]).powf(conf_pow)`.
///
/// Because `P_i[0] >= P_i[1] >= ...` is monotonically non-increasing within each slot `i`,
/// taking the top `B_draft = max_verify_tokens - n_slots` draft positions globally automatically
/// yields a contiguous prefix `0..keep[i]` for every slot `i` with zero straggler truncation!
pub use crate::qwen4_spec_policy::select_ragged_batch_drafts_by_survival;

/// Decoupled grammar / constrained-decoding hook for Joint FSM + DFlash2 Speculative Decoding.
pub trait SpecGrammarHook {
    /// Returns the bitmask (`[u32; vocab.div_ceil(32)]`) active at the current state, or `None` if unconstrained.
    fn current_mask(&self) -> Option<Arc<Vec<u32>>>;
    /// Walks a candidate speculative draft slice from the current state, returning
    /// `(valid_prefix_len, per_position_masks[0..=valid_prefix_len])`.
    fn prepare_speculative_chain(&self, drafts: &[u32]) -> (usize, Vec<Option<Arc<Vec<u32>>>>);
    /// Optional deterministic single-path forced literal tokens (e.g. JSON keys `{"verdict":"`,
    /// `","score":`) proposed as zero-cost speculative drafts when DFlash2 diverges from the schema.
    fn forced_draft_tokens(&self, max_tokens: usize) -> Vec<u32> {
        let _ = max_tokens;
        Vec::new()
    }
    /// Advances the FSM state by one committed token ID.
    fn advance_token(&mut self, tok_id: u32) -> bool;
    /// Records how many FSM-forced jump-forward tokens were accepted by the target model.
    fn record_jump_tokens(&mut self, _n: usize) {}
}

struct BatchDFlashSlot {
    ctx_k: Vec<Arc<CudaBuffer>>,
    ctx_v: Vec<Arc<CudaBuffer>>,
    n_ctx: usize,
    ring_cap: usize,
    draft_graph: Option<CudaGraphExec>,
}

pub struct CudaQwen4DFlash2Drafter {
    device: CudaDevice,
    cfg: DFlash2Config,
    opts: Q4DFlashOptions,
    vocab_size: usize,
    n_base: usize,
    extra_cap: usize,
    n_short_cap: usize,
    ring_cap: usize,
    n_ctx: usize,
    vram_bytes: u64,
    _owned: Vec<Arc<CudaBuffer>>,
    _mapped_codebooks: Vec<MappedPinnedBuffer>,
    inject_stream: CudaStream,
    taps_ready_ev: CudaEvent,
    taps_consumed_ev: CudaEvent,
    inject_done_ev: CudaEvent,
    taps_pending: bool,
    inject_pending: bool,
    inj_pos_buf: Arc<CudaBuffer>,
    inj_pos_hosts: [PinnedHostBuffer; 4],
    inject_graphs: HashMap<(u32, u32, u64), CudaGraphExec>,

    // Target weights / drafter weights
    target_embd: DsMat,
    target_lm_head: DsMat,
    fc_proj: DsMat,
    hidden_norm: u64,
    final_norm: u64,
    hidden_proj: DsMat,
    codebook_a: u64,
    codebook_b: u64,
    layers: Vec<Q4DfLayer>,

    // Injection buffers (separate from draft graph buffers)
    inj_concat_buf: Arc<CudaBuffer>,
    inj_fc_buf: Arc<CudaBuffer>,
    inj_c_buf: Arc<CudaBuffer>,
    inj_k_ptrs: Vec<u64>,
    inj_v_ptrs: Vec<u64>,

    // Draft buffers & step state
    step_buf: Arc<CudaBuffer>,
    host_step: PinnedHostBuffer,
    ids_buf: Arc<CudaBuffer>,
    host_ids: PinnedHostBuffer,
    extras: Vec<u32>,
    extra_seen: Vec<u64>,
    ids_dirty: bool,
    res_ptr: u64,
    h_ptr: u64,
    h_conv_ptr: u64,
    delta_ptr: u64,
    q_ptr: u64,
    k_ptr: u64,
    v_ptr: u64,
    attn_scratch_ptr: u64,
    attn_out_ptr: u64,
    o_out_ptr: u64,
    mlp_h_ptr: u64,
    mlp_out_ptr: u64,
    base_logits_ptr: u64,
    sel_g_ptr: u64,
    part_vals_ptr: u64,
    part_ids_ptr: u64,
    gemv_splitk_ptr: u64,

    // Optional debug buffers
    h_buf: Arc<CudaBuffer>,
    dbg_cand_buf: Option<Arc<CudaBuffer>>,
    dbg_unary_buf: Option<Arc<CudaBuffer>>,
    dbg_scores_buf: Option<Arc<CudaBuffer>>,

    // Full-distribution p/q sampled draft buffers (temp > 0 lossless rejection sampling)
    sample_in_buf: Arc<CudaBuffer>,
    host_sample_in: PinnedHostBuffer,
    sampled_cand_ids_ptr: u64,
    sampled_cand_probs_ptr: u64,

    draft_graph: Option<CudaGraphExec>,
    draft_sampled_graph: Option<CudaGraphExec>,
    batch_slots: Vec<BatchDFlashSlot>,
    batch_steps_dev: Option<Arc<CudaBuffer>>,
    batch_steps_host: Option<PinnedHostBuffer>,
}

impl CudaQwen4DFlash2Drafter {
    pub fn load(
        engine: &mut CudaQwen4Engine,
        model_path: impl AsRef<Path>,
        opts: &Q4DFlashOptions,
    ) -> Result<Self> {
        let (cfg, weights_path) = DFlash2Config::load(model_path.as_ref())
            .map_err(|e| EngineError::Unsupported(format!("DFlash2 config load: {e}")))?;
        if cfg.num_hidden_layers > Q4DF_MAX_LAYERS {
            return Err(EngineError::Unsupported(format!(
                "DFlash2 num_hidden_layers={} exceeds Q4DF_MAX_LAYERS={Q4DF_MAX_LAYERS}",
                cfg.num_hidden_layers
            )));
        }
        if cfg.dflash_config.target_layer_ids.len() > Q4DF_MAX_TAPS {
            return Err(EngineError::Unsupported(format!(
                "DFlash2 taps={} exceeds Q4DF_MAX_TAPS={Q4DF_MAX_TAPS}",
                cfg.dflash_config.target_layer_ids.len()
            )));
        }
        if cfg.head_dim != 128 || cfg.num_attention_heads != cfg.num_key_value_heads * 8 {
            return Err(EngineError::Unsupported(format!(
                "DFlash2 GQA requires head_dim=128 and 8:1 GQA, got hd={} q={} kv={}",
                cfg.head_dim, cfg.num_attention_heads, cfg.num_key_value_heads
            )));
        }
        if cfg.dflash_config.block_size >= DS_MAX_TOK || cfg.dflash_config.block_size < 2 {
            return Err(EngineError::Unsupported(format!(
                "DFlash2 block_size={} outside 2..{}",
                cfg.dflash_config.block_size, DS_MAX_TOK
            )));
        }
        if cfg.dflash_config.selector_rank != Q4DF_SELECTOR_RANK
            || cfg.dflash_config.selector_top_k != Q4DF_TOP_K
        {
            return Err(EngineError::Unsupported(format!(
                "DFlash2 selector requires rank={Q4DF_SELECTOR_RANK}, top_k={Q4DF_TOP_K}, got {} / {}",
                cfg.dflash_config.selector_rank, cfg.dflash_config.selector_top_k
            )));
        }

        let ring_cap = opts.ring_cap.next_power_of_two().max(2048);
        engine.enable_dflash_taps(&cfg.capture_layer_ids())?;
        let target_embd = engine.dflash_target_embed_mat()?;
        let raw_lm_head = engine.dflash_target_lm_head_mat()?;
        let device = engine.dflash_device().clone();
        let sf = SafetensorsFile::open(&weights_path)
            .map_err(|e| EngineError::Unsupported(format!("DFlash2 safetensors: {e}")))?;

        let d = cfg.hidden_size;
        let ff = cfg.intermediate_size;
        let n_taps = cfg.dflash_config.target_layer_ids.len();
        let n_layers = cfg.num_hidden_layers;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let rank = cfg.dflash_config.selector_rank;
        let conv_proj_dim = 2 * cfg.dflash_config.conv_kernel_size * (d / cfg.dflash_config.conv_group_size);
        let vocab_size = cfg.vocab_size;

        let mut up = Uploader::new(&device, &sf, &opts.fmt)?;
        let target_lm_head = if opts.fmt == "nvfp4" {
            up.convert_mat(&raw_lm_head, "target.lm_head")?
        } else {
            raw_lm_head
        };

        let fc_proj = up.mat_bf16("fc.weight", d, n_taps * d)?;
        let hidden_norm = up.vec_bf16_f32("hidden_norm.weight", &[d])?;
        let final_norm = up.vec_bf16_f32("norm.weight", &[d])?;
        let hidden_proj = up.mat_bf16("candidate_selector.hidden_projection.weight", rank, d)?;

        let a_raw = sf.require_bf16("candidate_selector.predecessor_codebook", &[vocab_size, rank])?;
        let b_raw = sf.require_bf16("candidate_selector.successor_codebook", &[vocab_size, rank])?;
        let total_vram = device.info().total_global_mem_bytes as u64;
        let use_host_selector = opts.host_selector.unwrap_or(
            total_vram > 0 && total_vram <= 25 * (1u64 << 30),
        );
        let mut mapped_codebooks = Vec::new();
        let (codebook_a, codebook_b) = if use_host_selector {
            let cb_a = MappedPinnedBuffer::from_slice(a_raw)?;
            let cb_b = MappedPinnedBuffer::from_slice(b_raw)?;
            let pa = cb_a.dev_ptr();
            let pb = cb_b.dev_ptr();
            mapped_codebooks.push(cb_a);
            mapped_codebooks.push(cb_b);
            (pa, pb)
        } else {
            (
                up.upload_bytes(a_raw, "dflash.codebook_a")?,
                up.upload_bytes(b_raw, "dflash.codebook_b")?,
            )
        };

        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let pfx = format!("layers.{i}");
            let input_ln = up.vec_bf16_f32(&format!("{pfx}.input_layernorm.weight"), &[d])?;
            let post_attn_ln =
                up.vec_bf16_f32(&format!("{pfx}.post_attention_layernorm.weight"), &[d])?;

            let attn_conv_base =
                up.vec_bf16_f32(&format!("{pfx}.attention_conv.base_kernel"), &[2, 2, d])?;
            let attn_conv_base_s0 = attn_conv_base;
            let attn_conv_base_s1 = attn_conv_base + (2 * d * 4) as u64;
            let attn_conv_proj =
                up.mat_bf16(&format!("{pfx}.attention_conv.kernel_projection.weight"), conv_proj_dim, d)?;

            let q_proj = up.mat_bf16(&format!("{pfx}.self_attn.q_proj.weight"), q_dim, d)?;
            let k_proj = up.mat_bf16(&format!("{pfx}.self_attn.k_proj.weight"), kv_dim, d)?;
            let v_proj = up.mat_bf16(&format!("{pfx}.self_attn.v_proj.weight"), kv_dim, d)?;
            let o_proj = up.mat_bf16(&format!("{pfx}.self_attn.o_proj.weight"), d, q_dim)?;
            let q_norm = up.vec_bf16_f32(&format!("{pfx}.self_attn.q_norm.weight"), &[cfg.head_dim])?;
            let k_norm = up.vec_bf16_f32(&format!("{pfx}.self_attn.k_norm.weight"), &[cfg.head_dim])?;

            let mlp_conv_base =
                up.vec_bf16_f32(&format!("{pfx}.mlp_conv.base_kernel"), &[2, 2, d])?;
            let mlp_conv_base_s0 = mlp_conv_base;
            let mlp_conv_base_s1 = mlp_conv_base + (2 * d * 4) as u64;
            let mlp_conv_proj =
                up.mat_bf16(&format!("{pfx}.mlp_conv.kernel_projection.weight"), conv_proj_dim, d)?;

            let gate_proj = up.mat_bf16(&format!("{pfx}.mlp.gate_proj.weight"), ff, d)?;
            let up_proj = up.mat_bf16(&format!("{pfx}.mlp.up_proj.weight"), ff, d)?;
            let down_proj = up.mat_bf16(&format!("{pfx}.mlp.down_proj.weight"), d, ff)?;

            let ctx_k = up
                .alloc(ring_cap * kv_dim * 2, &format!("q4df_ctx_k_{i}"))?
                .dev_ptr();
            let ctx_v = up
                .alloc(ring_cap * kv_dim * 2, &format!("q4df_ctx_v_{i}"))?
                .dev_ptr();

            layers.push(Q4DfLayer {
                input_ln,
                post_attn_ln,
                attn_conv_proj,
                attn_conv_base_s0,
                attn_conv_base_s1,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                q_norm,
                k_norm,
                mlp_conv_proj,
                mlp_conv_base_s0,
                mlp_conv_base_s1,
                gate_proj,
                up_proj,
                down_proj,
                ctx_k,
                ctx_v,
            });
        }

        // Injection workspace (handles up to 16 tokens per chunk)
        let inj_concat_buf = up.alloc(16 * n_taps * d * 4, "q4df_inj_concat")?;
        let inj_fc_buf = up.alloc(16 * d * 4, "q4df_inj_fc")?;
        let inj_c_buf = up.alloc(16 * d * 4, "q4df_inj_c")?;
        let mut inj_k_ptrs = Vec::with_capacity(n_layers);
        let mut inj_v_ptrs = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            inj_k_ptrs.push(up.alloc(16 * kv_dim * 4, &format!("q4df_inj_k_{i}"))?.dev_ptr());
            inj_v_ptrs.push(up.alloc(16 * kv_dim * 4, &format!("q4df_inj_v_{i}"))?.dev_ptr());
        }

        // Shortlist capacity
        let n_base = if opts.shortlist == 0 || opts.shortlist >= vocab_size {
            vocab_size
        } else {
            opts.shortlist
        };
        let extra_cap = if n_base == vocab_size {
            0
        } else {
            opts.extra_rows
        };
        let n_short_cap = n_base + extra_cap;

        // Draft buffers (block_size = 8, n_draft = 7)
        let bs = cfg.dflash_config.block_size;
        let n_draft = bs - 1;
        let step_buf = up.alloc(std::mem::size_of::<DsStep>(), "q4df_step")?;
        let host_step = PinnedHostBuffer::alloc(std::mem::size_of::<DsStep>())?;
        let ids_buf = up.alloc(extra_cap.max(4) * 4, "q4df_extra_ids")?;
        let host_ids = PinnedHostBuffer::alloc((extra_cap * 4).max(16))?;

        let res_ptr = up.alloc(bs * d * 4, "q4df_res")?.dev_ptr();
        let h_buf = up.alloc(bs * d * 4, "q4df_h")?;
        let h_ptr = h_buf.dev_ptr();
        let h_conv_ptr = up.alloc(bs * d * 4, "q4df_h_conv")?.dev_ptr();
        let delta_ptr = up.alloc(bs * conv_proj_dim * 4, "q4df_delta")?.dev_ptr();
        let q_ptr = up.alloc(bs * q_dim * 4, "q4df_q")?.dev_ptr();
        let k_ptr = up.alloc(bs * kv_dim * 4, "q4df_k")?.dev_ptr();
        let v_ptr = up.alloc(bs * kv_dim * 4, "q4df_v")?.dev_ptr();
        let attn_scratch_ptr = up
            .alloc(
                bs * cfg.num_attention_heads * Q4DF_ATTN_SPLITS * (cfg.head_dim + 2) * 4,
                "q4df_attn_scratch",
            )?
            .dev_ptr();
        let attn_out_ptr = up.alloc(bs * q_dim * 4, "q4df_attn_out")?.dev_ptr();
        let o_out_ptr = up.alloc(bs * d * 4, "q4df_o_out")?.dev_ptr();
        let mlp_h_ptr = up.alloc(bs * ff * 4, "q4df_mlp_h")?.dev_ptr();
        let mlp_out_ptr = up.alloc(bs * d * 4, "q4df_mlp_out")?.dev_ptr();
        let base_logits_ptr = up.alloc(n_draft * n_short_cap * 4, "q4df_base_logits")?.dev_ptr();
        let sel_g_ptr = up.alloc(n_draft * rank * 4, "q4df_sel_g")?.dev_ptr();
        let part_vals_ptr = up
            .alloc(n_draft * Q4DF_TOPK_CTAS * Q4DF_TOP_K * 4, "q4df_part_vals")?
            .dev_ptr();
        let part_ids_ptr = up
            .alloc(n_draft * Q4DF_TOPK_CTAS * Q4DF_TOP_K * 4, "q4df_part_ids")?
            .dev_ptr();
        let gemv_splitk_ptr = up
            .alloc(
                (Q4DF_GEMV_SPLIT_K as usize) * bs * d.max(conv_proj_dim) * 4,
                "q4df_gemv_splitk",
            )?
            .dev_ptr();

        let (dbg_cand_buf, dbg_unary_buf, dbg_scores_buf) = if opts.debug_select {
            (
                Some(up.alloc(n_draft * Q4DF_TOP_K * 4, "q4df_dbg_cand")?),
                Some(up.alloc(n_draft * Q4DF_TOP_K * 4, "q4df_dbg_unary")?),
                Some(up.alloc(n_draft * Q4DF_TOP_K * 4, "q4df_dbg_scores")?),
            )
        } else {
            (None, None, None)
        };

        let sample_in_buf = up.alloc(
            std::mem::size_of::<Q4DfSampleInput>().max(64),
            "q4df_sample_in",
        )?;
        let host_sample_in =
            PinnedHostBuffer::alloc(std::mem::size_of::<Q4DfSampleInput>().max(64))?;
        let sampled_cand_ids_ptr = up
            .alloc(n_draft * Q4DF_TOP_K * 4, "q4df_sampled_cids")?
            .dev_ptr();
        let sampled_cand_probs_ptr = up
            .alloc(n_draft * Q4DF_TOP_K * 4, "q4df_sampled_cprobs")?
            .dev_ptr();

        let inj_pos_buf = up.alloc(16, "q4df_inj_pos")?;
        let inj_pos_hosts = [
            PinnedHostBuffer::alloc(16)?,
            PinnedHostBuffer::alloc(16)?,
            PinnedHostBuffer::alloc(16)?,
            PinnedHostBuffer::alloc(16)?,
        ];
        let vram_bytes = up.bytes;
        let inject_stream = CudaStream::new()?;
        let taps_ready_ev = CudaEvent::new()?;
        let taps_consumed_ev = CudaEvent::new()?;
        let inject_done_ev = CudaEvent::new()?;

        let Uploader { owned, .. } = up;

        Ok(Self {
            device,
            cfg,
            opts: opts.clone(),
            vocab_size,
            n_base,
            extra_cap,
            n_short_cap,
            ring_cap,
            n_ctx: 0,
            vram_bytes,
            _owned: owned,
            _mapped_codebooks: mapped_codebooks,
            inject_stream,
            taps_ready_ev,
            taps_consumed_ev,
            inject_done_ev,
            taps_pending: false,
            inject_pending: false,
            inj_pos_buf,
            inj_pos_hosts,
            inject_graphs: HashMap::new(),
            target_embd,
            target_lm_head,
            fc_proj,
            hidden_norm,
            final_norm,
            hidden_proj,
            codebook_a,
            codebook_b,
            layers,
            inj_concat_buf,
            inj_fc_buf,
            inj_c_buf,
            inj_k_ptrs,
            inj_v_ptrs,
            step_buf,
            host_step,
            ids_buf,
            host_ids,
            extras: Vec::new(),
            extra_seen: vec![0u64; vocab_size.div_ceil(64)],
            ids_dirty: false,
            res_ptr,
            h_ptr,
            h_conv_ptr,
            delta_ptr,
            q_ptr,
            k_ptr,
            v_ptr,
            attn_scratch_ptr,
            attn_out_ptr,
            o_out_ptr,
            mlp_h_ptr,
            mlp_out_ptr,
            base_logits_ptr,
            sel_g_ptr,
            part_vals_ptr,
            part_ids_ptr,
            gemv_splitk_ptr,
            h_buf,
            dbg_cand_buf,
            dbg_unary_buf,
            dbg_scores_buf,
            sample_in_buf,
            host_sample_in,
            sampled_cand_ids_ptr,
            sampled_cand_probs_ptr,
            draft_graph: None,
            draft_sampled_graph: None,
            batch_slots: Vec::new(),
            batch_steps_dev: None,
            batch_steps_host: None,
        })
    }

    pub fn config(&self) -> &DFlash2Config {
        &self.cfg
    }

    pub fn vram_bytes(&self) -> u64 {
        let batch_b: u64 = self
            .batch_slots
            .iter()
            .map(|s| {
                s.ctx_k.iter().map(|b| b.len() as u64).sum::<u64>()
                    + s.ctx_v.iter().map(|b| b.len() as u64).sum::<u64>()
            })
            .sum();
        self.vram_bytes + batch_b
    }

    /// Lazily allocates compact `ring_cap = 1024` per-slot DFlash2 KV rings (`~20 MiB/slot`)
    /// for up to `QWEN4_BATCH_DFLASH_MAX_SLOTS` (`4`) concurrent batch slots (`C = 2..=4`).
    pub fn ensure_batch_slots(&mut self, max_slots: usize) -> Result<()> {
        let need = max_slots.min(QWEN4_BATCH_DFLASH_MAX_SLOTS);
        if self.batch_slots.len() >= need {
            return Ok(());
        }
        let n_layers = self.cfg.num_hidden_layers;
        let kv_dim = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let ring_cap = BATCH_DFLASH_RING_CAP.max(self.cfg.effective_sliding_window().next_power_of_two()).min(2048);
        let bytes = ring_cap * kv_dim * 2;
        while self.batch_slots.len() < need {
            let mut ctx_k = Vec::with_capacity(n_layers);
            let mut ctx_v = Vec::with_capacity(n_layers);
            for l in 0..n_layers {
                ctx_k.push(self.device.alloc_zeroed(bytes.max(64), Some(&format!("q4df_bk_{l}")))?);
                ctx_v.push(self.device.alloc_zeroed(bytes.max(64), Some(&format!("q4df_bv_{l}")))?);
            }
            self.batch_slots.push(BatchDFlashSlot {
                ctx_k,
                ctx_v,
                n_ctx: 0,
                ring_cap,
                draft_graph: None,
            });
        }
        Ok(())
    }

    pub fn reset_batch_slot(&mut self, slot: usize) {
        if let Some(bs) = self.batch_slots.get_mut(slot) {
            bs.n_ctx = 0;
        }
    }

    pub fn batch_slot_ctx_len(&self, slot: usize) -> usize {
        self.batch_slots.get(slot).map_or(0, |s| s.n_ctx)
    }

    pub fn inject_batch_slot(
        &mut self,
        stream: &CudaStream,
        slot: usize,
        taps: &[u64],
        tap_tok_off: usize,
        pos0: usize,
        n_tok: usize,
    ) -> Result<()> {
        if n_tok == 0 || slot >= self.batch_slots.len() {
            return Ok(());
        }
        let n_layers = self.layers.len();
        let saved_ring = self.ring_cap;
        let saved_n_ctx = self.n_ctx;
        let mut saved_k = [0u64; Q4DF_MAX_LAYERS];
        let mut saved_v = [0u64; Q4DF_MAX_LAYERS];
        for l in 0..n_layers {
            saved_k[l] = self.layers[l].ctx_k;
            saved_v[l] = self.layers[l].ctx_v;
            self.layers[l].ctx_k = self.batch_slots[slot].ctx_k[l].dev_ptr();
            self.layers[l].ctx_v = self.batch_slots[slot].ctx_v[l].dev_ptr();
        }
        self.ring_cap = self.batch_slots[slot].ring_cap;
        self.n_ctx = self.batch_slots[slot].n_ctx;
        let res = self.inject_on(Some(stream), taps, tap_tok_off, pos0, n_tok);
        let new_n_ctx = self.n_ctx;
        for l in 0..n_layers {
            self.layers[l].ctx_k = saved_k[l];
            self.layers[l].ctx_v = saved_v[l];
        }
        self.ring_cap = saved_ring;
        self.n_ctx = saved_n_ctx;
        res?;
        self.batch_slots[slot].n_ctx = new_n_ctx;
        Ok(())
    }

    pub fn draft_batch_slot(
        &mut self,
        stream: &CudaStream,
        slot: usize,
        anchor: u32,
        max_k: usize,
    ) -> Result<Vec<u32>> {
        if slot >= self.batch_slots.len() || self.batch_slots[slot].n_ctx == 0 {
            return Err(EngineError::InvalidArgument(format!(
                "dflash2 batch slot {slot} not primed"
            )));
        }
        let n_layers = self.layers.len();
        let saved_ring = self.ring_cap;
        let saved_n_ctx = self.n_ctx;
        let mut saved_k = [0u64; Q4DF_MAX_LAYERS];
        let mut saved_v = [0u64; Q4DF_MAX_LAYERS];
        for l in 0..n_layers {
            saved_k[l] = self.layers[l].ctx_k;
            saved_v[l] = self.layers[l].ctx_v;
            self.layers[l].ctx_k = self.batch_slots[slot].ctx_k[l].dev_ptr();
            self.layers[l].ctx_v = self.batch_slots[slot].ctx_v[l].dev_ptr();
        }
        self.ring_cap = self.batch_slots[slot].ring_cap;
        self.n_ctx = self.batch_slots[slot].n_ctx;

        let res = (|| -> Result<(Vec<u32>, Vec<f32>)> {
            self.upload_ids(stream)?;
            self.upload_draft_step(stream, anchor)?;
            if self.opts.use_graph {
                if self.batch_slots[slot].draft_graph.is_none() {
                    GraphCapture::begin(stream)?;
                    let r = self.launch_draft(stream, false);
                    let g = GraphCapture::end_instantiate(stream);
                    r?;
                    self.batch_slots[slot].draft_graph = Some(g?);
                }
                self.batch_slots[slot]
                    .draft_graph
                    .as_ref()
                    .unwrap()
                    .launch(stream)?;
            } else {
                self.launch_draft(stream, false)?;
            }
            let st_bytes = std::mem::size_of::<DsStep>();
            self.step_buf
                .download_to_pinned_async(stream, &mut self.host_step, st_bytes)?;
            stream.synchronize()?;
            let st = self.host_step.read_pod::<DsStep>()?;
            let k = self.cfg.dflash_config.block_size - 1;
            Ok((st.tok[..k].to_vec(), st.conf[..k].to_vec()))
        })();

        for l in 0..n_layers {
            self.layers[l].ctx_k = saved_k[l];
            self.layers[l].ctx_v = saved_v[l];
        }
        self.ring_cap = saved_ring;
        self.n_ctx = saved_n_ctx;

        let (toks, confs) = res?;
        let k_lim = max_k.min(toks.len());
        let draft_cost_ms = env_f32("LOOPY_QWEN4_DFLASH_DRAFT_COST").unwrap_or(0.25);
        let conf_pow = env_f32("LOOPY_QWEN4_DFLASH_CONF_POW").unwrap_or(1.60);
        let keep = select_dflash_draft_count(&confs, k_lim, draft_cost_ms, conf_pow).max(1.min(k_lim));
        Ok(toks[..keep].to_vec())
    }

    /// Pipelined multi-slot Batch DFlash2 drafting across `C = 2..=16` active slots:
    /// uploads all `C` `DsStep` anchors in ONE H2D DMA, launches all `C` cached slot draft graphs
    /// back-to-back on `stream` with ZERO intermediate `stream.synchronize()`, downloads all `C`
    /// `DsStep` results in ONE D2H DMA, and synchronizes ONCE for the entire batch!
    pub fn draft_batch_slots_pipelined(
        &mut self,
        stream: &CudaStream,
        slot_anchors: &[(usize, u32)],
        max_k: usize,
    ) -> Result<Vec<(Vec<u32>, Vec<f32>)>> {
        let n_act = slot_anchors.len();
        if n_act == 0 {
            return Ok(Vec::new());
        }
        if n_act > QWEN4_BATCH_DFLASH_MAX_SLOTS {
            return Err(EngineError::InvalidArgument(format!(
                "draft_batch_slots_pipelined: n_act={n_act} exceeds {QWEN4_BATCH_DFLASH_MAX_SLOTS}"
            )));
        }
        for &(slot, _) in slot_anchors {
            if slot >= self.batch_slots.len() {
                return Err(EngineError::InvalidArgument(format!(
                    "batch dflash slot {slot} not initialized (len={})",
                    self.batch_slots.len()
                )));
            }
        }

        let st_bytes = std::mem::size_of::<DsStep>();
        let total_bytes = QWEN4_BATCH_DFLASH_MAX_SLOTS * st_bytes;
        if self.batch_steps_dev.is_none() {
            self.batch_steps_dev = Some(
                self.device
                    .alloc_zeroed(total_bytes, Some("q4df_batch_steps"))?,
            );
            self.batch_steps_host = Some(PinnedHostBuffer::alloc(total_bytes)?);
        }

        self.upload_ids(stream)?;
        let n_short_u32 = self.n_short() as u32;
        let mut host_steps = Vec::with_capacity(n_act);
        for &(slot, anchor) in slot_anchors {
            host_steps.push(DsStep {
                n_ctx: self.batch_slots[slot].n_ctx as u32,
                anchor,
                prev: anchor,
                inj_pos0: 0,
                n_short: n_short_u32,
                ..DsStep::default()
            });
        }
        let batch_host = self.batch_steps_host.as_mut().unwrap();
        let batch_dev = Arc::clone(self.batch_steps_dev.as_ref().unwrap());
        batch_host.write_pod(&host_steps)?;
        batch_dev.upload_from_pinned_async(stream, batch_host, n_act * st_bytes)?;

        let n_layers = self.layers.len();
        let saved_ring = self.ring_cap;
        let saved_n_ctx = self.n_ctx;
        let mut saved_k = [0u64; Q4DF_MAX_LAYERS];
        let mut saved_v = [0u64; Q4DF_MAX_LAYERS];
        for l in 0..n_layers {
            saved_k[l] = self.layers[l].ctx_k;
            saved_v[l] = self.layers[l].ctx_v;
        }

        let launch_res = (|| -> Result<()> {
            for (idx, &(slot, _anchor)) in slot_anchors.iter().enumerate() {
                let off_bytes = idx * st_bytes;
                // Stage slot's DsStep into fixed `self.step_buf` on GPU (zero host sync!).
                self.step_buf.copy_d2d_async(
                    0,
                    batch_dev.dev_ptr() + off_bytes as u64,
                    st_bytes,
                    stream,
                )?;
                for l in 0..n_layers {
                    self.layers[l].ctx_k = self.batch_slots[slot].ctx_k[l].dev_ptr();
                    self.layers[l].ctx_v = self.batch_slots[slot].ctx_v[l].dev_ptr();
                }
                self.ring_cap = self.batch_slots[slot].ring_cap;
                self.n_ctx = self.batch_slots[slot].n_ctx;

                if self.opts.use_graph {
                    if self.batch_slots[slot].draft_graph.is_none() {
                        GraphCapture::begin(stream)?;
                        let r = self.launch_draft(stream, false);
                        let g = GraphCapture::end_instantiate(stream);
                        r?;
                        self.batch_slots[slot].draft_graph = Some(g?);
                    }
                    self.batch_slots[slot]
                        .draft_graph
                        .as_ref()
                        .unwrap()
                        .launch(stream)?;
                } else {
                    self.launch_draft(stream, false)?;
                }

                // Save slot's output DsStep back into `batch_dev[idx]` on GPU!
                batch_dev.copy_d2d_async(
                    off_bytes,
                    self.step_buf.dev_ptr(),
                    st_bytes,
                    stream,
                )?;
            }
            Ok(())
        })();

        for l in 0..n_layers {
            self.layers[l].ctx_k = saved_k[l];
            self.layers[l].ctx_v = saved_v[l];
        }
        self.ring_cap = saved_ring;
        self.n_ctx = saved_n_ctx;
        launch_res?;

        let batch_host = self.batch_steps_host.as_mut().unwrap();
        batch_dev.download_to_pinned_async(stream, batch_host, n_act * st_bytes)?;
        stream.synchronize()?;

        let out_steps = batch_host.read_pod_vec::<DsStep>(n_act)?;
        let k = (self.cfg.dflash_config.block_size - 1).min(max_k);
        let mut results = Vec::with_capacity(n_act);
        for st in out_steps {
            results.push((st.tok[..k].to_vec(), st.conf[..k].to_vec()));
        }
        Ok(results)
    }

    pub fn n_short(&self) -> usize {
        self.n_base + self.extras.len()
    }

    pub fn n_ctx(&self) -> usize {
        self.n_ctx
    }

    pub fn set_ctx_len(&mut self, n_ctx: usize) {
        self.n_ctx = n_ctx;
    }

    pub fn in_shortlist(&self, tok: u32) -> bool {
        let i = tok as usize;
        if i < self.n_base {
            return true;
        }
        if i >= self.vocab_size {
            return false;
        }
        (self.extra_seen[i / 64] & (1u64 << (i % 64))) != 0
    }

    pub fn reset(&mut self) {
        if self.inject_pending {
            let _ = self.inject_stream.synchronize();
            self.taps_pending = false;
            self.inject_pending = false;
        }
        self.n_ctx = 0;
        self.extras.clear();
        self.extra_seen.fill(0);
        self.ids_dirty = false;
    }

    pub fn note_tokens(&mut self, tokens: &[u32]) {
        let mut changed = false;
        for &t in tokens {
            let i = t as usize;
            if i < self.n_base || i >= self.vocab_size || self.extras.len() >= self.extra_cap {
                continue;
            }
            let (w, b) = (i / 64, 1u64 << (i % 64));
            if self.extra_seen[w] & b == 0 {
                self.extra_seen[w] |= b;
                self.extras.push(t);
                changed = true;
            }
        }
        self.ids_dirty |= changed;
    }

    fn upload_ids(&mut self, stream: &CudaStream) -> Result<()> {
        if self.ids_dirty && !self.extras.is_empty() {
            let bytes = self.host_ids.write_pod(&self.extras)?;
            self.ids_buf
                .upload_from_pinned_async(stream, &self.host_ids, bytes)?;
        }
        self.ids_dirty = false;
        Ok(())
    }

    fn upload_draft_step(&mut self, stream: &CudaStream, anchor: u32) -> Result<()> {
        let st = DsStep {
            n_ctx: self.n_ctx as u32,
            anchor,
            prev: anchor,
            inj_pos0: 0,
            n_short: self.n_short() as u32,
            ..DsStep::default()
        };
        let bytes = self.host_step.write_pod(&[st])?;
        self.step_buf
            .upload_from_pinned_async(stream, &self.host_step, bytes)?;
        Ok(())
    }

    pub fn wait_async_taps(&mut self, engine_stream: &CudaStream) -> Result<()> {
        if self.taps_pending {
            engine_stream.wait_event(&self.taps_consumed_ev)?;
            self.taps_pending = false;
        }
        Ok(())
    }

    pub fn wait_async_inject(&mut self, engine_stream: &CudaStream) -> Result<()> {
        if self.inject_pending {
            engine_stream.wait_event(&self.inject_done_ev)?;
            self.taps_pending = false;
            self.inject_pending = false;
        }
        Ok(())
    }

    pub fn inject(
        &mut self,
        stream: &CudaStream,
        taps: &[u64],
        tap_tok_off: usize,
        pos0: usize,
        n_tok: usize,
    ) -> Result<()> {
        self.inject_on(Some(stream), taps, tap_tok_off, pos0, n_tok)
    }

    pub fn begin_async_inject(
        &mut self,
        engine_stream: &CudaStream,
        taps: &[u64],
        tap_tok_off: usize,
        pos0: usize,
        n_tok: usize,
    ) -> Result<()> {
        if n_tok == 0 {
            return Ok(());
        }
        self.taps_ready_ev.record(engine_stream)?;
        self.inject_stream.wait_event(&self.taps_ready_ev)?;
        self.inject_on(None, taps, tap_tok_off, pos0, n_tok)?;
        self.inject_done_ev.record(&self.inject_stream)?;
        self.taps_pending = true;
        self.inject_pending = true;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_inject_chunk_kernels(
        &self,
        s: &CudaStream,
        taps: &[u64],
        n_taps: usize,
        tap_tok_off: u32,
        chunk: u32,
        inj_pos0: u32,
        inj_pos_ptr: u64,
        d: u32,
        kv_dim: u32,
        n_layers: usize,
    ) -> Result<()> {
        let mut concat_args = Q4DfTapConcatArgs {
            out: self.inj_concat_buf.dev_ptr(),
            n_taps: n_taps as u32,
            tap_tok_off,
            n_tok: chunk,
            d,
            ..Q4DfTapConcatArgs::default()
        };
        concat_args.taps[..n_taps].copy_from_slice(taps);
        q4df::tap_concat(s, &concat_args)?;

        let mut g_fc = DsGemvArgs {
            n_seg: 1,
            n_tok: chunk,
            x_stride: (n_taps as u32) * d,
            ..DsGemvArgs::default()
        };
        g_fc.seg[0] = DsSeg {
            w: self.fc_proj,
            x: self.inj_concat_buf.dev_ptr(),
            out: self.inj_fc_buf.dev_ptr(),
            out_stride: d,
            ..DsSeg::default()
        };
        kd::gemv(s, &g_fc)?;

        kd::norm_quant_f4(
            s,
            &DsNormArgs {
                a: self.inj_fc_buf.dev_ptr(),
                b: 0,
                sum_out: 0,
                gamma: self.hidden_norm,
                out: self.inj_c_buf.dev_ptr(),
                n_tok: chunk,
                d,
                eps: self.cfg.rms_norm_eps,
                pad: 0,
            },
        )?;

        if 2 * n_layers <= kd::DS_MAX_SEGS {
            let mut gkv = DsGemvArgs {
                n_seg: (2 * n_layers) as u32,
                n_tok: chunk,
                x_stride: d,
                ..DsGemvArgs::default()
            };
            for (l, lw) in self.layers.iter().enumerate() {
                gkv.seg[l] = DsSeg {
                    w: lw.k_proj,
                    x: self.inj_c_buf.dev_ptr(),
                    out: self.inj_k_ptrs[l],
                    out_stride: kv_dim,
                    ..DsSeg::default()
                };
                gkv.seg[n_layers + l] = DsSeg {
                    w: lw.v_proj,
                    x: self.inj_c_buf.dev_ptr(),
                    out: self.inj_v_ptrs[l],
                    out_stride: kv_dim,
                    ..DsSeg::default()
                };
            }
            kd::gemv_preq(s, &gkv)?;
        } else {
            let mut gk = DsGemvArgs {
                n_seg: n_layers as u32,
                n_tok: chunk,
                x_stride: d,
                ..DsGemvArgs::default()
            };
            let mut gv = gk;
            for (l, lw) in self.layers.iter().enumerate() {
                gk.seg[l] = DsSeg {
                    w: lw.k_proj,
                    x: self.inj_c_buf.dev_ptr(),
                    out: self.inj_k_ptrs[l],
                    out_stride: kv_dim,
                    ..DsSeg::default()
                };
                gv.seg[l] = DsSeg {
                    w: lw.v_proj,
                    x: self.inj_c_buf.dev_ptr(),
                    out: self.inj_v_ptrs[l],
                    out_stride: kv_dim,
                    ..DsSeg::default()
                };
            }
            kd::gemv_preq(s, &gk)?;
            kd::gemv_preq(s, &gv)?;
        }

        let mut store = Q4DfCtxStoreArgs {
            inj_pos0,
            pad: 0,
            inj_pos_ptr,
            n_layers: n_layers as u32,
            n_tok: chunk,
            n_kv_heads: self.cfg.num_key_value_heads as u32,
            head_dim: self.cfg.head_dim as u32,
            rope_dim: self.cfg.head_dim as u32,
            ring_cap: self.ring_cap as u32,
            eps: self.cfg.rms_norm_eps,
            theta: self.cfg.effective_rope_theta(),
            ..Q4DfCtxStoreArgs::default()
        };
        for (l, lw) in self.layers.iter().enumerate() {
            store.k_raw[l] = self.inj_k_ptrs[l];
            store.v_raw[l] = self.inj_v_ptrs[l];
            store.k_norm[l] = lw.k_norm;
            store.ctx_k[l] = lw.ctx_k;
            store.ctx_v[l] = lw.ctx_v;
        }
        q4df::ctx_kv_store(s, &store)?;
        Ok(())
    }

    fn inject_on(
        &mut self,
        sync_stream: Option<&CudaStream>,
        taps: &[u64],
        tap_tok_off: usize,
        pos0: usize,
        n_tok: usize,
    ) -> Result<()> {
        if n_tok == 0 {
            return Ok(());
        }
        let n_taps = self.cfg.dflash_config.target_layer_ids.len();
        if taps.len() != n_taps {
            return Err(EngineError::InvalidArgument(format!(
                "dflash inject expected {n_taps} taps, got {}",
                taps.len()
            )));
        }
        let d = self.cfg.hidden_size as u32;
        let kv_dim = (self.cfg.num_key_value_heads * self.cfg.head_dim) as u32;
        let n_layers = self.cfg.num_hidden_layers;
        let use_inject_graph = sync_stream.is_none()
            && self.opts.use_graph
            && env_flag("LOOPY_QWEN4_DFLASH_INJECT_GRAPH", true);
        let mut taps_sig = 0xcbf2_9ce4_8422_2325u64;
        for &tp in taps {
            taps_sig ^= tp;
            taps_sig = taps_sig.wrapping_mul(0x0000_0100_0000_01b3);
        }

        let mut off = 0usize;
        while off < n_tok {
            let chunk = (n_tok - off).min(16);
            let is_last = off + chunk == n_tok;
            let tap_off_u32 = (tap_tok_off + off) as u32;
            let chunk_u32 = chunk as u32;

            if use_inject_graph && tap_off_u32 <= 48 {
                let slot_idx = (off / 16) & 3;
                let pos_val = [(pos0 + off) as u32, 0, 0, 0];
                self.inj_pos_hosts[slot_idx].write_pod(&pos_val)?;
                self.inj_pos_buf.upload_from_pinned_async(
                    &self.inject_stream,
                    &self.inj_pos_hosts[slot_idx],
                    16,
                )?;
                let gkey = (tap_off_u32, chunk_u32, taps_sig);
                if !self.inject_graphs.contains_key(&gkey) {
                    let inj_pos_ptr = self.inj_pos_buf.dev_ptr();
                    GraphCapture::begin(&self.inject_stream)?;
                    let cap_res = self.encode_inject_chunk_kernels(
                        &self.inject_stream,
                        taps,
                        n_taps,
                        tap_off_u32,
                        chunk_u32,
                        0,
                        inj_pos_ptr,
                        d,
                        kv_dim,
                        n_layers,
                    );
                    match cap_res {
                        Ok(()) => {
                            let exec = GraphCapture::end_instantiate(&self.inject_stream)?;
                            self.inject_graphs.insert(gkey, exec);
                        }
                        Err(e) => {
                            let _ = GraphCapture::end_instantiate(&self.inject_stream);
                            return Err(e);
                        }
                    }
                }
                self.inject_graphs
                    .get(&gkey)
                    .unwrap()
                    .launch(&self.inject_stream)?;
                if is_last {
                    self.taps_consumed_ev.record(&self.inject_stream)?;
                }
                off += chunk;
                continue;
            }

            let s: &CudaStream = match sync_stream {
                Some(st) => st,
                None => &self.inject_stream,
            };
            self.encode_inject_chunk_kernels(
                s,
                taps,
                n_taps,
                tap_off_u32,
                chunk_u32,
                (pos0 + off) as u32,
                0,
                d,
                kv_dim,
                n_layers,
            )?;
            if sync_stream.is_none() && is_last {
                self.taps_consumed_ev.record(s)?;
            }

            off += chunk;
        }
        self.n_ctx = pos0 + n_tok;
        Ok(())
    }

    fn launch_draft(&self, stream: &CudaStream, sampled: bool) -> Result<()> {
        let bs = self.cfg.dflash_config.block_size as u32;
        let n_draft = bs - 1;
        let d = self.cfg.hidden_size as u32;
        let ff = self.cfg.intermediate_size as u32;
        let q_dim = (self.cfg.num_attention_heads * self.cfg.head_dim) as u32;
        let kv_dim = (self.cfg.num_key_value_heads * self.cfg.head_dim) as u32;
        let num_groups = (self.cfg.hidden_size / self.cfg.dflash_config.conv_group_size) as u32;
        let conv_proj_dim = 2 * (self.cfg.dflash_config.conv_kernel_size as u32) * num_groups;
        let eps = self.cfg.rms_norm_eps;
        let st_ptr = self.step_buf.dev_ptr();

        q4df::embed(
            stream,
            &Q4DfEmbedArgs {
                st: st_ptr,
                embd: self.target_embd,
                out: self.res_ptr,
                mask_tok_id: self.cfg.dflash_config.mask_token_id,
                len: bs,
                d,
                pad: 0,
            },
        )?;

        kd::norm_quant_f4(
            stream,
            &DsNormArgs {
                a: self.res_ptr,
                b: 0,
                sum_out: 0,
                gamma: self.layers[0].input_ln,
                out: self.h_ptr,
                n_tok: bs,
                d,
                eps,
                pad: 0,
            },
        )?;

        for (i, lw) in self.layers.iter().enumerate() {
            if i > 0 {
                kd::norm_quant_f4(
                    stream,
                    &DsNormArgs {
                        a: self.res_ptr,
                        b: self.h_ptr,
                        sum_out: self.res_ptr,
                        gamma: lw.input_ln,
                        out: self.h_ptr,
                        n_tok: bs,
                        d,
                        eps,
                        pad: 0,
                    },
                )?;
            }

            // Attention conv projection & input conv
            let mut g_acp = DsGemvArgs {
                n_seg: 1,
                n_tok: bs,
                x_stride: d,
                ..DsGemvArgs::default()
            };
            g_acp.seg[0] = DsSeg {
                w: lw.attn_conv_proj,
                x: self.h_ptr,
                out: self.delta_ptr,
                out_stride: conv_proj_dim,
                ..DsSeg::default()
            };
            kd::gemv_splitk_preq(stream, &g_acp, self.gemv_splitk_ptr, q4df_gemv_split_k())?;

            q4df::grouped_conv(
                stream,
                &Q4DfConvArgs {
                    x: self.h_ptr,
                    delta: self.delta_ptr,
                    base_side: lw.attn_conv_base_s0,
                    out: self.h_conv_ptr,
                    block_size: bs,
                    d,
                    num_groups,
                    side: 0,
                },
            )?;

            // Fused Q/K/V projections on conv input
            let mut g_qkv = DsGemvArgs {
                n_seg: 3,
                n_tok: bs,
                x_stride: d,
                ..DsGemvArgs::default()
            };
            g_qkv.seg[0] = DsSeg {
                w: lw.q_proj,
                x: self.h_conv_ptr,
                out: self.q_ptr,
                out_stride: q_dim,
                ..DsSeg::default()
            };
            g_qkv.seg[1] = DsSeg {
                w: lw.k_proj,
                x: self.h_conv_ptr,
                out: self.k_ptr,
                out_stride: kv_dim,
                ..DsSeg::default()
            };
            g_qkv.seg[2] = DsSeg {
                w: lw.v_proj,
                x: self.h_conv_ptr,
                out: self.v_ptr,
                out_stride: kv_dim,
                ..DsSeg::default()
            };
            kd::gemv(stream, &g_qkv)?;

            q4df::attn(
                stream,
                &Q4DfAttnArgs {
                    st: st_ptr,
                    q: self.q_ptr,
                    k: self.k_ptr,
                    v: self.v_ptr,
                    q_norm: lw.q_norm,
                    k_norm: lw.k_norm,
                    ctx_k: lw.ctx_k,
                    ctx_v: lw.ctx_v,
                    scratch: self.attn_scratch_ptr,
                    out: self.attn_out_ptr,
                    len: bs,
                    n_heads: self.cfg.num_attention_heads as u32,
                    n_kv_heads: self.cfg.num_key_value_heads as u32,
                    head_dim: self.cfg.head_dim as u32,
                    rope_dim: self.cfg.head_dim as u32,
                    window: self.cfg.effective_sliding_window() as u32,
                    ring_cap: self.ring_cap as u32,
                    n_splits: Q4DF_ATTN_SPLITS as u32,
                    eps,
                    scale: 1.0f32 / (self.cfg.head_dim as f32).sqrt(),
                    theta: self.cfg.effective_rope_theta(),
                    pad: 0.0,
                },
            )?;

            let mut g_o = DsGemvArgs {
                n_seg: 1,
                n_tok: bs,
                x_stride: q_dim,
                ..DsGemvArgs::default()
            };
            g_o.seg[0] = DsSeg {
                w: lw.o_proj,
                x: self.attn_out_ptr,
                out: self.o_out_ptr,
                out_stride: d,
                ..DsSeg::default()
            };
            kd::gemv(stream, &g_o)?;

            q4df::grouped_conv(
                stream,
                &Q4DfConvArgs {
                    x: self.o_out_ptr,
                    delta: self.delta_ptr,
                    base_side: lw.attn_conv_base_s1,
                    out: self.h_conv_ptr,
                    block_size: bs,
                    d,
                    num_groups,
                    side: 1,
                },
            )?;

            // Residual add + post-attention layernorm
            kd::norm_quant_f4(
                stream,
                &DsNormArgs {
                    a: self.res_ptr,
                    b: self.h_conv_ptr,
                    sum_out: self.res_ptr,
                    gamma: lw.post_attn_ln,
                    out: self.h_ptr,
                    n_tok: bs,
                    d,
                    eps,
                    pad: 0,
                },
            )?;

            // MLP conv projection & input conv
            let mut g_mcp = DsGemvArgs {
                n_seg: 1,
                n_tok: bs,
                x_stride: d,
                ..DsGemvArgs::default()
            };
            g_mcp.seg[0] = DsSeg {
                w: lw.mlp_conv_proj,
                x: self.h_ptr,
                out: self.delta_ptr,
                out_stride: conv_proj_dim,
                ..DsSeg::default()
            };
            kd::gemv_splitk_preq(stream, &g_mcp, self.gemv_splitk_ptr, q4df_gemv_split_k())?;

            q4df::grouped_conv(
                stream,
                &Q4DfConvArgs {
                    x: self.h_ptr,
                    delta: self.delta_ptr,
                    base_side: lw.mlp_conv_base_s0,
                    out: self.h_conv_ptr,
                    block_size: bs,
                    d,
                    num_groups,
                    side: 0,
                },
            )?;

            // Fused SwiGLU gate * up -> down -> output conv
            let mut g_gu = DsGemvArgs {
                n_seg: 1,
                n_tok: bs,
                x_stride: d,
                ..DsGemvArgs::default()
            };
            g_gu.seg[0] = DsSeg {
                w: lw.gate_proj,
                w2: lw.up_proj,
                x: self.h_conv_ptr,
                out: self.mlp_h_ptr,
                out_stride: ff,
                glu: 1,
                ..DsSeg::default()
            };
            kd::gemv(stream, &g_gu)?;

            let mut g_dn = DsGemvArgs {
                n_seg: 1,
                n_tok: bs,
                x_stride: ff,
                ..DsGemvArgs::default()
            };
            g_dn.seg[0] = DsSeg {
                w: lw.down_proj,
                x: self.mlp_h_ptr,
                out: self.mlp_out_ptr,
                out_stride: d,
                ..DsSeg::default()
            };
            kd::gemv_splitk(stream, &g_dn, self.gemv_splitk_ptr, q4df_gemv_split_k())?;

            q4df::grouped_conv(
                stream,
                &Q4DfConvArgs {
                    x: self.mlp_out_ptr,
                    delta: self.delta_ptr,
                    base_side: lw.mlp_conv_base_s1,
                    out: self.h_ptr,
                    block_size: bs,
                    d,
                    num_groups,
                    side: 1,
                },
            )?;
        }

        // Final residual add + norm into self.h_ptr ([bs, d]), quantizing rows 1..bs into preq[0..n_draft].
        kd::norm_quant_f4(
            stream,
            &DsNormArgs {
                a: self.res_ptr,
                b: self.h_ptr,
                sum_out: self.res_ptr,
                gamma: self.final_norm,
                out: self.h_ptr,
                n_tok: bs,
                d,
                eps,
                pad: 1,
            },
        )?;

        // NOTE: DsBaseArgs skips row 0 (+ d internally), so pass h_ptr directly for rows 1..7!
        kd::base_preq(
            stream,
            &DsBaseArgs {
                st: st_ptr,
                out_w: self.target_lm_head,
                x: self.h_ptr,
                ids: self.ids_buf.dev_ptr(),
                base: self.base_logits_ptr,
                n_base: self.n_base as u32,
                n_short: self.n_short_cap as u32,
                n_tok: n_draft,
                d,
            },
        )?;

        // hidden_projection GEMV needs explicit skip past row 0 (anchor row).
        let mut g_hp = DsGemvArgs {
            n_seg: 1,
            n_tok: n_draft,
            x_stride: d,
            ..DsGemvArgs::default()
        };
        g_hp.seg[0] = DsSeg {
            w: self.hidden_proj,
            x: self.h_ptr + (d as u64) * 4,
            out: self.sel_g_ptr,
            out_stride: Q4DF_SELECTOR_RANK as u32,
            ..DsSeg::default()
        };
        kd::gemv_splitk_preq(stream, &g_hp, self.gemv_splitk_ptr, q4df_gemv_split_k())?;

        let sel_args = Q4DfSelectArgs {
            st: st_ptr,
            base: self.base_logits_ptr,
            ids: self.ids_buf.dev_ptr(),
            g: self.sel_g_ptr,
            codebook_a: self.codebook_a,
            codebook_b: self.codebook_b,
            part_vals: self.part_vals_ptr,
            part_ids: self.part_ids_ptr,
            dbg_cand: self.dbg_cand_buf.as_ref().map_or(0, |b| b.dev_ptr()),
            dbg_unary: self.dbg_unary_buf.as_ref().map_or(0, |b| b.dev_ptr()),
            dbg_scores: self.dbg_scores_buf.as_ref().map_or(0, |b| b.dev_ptr()),
            n_base: self.n_base as u32,
            n_short: self.n_short_cap as u32,
            n_draft,
            rank: Q4DF_SELECTOR_RANK as u32,
            top_k: Q4DF_TOP_K as u32,
            n_ctas: Q4DF_TOPK_CTAS as u32,
            vocab_size: self.vocab_size as u32,
            pad: 0,
        };
        if sampled {
            q4df::select_sampled(
                stream,
                &Q4DfSelectSampledArgs {
                    base: sel_args,
                    sample_in: self.sample_in_buf.dev_ptr(),
                    out_cand_ids: self.sampled_cand_ids_ptr,
                    out_cand_probs: self.sampled_cand_probs_ptr,
                },
            )?;
        } else {
            q4df::select(stream, &sel_args)?;
        }

        Ok(())
    }

    pub fn sampled_cand_ptrs(&self) -> (u64, u64, u32) {
        (
            self.sampled_cand_ids_ptr,
            self.sampled_cand_probs_ptr,
            Q4DF_TOP_K as u32,
        )
    }

    pub fn draft(&mut self, engine_stream: &CudaStream, anchor: u32) -> Result<(Vec<u32>, Vec<f32>)> {
        if self.n_ctx == 0 {
            return Err(EngineError::InvalidArgument(
                "dflash2 draft requires injected context".into(),
            ));
        }
        // When inject_pending is false (e.g., right after sync prefill), bridge engine_stream -> inject_stream.
        // When inject_pending is true, inject is already queued on inject_stream, so draft overlaps commit_verify_replay!
        if !self.inject_pending {
            self.taps_ready_ev.record(engine_stream)?;
            self.inject_stream.wait_event(&self.taps_ready_ev)?;
        }
        let draft_stream = &self.inject_stream;
        if self.ids_dirty && !self.extras.is_empty() {
            let bytes = self.host_ids.write_pod(&self.extras)?;
            self.ids_buf
                .upload_from_pinned_async(draft_stream, &self.host_ids, bytes)?;
        }
        self.ids_dirty = false;
        {
            let st = DsStep {
                n_ctx: self.n_ctx as u32,
                anchor,
                prev: anchor,
                inj_pos0: 0,
                n_short: self.n_short() as u32,
                ..DsStep::default()
            };
            let bytes = self.host_step.write_pod(&[st])?;
            self.step_buf
                .upload_from_pinned_async(draft_stream, &self.host_step, bytes)?;
        }

        if self.opts.use_graph {
            if self.draft_graph.is_none() {
                GraphCapture::begin(draft_stream)?;
                let res = self.launch_draft(draft_stream, false);
                let graph = GraphCapture::end_instantiate(draft_stream);
                res?;
                self.draft_graph = Some(graph?);
            }
            self.draft_graph.as_ref().unwrap().launch(draft_stream)?;
        } else {
            self.launch_draft(draft_stream, false)?;
        }

        let st_bytes = std::mem::size_of::<DsStep>();
        self.step_buf
            .download_to_pinned_async(draft_stream, &mut self.host_step, st_bytes)?;
        draft_stream.synchronize()?;
        self.taps_pending = false;
        self.inject_pending = false;
        let st = self.host_step.read_pod::<DsStep>()?;
        let k = self.cfg.dflash_config.block_size - 1;
        Ok((st.tok[..k].to_vec(), st.conf[..k].to_vec()))
    }

    /// Samples a block of `block_size - 1` tokens from DFlash2's exact top-16 conditional
    /// distribution `q` under `(temp, top_k, min_p, top_p)`, writing `(cand_ids, cand_probs)`
    /// directly in GPU L2 for exact Leviathan/Chen `p/q` lossless rejection sampling!
    pub fn draft_sampled(
        &mut self,
        engine_stream: &CudaStream,
        anchor: u32,
        sampling: &SamplingParams,
        sampler: &mut Sampler,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        if self.n_ctx == 0 {
            return Err(EngineError::InvalidArgument(
                "dflash2 draft_sampled requires injected context".into(),
            ));
        }
        if !self.inject_pending {
            self.taps_ready_ev.record(engine_stream)?;
            self.inject_stream.wait_event(&self.taps_ready_ev)?;
        }
        let draft_stream = &self.inject_stream;
        if self.ids_dirty && !self.extras.is_empty() {
            let bytes = self.host_ids.write_pod(&self.extras)?;
            self.ids_buf
                .upload_from_pinned_async(draft_stream, &self.host_ids, bytes)?;
        }
        self.ids_dirty = false;
        {
            let st = DsStep {
                n_ctx: self.n_ctx as u32,
                anchor,
                prev: anchor,
                inj_pos0: 0,
                n_short: self.n_short() as u32,
                ..DsStep::default()
            };
            let bytes = self.host_step.write_pod(&[st])?;
            self.step_buf
                .upload_from_pinned_async(draft_stream, &self.host_step, bytes)?;
        }
        let k = self.cfg.dflash_config.block_size - 1;
        {
            // Temperature-sharpened top-K proposal distribution `q`: stays on DFlash2's high-prob
            // block trajectory while capturing 2..4-way target splits via exact min(1, p/q).
            // 100% mathematically lossless because min(p, q) + max(0, p - q) == p for ANY valid q!
            // Empirical sweet spot on Qwen4-35B-A3B DFlash2: q_temp ~ 0.35-0.38 across t=0.7..1.0.
            let q_temp = if let Some(scale) = env_f32("LOOPY_QWEN4_DFLASH_PQ_TEMP_SCALE") {
                (sampling.temperature * scale.clamp(0.05, 1.5)).max(1e-5)
            } else {
                (sampling.temperature * 0.55).min(0.38).max(1e-5)
            };
            let default_topk = if sampling.temperature >= 0.85 { 3 } else { 4 };
            let pq_topk_cap = env_usize("LOOPY_QWEN4_DFLASH_PQ_TOPK")
                .unwrap_or(default_topk)
                .clamp(1, Q4DF_TOP_K) as u32;
            let eff_topk = if sampling.top_k > 0 {
                (sampling.top_k as u32).min(pq_topk_cap)
            } else {
                pq_topk_cap
            };
            let mut sinp = Q4DfSampleInput {
                temp: q_temp,
                top_p: sampling.top_p,
                min_p: sampling.min_p.max(0.05),
                top_k: eff_topk,
                u_draft: [0.5f32; 16],
            };
            for u in sinp.u_draft.iter_mut().take(k) {
                *u = sampler.next_uniform_f32();
            }
            let bytes = self.host_sample_in.write_pod(&[sinp])?;
            self.sample_in_buf
                .upload_from_pinned_async(draft_stream, &self.host_sample_in, bytes)?;
        }

        if self.opts.use_graph {
            if self.draft_sampled_graph.is_none() {
                GraphCapture::begin(draft_stream)?;
                let res = self.launch_draft(draft_stream, true);
                let graph = GraphCapture::end_instantiate(draft_stream);
                res?;
                self.draft_sampled_graph = Some(graph?);
            }
            self.draft_sampled_graph
                .as_ref()
                .unwrap()
                .launch(draft_stream)?;
        } else {
            self.launch_draft(draft_stream, true)?;
        }

        let st_bytes = std::mem::size_of::<DsStep>();
        self.step_buf
            .download_to_pinned_async(draft_stream, &mut self.host_step, st_bytes)?;
        draft_stream.synchronize()?;
        self.taps_pending = false;
        self.inject_pending = false;
        let st = self.host_step.read_pod::<DsStep>()?;
        Ok((st.tok[..k].to_vec(), st.conf[..k].to_vec()))
    }

    pub fn draft_debug(&mut self, stream: &CudaStream, anchor: u32) -> Result<Q4DFlashDebugOut> {
        if !self.opts.debug_select {
            return Err(EngineError::InvalidArgument(
                "draft_debug requires Q4DFlashOptions::debug_select = true".into(),
            ));
        }
        self.wait_async_inject(stream)?;
        self.upload_ids(stream)?;
        self.upload_draft_step(stream, anchor)?;
        self.launch_draft(stream, false)?;
        stream.synchronize()?;

        let bs = self.cfg.dflash_config.block_size;
        let d = self.cfg.hidden_size;
        let n_draft = bs - 1;
        let hidden = self.h_buf.read_f32(stream, bs * d)?;
        let cand_ids = self
            .dbg_cand_buf
            .as_ref()
            .unwrap()
            .read_u32(stream, n_draft * Q4DF_TOP_K)?;
        let unary = self
            .dbg_unary_buf
            .as_ref()
            .unwrap()
            .read_f32(stream, n_draft * Q4DF_TOP_K)?;
        let scores = self
            .dbg_scores_buf
            .as_ref()
            .unwrap()
            .read_f32(stream, n_draft * Q4DF_TOP_K)?;
        let st = self.step_buf.read_pod::<DsStep>(stream)?;
        Ok(Q4DFlashDebugOut {
            hidden,
            cand_ids,
            unary,
            scores,
            tokens: st.tok[..n_draft].to_vec(),
            confs: st.conf[..n_draft].to_vec(),
        })
    }
}

#[derive(Clone, Debug, Default)]
pub struct Q4DFlashRunStats {
    pub draft_ms: f64,
    pub verify_ms: f64,
    pub inject_ms: f64,
    pub plain_steps: usize,
    pub suffix_steps: usize,
    pub shortlist_misses: usize,
    pub hist: Vec<usize>,
}

const Q4DF_VERIFY_COST_MS: [f32; 9] = [
    3.39, // T=0 unused
    3.39, // T=1
    3.39, // T=2
    3.98, // T=3
    4.34, // T=4
    4.97, // T=5
    5.60, // T=6
    6.10, // T=7
    6.60, // T=8
];

fn select_dflash_draft_count(
    confs: &[f32],
    max_k: usize,
    draft_cost_ms: f32,
    conf_pow: f32,
) -> usize {
    if let Some(fixed) = env_usize("LOOPY_QWEN4_DFLASH_FIXED_K") {
        return fixed.min(max_k);
    }
    let avail = confs.len().min(max_k);
    if avail == 0 {
        return 0;
    }
    let mut best_k = 0usize;
    let mut best_rate = 1.0f32 / (draft_cost_ms + Q4DF_VERIFY_COST_MS[1]);
    let mut exp_toks = 1.0f32;
    let mut cum_p = 1.0f32;
    for (idx, &p_raw) in confs.iter().take(avail).enumerate() {
        let p = p_raw.clamp(0.0, 1.0).powf(conf_pow);
        cum_p *= p;
        exp_toks += cum_p;
        let t = (idx + 2).min(Q4DF_VERIFY_COST_MS.len() - 1);
        let rate = exp_toks / (draft_cost_ms + Q4DF_VERIFY_COST_MS[t]);
        if rate > best_rate {
            best_rate = rate;
            best_k = idx + 1;
        }
    }
    best_k
}

/// Captures the DFlash2 draft graph once on a tiny prompt so the first request pays zero graph capture cost.
pub fn warmup_qwen4_dflash2(
    engine: &mut CudaQwen4Engine,
    drafter: &mut CudaQwen4DFlash2Drafter,
) -> Result<()> {
    engine.warmup()?;
    engine.warmup_verify_graphs(drafter.config().dflash_config.block_size)?;
    let vocab = engine.weights().config().vocab_size.max(1);
    let n = 4.min(vocab);
    let prompt: Vec<u32> = (0..n as u32).map(|i| 10 + i).collect();
    drafter.reset();
    let pf = engine.prefill_with_dflash_taps(&prompt, SamplingMode::Greedy, |stream, pos0, len, taps| {
        drafter.inject(stream, taps, 0, pos0, len)
    })?;
    drafter.set_ctx_len(prompt.len());
    let _ = drafter.draft(engine.dflash_stream(), pf.next_token_id)?;
    drafter.reset();
    engine.reset()?;
    Ok(())
}

/// Runs generation using DFlash2 block drafting + hybrid SuffixDrafter.
/// Supports BOTH greedy (`temp == 0`, bit-exact vs `SpecMode::Off`) AND `temp > 0`
/// (100% mathematically lossless GPU L2 rejection sampling via `forward_verify_sampled_with_replay`!).
/// Penalized sampling or `SpecMode::Off | SpecMode::Suffix` delegates directly to `engine.generate_with_callback`.
pub fn generate_qwen4_dflash2<F>(
    engine: &mut CudaQwen4Engine,
    drafter: &mut CudaQwen4DFlash2Drafter,
    prompt_tokens: &[u32],
    cfg: &GenerateConfig,
    run_stats: &mut Q4DFlashRunStats,
    on_tokens: F,
) -> Result<GenerationOutput>
where
    F: FnMut(&[u32]) -> bool,
{
    generate_qwen4_dflash2_with_vision(
        engine,
        drafter,
        prompt_tokens,
        &[],
        cfg,
        run_stats,
        on_tokens,
    )
}

/// Runs multimodal DFlash2 block drafting + hybrid SuffixDrafter with Qwen4 ViT embeddings
/// and 3D Interleaved M-RoPE (`sections = [11, 11, 10]`).
pub fn generate_qwen4_dflash2_with_vision<F>(
    engine: &mut CudaQwen4Engine,
    drafter: &mut CudaQwen4DFlash2Drafter,
    prompt_tokens: &[u32],
    vision_spans: &[Qwen4ImageSpan],
    cfg: &GenerateConfig,
    run_stats: &mut Q4DFlashRunStats,
    on_tokens: F,
) -> Result<GenerationOutput>
where
    F: FnMut(&[u32]) -> bool,
{
    generate_qwen4_dflash2_with_vision_and_grammar(
        engine,
        drafter,
        prompt_tokens,
        vision_spans,
        cfg,
        run_stats,
        None,
        on_tokens,
    )
}

/// Runs multimodal DFlash2 block drafting with optional Joint FSM Structured-Output Grammar
/// verification + deterministic jump-forward (`temp == 0` greedy AND `temp > 0` lossless `p/q`!).
#[allow(clippy::too_many_arguments)]
pub fn generate_qwen4_dflash2_with_vision_and_grammar<F>(
    engine: &mut CudaQwen4Engine,
    drafter: &mut CudaQwen4DFlash2Drafter,
    prompt_tokens: &[u32],
    vision_spans: &[Qwen4ImageSpan],
    cfg: &GenerateConfig,
    run_stats: &mut Q4DFlashRunStats,
    grammar: Option<&mut dyn SpecGrammarHook>,
    on_tokens: F,
) -> Result<GenerationOutput>
where
    F: FnMut(&[u32]) -> bool,
{
    generate_qwen4_dflash2_with_vision_and_grammar_and_policy(
        engine,
        drafter,
        prompt_tokens,
        vision_spans,
        cfg,
        &crate::GeneratePolicy::default(),
        run_stats,
        grammar,
        on_tokens,
    )
}

/// Runs multimodal DFlash2 block drafting with optional Joint FSM Structured-Output Grammar
/// AND `GeneratePolicy` (`ignore_eos`, `min_tokens`, single-stream prefix cache reuse, and
/// soft/explicit `thinking_budget` reserve `\n</think>\n` injection).
#[allow(clippy::too_many_arguments)]
pub fn generate_qwen4_dflash2_with_vision_and_grammar_and_policy<F>(
    engine: &mut CudaQwen4Engine,
    drafter: &mut CudaQwen4DFlash2Drafter,
    prompt_tokens: &[u32],
    vision_spans: &[Qwen4ImageSpan],
    cfg: &GenerateConfig,
    policy: &crate::GeneratePolicy,
    run_stats: &mut Q4DFlashRunStats,
    mut grammar: Option<&mut dyn SpecGrammarHook>,
    mut on_tokens: F,
) -> Result<GenerationOutput>
where
    F: FnMut(&[u32]) -> bool,
{
    if prompt_tokens.is_empty() {
        return Err(EngineError::InvalidArgument(
            "prompt cannot be empty".into(),
        ));
    }
    let greedy = cfg.sampling.is_greedy();
    if grammar.is_none()
        && ((!greedy && cfg.sampling.has_penalties())
            || matches!(cfg.spec_mode, SpecMode::Off | SpecMode::Suffix))
    {
        return engine.generate_with_vision_and_policy_callback(
            prompt_tokens,
            vision_spans,
            cfg,
            policy,
            on_tokens,
        );
    }

    let window_cap = drafter.config().effective_sliding_window();
    let prompt_win_start = prompt_tokens.len().saturating_sub(window_cap);
    drafter.reset();
    drafter.note_tokens(prompt_tokens);

    let max_k_cfg = match cfg.spec_mode {
        SpecMode::Mtp { draft_len } => draft_len.min(drafter.config().dflash_config.block_size - 1),
        _ => drafter.config().dflash_config.block_size - 1,
    };
    run_stats.hist = vec![0; MAX_WIDE_VERIFY_TOKENS];

    let initial_mask = grammar.as_ref().and_then(|g| g.current_mask());
    let need_pf_logits = !greedy || initial_mask.is_some();
    let pf_t0 = Instant::now();
    let mut first_chunk_offset: Option<usize> = None;
    let (pf, reused) = engine.prefill_with_vision_and_dflash_taps_cached(
        prompt_tokens,
        vision_spans,
        if need_pf_logits {
            SamplingMode::Logits
        } else {
            SamplingMode::Greedy
        },
        cfg.prefix_cache,
        policy.min_prefix_cache_tokens,
        |stream, offset, chunk_len, taps| {
            let base = *first_chunk_offset.get_or_insert(offset);
            let eff_win_start = prompt_win_start.max(base);
            let lo = offset.max(eff_win_start);
            let hi = (offset + chunk_len).min(prompt_tokens.len());
            if lo < hi {
                drafter.inject(stream, taps, lo - offset, lo - base, hi - lo)?;
            }
            Ok(())
        },
    )?;
    drafter.set_ctx_len(prompt_tokens.len().saturating_sub(reused));
    let mut sampler = Sampler::new(cfg.sampling);
    let first_tok = if let Some(ref mask) = initial_mask {
        if let Some(ref logits) = pf.logits {
            let mut masked = logits.clone();
            for (tid, v) in masked.iter_mut().enumerate() {
                let w = mask.get(tid >> 5).copied().unwrap_or(0);
                if ((w >> (tid & 31)) & 1) == 0 {
                    *v = f32::NEG_INFINITY;
                }
            }
            if greedy {
                masked
                    .iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.total_cmp(b))
                    .map(|(i, _)| i as u32)
                    .unwrap_or(pf.next_token_id)
            } else {
                sampler.sample_with_history(&masked, &[])
            }
        } else {
            pf.next_token_id
        }
    } else if greedy {
        pf.next_token_id
    } else if let Some(ref logits) = pf.logits {
        sampler.sample_with_history(logits, &[])
    } else {
        pf.next_token_id
    };
    let prefill_ms = pf_t0.elapsed().as_secs_f64() * 1000.0;
    let prefill_tok_s = if prefill_ms > 0.0 {
        prompt_tokens.len() as f64 / (prefill_ms / 1000.0)
    } else {
        0.0
    };
    let active_bytes = engine.weights().active_bytes_per_token() as f64;

    let mut generated: Vec<u32> = Vec::with_capacity(cfg.max_tokens);
    let mut spec_stats = SpecStats::default();
    let mut stop_reason = StopReason::Length;
    let is_stop_at = |tok: u32, cur_gen_len: usize| -> Option<StopReason> {
        if policy.suppress_stop(cur_gen_len) {
            return None;
        }
        if cfg.eos_token_id == Some(tok) {
            Some(StopReason::Eos)
        } else if cfg.stop_token_ids.contains(&tok) {
            Some(StopReason::Stop)
        } else {
            None
        }
    };
    let finish = |generated: Vec<u32>, decode_ms: f64, spec_stats: SpecStats, stop_reason: StopReason| {
        let decode_toks = generated.len().saturating_sub(1);
        let decode_tok_s = if decode_ms > 0.0 && decode_toks > 0 {
            decode_toks as f64 / (decode_ms / 1000.0)
        } else {
            0.0
        };
        GenerationOutput {
            token_ids: generated,
            prompt_tokens: prompt_tokens.len(),
            reused_prefix_tokens: reused,
            ttft_ms: prefill_ms,
            prefill_ms,
            prefill_gpu_ms: pf.gpu_ms,
            prefill_eff_gb_s: pf.eff_gb_s,
            decode_ms,
            decode_tok_s,
            prefill_tok_s,
            decode_eff_gb_s: decode_tok_s * active_bytes / 1e9,
            spec_stats,
            stop_reason,
        }
    };

    if cfg.max_tokens == 0 {
        return Ok(finish(generated, 0.0, spec_stats, stop_reason));
    }
    if let Some(reason) = is_stop_at(first_tok, 0) {
        return Ok(finish(generated, 0.0, spec_stats, reason));
    }
    let mut closed_thinking = policy.think_close_token_id == Some(first_tok);
    if let Some(ref mut g) = grammar {
        g.advance_token(first_tok);
    }
    generated.push(first_tok);
    if !drafter.in_shortlist(first_tok) {
        run_stats.shortlist_misses += 1;
    }
    drafter.note_tokens(&[first_tok]);
    if !on_tokens(&[first_tok]) {
        stop_reason = StopReason::Stop;
    }

    let async_inject = env_flag("LOOPY_QWEN4_DFLASH_ASYNC_INJECT", true);
    let draft_cost_ms = env_f32("LOOPY_QWEN4_DFLASH_DRAFT_COST").unwrap_or(0.25);
    let conf_pow = env_f32("LOOPY_QWEN4_DFLASH_CONF_POW").unwrap_or(1.60);
    let pq_sample = !greedy && env_flag("LOOPY_QWEN4_PQ_SAMPLE", true);
    let pq_collision_tau = env_f32("LOOPY_QWEN4_DFLASH_PQ_TAU").unwrap_or(0.035);
    let suffix_min_match = env_usize("LOOPY_QWEN4_DFLASH_SUFFIX_MIN").unwrap_or(4).max(2);
    let max_burst_win = env_usize("LOOPY_QWEN4_DFLASH_BURST_MAX")
        .unwrap_or(MAX_WIDE_VERIFY_TOKENS)
        .clamp(16, MAX_WIDE_VERIFY_TOKENS);
    let mut sam = env_flag("LOOPY_QWEN4_DFLASH_SUFFIX", true).then(|| {
        let mut s = SamLookup::new(65_536);
        s.push_slice(prompt_tokens);
        s.push_token(first_tok);
        s
    });
    let mut burst_ctrl = LmsBurstController::new(16, max_burst_win);
    let vocab_limit = drafter.config().vocab_size as u32;

    let tap_layers = drafter.config().capture_layer_ids();
    let _ = tap_layers;
    let decode_start = Instant::now();
    let mut cur_tok = first_tok;

    while generated.len() < cfg.max_tokens && stop_reason == StopReason::Length {
        let remaining = cfg.max_tokens - generated.len();
        if !closed_thinking
            && !policy.think_force_close_tokens.is_empty()
            && policy.thinking_budget.is_some_and(|b| generated.len() >= b)
        {
            closed_thinking = true;
            drafter.wait_async_taps(engine.dflash_stream())?;
            let take = policy.think_force_close_tokens.len().min(remaining);
            let forced = &policy.think_force_close_tokens[..take];
            let mut fwd = Vec::with_capacity(take);
            fwd.push(cur_tok);
            if take > 1 {
                fwd.extend_from_slice(&forced[..take - 1]);
            }
            let inject_pos = engine.seq_len().saturating_sub(reused);
            let _ = engine.forward_window(&fwd, SamplingMode::Greedy)?;
            let taps = engine.dflash_tap_ptrs()?;
            if async_inject {
                drafter.begin_async_inject(engine.dflash_stream(), &taps, 0, inject_pos, fwd.len())?;
            } else {
                drafter.inject(engine.dflash_stream(), &taps, 0, inject_pos, fwd.len())?;
            }
            if let Some(ref mut g) = grammar {
                for &t in forced {
                    g.advance_token(t);
                }
            }
            drafter.note_tokens(forced);
            if let Some(sd) = sam.as_mut() {
                sd.push_slice(forced);
            }
            generated.extend_from_slice(forced);
            if !on_tokens(forced) {
                stop_reason = StopReason::Stop;
                break;
            }
            cur_tok = *forced.last().unwrap();
            continue;
        }
        let think_rem = if !closed_thinking {
            policy
                .thinking_budget
                .map(|b| b.saturating_sub(generated.len()).max(1))
        } else {
            None
        };
        let eff_remaining = think_rem.map_or(remaining, |tr| remaining.min(tr));

        if remaining == 1 {
            drafter.wait_async_taps(engine.dflash_stream())?;
            let m0 = grammar.as_ref().and_then(|g| g.current_mask());
            let next_tok = if greedy && m0.is_none() {
                engine.forward_window(&[cur_tok], SamplingMode::Greedy)?.token_ids[0]
            } else {
                engine.forward_token_sampled(
                    cur_tok,
                    &cfg.sampling,
                    &mut sampler,
                    m0.as_deref().map(Vec::as_slice),
                    &[],
                )?
            };
            run_stats.plain_steps += 1;
            let _ = policy.think_close_token_id == Some(next_tok);
            if let Some(reason) = is_stop_at(next_tok, generated.len()) {
                stop_reason = reason;
                break;
            }
            if let Some(ref mut g) = grammar {
                g.advance_token(next_tok);
            }
            generated.push(next_tok);
            let _ = on_tokens(&[next_tok]);
            break;
        }

        let max_verify_draft = eff_remaining.saturating_sub(1).min(15);
        let max_burst_draft = eff_remaining
            .saturating_sub(1)
            .min(max_burst_win.saturating_sub(1));
        let mut draft: Vec<u32> = Vec::new();
        let mut used_suffix = false;
        let mut used_fsm_jump = false;
        let mut suf_len = 0usize;
        let mut step_draft_ms = 0.0f32;

        // Deterministic FSM single-path jump-forward: when the JSON schema forces a unique
        // literal sequence (e.g. `{"verdict":"`, `","score":`), propose it directly at ZERO
        // drafter cost and verify it in ONE GPU pass!
        if let Some(ref g) = grammar {
            let forced = g.forced_draft_tokens(max_verify_draft.min(7));
            if !forced.is_empty() {
                draft = forced;
                used_fsm_jump = true;
            }
        }

        if !used_fsm_jump && max_burst_draft > 0 {
            if let Some(sd) = sam.as_ref() {
                // 1) O(1) Online Suffix Automaton match (`match_len >= 4`) + LMS cost arbitration.
                if let Some((mlen, _)) = sd.longest_match() {
                    if mlen >= suffix_min_match {
                        let k_burst = burst_ctrl.choose_burst_draft_len(mlen, max_burst_draft);
                        if k_burst >= 4.min(max_burst_draft) {
                            let mut suf_buf = vec![0u32; k_burst];
                            if let Some((n_prop, _)) =
                                sd.propose_copy(suffix_min_match, k_burst, &mut suf_buf)
                            {
                                if n_prop > 0 {
                                    suf_buf.truncate(n_prop);
                                    draft = suf_buf;
                                    used_suffix = true;
                                    suf_len = n_prop;
                                    run_stats.suffix_steps += 1;
                                }
                            }
                        }
                    }
                }
                // 2) Backward periodic arithmetic delta extrapolator (`propose_series`).
                if !used_suffix {
                    let k_series = burst_ctrl.choose_burst_draft_len(8, max_burst_draft);
                    if k_series >= 4.min(max_burst_draft) {
                        let mut ser_buf = vec![0u32; k_series];
                        if let Some((n_prop, _period)) =
                            sd.propose_series(2, 32, 16, vocab_limit, &mut ser_buf)
                        {
                            if n_prop >= 4.min(max_burst_draft) {
                                ser_buf.truncate(n_prop);
                                draft = ser_buf;
                                used_suffix = true;
                                suf_len = n_prop;
                                run_stats.suffix_steps += 1;
                            }
                        }
                    }
                }
            }
        }

        let mut used_pq_sparse = false;
        if !used_suffix && !used_fsm_jump {
            let k_lim = max_k_cfg.min(max_verify_draft);
            if k_lim > 0 {
                let td = Instant::now();
                let (toks, confs) = if pq_sample {
                    used_pq_sparse = true;
                    drafter.draft_sampled(
                        engine.dflash_stream(),
                        cur_tok,
                        &cfg.sampling,
                        &mut sampler,
                    )?
                } else {
                    drafter.draft(engine.dflash_stream(), cur_tok)?
                };
                step_draft_ms = (td.elapsed().as_secs_f64() * 1000.0) as f32;
                run_stats.draft_ms += step_draft_ms as f64;
                let keep = if used_pq_sparse {
                    // Unbiased Collision-Probability Confidence Trimming:
                    // `confs[j] = (\prod_{i<j} q_i(d_i)) * \sum_x q_j(x)^2`, preserving exact target p!
                    trim_draft_len_unbiased_collision(&confs, k_lim, pq_collision_tau)
                } else {
                    select_dflash_draft_count(&confs, k_lim, draft_cost_ms, conf_pow)
                };
                draft = toks[..keep].to_vec();
            }
        }

        // Joint FSM + DFlash2 Grammar Chain Verification: truncate drafts right before the first
        // grammar-violating token and build per-position GPU logit masks `[0..=valid_drafts]`.
        let mut grammar_masks: Option<Vec<Option<Arc<Vec<u32>>>>> = None;
        if let Some(ref g) = grammar {
            let (valid_len, masks) = g.prepare_speculative_chain(&draft);
            draft.truncate(valid_len);
            if valid_len == 0 {
                used_pq_sparse = false;
                used_fsm_jump = false;
            }
            if masks.iter().any(Option::is_some) {
                grammar_masks = Some(masks);
            }
        }

        let mut window = Vec::with_capacity(1 + draft.len());
        window.push(cur_tok);
        window.extend_from_slice(&draft);
        drafter.wait_async_taps(engine.dflash_stream())?;
        let verify_start = engine.seq_len();
        let tv = Instant::now();
        let (accepted, bonus_tok, used_plain_step) = if draft.is_empty() {
            let m0 = grammar_masks
                .as_ref()
                .and_then(|ms| ms.first())
                .and_then(|o| o.as_deref().map(Vec::as_slice));
            let tok = if greedy && m0.is_none() {
                engine.forward_window(&[cur_tok], SamplingMode::Greedy)?.token_ids[0]
            } else {
                engine.forward_token_sampled(cur_tok, &cfg.sampling, &mut sampler, m0, &[])?
            };
            (0usize, tok, true)
        } else if let Some(ref gmasks) = grammar_masks {
            let mask_refs: Vec<Option<&[u32]>> = gmasks
                .iter()
                .map(|o| o.as_deref().map(Vec::as_slice))
                .collect();
            let dist = if !greedy && used_pq_sparse {
                let (cids, cprobs, ck) = drafter.sampled_cand_ptrs();
                SpecDraftDist::SparseQ {
                    cand_ids_dev: cids,
                    cand_probs_dev: cprobs,
                    k: ck,
                }
            } else {
                SpecDraftDist::OneHot
            };
            let (acc, tok, _gpu_ms) = engine.forward_verify_masked_pq_with_replay(
                &window,
                &cfg.sampling,
                &mut sampler,
                Some(&mask_refs),
                dist,
            )?;
            (acc, tok, false)
        } else if greedy {
            let out = engine.forward_verify_with_replay(&window, SamplingMode::Greedy)?;
            let mut acc = 0usize;
            while acc < draft.len() && draft[acc] == out.token_ids[acc] {
                acc += 1;
            }
            (acc, out.token_ids[acc], false)
        } else {
            let dist = if used_pq_sparse {
                let (cids, cprobs, ck) = drafter.sampled_cand_ptrs();
                SpecDraftDist::SparseQ {
                    cand_ids_dev: cids,
                    cand_probs_dev: cprobs,
                    k: ck,
                }
            } else {
                SpecDraftDist::OneHot
            };
            let (acc, tok, _gpu_ms) = engine.forward_verify_sampled_pq_with_replay(
                &window,
                &cfg.sampling,
                &mut sampler,
                None,
                dist,
            )?;
            (acc, tok, false)
        };
        let step_verify_ms = tv.elapsed().as_secs_f64() * 1000.0;
        run_stats.verify_ms += step_verify_ms;

        if used_fsm_jump && accepted > 0 {
            if let Some(ref mut g) = grammar {
                g.record_jump_tokens(accepted);
            }
        }

        if draft.is_empty() {
            run_stats.plain_steps += 1;
        } else {
            spec_stats.verify_steps += 1;
            if !used_suffix {
                spec_stats.mtp_steps += 1;
            }
            spec_stats.drafted += draft.len();
            spec_stats.accepted += accepted;
            if accepted < run_stats.hist.len() {
                run_stats.hist[accepted] += 1;
            }
            if used_suffix {
                burst_ctrl.record_burst_outcome(
                    suf_len,
                    accepted.min(suf_len),
                    step_verify_ms as f32,
                );
            } else if !used_fsm_jump {
                burst_ctrl.record_dflash_outcome(
                    step_draft_ms,
                    window.len(),
                    step_verify_ms as f32,
                    accepted,
                );
            }
        }

        let mut step_emitted = Vec::with_capacity(accepted + 1);
        let mut hit_stop = false;
        for &tok in &draft[..accepted] {
            if policy.think_close_token_id == Some(tok) {
                closed_thinking = true;
            }
            if let Some(reason) = is_stop_at(tok, generated.len() + step_emitted.len()) {
                stop_reason = reason;
                hit_stop = true;
                break;
            }
            step_emitted.push(tok);
            if generated.len() + step_emitted.len() >= cfg.max_tokens {
                break;
            }
        }
        if !hit_stop && generated.len() + step_emitted.len() < cfg.max_tokens {
            if !drafter.in_shortlist(bonus_tok) {
                run_stats.shortlist_misses += 1;
            }
            if policy.think_close_token_id == Some(bonus_tok) {
                closed_thinking = true;
            }
            if let Some(reason) = is_stop_at(bonus_tok, generated.len() + step_emitted.len()) {
                stop_reason = reason;
                hit_stop = true;
            } else {
                step_emitted.push(bonus_tok);
            }
        }

        let n_keep = step_emitted.len().clamp(1, accepted + 1);
        let ti = Instant::now();
        let taps = engine.dflash_tap_ptrs()?;
        let drafter_verify_start = verify_start.saturating_sub(reused);
        if async_inject {
            drafter.begin_async_inject(engine.dflash_stream(), &taps, 0, drafter_verify_start, n_keep)?;
        } else {
            drafter.inject(engine.dflash_stream(), &taps, 0, drafter_verify_start, n_keep)?;
        }
        run_stats.inject_ms += ti.elapsed().as_secs_f64() * 1000.0;

        if !used_plain_step {
            engine.commit_verify_replay(
                verify_start,
                window.len(),
                n_keep,
                &draft[..accepted],
                false,
            )?;
        }

        if !step_emitted.is_empty() {
            if let Some(ref mut g) = grammar {
                for &t in &step_emitted {
                    g.advance_token(t);
                }
            }
            drafter.note_tokens(&step_emitted);
            if let Some(sd) = sam.as_mut() {
                sd.push_slice(&step_emitted);
            }
            generated.extend_from_slice(&step_emitted);
            if !on_tokens(&step_emitted) {
                stop_reason = StopReason::Stop;
                break;
            }
            cur_tok = *step_emitted.last().unwrap();
        }
        if hit_stop {
            break;
        }
    }

    drafter.wait_async_inject(engine.dflash_stream())?;
    engine.dflash_stream().synchronize()?;
    if env_flag("LOOPY_QWEN4_DFLASH_STATS", false) {
        eprintln!(
            "[dflash2 stats] draft={:.2}ms verify={:.2}ms inject={:.2}ms plain={} suffix={} shortlist_misses={} hist={:?}",
            run_stats.draft_ms,
            run_stats.verify_ms,
            run_stats.inject_ms,
            run_stats.plain_steps,
            run_stats.suffix_steps,
            run_stats.shortlist_misses,
            run_stats.hist
        );
    }
    let decode_ms = decode_start.elapsed().as_secs_f64() * 1000.0;
    Ok(finish(generated, decode_ms, spec_stats, stop_reason))
}
