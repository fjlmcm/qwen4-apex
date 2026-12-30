//! Inference scheduling backends (Gemma 4, Qwen4, and Inkling 2 single/batch workers).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};
#[cfg(not(target_os = "macos"))]
use std::time::Duration;
use std::time::Instant;

#[cfg(not(target_os = "macos"))]
use loopy_core::{Sampler, DEFAULT_SHORTLIST_SIZE};
use loopy_core::SamplingParams;
#[cfg(not(target_os = "macos"))]
use loopy_cuda::qwen4_apex::{
    Q4aDecideResult, Q4aDecideSpec, Q4aSampleParam, Q4A_MAX_DECIDE_LABELS, Q4A_MAX_LABEL_VARS,
};
use loopy_engine::{
    speculative::generate_until_with_policy, BatchGemma4Engine, GeneratePolicy, GlimmerRawImage,
    Qwen4RawMedia, SamplingMode, SpecMode, StopReason,
};
#[cfg(not(target_os = "macos"))]
use loopy_engine::{
    build_qwen4_prefix_cache_key_raw, BatchInkling2Engine, BatchQwen4Engine, CudaDSparkDrafter,
    CudaGlimmerEngine, CudaInkling2Engine, CudaQwen35DecisionEngine, CudaQwen4Audio,
    CudaQwen4DFlash2Drafter, CudaQwen4Engine, CudaQwen4Vision, DSparkRunStats, GenerateConfig,
    GlimmerDecideSlotInput, GlimmerImageSpan, Q4DFlashRunStats, Qwen35DecisionInput,
    Qwen35DecisionOutput, Qwen4DecideSlotInput, Qwen4ImageSpan, QWEN4_BATCH_DFLASH_MAX_SLOTS,
    QWEN4_BATCH_SPEC_MAX_CHECKPOINTS,
};
use loopy_gguf::{TokenStreamDecoder, Tokenizer};
use tokio::sync::mpsc::UnboundedSender;
use tokio::sync::Mutex;

#[cfg(not(target_os = "macos"))]
use crate::common::{
    inkling2_generate, qwen4_generate_with_vision_and_grammar_and_policy, RuntimeOpts,
};
use crate::common::{prepare_prefix_cache_safe, LoadedRuntime};
use crate::sys::peak_rss_bytes;

#[cfg(not(target_os = "macos"))]
use super::json_grammar::JsonGrammarSpecHook;
use super::json_grammar::JsonGrammarSession;
use super::parser::StopBuffer;

/// GGUF special control tags that must survive token-to-text decoding in chat/messages endpoints
/// so `AssistantOutputParser` can parse `<think>...</think>`, `<|channel>thought...<channel|>`,
/// and `<tool_call>...</tool_call>` blocks incrementally.
pub const PRESERVED_SPECIAL_TAGS: &[&str] = &[
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<|channel>",
    "<channel|>",
];

#[derive(Debug, Clone)]
pub enum StreamEvent {
    Delta(String),
    Done {
        finish_reason: StopReason,
        prompt_tokens: usize,
        cached_tokens: usize,
        completion_tokens: usize,
        ttft_ms: f64,
        decode_tok_s: f64,
        stop_sequence: Option<String>,
    },
    Error(String),
}

pub const DECIDE_MAX_LABELS: usize = 16;
pub const DECIDE_MAX_LABEL_VARS: usize = 4;

#[cfg_attr(target_os = "macos", allow(dead_code))]
#[derive(Debug)]
pub struct DecisionJobSpec {
    pub labels: Vec<String>,
    pub cand_counts: [u32; DECIDE_MAX_LABELS],
    pub cand_ids: [u32; DECIDE_MAX_LABELS * DECIDE_MAX_LABEL_VARS],
    pub temperature: f32,
    pub radix_anchor: usize,
    pub rollback_tokens: usize,
    pub open_self_msg_token: u32,
    pub cascade_threshold: f32,
    pub cascade_max_entropy: f32,
    pub cascade_min_label_mass: f32,
    pub cascade_max_tokens: usize,
    pub reply_tx: tokio::sync::oneshot::Sender<Result<DecisionResultPayload, String>>,
}

#[cfg_attr(target_os = "macos", allow(dead_code))]
#[derive(Debug, Clone)]
pub struct DecisionResultPayload {
    pub decision_index: usize,
    pub confidence: f32,
    pub norm_probs: Vec<f32>,
    pub raw_probs: Vec<f32>,
    pub label_mass: f32,
    pub vocab_entropy: f32,
    pub label_entropy: f32,
    pub top_vocab_token: u32,
    pub top_vocab_prob: f32,
    pub system1_index: usize,
    pub system1_confidence: f32,
    pub system2_parsed: bool,
    pub tier: &'static str,
    pub system2_reasoning: Option<String>,
    pub system2_rationale: Option<String>,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub completion_tokens: usize,
    pub latency_ms: f64,
    pub system1_latency_ms: f64,
}

pub struct InferenceJob {
    pub prompt_tokens: Vec<u32>,
    #[cfg_attr(target_os = "macos", allow(dead_code))]
    pub glimmer_images: Vec<GlimmerRawImage>,
    #[cfg_attr(target_os = "macos", allow(dead_code))]
    pub qwen4_media: Vec<Qwen4RawMedia>,
    pub max_tokens: usize,
    pub sampling: SamplingParams,
    pub stop_sequences: Vec<String>,
    pub preserve_special_tags: bool,
    pub policy: GeneratePolicy,
    #[cfg_attr(target_os = "macos", allow(dead_code))]
    pub lora: (u32, f32),
    #[cfg_attr(target_os = "macos", allow(dead_code))]
    pub grammar: Option<JsonGrammarSession>,
    #[cfg_attr(target_os = "macos", allow(dead_code))]
    pub decision: Option<DecisionJobSpec>,
    pub tx: UnboundedSender<StreamEvent>,
}

const TTFT_BUCKETS_SEC: [f64; 10] = [0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0];
const TPOT_BUCKETS_SEC: [f64; 9] = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5];

/// Live operational telemetry exposed via `/v1/status` and `/metrics` (Prometheus histograms & gauges).
pub struct ServerMetrics {
    pub active_requests: AtomicUsize,
    pub queued_requests: AtomicUsize,
    pub total_requests: AtomicU64,
    pub total_errors: AtomicU64,
    pub total_prompt_tokens: AtomicU64,
    pub total_completion_tokens: AtomicU64,
    pub total_ttft_us: AtomicU64,
    pub ttft_samples: AtomicU64,
    pub ttft_buckets: [AtomicU64; 11],
    pub total_tpot_us: AtomicU64,
    pub tpot_samples: AtomicU64,
    pub tpot_buckets: [AtomicU64; 10],
    pub total_decode_mtps: AtomicU64,
    pub decode_samples: AtomicU64,
    pub host_kv_used_pages: AtomicU64,
    pub host_kv_max_pages: AtomicU64,
    pub host_kv_evicted_pages: AtomicU64,
    pub host_kv_promoted_pages: AtomicU64,
    // 3-Tier Qwen4 Prefix Cache telemetry
    pub pc_vram_entries: AtomicU64,
    pub pc_host_entries: AtomicU64,
    pub pc_nvme_entries: AtomicU64,
    pub pc_vram_hits: AtomicU64,
    pub pc_host_hits: AtomicU64,
    pub pc_nvme_hits: AtomicU64,
    pub pc_misses: AtomicU64,
    pub pc_saved_tokens: AtomicU64,
    pub nvme_kv_bytes: AtomicU64,
    pub nvme_kv_evictions: AtomicU64,
    pub nvme_kv_promotions: AtomicU64,
    // Speculative decoding telemetry
    pub spec_dflash2_drafted: AtomicU64,
    pub spec_dflash2_accepted: AtomicU64,
    pub spec_bdflash2_drafted: AtomicU64,
    pub spec_bdflash2_accepted: AtomicU64,
    pub spec_bmtp_drafted: AtomicU64,
    pub spec_bmtp_accepted: AtomicU64,
    pub adaptive_mtp_bypasses: AtomicU64,
    // Chunked prefill & structured output telemetry
    pub prefill_chunks_total: AtomicU64,
    pub active_prefilling_slots: AtomicUsize,
    pub structured_requests_total: AtomicU64,
    pub grammar_jump_tokens_total: AtomicU64,
    // Dual-Brain Unified Decision Engine telemetry (v0.4.0)
    pub decision_fast_requests_total: AtomicU64,
    pub decision_deep_requests_total: AtomicU64,
    pub decision_cascade_escalations_total: AtomicU64,
    pub decision_fast_batches_total: AtomicU64,
    pub decision_fast_batch_items_total: AtomicU64,
    pub gpu_kv_cache_tokens: AtomicU64,
    pub ready: AtomicBool,
    pub started_at: Instant,
}

impl ServerMetrics {
    pub fn new() -> Self {
        Self {
            active_requests: AtomicUsize::new(0),
            queued_requests: AtomicUsize::new(0),
            total_requests: AtomicU64::new(0),
            total_errors: AtomicU64::new(0),
            total_prompt_tokens: AtomicU64::new(0),
            total_completion_tokens: AtomicU64::new(0),
            total_ttft_us: AtomicU64::new(0),
            ttft_samples: AtomicU64::new(0),
            ttft_buckets: std::array::from_fn(|_| AtomicU64::new(0)),
            total_tpot_us: AtomicU64::new(0),
            tpot_samples: AtomicU64::new(0),
            tpot_buckets: std::array::from_fn(|_| AtomicU64::new(0)),
            total_decode_mtps: AtomicU64::new(0),
            decode_samples: AtomicU64::new(0),
            host_kv_used_pages: AtomicU64::new(0),
            host_kv_max_pages: AtomicU64::new(0),
            host_kv_evicted_pages: AtomicU64::new(0),
            host_kv_promoted_pages: AtomicU64::new(0),
            pc_vram_entries: AtomicU64::new(0),
            pc_host_entries: AtomicU64::new(0),
            pc_nvme_entries: AtomicU64::new(0),
            pc_vram_hits: AtomicU64::new(0),
            pc_host_hits: AtomicU64::new(0),
            pc_nvme_hits: AtomicU64::new(0),
            pc_misses: AtomicU64::new(0),
            pc_saved_tokens: AtomicU64::new(0),
            nvme_kv_bytes: AtomicU64::new(0),
            nvme_kv_evictions: AtomicU64::new(0),
            nvme_kv_promotions: AtomicU64::new(0),
            spec_dflash2_drafted: AtomicU64::new(0),
            spec_dflash2_accepted: AtomicU64::new(0),
            spec_bdflash2_drafted: AtomicU64::new(0),
            spec_bdflash2_accepted: AtomicU64::new(0),
            spec_bmtp_drafted: AtomicU64::new(0),
            spec_bmtp_accepted: AtomicU64::new(0),
            adaptive_mtp_bypasses: AtomicU64::new(0),
            prefill_chunks_total: AtomicU64::new(0),
            active_prefilling_slots: AtomicUsize::new(0),
            structured_requests_total: AtomicU64::new(0),
            grammar_jump_tokens_total: AtomicU64::new(0),
            decision_fast_requests_total: AtomicU64::new(0),
            decision_deep_requests_total: AtomicU64::new(0),
            decision_cascade_escalations_total: AtomicU64::new(0),
            decision_fast_batches_total: AtomicU64::new(0),
            decision_fast_batch_items_total: AtomicU64::new(0),
            gpu_kv_cache_tokens: AtomicU64::new(0),
            ready: AtomicBool::new(true),
            started_at: Instant::now(),
        }
    }

    #[cfg_attr(target_os = "macos", allow(dead_code))]
    pub fn update_host_kv(&self, used: u32, max_p: u32, evicted: u64, promoted: u64) {
        self.host_kv_used_pages.store(used as u64, Ordering::Relaxed);
        self.host_kv_max_pages.store(max_p as u64, Ordering::Relaxed);
        self.host_kv_evicted_pages.store(evicted, Ordering::Relaxed);
        self.host_kv_promoted_pages.store(promoted, Ordering::Relaxed);
    }

    #[cfg_attr(target_os = "macos", allow(dead_code))]
    #[allow(clippy::too_many_arguments)]
    pub fn update_qwen4_prefix_cache(
        &self,
        vram_entries: usize,
        host_entries: usize,
        nvme_entries: usize,
        vram_hits: u64,
        host_hits: u64,
        nvme_hits: u64,
        misses: u64,
        saved_tokens: u64,
        host_used_pages: u32,
        host_max_pages: u32,
        host_evictions: u64,
        host_promotions: u64,
        nvme_used_bytes: u64,
        nvme_evictions: u64,
        nvme_promotions: u64,
    ) {
        self.pc_vram_entries.store(vram_entries as u64, Ordering::Relaxed);
        self.pc_host_entries.store(host_entries as u64, Ordering::Relaxed);
        self.pc_nvme_entries.store(nvme_entries as u64, Ordering::Relaxed);
        self.pc_vram_hits.store(vram_hits, Ordering::Relaxed);
        self.pc_host_hits.store(host_hits, Ordering::Relaxed);
        self.pc_nvme_hits.store(nvme_hits, Ordering::Relaxed);
        self.pc_misses.store(misses, Ordering::Relaxed);
        self.pc_saved_tokens.store(saved_tokens, Ordering::Relaxed);
        self.update_host_kv(host_used_pages, host_max_pages, host_evictions, host_promotions);
        self.nvme_kv_bytes.store(nvme_used_bytes, Ordering::Relaxed);
        self.nvme_kv_evictions.store(nvme_evictions, Ordering::Relaxed);
        self.nvme_kv_promotions.store(nvme_promotions, Ordering::Relaxed);
    }

    #[cfg_attr(target_os = "macos", allow(dead_code))]
    pub fn update_batch_mtp_telemetry(&self, drafted: u64, accepted: u64, bypasses: u64) {
        self.spec_bmtp_drafted.store(drafted, Ordering::Relaxed);
        self.spec_bmtp_accepted.store(accepted, Ordering::Relaxed);
        self.adaptive_mtp_bypasses.store(bypasses, Ordering::Relaxed);
    }

    pub fn record_completion(
        &self,
        prompt_tokens: usize,
        completion_tokens: usize,
        ttft_ms: f64,
        decode_tok_s: f64,
    ) {
        self.total_prompt_tokens
            .fetch_add(prompt_tokens as u64, Ordering::Relaxed);
        self.total_completion_tokens
            .fetch_add(completion_tokens as u64, Ordering::Relaxed);
        if ttft_ms.is_finite() && ttft_ms > 0.0 {
            self.total_ttft_us
                .fetch_add((ttft_ms * 1000.0) as u64, Ordering::Relaxed);
            self.ttft_samples.fetch_add(1, Ordering::Relaxed);
            let ttft_s = ttft_ms / 1000.0;
            for (i, &le) in TTFT_BUCKETS_SEC.iter().enumerate() {
                if ttft_s <= le {
                    self.ttft_buckets[i].fetch_add(1, Ordering::Relaxed);
                }
            }
            self.ttft_buckets[TTFT_BUCKETS_SEC.len()].fetch_add(1, Ordering::Relaxed);
        }
        if decode_tok_s.is_finite() && decode_tok_s > 0.0 {
            self.total_decode_mtps
                .fetch_add((decode_tok_s * 1000.0) as u64, Ordering::Relaxed);
            self.decode_samples.fetch_add(1, Ordering::Relaxed);
            let tpot_s = 1.0 / decode_tok_s;
            self.total_tpot_us
                .fetch_add((tpot_s * 1_000_000.0) as u64, Ordering::Relaxed);
            self.tpot_samples.fetch_add(1, Ordering::Relaxed);
            for (i, &le) in TPOT_BUCKETS_SEC.iter().enumerate() {
                if tpot_s <= le {
                    self.tpot_buckets[i].fetch_add(1, Ordering::Relaxed);
                }
            }
            self.tpot_buckets[TPOT_BUCKETS_SEC.len()].fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn avg_ttft_ms(&self) -> f64 {
        let samples = self.ttft_samples.load(Ordering::Relaxed);
        if samples == 0 {
            return 0.0;
        }
        (self.total_ttft_us.load(Ordering::Relaxed) as f64 / 1000.0) / (samples as f64)
    }

    pub fn avg_decode_tok_s(&self) -> f64 {
        let samples = self.decode_samples.load(Ordering::Relaxed);
        if samples == 0 {
            return 0.0;
        }
        (self.total_decode_mtps.load(Ordering::Relaxed) as f64 / 1000.0) / (samples as f64)
    }

    pub fn uptime_secs(&self) -> u64 {
        self.started_at.elapsed().as_secs()
    }

    pub fn render_prometheus(&self, model: &str, backend: &str, max_batch: usize) -> String {
        use std::fmt::Write as _;
        let m = escape_prom_label(model);
        let b = escape_prom_label(backend);
        let df_d = self.spec_dflash2_drafted.load(Ordering::Relaxed);
        let df_a = self.spec_dflash2_accepted.load(Ordering::Relaxed);
        let bdf_d = self.spec_bdflash2_drafted.load(Ordering::Relaxed);
        let bdf_a = self.spec_bdflash2_accepted.load(Ordering::Relaxed);
        let mtp_d = self.spec_bmtp_drafted.load(Ordering::Relaxed);
        let mtp_a = self.spec_bmtp_accepted.load(Ordering::Relaxed);
        let rate = |a: u64, d: u64| if d > 0 { a as f64 / d as f64 } else { 0.0 };

        let mut out = format!(
            "# HELP loopy_requests_total Total inference requests accepted.\n\
             # TYPE loopy_requests_total counter\n\
             loopy_requests_total{{model=\"{m}\",backend=\"{b}\"}} {}\n\
             # HELP loopy_request_errors_total Total failed or rejected inference requests.\n\
             # TYPE loopy_request_errors_total counter\n\
             loopy_request_errors_total{{model=\"{m}\",backend=\"{b}\"}} {}\n\
             # HELP loopy_prompt_tokens_total Total prompt tokens processed.\n\
             # TYPE loopy_prompt_tokens_total counter\n\
             loopy_prompt_tokens_total{{model=\"{m}\",backend=\"{b}\"}} {}\n\
             # HELP loopy_completion_tokens_total Total completion tokens generated.\n\
             # TYPE loopy_completion_tokens_total counter\n\
             loopy_completion_tokens_total{{model=\"{m}\",backend=\"{b}\"}} {}\n\
             # HELP loopy_active_requests Requests currently executing on engine slots.\n\
             # TYPE loopy_active_requests gauge\n\
             loopy_active_requests{{model=\"{m}\",backend=\"{b}\"}} {}\n\
             # HELP loopy_queued_requests Requests waiting for engine admission.\n\
             # TYPE loopy_queued_requests gauge\n\
             loopy_queued_requests{{model=\"{m}\",backend=\"{b}\"}} {}\n\
             # HELP loopy_max_batch Configured maximum concurrent slots.\n\
             # TYPE loopy_max_batch gauge\n\
             loopy_max_batch{{model=\"{m}\",backend=\"{b}\"}} {max_batch}\n\
             # HELP loopy_gpu_kv_cache_tokens Physical GPU KV cache capacity in tokens.\n\
             # TYPE loopy_gpu_kv_cache_tokens gauge\n\
             loopy_gpu_kv_cache_tokens{{model=\"{m}\",backend=\"{b}\"}} {}\n\
             # HELP loopy_avg_ttft_ms Mean time to first token in milliseconds.\n\
             # TYPE loopy_avg_ttft_ms gauge\n\
             loopy_avg_ttft_ms{{model=\"{m}\",backend=\"{b}\"}} {:.3}\n\
             # HELP loopy_avg_decode_tok_s Mean decode speed in tokens per second.\n\
             # TYPE loopy_avg_decode_tok_s gauge\n\
             loopy_avg_decode_tok_s{{model=\"{m}\",backend=\"{b}\"}} {:.3}\n\
             # HELP loopy_peak_rss_bytes Process peak resident set size in bytes.\n\
             # TYPE loopy_peak_rss_bytes gauge\n\
             loopy_peak_rss_bytes {}\n\
             # HELP loopy_host_kv_used_pages Tier-2 Host DRAM Radix KV Cache pages currently occupied.\n\
             # TYPE loopy_host_kv_used_pages gauge\n\
             loopy_host_kv_used_pages{{model=\"{m}\",backend=\"{b}\"}} {}\n\
             # HELP loopy_host_kv_max_pages Tier-2 Host DRAM Radix KV Cache total page capacity.\n\
             # TYPE loopy_host_kv_max_pages gauge\n\
             loopy_host_kv_max_pages{{model=\"{m}\",backend=\"{b}\"}} {}\n\
             # HELP loopy_host_kv_evicted_pages_total Total VRAM Radix KV pages spilled to Tier-2 Host DRAM.\n\
             # TYPE loopy_host_kv_evicted_pages_total counter\n\
             loopy_host_kv_evicted_pages_total{{model=\"{m}\",backend=\"{b}\"}} {}\n\
             # HELP loopy_host_kv_promoted_pages_total Total Tier-2 Host DRAM Radix KV pages DMA-promoted back to VRAM.\n\
             # TYPE loopy_host_kv_promoted_pages_total counter\n\
             loopy_host_kv_promoted_pages_total{{model=\"{m}\",backend=\"{b}\"}} {}\n\
             # HELP loopy_prefix_cache_hits_total Prefix cache hits broken down by storage tier.\n\
             # TYPE loopy_prefix_cache_hits_total counter\n\
             loopy_prefix_cache_hits_total{{model=\"{m}\",backend=\"{b}\",tier=\"vram\"}} {}\n\
             loopy_prefix_cache_hits_total{{model=\"{m}\",backend=\"{b}\",tier=\"host\"}} {}\n\
             loopy_prefix_cache_hits_total{{model=\"{m}\",backend=\"{b}\",tier=\"nvme\"}} {}\n\
             # HELP loopy_prefix_cache_misses_total Prefix cache misses.\n\
             # TYPE loopy_prefix_cache_misses_total counter\n\
             loopy_prefix_cache_misses_total{{model=\"{m}\",backend=\"{b}\"}} {}\n\
             # HELP loopy_prefix_cache_saved_tokens_total Total prefill tokens skipped via prefix cache hits.\n\
             # TYPE loopy_prefix_cache_saved_tokens_total counter\n\
             loopy_prefix_cache_saved_tokens_total{{model=\"{m}\",backend=\"{b}\"}} {}\n\
             # HELP loopy_prefix_cache_entries Active cached prefix snapshots per tier.\n\
             # TYPE loopy_prefix_cache_entries gauge\n\
             loopy_prefix_cache_entries{{model=\"{m}\",backend=\"{b}\",tier=\"vram\"}} {}\n\
             loopy_prefix_cache_entries{{model=\"{m}\",backend=\"{b}\",tier=\"host\"}} {}\n\
             loopy_prefix_cache_entries{{model=\"{m}\",backend=\"{b}\",tier=\"nvme\"}} {}\n\
             # HELP loopy_nvme_kv_bytes Disk bytes currently occupied by Tier-3 NVMe KV snapshots.\n\
             # TYPE loopy_nvme_kv_bytes gauge\n\
             loopy_nvme_kv_bytes{{model=\"{m}\",backend=\"{b}\"}} {}\n\
             # HELP loopy_nvme_kv_evictions_total Total snapshots spilled to Tier-3 NVMe cold cache.\n\
             # TYPE loopy_nvme_kv_evictions_total counter\n\
             loopy_nvme_kv_evictions_total{{model=\"{m}\",backend=\"{b}\"}} {}\n\
             # HELP loopy_nvme_kv_promotions_total Total snapshots promoted from Tier-3 NVMe cold cache.\n\
             # TYPE loopy_nvme_kv_promotions_total counter\n\
             loopy_nvme_kv_promotions_total{{model=\"{m}\",backend=\"{b}\"}} {}\n\
             # HELP loopy_spec_draft_tokens_total Total speculative draft tokens proposed.\n\
             # TYPE loopy_spec_draft_tokens_total counter\n\
             loopy_spec_draft_tokens_total{{model=\"{m}\",backend=\"{b}\",mode=\"dflash2\"}} {df_d}\n\
             loopy_spec_draft_tokens_total{{model=\"{m}\",backend=\"{b}\",mode=\"batch_dflash2\"}} {bdf_d}\n\
             loopy_spec_draft_tokens_total{{model=\"{m}\",backend=\"{b}\",mode=\"batch_mtp\"}} {mtp_d}\n\
             # HELP loopy_spec_accepted_tokens_total Total speculative draft tokens accepted.\n\
             # TYPE loopy_spec_accepted_tokens_total counter\n\
             loopy_spec_accepted_tokens_total{{model=\"{m}\",backend=\"{b}\",mode=\"dflash2\"}} {df_a}\n\
             loopy_spec_accepted_tokens_total{{model=\"{m}\",backend=\"{b}\",mode=\"batch_dflash2\"}} {bdf_a}\n\
             loopy_spec_accepted_tokens_total{{model=\"{m}\",backend=\"{b}\",mode=\"batch_mtp\"}} {mtp_a}\n\
             # HELP loopy_spec_acceptance_rate Speculative draft token acceptance ratio.\n\
             # TYPE loopy_spec_acceptance_rate gauge\n\
             loopy_spec_acceptance_rate{{model=\"{m}\",backend=\"{b}\",mode=\"dflash2\"}} {:.4}\n\
             loopy_spec_acceptance_rate{{model=\"{m}\",backend=\"{b}\",mode=\"batch_dflash2\"}} {:.4}\n\
             loopy_spec_acceptance_rate{{model=\"{m}\",backend=\"{b}\",mode=\"batch_mtp\"}} {:.4}\n\
             # HELP loopy_adaptive_mtp_bypasses_total Decode steps where Adaptive Batch MTP bypassed to CUDA-graphed step_batch.\n\
             # TYPE loopy_adaptive_mtp_bypasses_total counter\n\
             loopy_adaptive_mtp_bypasses_total{{model=\"{m}\",backend=\"{b}\"}} {}\n\
             # HELP loopy_prefill_chunks_total Total interleaved prefill chunks executed.\n\
             # TYPE loopy_prefill_chunks_total counter\n\
             loopy_prefill_chunks_total{{model=\"{m}\",backend=\"{b}\"}} {}\n\
             # HELP loopy_active_prefilling_slots Slots currently undergoing interleaved chunked prefill.\n\
             # TYPE loopy_active_prefilling_slots gauge\n\
             loopy_active_prefilling_slots{{model=\"{m}\",backend=\"{b}\"}} {}\n\
             # HELP loopy_structured_requests_total Total JSON Schema / grammar-constrained requests served.\n\
             # TYPE loopy_structured_requests_total counter\n\
             loopy_structured_requests_total{{model=\"{m}\",backend=\"{b}\"}} {}\n\
             # HELP loopy_grammar_jump_tokens_total Total deterministic FSM jump-forward tokens accepted.\n\
             # TYPE loopy_grammar_jump_tokens_total counter\n\
             loopy_grammar_jump_tokens_total{{model=\"{m}\",backend=\"{b}\"}} {}\n\
             # HELP loopy_decision_fast_requests_total Decision questions evaluated on the Fast Decision Brain (SenseNova-4B).\n\
             # TYPE loopy_decision_fast_requests_total counter\n\
             loopy_decision_fast_requests_total{{model=\"{m}\",backend=\"{b}\"}} {}\n\
             # HELP loopy_decision_deep_requests_total Decision questions evaluated on the Deep Brain (Qwen4-35B / Glimmer).\n\
             # TYPE loopy_decision_deep_requests_total counter\n\
             loopy_decision_deep_requests_total{{model=\"{m}\",backend=\"{b}\"}} {}\n\
             # HELP loopy_decision_cascade_escalations_total Dual-Brain gray-zone escalations from Fast Brain to Deep Brain.\n\
             # TYPE loopy_decision_cascade_escalations_total counter\n\
             loopy_decision_cascade_escalations_total{{model=\"{m}\",backend=\"{b}\"}} {}\n\
             # HELP loopy_decision_fast_batches_total Packed ragged batches executed on the Fast Decision Brain.\n\
             # TYPE loopy_decision_fast_batches_total counter\n\
             loopy_decision_fast_batches_total{{model=\"{m}\",backend=\"{b}\"}} {}\n\
             # HELP loopy_uptime_seconds Server uptime in seconds.\n\
             # TYPE loopy_uptime_seconds gauge\n\
             loopy_uptime_seconds {}\n",
            self.total_requests.load(Ordering::Relaxed),
            self.total_errors.load(Ordering::Relaxed),
            self.total_prompt_tokens.load(Ordering::Relaxed),
            self.total_completion_tokens.load(Ordering::Relaxed),
            self.active_requests.load(Ordering::Relaxed),
            self.queued_requests.load(Ordering::Relaxed),
            self.gpu_kv_cache_tokens.load(Ordering::Relaxed),
            self.avg_ttft_ms(),
            self.avg_decode_tok_s(),
            peak_rss_bytes(),
            self.host_kv_used_pages.load(Ordering::Relaxed),
            self.host_kv_max_pages.load(Ordering::Relaxed),
            self.host_kv_evicted_pages.load(Ordering::Relaxed),
            self.host_kv_promoted_pages.load(Ordering::Relaxed),
            self.pc_vram_hits.load(Ordering::Relaxed),
            self.pc_host_hits.load(Ordering::Relaxed),
            self.pc_nvme_hits.load(Ordering::Relaxed),
            self.pc_misses.load(Ordering::Relaxed),
            self.pc_saved_tokens.load(Ordering::Relaxed),
            self.pc_vram_entries.load(Ordering::Relaxed),
            self.pc_host_entries.load(Ordering::Relaxed),
            self.pc_nvme_entries.load(Ordering::Relaxed),
            self.nvme_kv_bytes.load(Ordering::Relaxed),
            self.nvme_kv_evictions.load(Ordering::Relaxed),
            self.nvme_kv_promotions.load(Ordering::Relaxed),
            rate(df_a, df_d),
            rate(bdf_a, bdf_d),
            rate(mtp_a, mtp_d),
            self.adaptive_mtp_bypasses.load(Ordering::Relaxed),
            self.prefill_chunks_total.load(Ordering::Relaxed),
            self.active_prefilling_slots.load(Ordering::Relaxed),
            self.structured_requests_total.load(Ordering::Relaxed),
            self.grammar_jump_tokens_total.load(Ordering::Relaxed),
            self.decision_fast_requests_total.load(Ordering::Relaxed),
            self.decision_deep_requests_total.load(Ordering::Relaxed),
            self.decision_cascade_escalations_total.load(Ordering::Relaxed),
            self.decision_fast_batches_total.load(Ordering::Relaxed),
            self.uptime_secs(),
        );

        let _ = writeln!(
            out,
            "# HELP loopy_ttft_seconds Time to first token distribution in seconds.\n\
             # TYPE loopy_ttft_seconds histogram"
        );
        for (i, &le) in TTFT_BUCKETS_SEC.iter().enumerate() {
            let _ = writeln!(
                out,
                "loopy_ttft_seconds_bucket{{model=\"{m}\",backend=\"{b}\",le=\"{le}\"}} {}",
                self.ttft_buckets[i].load(Ordering::Relaxed)
            );
        }
        let _ = writeln!(
            out,
            "loopy_ttft_seconds_bucket{{model=\"{m}\",backend=\"{b}\",le=\"+Inf\"}} {}\n\
             loopy_ttft_seconds_sum{{model=\"{m}\",backend=\"{b}\"}} {:.6}\n\
             loopy_ttft_seconds_count{{model=\"{m}\",backend=\"{b}\"}} {}",
            self.ttft_buckets[TTFT_BUCKETS_SEC.len()].load(Ordering::Relaxed),
            self.total_ttft_us.load(Ordering::Relaxed) as f64 / 1_000_000.0,
            self.ttft_samples.load(Ordering::Relaxed),
        );

        let _ = writeln!(
            out,
            "# HELP loopy_tpot_seconds Time per output token distribution in seconds.\n\
             # TYPE loopy_tpot_seconds histogram"
        );
        for (i, &le) in TPOT_BUCKETS_SEC.iter().enumerate() {
            let _ = writeln!(
                out,
                "loopy_tpot_seconds_bucket{{model=\"{m}\",backend=\"{b}\",le=\"{le}\"}} {}",
                self.tpot_buckets[i].load(Ordering::Relaxed)
            );
        }
        let _ = writeln!(
            out,
            "loopy_tpot_seconds_bucket{{model=\"{m}\",backend=\"{b}\",le=\"+Inf\"}} {}\n\
             loopy_tpot_seconds_sum{{model=\"{m}\",backend=\"{b}\"}} {:.6}\n\
             loopy_tpot_seconds_count{{model=\"{m}\",backend=\"{b}\"}} {}",
            self.tpot_buckets[TPOT_BUCKETS_SEC.len()].load(Ordering::Relaxed),
            self.total_tpot_us.load(Ordering::Relaxed) as f64 / 1_000_000.0,
            self.tpot_samples.load(Ordering::Relaxed),
        );
        out
    }
}

impl Default for ServerMetrics {
    fn default() -> Self {
        Self::new()
    }
}

fn escape_prom_label(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

#[cfg(not(target_os = "macos"))]
pub struct FastDecisionJob {
    pub inputs: Vec<Qwen35DecisionInput>,
    pub reply_tx: tokio::sync::oneshot::Sender<Result<Vec<Qwen35DecisionOutput>, String>>,
}

#[derive(Clone)]
pub struct FastBrainHandle {
    pub model_id: String,
    #[cfg_attr(target_os = "macos", allow(dead_code))]
    pub tokenizer: Arc<Tokenizer>,
    pub has_vision: bool,
    pub has_bbox: bool,
    pub has_temporal: bool,
    pub num_classes: usize,
    pub max_batch: usize,
    #[cfg_attr(target_os = "macos", allow(dead_code))]
    pub max_ctx: usize,
    pub vram_bytes: u64,
    #[cfg(not(target_os = "macos"))]
    pub tx: mpsc::Sender<FastDecisionJob>,
}

#[derive(Clone)]
pub enum ServeBackend {
    Single {
        runtime: Arc<Mutex<LoadedRuntime>>,
        spec_mode: SpecMode,
        draft_len: usize,
    },
    Batch {
        tx: mpsc::Sender<InferenceJob>,
    },
    #[cfg(not(target_os = "macos"))]
    Qwen4Hybrid {
        tx: mpsc::Sender<InferenceJob>,
    },
    #[cfg(not(target_os = "macos"))]
    Qwen35DecisionOnly,
    #[cfg(not(target_os = "macos"))]
    Inkling2Hybrid {
        tx: mpsc::Sender<InferenceJob>,
    },
    #[cfg(not(target_os = "macos"))]
    Glimmer {
        tx: mpsc::Sender<InferenceJob>,
    },
}

fn make_decoder(tokenizer: &Tokenizer, preserve_special_tags: bool) -> TokenStreamDecoder<'_> {
    if preserve_special_tags {
        tokenizer.stream_decoder_preserving(PRESERVED_SPECIAL_TAGS)
    } else {
        tokenizer.stream_decoder(true)
    }
}

struct ActiveMetricGuard {
    metrics: Arc<ServerMetrics>,
}

impl ActiveMetricGuard {
    fn acquire_from_queue(metrics: &Arc<ServerMetrics>) -> Self {
        metrics.queued_requests.fetch_sub(1, Ordering::AcqRel);
        metrics.active_requests.fetch_add(1, Ordering::AcqRel);
        Self {
            metrics: Arc::clone(metrics),
        }
    }
}

impl Drop for ActiveMetricGuard {
    fn drop(&mut self) {
        self.metrics.active_requests.fetch_sub(1, Ordering::AcqRel);
    }
}

pub enum DispatchError {
    Full,
    Unavailable(&'static str),
}

pub fn dispatch_job(
    backend: &ServeBackend,
    metrics: &Arc<ServerMetrics>,
    job: InferenceJob,
    max_queue: usize,
) -> Result<(), DispatchError> {
    // Reserve a place atomically so simultaneous requests cannot bypass --max-queue.
    #[allow(deprecated, reason = "The replacement try_update is unstable on Rust 1.88")]
    let reserved = metrics.queued_requests.fetch_update(
        Ordering::AcqRel,
        Ordering::Acquire,
        |n| (n < max_queue).then(|| n + 1),
    );
    if reserved.is_err() {
        metrics.total_errors.fetch_add(1, Ordering::Relaxed);
        return Err(DispatchError::Full);
    }
    metrics.total_requests.fetch_add(1, Ordering::Relaxed);

    match backend {
        ServeBackend::Batch { tx } => {
            if tx.send(job).is_err() {
                metrics.queued_requests.fetch_sub(1, Ordering::AcqRel);
                metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                return Err(DispatchError::Unavailable("batch inference worker unavailable"));
            }
            Ok(())
        }
        #[cfg(not(target_os = "macos"))]
        ServeBackend::Qwen4Hybrid { tx } => {
            if tx.send(job).is_err() {
                metrics.queued_requests.fetch_sub(1, Ordering::AcqRel);
                metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                return Err(DispatchError::Unavailable("qwen4 inference worker unavailable"));
            }
            Ok(())
        }
        #[cfg(not(target_os = "macos"))]
        ServeBackend::Qwen35DecisionOnly => {
            metrics.queued_requests.fetch_sub(1, Ordering::AcqRel);
            metrics.total_errors.fetch_add(1, Ordering::Relaxed);
            Err(DispatchError::Unavailable(
                "SenseNova-Decision-4B is a non-autoregressive decision model; use /v1/decisions, /v1/decide, /v1/moderations, or /v1/rerank (or mount alongside Qwen4-35B with --decision-model)",
            ))
        }
        #[cfg(not(target_os = "macos"))]
        ServeBackend::Inkling2Hybrid { tx } => {
            if tx.send(job).is_err() {
                metrics.queued_requests.fetch_sub(1, Ordering::AcqRel);
                metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                return Err(DispatchError::Unavailable("inkling2 inference worker unavailable"));
            }
            Ok(())
        }
        #[cfg(not(target_os = "macos"))]
        ServeBackend::Glimmer { tx } => {
            if tx.send(job).is_err() {
                metrics.queued_requests.fetch_sub(1, Ordering::AcqRel);
                metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                return Err(DispatchError::Unavailable("glimmer inference worker unavailable"));
            }
            Ok(())
        }
        ServeBackend::Single {
            runtime,
            spec_mode,
            draft_len,
        } => {
            let runtime = Arc::clone(runtime);
            let spec_mode = *spec_mode;
            let draft_len = *draft_len;
            let metrics = Arc::clone(metrics);
            tokio::spawn(async move {
                let guard_rt = tokio::select! {
                    _ = job.tx.closed() => {
                        metrics.queued_requests.fetch_sub(1, Ordering::AcqRel);
                        return;
                    }
                    guard = runtime.lock_owned() => guard,
                };
                let _active = ActiveMetricGuard::acquire_from_queue(&metrics);
                let _ = tokio::task::spawn_blocking(move || {
                    let mut rt = guard_rt;
                    run_gemma_single_job(&mut rt, spec_mode, draft_len, &metrics, job);
                })
                .await;
            });
            Ok(())
        }
    }
}

fn run_gemma_single_job(
    rt: &mut LoadedRuntime,
    spec_mode: SpecMode,
    draft_len: usize,
    metrics: &ServerMetrics,
    job: InferenceJob,
) {
    if job.tx.is_closed() {
        return;
    }

    prepare_prefix_cache_safe(&mut rt.engine, &job.prompt_tokens);
    let cfg = rt.generate_config(
        job.max_tokens.max(1),
        job.sampling,
        spec_mode,
        draft_len,
        true,
    );

    let eog_ids = rt.tokenizer.eog_token_ids().to_vec();
    let mut decoder = make_decoder(&rt.tokenizer, job.preserve_special_tags);
    let mut stop_buf = StopBuffer::new(job.stop_sequences.clone());
    let mut stopped_early: Option<String> = None;
    let mut emitted_tokens = 0usize;
    let policy = job.policy.clone();

    let res = generate_until_with_policy(
        &mut rt.engine,
        rt.assistant.as_mut(),
        &job.prompt_tokens,
        cfg,
        policy.clone(),
        |toks| {
            if job.tx.is_closed() {
                return false;
            }
            for &tok in toks {
                let suppressing = policy.suppress_stop(emitted_tokens);
                if eog_ids.contains(&tok) {
                    if suppressing {
                        emitted_tokens += 1;
                    }
                    continue;
                }
                emitted_tokens += 1;
                let piece = decoder.push(tok);
                if !piece.is_empty() {
                    let (emit, hit) = stop_buf.push(&piece);
                    if !emit.is_empty() {
                        let _ = job.tx.send(StreamEvent::Delta(emit));
                    }
                    if let Some(matched) = hit {
                        if !policy.suppress_stop(emitted_tokens.saturating_sub(1)) {
                            stopped_early = Some(matched);
                            break;
                        }
                    }
                }
            }
            stopped_early.is_none() && !job.tx.is_closed()
        },
    );

    match res {
        Ok(out) => {
            if stopped_early.is_none() && !job.tx.is_closed() {
                let tail = decoder.finish();
                if !tail.is_empty() {
                    let (emit, hit) = stop_buf.push(&tail);
                    if !emit.is_empty() {
                        let _ = job.tx.send(StreamEvent::Delta(emit));
                    }
                    if let Some(matched) = hit {
                        if !policy.suppress_stop(emitted_tokens) {
                            stopped_early = Some(matched);
                        }
                    }
                }
                if stopped_early.is_none() {
                    let rem = stop_buf.finish();
                    if !rem.is_empty() {
                        let _ = job.tx.send(StreamEvent::Delta(rem));
                    }
                }
            }
            let finish_reason = if stopped_early.is_some() {
                StopReason::Stop
            } else {
                out.stop_reason
            };
            metrics.record_completion(
                job.prompt_tokens.len(),
                emitted_tokens,
                out.ttft_ms,
                out.decode_tok_s,
            );
            let _ = job.tx.send(StreamEvent::Done {
                finish_reason,
                prompt_tokens: job.prompt_tokens.len(),
                cached_tokens: out.reused_prefix_tokens,
                completion_tokens: emitted_tokens,
                ttft_ms: out.ttft_ms,
                decode_tok_s: out.decode_tok_s,
                stop_sequence: stopped_early,
            });
        }
        Err(err) => {
            metrics.total_errors.fetch_add(1, Ordering::Relaxed);
            let _ = job.tx.send(StreamEvent::Error(err.to_string()));
        }
    }
}

// ---------------------------------------------------------------------------
// Gemma 4 continuous batching worker
// ---------------------------------------------------------------------------

struct ActiveGemmaSlot<'a> {
    tx: UnboundedSender<StreamEvent>,
    prompt_tokens: usize,
    cached_tokens: usize,
    max_tokens: usize,
    policy: GeneratePolicy,
    closed_thinking: bool,
    pending_forced: VecDeque<u32>,
    next_tok: u32,
    emitted: usize,
    decoder: TokenStreamDecoder<'a>,
    stop_buf: StopBuffer,
    ttft_ms: f64,
    decode_start: Instant,
    _guard: ActiveMetricGuard,
}

pub fn spawn_gemma_batch_worker(
    mut engine: BatchGemma4Engine,
    tokenizer: Arc<Tokenizer>,
    metrics: Arc<ServerMetrics>,
) -> mpsc::Sender<InferenceJob> {
    let (tx, rx) = mpsc::channel::<InferenceJob>();
    std::thread::spawn(move || {
        let max_batch = engine.max_batch();
        let eog_ids = tokenizer.eog_token_ids().to_vec();
        let swa_window = engine.weights().config().sliding_window;
        let mut slot_histories: Vec<Vec<u32>> = vec![Vec::new(); max_batch];
        let mut slots: Vec<Option<ActiveGemmaSlot<'_>>> = (0..max_batch).map(|_| None).collect();
        let mut pending: VecDeque<InferenceJob> = VecDeque::new();

        'outer: loop {
            if slots.iter().all(Option::is_none) && pending.is_empty() {
                match rx.recv() {
                    Ok(job) => pending.push_back(job),
                    Err(_) => break 'outer,
                }
            }

            while let Ok(job) = rx.try_recv() {
                pending.push_back(job);
            }

            // Fill empty slots from pending queue.
            for slot_idx in 0..max_batch {
                if slots[slot_idx].is_some() {
                    continue;
                }
                let Some(job) = pending.pop_front() else {
                    break;
                };
                let guard = ActiveMetricGuard::acquire_from_queue(&metrics);
                if job.tx.is_closed() {
                    continue;
                }
                if job.prompt_tokens.is_empty() {
                    metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                    let _ = job
                        .tx
                        .send(StreamEvent::Error("prompt cannot be empty".to_string()));
                    continue;
                }

                let t_req = Instant::now();
                let lcp = common_prefix_len(&slot_histories[slot_idx], &job.prompt_tokens)
                    .min(job.prompt_tokens.len().saturating_sub(1));
                let cur_len = engine.slot_len(slot_idx);
                let can_reuse = lcp > 0
                    && lcp >= job.policy.min_prefix_cache_tokens
                    && lcp <= cur_len
                    && cur_len.saturating_sub(lcp) <= (swa_window / 2).max(16);
                let reused_prefix = if can_reuse { lcp } else { 0 };

                let prefill_res = if can_reuse {
                    engine.prefill_slot_at(
                        slot_idx,
                        &job.prompt_tokens[lcp..],
                        lcp,
                        512,
                        SamplingMode::Greedy,
                    )
                } else {
                    if let Err(err) = engine.reset_slot(slot_idx) {
                        metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                        let _ = job.tx.send(StreamEvent::Error(err.to_string()));
                        continue;
                    }
                    engine.prefill_slot_at(
                        slot_idx,
                        &job.prompt_tokens,
                        0,
                        512,
                        SamplingMode::Greedy,
                    )
                };

                match prefill_res {
                    Ok(out) => {
                        slot_histories[slot_idx] = job.prompt_tokens.clone();
                        let ttft_ms = t_req.elapsed().as_secs_f64() * 1000.0;
                        let first_tok = out.next_token_id;
                        let mut decoder = make_decoder(&tokenizer, job.preserve_special_tags);
                        let mut stop_buf = StopBuffer::new(job.stop_sequences);
                        let is_first_eog = eog_ids.contains(&first_tok) && !job.policy.suppress_stop(0);

                        if job.max_tokens == 0 || is_first_eog {
                            let reason = if is_first_eog {
                                StopReason::Eos
                            } else {
                                StopReason::Length
                            };
                            metrics.record_completion(job.prompt_tokens.len(), 0, ttft_ms, 0.0);
                            let _ = job.tx.send(StreamEvent::Done {
                                finish_reason: reason,
                                prompt_tokens: job.prompt_tokens.len(),
                                cached_tokens: reused_prefix,
                                completion_tokens: 0,
                                ttft_ms,
                                decode_tok_s: 0.0,
                                stop_sequence: None,
                            });
                            continue;
                        }

                        slot_histories[slot_idx].push(first_tok);
                        let closed_thinking = job.policy.think_close_token_id == Some(first_tok);
                        let piece = if eog_ids.contains(&first_tok) {
                            String::new()
                        } else {
                            decoder.push(first_tok)
                        };
                        let mut stopped: Option<String> = None;
                        if !piece.is_empty() {
                            let (emit, hit) = stop_buf.push(&piece);
                            if !emit.is_empty() {
                                let _ = job.tx.send(StreamEvent::Delta(emit));
                            }
                            if !job.policy.suppress_stop(0) {
                                stopped = hit;
                            }
                        }

                        if job.max_tokens <= 1 || stopped.is_some() {
                            if stopped.is_none() {
                                let tail = decoder.finish();
                                if !tail.is_empty() {
                                    let (emit, hit) = stop_buf.push(&tail);
                                    if !emit.is_empty() {
                                        let _ = job.tx.send(StreamEvent::Delta(emit));
                                    }
                                    if !job.policy.suppress_stop(1) {
                                        stopped = hit;
                                    }
                                }
                                if stopped.is_none() {
                                    let rem = stop_buf.finish();
                                    if !rem.is_empty() {
                                        let _ = job.tx.send(StreamEvent::Delta(rem));
                                    }
                                }
                            }
                            let reason = if stopped.is_some() {
                                StopReason::Stop
                            } else {
                                StopReason::Length
                            };
                            metrics.record_completion(job.prompt_tokens.len(), 1, ttft_ms, 0.0);
                            let _ = job.tx.send(StreamEvent::Done {
                                finish_reason: reason,
                                prompt_tokens: job.prompt_tokens.len(),
                                cached_tokens: reused_prefix,
                                completion_tokens: 1,
                                ttft_ms,
                                decode_tok_s: 0.0,
                                stop_sequence: stopped,
                            });
                            continue;
                        }

                        let mut pending_forced = VecDeque::new();
                        let mut init_closed = closed_thinking;
                        if !init_closed
                            && !job.policy.think_force_close_tokens.is_empty()
                            && job.policy.thinking_budget.is_some_and(|b| 1 >= b)
                        {
                            init_closed = true;
                            pending_forced.extend(job.policy.think_force_close_tokens.iter().copied());
                        }

                        slots[slot_idx] = Some(ActiveGemmaSlot {
                            tx: job.tx,
                            prompt_tokens: job.prompt_tokens.len(),
                            cached_tokens: reused_prefix,
                            max_tokens: job.max_tokens,
                            policy: job.policy,
                            closed_thinking: init_closed,
                            pending_forced,
                            next_tok: first_tok,
                            emitted: 1,
                            decoder,
                            stop_buf,
                            ttft_ms,
                            decode_start: Instant::now(),
                            _guard: guard,
                        });
                    }
                    Err(err) => {
                        metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                        let _ = job.tx.send(StreamEvent::Error(err.to_string()));
                    }
                }
            }

            let mut active_pairs = Vec::with_capacity(max_batch);
            for (slot_idx, slot_opt) in slots.iter_mut().enumerate() {
                if let Some(s) = slot_opt {
                    if s.tx.is_closed() {
                        *slot_opt = None;
                        continue;
                    }
                    active_pairs.push((slot_idx, s.next_tok));
                }
            }

            if active_pairs.is_empty() {
                continue;
            }

            match engine.step_batch(&active_pairs) {
                Ok(step) => {
                    for (slot_idx, raw_tok) in step.slot_tokens {
                        let Some(mut s) = slots[slot_idx].take() else {
                            continue;
                        };
                        let tok = s.pending_forced.pop_front().unwrap_or(raw_tok);
                        if s.policy.think_close_token_id == Some(tok) {
                            s.closed_thinking = true;
                        }
                        if eog_ids.contains(&tok) && !s.policy.suppress_stop(s.emitted) {
                            let mut tail = s.decoder.finish();
                            let (emit, mut hit) = s.stop_buf.push(&std::mem::take(&mut tail));
                            if !emit.is_empty() {
                                let _ = s.tx.send(StreamEvent::Delta(emit));
                            }
                            if hit.is_none() {
                                let rem = s.stop_buf.finish();
                                if !rem.is_empty() {
                                    let _ = s.tx.send(StreamEvent::Delta(rem));
                                }
                            }
                            let decode_secs = s.decode_start.elapsed().as_secs_f64();
                            let decode_tok_s = if decode_secs > 0.0 && s.emitted > 1 {
                                ((s.emitted - 1) as f64) / decode_secs
                            } else {
                                0.0
                            };
                            let reason = if hit.is_some() {
                                StopReason::Stop
                            } else {
                                StopReason::Eos
                            };
                            metrics.record_completion(
                                s.prompt_tokens,
                                s.emitted,
                                s.ttft_ms,
                                decode_tok_s,
                            );
                            let _ = s.tx.send(StreamEvent::Done {
                                finish_reason: reason,
                                prompt_tokens: s.prompt_tokens,
                                cached_tokens: s.cached_tokens,
                                completion_tokens: s.emitted,
                                ttft_ms: s.ttft_ms,
                                decode_tok_s,
                                stop_sequence: hit.take(),
                            });
                            continue;
                        }

                        s.emitted += 1;
                        s.next_tok = tok;
                        slot_histories[slot_idx].push(tok);

                        let piece = if eog_ids.contains(&tok) {
                            String::new()
                        } else {
                            s.decoder.push(tok)
                        };
                        let mut stopped: Option<String> = None;
                        if !piece.is_empty() {
                            let (emit, hit) = s.stop_buf.push(&piece);
                            if !emit.is_empty() {
                                let _ = s.tx.send(StreamEvent::Delta(emit));
                            }
                            if !s.policy.suppress_stop(s.emitted.saturating_sub(1)) {
                                stopped = hit;
                            }
                        }

                        if !s.closed_thinking
                            && s.pending_forced.is_empty()
                            && !s.policy.think_force_close_tokens.is_empty()
                            && s.policy.thinking_budget.is_some_and(|b| s.emitted >= b)
                        {
                            s.closed_thinking = true;
                            s.pending_forced
                                .extend(s.policy.think_force_close_tokens.iter().copied());
                        }

                        if s.emitted >= s.max_tokens || stopped.is_some() || s.tx.is_closed() {
                            if stopped.is_none() && !s.tx.is_closed() {
                                let tail = s.decoder.finish();
                                if !tail.is_empty() {
                                    let (emit, hit) = s.stop_buf.push(&tail);
                                    if !emit.is_empty() {
                                        let _ = s.tx.send(StreamEvent::Delta(emit));
                                    }
                                    if !s.policy.suppress_stop(s.emitted) {
                                        stopped = hit;
                                    }
                                }
                                if stopped.is_none() {
                                    let rem = s.stop_buf.finish();
                                    if !rem.is_empty() {
                                        let _ = s.tx.send(StreamEvent::Delta(rem));
                                    }
                                }
                            }
                            let decode_secs = s.decode_start.elapsed().as_secs_f64();
                            let decode_tok_s = if decode_secs > 0.0 && s.emitted > 1 {
                                ((s.emitted - 1) as f64) / decode_secs
                            } else {
                                0.0
                            };
                            let reason = if stopped.is_some() {
                                StopReason::Stop
                            } else {
                                StopReason::Length
                            };
                            metrics.record_completion(
                                s.prompt_tokens,
                                s.emitted,
                                s.ttft_ms,
                                decode_tok_s,
                            );
                            let _ = s.tx.send(StreamEvent::Done {
                                finish_reason: reason,
                                prompt_tokens: s.prompt_tokens,
                                cached_tokens: s.cached_tokens,
                                completion_tokens: s.emitted,
                                ttft_ms: s.ttft_ms,
                                decode_tok_s,
                                stop_sequence: stopped,
                            });
                        } else {
                            slots[slot_idx] = Some(s);
                        }
                    }
                }
                Err(err) => {
                    for slot_opt in &mut slots {
                        if let Some(s) = slot_opt.take() {
                            metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                            let _ = s.tx.send(StreamEvent::Error(err.to_string()));
                        }
                    }
                }
            }
        }
    });
    tx
}

fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

// ---------------------------------------------------------------------------
// Qwen4 hybrid scheduler: MTP single-stream (con=1) + Continuous Batch (con>=2)
// ---------------------------------------------------------------------------

#[cfg(not(target_os = "macos"))]
#[allow(dead_code)]
struct ActiveQwen4Slot<'a> {
    tx: UnboundedSender<StreamEvent>,
    prompt_tokens: usize,
    max_tokens: usize,
    policy: GeneratePolicy,
    sampling: SamplingParams,
    sampler: Sampler,
    generated_tokens: Vec<u32>,
    next_tok: u32,
    emitted: usize,
    decoder: TokenStreamDecoder<'a>,
    stop_buf: StopBuffer,
    ttft_ms: f64,
    decode_start: Instant,
    _guard: ActiveMetricGuard,
}

#[cfg(not(target_os = "macos"))]
enum ActiveQwen4SlotState<'a> {
    Prefilling {
        job: InferenceJob,
        guard: ActiveMetricGuard,
        t_req: Instant,
        sampler: Sampler,
        vis_spans: Vec<Qwen4ImageSpan>,
        cache_key: Option<Vec<u32>>,
        cached_tokens: usize,
        cursor: usize,
    },
    Chat {
        tx: UnboundedSender<StreamEvent>,
        prompt_tokens: usize,
        cached_tokens: usize,
        max_tokens: usize,
        policy: GeneratePolicy,
        closed_thinking: bool,
        pending_forced: VecDeque<u32>,
        sampling: SamplingParams,
        sampler: Sampler,
        grammar: Option<JsonGrammarSession>,
        generated_tokens: Vec<u32>,
        next_tok: u32,
        emitted: usize,
        decoder: TokenStreamDecoder<'a>,
        stop_buf: StopBuffer,
        ttft_ms: f64,
        decode_start: Instant,
        _guard: ActiveMetricGuard,
    },
    Cascade {
        tx: UnboundedSender<StreamEvent>,
        prompt_tokens_len: usize,
        cached_tokens: usize,
        max_tokens: usize,
        next_tok: u32,
        emitted: usize,
        raw_tokens: Vec<u32>,
        spec: DecisionJobSpec,
        s1_result: Q4aDecideResult,
        s1_latency_ms: f64,
        start_time: Instant,
        _guard: ActiveMetricGuard,
    },
}

#[cfg(not(target_os = "macos"))]
fn build_q4a_sample_param(sampling: &SamplingParams, rng_u: f32) -> Q4aSampleParam {
    Q4aSampleParam {
        temp: if sampling.is_greedy() {
            0.0
        } else {
            sampling.temperature
        },
        top_p: sampling.top_p,
        min_p: sampling.min_p,
        top_k: sampling.top_k as u32,
        rng_u,
        rep_penalty: sampling.repetition_penalty,
        freq_penalty: sampling.frequency_penalty,
        pres_penalty: sampling.presence_penalty,
        mask_row: -1,
        hist_offset: 0,
        hist_len: 0,
        pad: 0,
    }
}

#[cfg(not(target_os = "macos"))]
fn parse_qwen4_system2_cascade_output(
    tokenizer: &Tokenizer,
    raw_tokens: &[u32],
    labels: &[String],
    fallback_idx: usize,
) -> (usize, bool, Option<String>, Option<String>) {
    let mut dec = tokenizer.stream_decoder_preserving(&["<think>", "</think>"]);
    let mut full = String::new();
    for &t in raw_tokens {
        full.push_str(&dec.push(t));
    }
    full.push_str(&dec.finish());
    let (reasoning_raw, content_raw) = if let Some((r, c)) = full.split_once("</think>") {
        (r.trim_start_matches("<think>"), c)
    } else {
        (full.trim_start_matches("<think>"), "")
    };
    let synthetic = format!(
        "<|start|>assistant to=self<|message|>{}<|eom|><|start|>assistant to=user<|message|>{}",
        reasoning_raw, content_raw
    );
    parse_system2_cascade_text(&synthetic, labels, fallback_idx)
}

#[cfg(not(target_os = "macos"))]
fn encode_qwen4_media_batch(
    vision: &mut Option<CudaQwen4Vision>,
    audio: &mut Option<CudaQwen4Audio>,
    groups: &[&[Qwen4RawMedia]],
) -> Result<Vec<Vec<Qwen4ImageSpan>>, String> {
    let total: usize = groups.iter().map(|g| g.len()).sum();
    if total == 0 {
        return Ok(vec![Vec::new(); groups.len()]);
    }
    let mut vis_items: Vec<Qwen4RawMedia> = Vec::new();
    let mut aud_items: Vec<Qwen4RawMedia> = Vec::new();
    let mut routing: Vec<(bool, usize)> = Vec::with_capacity(total);
    for g in groups {
        for m in *g {
            if m.is_audio() {
                routing.push((true, aud_items.len()));
                aud_items.push(m.clone());
            } else {
                routing.push((false, vis_items.len()));
                vis_items.push(m.clone());
            }
        }
    }
    let vis_encoded = if vis_items.is_empty() {
        Vec::new()
    } else {
        let Some(vis) = vision.as_mut() else {
            return Err(
                "Multimodal image/video input requires --mmproj (mmproj-BF16.gguf).".into(),
            );
        };
        vis.encode_raw_media(&vis_items)
            .map_err(|e| format!("Qwen4 vision encoding failed: {e}"))?
    };
    let aud_encoded = if aud_items.is_empty() {
        Vec::new()
    } else {
        let Some(aud) = audio.as_mut() else {
            return Err(
                "Native audio input requires --audioproj (qwen4-audio-aut-bf16.gguf).".into(),
            );
        };
        aud.encode_raw_audio(&aud_items)
            .map_err(|e| format!("Qwen4 audio encoding failed: {e}"))?
    };
    let mut r_cursor = 0usize;
    let mut out = Vec::with_capacity(groups.len());
    for g in groups {
        let mut spans = Vec::with_capacity(g.len());
        for _ in 0..g.len() {
            let (is_aud, idx) = routing[r_cursor];
            r_cursor += 1;
            if is_aud {
                spans.push(aud_encoded[idx].clone());
            } else {
                spans.push(vis_encoded[idx].clone());
            }
        }
        out.push(spans);
    }
    Ok(out)
}

#[cfg(not(target_os = "macos"))]
#[allow(clippy::too_many_arguments)]
pub fn spawn_qwen4_hybrid_worker(
    mut single_engine: CudaQwen4Engine,
    mut dflash: Option<CudaQwen4DFlash2Drafter>,
    mut batch_engine: Option<BatchQwen4Engine>,
    mut vision: Option<CudaQwen4Vision>,
    mut audio: Option<CudaQwen4Audio>,
    tokenizer: Arc<Tokenizer>,
    spec_mode: SpecMode,
    draft_len: usize,
    runtime_opts: RuntimeOpts,
    metrics: Arc<ServerMetrics>,
) -> mpsc::Sender<InferenceJob> {
    let (tx, rx) = mpsc::channel::<InferenceJob>();
    std::thread::spawn(move || {
        let mut pending: VecDeque<InferenceJob> = VecDeque::new();
        let eog_ids = tokenizer.eog_token_ids().to_vec();
        let mut last_dflash: Option<Q4DFlashRunStats> = None;

        loop {
            if pending.is_empty() {
                match rx.recv() {
                    Ok(first) => pending.push_back(first),
                    Err(_) => break,
                }
                if batch_engine.is_some() {
                    let wait_ms = if pending.front().is_some_and(|j| j.decision.is_some()) {
                        1
                    } else {
                        2
                    };
                    if let Ok(second) = rx.recv_timeout(Duration::from_millis(wait_ms)) {
                        pending.push_back(second);
                    }
                    while let Ok(more) = rx.try_recv() {
                        pending.push_back(more);
                    }
                }
            }

            // Keep C=1 JSON-Schema / grammar requests on the ultra-fast CudaQwen4Engine + DFlash2
            // Joint FSM speculative fast path whenever DFlash2 is loaded!
            let needs_batch_feature = pending.front().is_some_and(|j| {
                j.decision.is_some() || (j.grammar.is_some() && dflash.is_none())
            });
            let always_batch = std::env::var("LOOPY_QWEN4_ALWAYS_BATCH")
                .is_ok_and(|v| v.trim() == "1");
            let use_batch =
                batch_engine.is_some() && (pending.len() >= 2 || needs_batch_feature || always_batch);
            if use_batch {
                if let Some(ref mut b_eng) = batch_engine {
                    run_qwen4_batch_drain(
                        b_eng,
                        &mut dflash,
                        &mut vision,
                        &mut audio,
                        &mut pending,
                        &rx,
                        &tokenizer,
                        &eog_ids,
                        &runtime_opts,
                        &metrics,
                    );
                }
            } else if let Some(job) = pending.pop_front() {
                let guard = ActiveMetricGuard::acquire_from_queue(&metrics);
                run_qwen4_single_job(
                    &mut single_engine,
                    &mut dflash,
                    &mut vision,
                    &mut audio,
                    &mut last_dflash,
                    &tokenizer,
                    &eog_ids,
                    spec_mode,
                    draft_len,
                    &runtime_opts,
                    &metrics,
                    job,
                );
                drop(guard);
                while let Ok(more) = rx.try_recv() {
                    pending.push_back(more);
                }
            }
        }
    });
    tx
}

#[cfg(not(target_os = "macos"))]
#[allow(clippy::too_many_arguments)]
fn run_qwen4_single_job(
    engine: &mut CudaQwen4Engine,
    dflash: &mut Option<CudaQwen4DFlash2Drafter>,
    vision: &mut Option<CudaQwen4Vision>,
    audio: &mut Option<CudaQwen4Audio>,
    last_dflash: &mut Option<Q4DFlashRunStats>,
    tokenizer: &Tokenizer,
    eog_ids: &[u32],
    spec_mode: SpecMode,
    draft_len: usize,
    runtime_opts: &RuntimeOpts,
    metrics: &ServerMetrics,
    job: InferenceJob,
) {
    if let Some(dspec) = job.decision {
        metrics.total_errors.fetch_add(1, Ordering::Relaxed);
        let _ = dspec.reply_tx.send(Err(
            "Qwen4 /v1/decide requires the batched runtime (launch with --parallel >= 2).".into(),
        ));
        return;
    }
    if job.tx.is_closed() {
        return;
    }
    if job.prompt_tokens.is_empty() {
        metrics.total_errors.fetch_add(1, Ordering::Relaxed);
        let _ = job
            .tx
            .send(StreamEvent::Error("prompt cannot be empty".to_string()));
        return;
    }

    let vision_spans = if job.qwen4_media.is_empty() {
        Vec::new()
    } else {
        match encode_qwen4_media_batch(vision, audio, &[job.qwen4_media.as_slice()]) {
            Ok(mut v) => v.pop().unwrap_or_default(),
            Err(msg) => {
                metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                let _ = job.tx.send(StreamEvent::Error(msg));
                return;
            }
        }
    };

    // Unlock 100% mathematically lossless temp > 0 MTP & DFlash2 speculative decoding!
    let (eff_spec, eff_draft) = if job.sampling.is_greedy() || !job.sampling.has_penalties() {
        (spec_mode, draft_len)
    } else {
        (SpecMode::Off, 0)
    };

    let single_prefix_cache_on = std::env::var("LOOPY_QWEN4_SINGLE_PREFIX_CACHE")
        .map(|v| v.trim() != "0")
        .unwrap_or(true);
    let cfg = GenerateConfig {
        max_tokens: job.max_tokens.max(1),
        sampling: job.sampling,
        spec_mode: eff_spec,
        auto_mtp_draft_len: eff_draft,
        draft_conf: runtime_opts.draft_conf,
        draft_shortlist: runtime_opts.draft_shortlist_or(DEFAULT_SHORTLIST_SIZE),
        chunk_size: engine.config().default_chunk_size,
        stop_token_ids: eog_ids.to_vec(),
        eos_token_id: Some(tokenizer.eos_token_id()),
        prefix_cache: single_prefix_cache_on,
    };

    let mut decoder = make_decoder(tokenizer, job.preserve_special_tags);
    let mut stop_buf = StopBuffer::new(job.stop_sequences.clone());
    let mut stopped_early: Option<String> = None;
    let mut emitted_tokens = 0usize;
    let policy = job.policy;
    let mut grammar = job.grammar;
    if grammar.is_some() {
        metrics
            .structured_requests_total
            .fetch_add(1, Ordering::Relaxed);
    }
    let mut jump_tokens_saved = 0usize;

    let res = if let Some(ref mut g_sess) = grammar {
        let mut hook = JsonGrammarSpecHook::new(g_sess);
        let r = qwen4_generate_with_vision_and_grammar_and_policy(
            engine,
            dflash,
            last_dflash,
            &job.prompt_tokens,
            &vision_spans,
            &cfg,
            &policy,
            Some(&mut hook),
            |toks| {
                if job.tx.is_closed() || stopped_early.is_some() {
                    return false;
                }
                for &tok in toks {
                    let suppressing = policy.suppress_stop(emitted_tokens);
                    if eog_ids.contains(&tok) {
                        if suppressing {
                            emitted_tokens += 1;
                        }
                        continue;
                    }
                    emitted_tokens += 1;
                    let piece = decoder.push(tok);
                    if !piece.is_empty() {
                        let (emit, hit) = stop_buf.push(&piece);
                        if !emit.is_empty() && job.tx.send(StreamEvent::Delta(emit)).is_err() {
                            return false;
                        }
                        if let Some(matched) = hit {
                            if !policy.suppress_stop(emitted_tokens.saturating_sub(1)) {
                                stopped_early = Some(matched);
                                return false;
                            }
                        }
                    }
                }
                !job.tx.is_closed()
            },
        );
        jump_tokens_saved = hook.jump_tokens;
        r
    } else {
        qwen4_generate_with_vision_and_grammar_and_policy(
            engine,
            dflash,
            last_dflash,
            &job.prompt_tokens,
            &vision_spans,
            &cfg,
            &policy,
            None,
            |toks| {
                if job.tx.is_closed() || stopped_early.is_some() {
                    return false;
                }
                for &tok in toks {
                    let suppressing = policy.suppress_stop(emitted_tokens);
                    if eog_ids.contains(&tok) {
                        if suppressing {
                            emitted_tokens += 1;
                        }
                        continue;
                    }
                    emitted_tokens += 1;
                    let piece = decoder.push(tok);
                    if !piece.is_empty() {
                        let (emit, hit) = stop_buf.push(&piece);
                        if !emit.is_empty() && job.tx.send(StreamEvent::Delta(emit)).is_err() {
                            return false;
                        }
                        if let Some(matched) = hit {
                            if !policy.suppress_stop(emitted_tokens.saturating_sub(1)) {
                                stopped_early = Some(matched);
                                return false;
                            }
                        }
                    }
                }
                !job.tx.is_closed()
            },
        )
    };
    if jump_tokens_saved > 0 {
        metrics
            .grammar_jump_tokens_total
            .fetch_add(jump_tokens_saved as u64, Ordering::Relaxed);
    }

    match res {
        Ok(out) => {
            if out.reused_prefix_tokens > 0 {
                metrics.pc_vram_hits.fetch_add(1, Ordering::Relaxed);
                metrics
                    .pc_saved_tokens
                    .fetch_add(out.reused_prefix_tokens as u64, Ordering::Relaxed);
            } else {
                metrics.pc_misses.fetch_add(1, Ordering::Relaxed);
            }
            if out.spec_stats.drafted > 0 {
                metrics
                    .spec_dflash2_drafted
                    .fetch_add(out.spec_stats.drafted as u64, Ordering::Relaxed);
                metrics
                    .spec_dflash2_accepted
                    .fetch_add(out.spec_stats.accepted as u64, Ordering::Relaxed);
            }
            if stopped_early.is_none() && !job.tx.is_closed() {
                let tail = decoder.finish();
                if !tail.is_empty() {
                    let (emit, hit) = stop_buf.push(&tail);
                    if !emit.is_empty() {
                        let _ = job.tx.send(StreamEvent::Delta(emit));
                    }
                    if !policy.suppress_stop(emitted_tokens) {
                        stopped_early = hit;
                    }
                }
                if stopped_early.is_none() {
                    let rem = stop_buf.finish();
                    if !rem.is_empty() {
                        let _ = job.tx.send(StreamEvent::Delta(rem));
                    }
                }
            }
            let finish_reason = if stopped_early.is_some() {
                StopReason::Stop
            } else {
                out.stop_reason
            };
            metrics.record_completion(
                job.prompt_tokens.len(),
                emitted_tokens,
                out.ttft_ms,
                out.decode_tok_s,
            );
            let _ = job.tx.send(StreamEvent::Done {
                finish_reason,
                prompt_tokens: job.prompt_tokens.len(),
                cached_tokens: out.reused_prefix_tokens,
                completion_tokens: emitted_tokens,
                ttft_ms: out.ttft_ms,
                decode_tok_s: out.decode_tok_s,
                stop_sequence: stopped_early,
            });
        }
        Err(err) => {
            metrics.total_errors.fetch_add(1, Ordering::Relaxed);
            let _ = job.tx.send(StreamEvent::Error(err.to_string()));
        }
    }
}

#[cfg(not(target_os = "macos"))]
#[allow(clippy::too_many_arguments)]
fn run_qwen4_batch_drain(
    engine: &mut BatchQwen4Engine,
    dflash: &mut Option<CudaQwen4DFlash2Drafter>,
    vision: &mut Option<CudaQwen4Vision>,
    audio: &mut Option<CudaQwen4Audio>,
    pending: &mut VecDeque<InferenceJob>,
    rx: &mpsc::Receiver<InferenceJob>,
    tokenizer: &Tokenizer,
    eog_ids: &[u32],
    runtime_opts: &RuntimeOpts,
    metrics: &Arc<ServerMetrics>,
) {
    let max_batch = engine.max_batch();
    let max_ctx = engine.max_ctx();
    let chunk_prefill_budget = runtime_opts.resolved_chunk_prefill();
    let batch_dflash_on = dflash.is_some()
        && std::env::var("LOOPY_QWEN4_BATCH_DFLASH")
            .map(|v| v.trim() != "0")
            .unwrap_or(true);
    let mut slots: Vec<Option<ActiveQwen4SlotState<'_>>> = (0..max_batch).map(|_| None).collect();

    let sync_qwen4_telemetry = |eng: &BatchQwen4Engine, m: &ServerMetrics| {
        let pc = eng.prefix_cache_telemetry();
        m.update_qwen4_prefix_cache(
            pc.vram_entries,
            pc.host_entries,
            pc.nvme_entries,
            pc.vram_hits,
            pc.host_hits,
            pc.nvme_hits,
            pc.misses,
            pc.saved_prefill_tokens,
            pc.host_used_pages,
            pc.host_max_pages,
            pc.host_evictions,
            pc.host_promotions,
            pc.nvme_used_bytes,
            pc.nvme_evictions,
            pc.nvme_promotions,
        );
        let (md, ma, _, mb) = eng.batch_mtp_telemetry();
        m.update_batch_mtp_telemetry(md, ma, mb);
    };

    loop {
        while let Ok(job) = rx.try_recv() {
            pending.push_back(job);
        }

        // ---- Phase A: Batch-admit pending `/v1/decide` jobs into free slots (0-Decode + batched LM Head!) ----
        let mut decide_admitted: Vec<(usize, InferenceJob, ActiveMetricGuard, Instant)> = Vec::new();
        let free_indices: Vec<usize> = slots
            .iter()
            .enumerate()
            .filter_map(|(i, s)| s.is_none().then_some(i))
            .collect();
        let mut free_cursor = 0usize;
        let mut non_decide_keep: VecDeque<InferenceJob> = VecDeque::new();
        while let Some(job) = pending.pop_front() {
            if job.decision.is_some() && free_cursor < free_indices.len() && decide_admitted.len() < 64 {
                let guard = ActiveMetricGuard::acquire_from_queue(metrics);
                decide_admitted.push((free_indices[free_cursor], job, guard, Instant::now()));
                free_cursor += 1;
            } else {
                non_decide_keep.push_back(job);
            }
        }
        while let Some(j) = non_decide_keep.pop_back() {
            pending.push_front(j);
        }

        if !decide_admitted.is_empty() {
            let media_groups: Vec<&[Qwen4RawMedia]> = decide_admitted
                .iter()
                .map(|(_, job, _, _)| job.qwen4_media.as_slice())
                .collect();
            let decide_spans = match encode_qwen4_media_batch(vision, audio, &media_groups) {
                Ok(v) => v,
                Err(msg) => {
                    for (slot_idx, job, _, _) in decide_admitted {
                        metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                        if let Some(spec) = job.decision {
                            let _ = spec.reply_tx.send(Err(msg.clone()));
                        }
                        let _ = engine.reset_slot(slot_idx);
                    }
                    continue;
                }
            };
            let mut inputs: Vec<Qwen4DecideSlotInput<'_>> = Vec::with_capacity(decide_admitted.len());
            for (idx, (slot_idx, job, _, _)) in decide_admitted.iter().enumerate() {
                let dspec = job.decision.as_ref().unwrap();
                let mut q_spec = Q4aDecideSpec {
                    n_labels: dspec.labels.len().min(Q4A_MAX_DECIDE_LABELS) as u32,
                    temperature: dspec.temperature,
                    cand_counts: [0u32; Q4A_MAX_DECIDE_LABELS],
                    cand_ids: [0u32; Q4A_MAX_DECIDE_LABELS * Q4A_MAX_LABEL_VARS],
                };
                for k in 0..dspec.labels.len().min(Q4A_MAX_DECIDE_LABELS) {
                    let c = (dspec.cand_counts[k] as usize).min(DECIDE_MAX_LABEL_VARS);
                    q_spec.cand_counts[k] = c as u32;
                    for j in 0..c {
                        q_spec.cand_ids[k * Q4A_MAX_LABEL_VARS + j] =
                            dspec.cand_ids[k * DECIDE_MAX_LABEL_VARS + j];
                    }
                }
                let allow_cascade = dspec.cascade_max_tokens > 0
                    && dspec.rollback_tokens > 0
                    && dspec.rollback_tokens < job.prompt_tokens.len()
                    && (dspec.cascade_threshold > 0.0
                        || dspec.cascade_max_entropy > 0.0
                        || dspec.cascade_min_label_mass > 0.0);
                inputs.push(Qwen4DecideSlotInput {
                    slot: *slot_idx,
                    prompt: job.prompt_tokens.as_slice(),
                    vision_spans: decide_spans[idx].as_slice(),
                    radix_anchor: dspec.radix_anchor,
                    spec: q_spec,
                    allow_cascade,
                    rollback_tokens: dspec.rollback_tokens,
                });
            }

            match engine.decide_slots_batch(&inputs) {
                Ok(results) => {
                    for ((slot_idx, job, guard, start_time), (res, cached_tokens)) in
                        decide_admitted.into_iter().zip(results.into_iter())
                    {
                        let spec = job.decision.unwrap();
                        let prompt_len = job.prompt_tokens.len();
                        let n_lab = spec.labels.len();
                        let s1_idx = (res.best_label as usize).min(n_lab.saturating_sub(1));
                        let s1_conf = res.norm_probs[s1_idx];
                        let s1_ms = start_time.elapsed().as_secs_f64() * 1000.0;

                        let need_cascade = spec.cascade_max_tokens > 0
                            && spec.rollback_tokens > 0
                            && spec.rollback_tokens < prompt_len
                            && ((spec.cascade_threshold > 0.0 && s1_conf < spec.cascade_threshold)
                                || (spec.cascade_max_entropy > 0.0
                                    && res.label_entropy > spec.cascade_max_entropy)
                                || (spec.cascade_min_label_mass > 0.0
                                    && res.label_mass < spec.cascade_min_label_mass));

                        if !need_cascade {
                            metrics.record_completion(prompt_len, 0, s1_ms, 0.0);
                            let _ = spec.reply_tx.send(Ok(DecisionResultPayload {
                                decision_index: s1_idx,
                                confidence: s1_conf,
                                norm_probs: res.norm_probs[..n_lab].to_vec(),
                                raw_probs: res.raw_probs[..n_lab].to_vec(),
                                label_mass: res.label_mass,
                                vocab_entropy: res.vocab_entropy,
                                label_entropy: res.label_entropy,
                                top_vocab_token: res.top_vocab_token,
                                top_vocab_prob: res.top_vocab_prob,
                                system1_index: s1_idx,
                                system1_confidence: s1_conf,
                                system2_parsed: false,
                                tier: "system1_0decode",
                                system2_reasoning: None,
                                system2_rationale: None,
                                prompt_tokens: prompt_len,
                                cached_tokens,
                                completion_tokens: 0,
                                latency_ms: s1_ms,
                                system1_latency_ms: s1_ms,
                            }));
                            let _ = engine.reset_slot(slot_idx);
                        } else {
                            match engine.restore_cascade_backup(slot_idx) {
                                Ok(()) => {
                                    let eff_max = spec
                                        .cascade_max_tokens
                                        .min(max_ctx.saturating_sub(prompt_len + 2))
                                        .max(1);
                                    slots[slot_idx] = Some(ActiveQwen4SlotState::Cascade {
                                        tx: job.tx,
                                        prompt_tokens_len: prompt_len,
                                        cached_tokens,
                                        max_tokens: eff_max,
                                        next_tok: spec.open_self_msg_token,
                                        emitted: 0,
                                        raw_tokens: Vec::with_capacity(eff_max.min(256)),
                                        spec,
                                        s1_result: res,
                                        s1_latency_ms: s1_ms,
                                        start_time,
                                        _guard: guard,
                                    });
                                }
                                Err(err) => {
                                    metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                                    let _ = spec.reply_tx.send(Err(err.to_string()));
                                    let _ = engine.reset_slot(slot_idx);
                                }
                            }
                        }
                    }
                }
                Err(err) => {
                    let msg = err.to_string();
                    for (slot_idx, job, _, _) in decide_admitted {
                        metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                        if let Some(spec) = job.decision {
                            let _ = spec.reply_tx.send(Err(msg.clone()));
                        }
                        let _ = engine.reset_slot(slot_idx);
                    }
                }
            }
        }

        // ---- Phase B: Admit regular chat/completion jobs into remaining free slots ----
        // Collect all currently free slots + pending non-decide jobs and prefill them in ONE
        // packed ragged forward pass (amortizing 21.17 GiB weights across all admitted jobs!).
        let mut chat_admitted = Vec::new();
        for (slot_idx, slot_opt) in slots.iter().enumerate() {
            if slot_opt.is_some() {
                continue;
            }
            if pending.front().is_some_and(|j| j.decision.is_some()) {
                break;
            }
            let Some(job) = pending.pop_front() else {
                break;
            };
            let guard = ActiveMetricGuard::acquire_from_queue(metrics);
            if job.tx.is_closed() {
                continue;
            }
            if job.prompt_tokens.is_empty() {
                metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                let _ = job
                    .tx
                    .send(StreamEvent::Error("prompt cannot be empty".to_string()));
                continue;
            }
            let t_req = Instant::now();
            let sampler = Sampler::new(job.sampling);
            let first_mask = job.grammar.as_ref().and_then(|g| g.current_mask());

            if let Err(err) = engine.reset_slot(slot_idx) {
                metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                let _ = job.tx.send(StreamEvent::Error(err.to_string()));
                continue;
            }
            let cache_key = if job.qwen4_media.is_empty() {
                None
            } else {
                Some(build_qwen4_prefix_cache_key_raw(
                    &job.prompt_tokens,
                    &job.qwen4_media,
                ))
            };
            let key_slice = cache_key.as_deref().unwrap_or(&job.prompt_tokens);
            let matched = engine
                .match_prefix_cache_keyed(
                    slot_idx,
                    key_slice,
                    job.prompt_tokens.len().saturating_sub(1),
                )
                .unwrap_or(0);
            chat_admitted.push((
                slot_idx, job, guard, t_req, sampler, first_mask, matched, cache_key,
            ));
            if chat_admitted.len() >= 32 {
                break;
            }
        }

        let packed_chat_on = std::env::var("LOOPY_QWEN4_PACKED_PREFILL")
            .map(|v| v.trim() != "0")
            .unwrap_or(true)
            && !std::env::var("LOOPY_QWEN4_BATCH_EXACT").is_ok_and(|v| v.trim() == "1");

        let any_active_decoding = slots
            .iter()
            .any(|s| matches!(s, Some(ActiveQwen4SlotState::Chat { .. } | ActiveQwen4SlotState::Cascade { .. })));

        if !chat_admitted.is_empty() {
            // Skip ViT encoding for any media span already covered by a Multimodal Radix Prefix Cache hit!
            let media_groups_owned: Vec<Vec<Qwen4RawMedia>> = chat_admitted
                .iter()
                .map(|(_, job, _, _, _, _, matched, _)| {
                    job.qwen4_media
                        .iter()
                        .filter(|m| m.token_offset + m.n_merged > *matched)
                        .cloned()
                        .collect()
                })
                .collect();
            let media_groups: Vec<&[Qwen4RawMedia]> =
                media_groups_owned.iter().map(Vec::as_slice).collect();
            let chat_spans = match encode_qwen4_media_batch(vision, audio, &media_groups) {
                Ok(v) => v,
                Err(msg) => {
                    for (slot_idx, job, _, _, _, _, _, _) in chat_admitted {
                        metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                        let _ = job.tx.send(StreamEvent::Error(msg.clone()));
                        let _ = engine.reset_slot(slot_idx);
                        if let Some(ref mut df) = dflash {
                            df.reset_batch_slot(slot_idx);
                        }
                    }
                    continue;
                }
            };

            // Route long prompts (or any prompt when Batch DFlash2 / interleaved chunked prefill is
            // active alongside decoding users!) through `ActiveQwen4SlotState::Prefilling` so
            // Phase B2 advances <= `chunk_prefill_budget` tokens per tick interleaved with Phase C!
            let mut immediate_admitted = Vec::new();
            for ((slot_idx, job, guard, t_req, sampler, first_mask, matched, cache_key), vis_spans) in
                chat_admitted.into_iter().zip(chat_spans.into_iter())
            {
                if job.grammar.is_some() {
                    metrics
                        .structured_requests_total
                        .fetch_add(1, Ordering::Relaxed);
                }
                if let Some(ref mut df) = dflash {
                    df.reset_batch_slot(slot_idx);
                }
                let rem_len = job.prompt_tokens.len().saturating_sub(matched);
                let use_chunked = chunk_prefill_budget > 0
                    && ((any_active_decoding && rem_len > chunk_prefill_budget)
                        || rem_len > chunk_prefill_budget * 2
                        || (batch_dflash_on && slot_idx < QWEN4_BATCH_DFLASH_MAX_SLOTS && matched == 0));
                if use_chunked {
                    slots[slot_idx] = Some(ActiveQwen4SlotState::Prefilling {
                        job,
                        guard,
                        t_req,
                        sampler,
                        vis_spans,
                        cache_key,
                        cached_tokens: matched,
                        cursor: matched,
                    });
                } else {
                    immediate_admitted.push((
                        (slot_idx, job, guard, t_req, sampler, first_mask, matched, cache_key),
                        vis_spans,
                    ));
                }
            }

            if !immediate_admitted.is_empty() {
                let (mut chat_admitted, chat_spans): (Vec<_>, Vec<_>) =
                    immediate_admitted.into_iter().unzip();
                if chat_admitted.len() >= 2 && packed_chat_on {
                    let mut params: Vec<Q4aSampleParam> = Vec::with_capacity(chat_admitted.len());
                    for (_, job, _, _, sampler, _, _, _) in &mut chat_admitted {
                        let sp = build_q4a_sample_param(
                            &job.sampling,
                            if job.sampling.is_greedy() {
                                0.0
                            } else {
                                sampler.next_uniform_f32()
                            },
                        );
                        params.push(sp);
                    }
                    let packed_res = {
                        let mut reqs: Vec<(usize, &[u32], &[Qwen4ImageSpan], usize)> =
                            Vec::with_capacity(chat_admitted.len());
                        let mut masks: Vec<Option<&[u32]>> =
                            Vec::with_capacity(chat_admitted.len());
                        for ((slot_idx, job, _, _, _, first_mask, matched, _), spans) in
                            chat_admitted.iter().zip(chat_spans.iter())
                        {
                            reqs.push((
                                *slot_idx,
                                &job.prompt_tokens[*matched..],
                                spans.as_slice(),
                                *matched,
                            ));
                            masks.push(first_mask.as_deref().map(Vec::as_slice));
                        }
                        engine.prefill_slots_packed_vision_sampled(&reqs, &params, &masks, 1024)
                    };
                    match packed_res {
                        Ok(first_toks) => {
                            for (
                                (slot_idx, mut job, guard, t_req, sampler, _, matched, cache_key),
                                first_tok,
                            ) in chat_admitted.into_iter().zip(first_toks.into_iter())
                            {
                                let plen = job.prompt_tokens.len();
                                let vis_end = job
                                    .qwen4_media
                                    .iter()
                                    .map(|m| m.token_offset + m.n_merged)
                                    .max()
                                    .unwrap_or(0);
                                if plen >= 16
                                    && (vis_end == 0 || plen % 4 == 0 || plen >= vis_end + 4)
                                {
                                    let kslice =
                                        cache_key.as_deref().unwrap_or(&job.prompt_tokens);
                                    let _ = engine.save_prefix_cache_keyed(
                                        slot_idx,
                                        kslice,
                                        &job.prompt_tokens,
                                    );
                                }
                                let ttft_ms = t_req.elapsed().as_secs_f64() * 1000.0;
                                let is_first_eog =
                                    eog_ids.contains(&first_tok) && !job.policy.suppress_stop(0);
                                if job.max_tokens == 0 || is_first_eog {
                                    let reason = if is_first_eog {
                                        StopReason::Eos
                                    } else {
                                        StopReason::Length
                                    };
                                    metrics.record_completion(
                                        job.prompt_tokens.len(),
                                        0,
                                        ttft_ms,
                                        0.0,
                                    );
                                    let _ = job.tx.send(StreamEvent::Done {
                                        finish_reason: reason,
                                        prompt_tokens: job.prompt_tokens.len(),
                                        cached_tokens: matched,
                                        completion_tokens: 0,
                                        ttft_ms,
                                        decode_tok_s: 0.0,
                                        stop_sequence: None,
                                    });
                                    let _ = engine.reset_slot(slot_idx);
                                    continue;
                                }

                                if let Some(ref mut g) = job.grammar {
                                    g.advance_token(first_tok);
                                }

                                let mut decoder = make_decoder(tokenizer, job.preserve_special_tags);
                                let mut stop_buf = StopBuffer::new(job.stop_sequences);
                                let piece = if eog_ids.contains(&first_tok) {
                                    String::new()
                                } else {
                                    decoder.push(first_tok)
                                };
                                let mut stopped: Option<String> = None;
                                if !piece.is_empty() {
                                    let (emit, hit) = stop_buf.push(&piece);
                                    if !emit.is_empty() {
                                        let _ = job.tx.send(StreamEvent::Delta(emit));
                                    }
                                    if !job.policy.suppress_stop(0) {
                                        stopped = hit;
                                    }
                                }

                                if job.max_tokens <= 1 || stopped.is_some() {
                                    let stopped = finish_stream_text(
                                        &job.tx,
                                        &mut decoder,
                                        &mut stop_buf,
                                        stopped,
                                    );
                                    let reason = if stopped.is_some() {
                                        StopReason::Stop
                                    } else {
                                        StopReason::Length
                                    };
                                    metrics.record_completion(
                                        job.prompt_tokens.len(),
                                        1,
                                        ttft_ms,
                                        0.0,
                                    );
                                    let _ = job.tx.send(StreamEvent::Done {
                                        finish_reason: reason,
                                        prompt_tokens: job.prompt_tokens.len(),
                                        cached_tokens: matched,
                                        completion_tokens: 1,
                                        ttft_ms,
                                        decode_tok_s: 0.0,
                                        stop_sequence: stopped,
                                    });
                                    let _ = engine.reset_slot(slot_idx);
                                    continue;
                                }

                                let mut init_closed =
                                    job.policy.think_close_token_id == Some(first_tok);
                                let mut pending_forced = VecDeque::new();
                                if !init_closed
                                    && !job.policy.think_force_close_tokens.is_empty()
                                    && job.policy.thinking_budget.is_some_and(|b| 1 >= b)
                                {
                                    init_closed = true;
                                    pending_forced
                                        .extend(job.policy.think_force_close_tokens.iter().copied());
                                }

                                slots[slot_idx] = Some(ActiveQwen4SlotState::Chat {
                                    tx: job.tx,
                                    prompt_tokens: job.prompt_tokens.len(),
                                    cached_tokens: matched,
                                    max_tokens: job.max_tokens,
                                    policy: job.policy,
                                    closed_thinking: init_closed,
                                    pending_forced,
                                    sampling: job.sampling,
                                    sampler,
                                    grammar: job.grammar,
                                    generated_tokens: vec![first_tok],
                                    next_tok: first_tok,
                                    emitted: 1,
                                    decoder,
                                    stop_buf,
                                    ttft_ms,
                                    decode_start: Instant::now(),
                                    _guard: guard,
                                });
                            }
                        }
                        Err(err) => {
                            let msg = err.to_string();
                            for (slot_idx, job, _, _, _, _, _, _) in chat_admitted {
                                metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                                let _ = job.tx.send(StreamEvent::Error(msg.clone()));
                                let _ = engine.reset_slot(slot_idx);
                            }
                        }
                    }
                } else {
                    for (
                        (
                            slot_idx,
                            mut job,
                            guard,
                            t_req,
                            mut sampler,
                            first_mask,
                            matched,
                            cache_key,
                        ),
                        vis_spans,
                    ) in chat_admitted.into_iter().zip(chat_spans.into_iter())
                    {
                        let suffix = &job.prompt_tokens[matched..];
                        let prefill_res = if !job.sampling.is_greedy() || first_mask.is_some() {
                            let sp = build_q4a_sample_param(
                                &job.sampling,
                                if job.sampling.is_greedy() {
                                    0.0
                                } else {
                                    sampler.next_uniform_f32()
                                },
                            );
                            if vis_spans.is_empty() {
                                engine.prefill_slot_sampled_at(
                                    slot_idx,
                                    suffix,
                                    matched,
                                    1024,
                                    sp,
                                    first_mask.as_deref().map(Vec::as_slice),
                                    &[],
                                )
                            } else {
                                engine.prefill_slot_vision_sampled_at(
                                    slot_idx,
                                    suffix,
                                    &vis_spans,
                                    matched,
                                    1024,
                                    sp,
                                    first_mask.as_deref().map(Vec::as_slice),
                                    &[],
                                )
                            }
                        } else if vis_spans.is_empty() {
                            engine.prefill_slot_at(
                                slot_idx,
                                suffix,
                                matched,
                                1024,
                                SamplingMode::Greedy,
                            )
                        } else {
                            engine.prefill_slot_vision_at(
                                slot_idx,
                                suffix,
                                &vis_spans,
                                matched,
                                1024,
                                SamplingMode::Greedy,
                            )
                        };

                        match prefill_res {
                            Ok(out) => {
                                let plen = job.prompt_tokens.len();
                                let vis_end = job
                                    .qwen4_media
                                    .iter()
                                    .map(|m| m.token_offset + m.n_merged)
                                    .max()
                                    .unwrap_or(0);
                                if plen >= 16
                                    && (vis_end == 0 || plen % 4 == 0 || plen >= vis_end + 4)
                                {
                                    let kslice =
                                        cache_key.as_deref().unwrap_or(&job.prompt_tokens);
                                    let _ = engine.save_prefix_cache_keyed(
                                        slot_idx,
                                        kslice,
                                        &job.prompt_tokens,
                                    );
                                }
                                let ttft_ms = t_req.elapsed().as_secs_f64() * 1000.0;
                                let first_tok = out.next_token_id;
                                let is_first_eog =
                                    eog_ids.contains(&first_tok) && !job.policy.suppress_stop(0);

                                if job.max_tokens == 0 || is_first_eog {
                                    let reason = if is_first_eog {
                                        StopReason::Eos
                                    } else {
                                        StopReason::Length
                                    };
                                    metrics.record_completion(
                                        job.prompt_tokens.len(),
                                        0,
                                        ttft_ms,
                                        0.0,
                                    );
                                    let _ = job.tx.send(StreamEvent::Done {
                                        finish_reason: reason,
                                        prompt_tokens: job.prompt_tokens.len(),
                                        cached_tokens: matched,
                                        completion_tokens: 0,
                                        ttft_ms,
                                        decode_tok_s: 0.0,
                                        stop_sequence: None,
                                    });
                                    let _ = engine.reset_slot(slot_idx);
                                    continue;
                                }

                                if let Some(ref mut g) = job.grammar {
                                    g.advance_token(first_tok);
                                }

                                let mut decoder = make_decoder(tokenizer, job.preserve_special_tags);
                                let mut stop_buf = StopBuffer::new(job.stop_sequences);
                                let piece = if eog_ids.contains(&first_tok) {
                                    String::new()
                                } else {
                                    decoder.push(first_tok)
                                };
                                let mut stopped: Option<String> = None;
                                if !piece.is_empty() {
                                    let (emit, hit) = stop_buf.push(&piece);
                                    if !emit.is_empty() {
                                        let _ = job.tx.send(StreamEvent::Delta(emit));
                                    }
                                    if !job.policy.suppress_stop(0) {
                                        stopped = hit;
                                    }
                                }

                                if job.max_tokens <= 1 || stopped.is_some() {
                                    let stopped = finish_stream_text(
                                        &job.tx,
                                        &mut decoder,
                                        &mut stop_buf,
                                        stopped,
                                    );
                                    let reason = if stopped.is_some() {
                                        StopReason::Stop
                                    } else {
                                        StopReason::Length
                                    };
                                    metrics.record_completion(
                                        job.prompt_tokens.len(),
                                        1,
                                        ttft_ms,
                                        0.0,
                                    );
                                    let _ = job.tx.send(StreamEvent::Done {
                                        finish_reason: reason,
                                        prompt_tokens: job.prompt_tokens.len(),
                                        cached_tokens: matched,
                                        completion_tokens: 1,
                                        ttft_ms,
                                        decode_tok_s: 0.0,
                                        stop_sequence: stopped,
                                    });
                                    let _ = engine.reset_slot(slot_idx);
                                    continue;
                                }

                                let mut init_closed =
                                    job.policy.think_close_token_id == Some(first_tok);
                                let mut pending_forced = VecDeque::new();
                                if !init_closed
                                    && !job.policy.think_force_close_tokens.is_empty()
                                    && job.policy.thinking_budget.is_some_and(|b| 1 >= b)
                                {
                                    init_closed = true;
                                    pending_forced
                                        .extend(job.policy.think_force_close_tokens.iter().copied());
                                }

                                slots[slot_idx] = Some(ActiveQwen4SlotState::Chat {
                                    tx: job.tx,
                                    prompt_tokens: job.prompt_tokens.len(),
                                    cached_tokens: matched,
                                    max_tokens: job.max_tokens,
                                    policy: job.policy,
                                    closed_thinking: init_closed,
                                    pending_forced,
                                    sampling: job.sampling,
                                    sampler,
                                    grammar: job.grammar,
                                    generated_tokens: vec![first_tok],
                                    next_tok: first_tok,
                                    emitted: 1,
                                    decoder,
                                    stop_buf,
                                    ttft_ms,
                                    decode_start: Instant::now(),
                                    _guard: guard,
                                });
                            }
                            Err(err) => {
                                metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                                let _ = job.tx.send(StreamEvent::Error(err.to_string()));
                                let _ = engine.reset_slot(slot_idx);
                            }
                        }
                    }
                }
            }
        }

        // ---- Phase B2: Interleaved Chunked Prefill Step (`<= chunk_prefill_budget` tokens/tick) ----
        let prefill_indices: Vec<usize> = slots
            .iter()
            .enumerate()
            .filter_map(|(i, s)| matches!(s, Some(ActiveQwen4SlotState::Prefilling { .. })).then_some(i))
            .collect();
        metrics
            .active_prefilling_slots
            .store(prefill_indices.len(), Ordering::Relaxed);
        if !prefill_indices.is_empty() {
            let eff_budget = chunk_prefill_budget.max(64);
            let mut budget_rem = eff_budget;
            let mut chunk_items: Vec<(usize, usize, usize, bool, Q4aSampleParam, Option<Arc<Vec<u32>>>)> =
                Vec::new();
            for &slot_idx in &prefill_indices {
                if budget_rem == 0 {
                    break;
                }
                if let Some(ActiveQwen4SlotState::Prefilling {
                    job,
                    sampler,
                    cursor,
                    ..
                }) = slots[slot_idx].as_mut()
                {
                    if job.tx.is_closed() {
                        slots[slot_idx] = None;
                        let _ = engine.reset_slot(slot_idx);
                        if let Some(ref mut df) = dflash {
                            df.reset_batch_slot(slot_idx);
                        }
                        continue;
                    }
                    let rem = job.prompt_tokens.len().saturating_sub(*cursor);
                    if rem == 0 {
                        continue;
                    }
                    let take = rem.min(budget_rem);
                    let is_final = *cursor + take == job.prompt_tokens.len();
                    let sp = if is_final {
                        build_q4a_sample_param(
                            &job.sampling,
                            if job.sampling.is_greedy() {
                                0.0
                            } else {
                                sampler.next_uniform_f32()
                            },
                        )
                    } else {
                        Q4aSampleParam::default()
                    };
                    let m_arc = if is_final {
                        job.grammar.as_ref().and_then(|g| g.current_mask())
                    } else {
                        None
                    };
                    chunk_items.push((slot_idx, *cursor, take, is_final, sp, m_arc));
                    budget_rem = budget_rem.saturating_sub(take);
                }
            }

            if !chunk_items.is_empty() {
                let chunk_res = {
                    let mut reqs: Vec<(usize, &[u32], &[Qwen4ImageSpan], usize, bool)> =
                        Vec::with_capacity(chunk_items.len());
                    let mut params: Vec<Q4aSampleParam> = Vec::with_capacity(chunk_items.len());
                    let mut masks: Vec<Option<&[u32]>> = Vec::with_capacity(chunk_items.len());
                    for (slot_idx, start_pos, take, is_final, sp, m_arc) in &chunk_items {
                        if let Some(ActiveQwen4SlotState::Prefilling { job, vis_spans, .. }) =
                            slots[*slot_idx].as_ref()
                        {
                            reqs.push((
                                *slot_idx,
                                &job.prompt_tokens[*start_pos..*start_pos + *take],
                                vis_spans.as_slice(),
                                *start_pos,
                                *is_final,
                            ));
                            params.push(*sp);
                            masks.push(m_arc.as_deref().map(Vec::as_slice));
                        }
                    }
                    engine.prefill_slots_chunk_step(&reqs, &params, &masks)
                };
                metrics.prefill_chunks_total.fetch_add(1, Ordering::Relaxed);
                match chunk_res {
                    Ok(chunk_outs) => {
                        // Prime Batch DFlash2 per-slot KV ring directly from this chunk's captured taps!
                        if batch_dflash_on {
                            if let (Some(ref mut df), Ok(taps)) =
                                (dflash.as_mut(), engine.dflash_tap_ptrs())
                            {
                                for ((slot_idx, start_pos, _, _, _, _), &(_, _, tap_off, take)) in
                                    chunk_items.iter().zip(chunk_outs.iter())
                                {
                                    if *slot_idx < QWEN4_BATCH_DFLASH_MAX_SLOTS {
                                        if let Some(ActiveQwen4SlotState::Prefilling { job, .. }) =
                                            slots[*slot_idx].as_ref()
                                        {
                                            df.note_tokens(
                                                &job.prompt_tokens[*start_pos..*start_pos + take],
                                            );
                                        }
                                        let _ = df.inject_batch_slot(
                                            engine.stream(),
                                            *slot_idx,
                                            &taps,
                                            tap_off,
                                            *start_pos,
                                            take,
                                        );
                                    }
                                }
                            }
                        }

                        for ((slot_idx, start_pos, take, is_final, _, _), (_, first_tok_opt, _, _)) in
                            chunk_items.into_iter().zip(chunk_outs.into_iter())
                        {
                            if !is_final {
                                if let Some(ActiveQwen4SlotState::Prefilling { cursor, .. }) =
                                    slots[slot_idx].as_mut()
                                {
                                    *cursor = start_pos + take;
                                }
                                continue;
                            }
                            let Some(ActiveQwen4SlotState::Prefilling {
                                mut job,
                                guard,
                                t_req,
                                sampler,
                                cache_key,
                                cached_tokens,
                                ..
                            }) = slots[slot_idx].take()
                            else {
                                continue;
                            };
                            let first_tok = first_tok_opt.unwrap_or(0);
                            let plen = job.prompt_tokens.len();
                            let vis_end = job
                                .qwen4_media
                                .iter()
                                .map(|m| m.token_offset + m.n_merged)
                                .max()
                                .unwrap_or(0);
                            if plen >= 16 && (vis_end == 0 || plen % 4 == 0 || plen >= vis_end + 4) {
                                let kslice = cache_key.as_deref().unwrap_or(&job.prompt_tokens);
                                let _ = engine.save_prefix_cache_keyed(
                                    slot_idx,
                                    kslice,
                                    &job.prompt_tokens,
                                );
                            }
                            let ttft_ms = t_req.elapsed().as_secs_f64() * 1000.0;
                            let is_first_eog =
                                eog_ids.contains(&first_tok) && !job.policy.suppress_stop(0);
                            if job.max_tokens == 0 || is_first_eog {
                                let reason = if is_first_eog {
                                    StopReason::Eos
                                } else {
                                    StopReason::Length
                                };
                                metrics.record_completion(job.prompt_tokens.len(), 0, ttft_ms, 0.0);
                                let _ = job.tx.send(StreamEvent::Done {
                                    finish_reason: reason,
                                    prompt_tokens: job.prompt_tokens.len(),
                                    cached_tokens,
                                    completion_tokens: 0,
                                    ttft_ms,
                                    decode_tok_s: 0.0,
                                    stop_sequence: None,
                                });
                                let _ = engine.reset_slot(slot_idx);
                                if let Some(ref mut df) = dflash {
                                    df.reset_batch_slot(slot_idx);
                                }
                                continue;
                            }
                            if let Some(ref mut g) = job.grammar {
                                g.advance_token(first_tok);
                            }
                            if let Some(ref mut df) = dflash {
                                df.note_tokens(&[first_tok]);
                            }
                            let mut decoder = make_decoder(tokenizer, job.preserve_special_tags);
                            let mut stop_buf = StopBuffer::new(job.stop_sequences);
                            let piece = if eog_ids.contains(&first_tok) {
                                String::new()
                            } else {
                                decoder.push(first_tok)
                            };
                            let mut stopped: Option<String> = None;
                            if !piece.is_empty() {
                                let (emit, hit) = stop_buf.push(&piece);
                                if !emit.is_empty() {
                                    let _ = job.tx.send(StreamEvent::Delta(emit));
                                }
                                if !job.policy.suppress_stop(0) {
                                    stopped = hit;
                                }
                            }
                            if job.max_tokens <= 1 || stopped.is_some() {
                                let stopped = finish_stream_text(
                                    &job.tx,
                                    &mut decoder,
                                    &mut stop_buf,
                                    stopped,
                                );
                                let reason = if stopped.is_some() {
                                    StopReason::Stop
                                } else {
                                    StopReason::Length
                                };
                                metrics.record_completion(job.prompt_tokens.len(), 1, ttft_ms, 0.0);
                                let _ = job.tx.send(StreamEvent::Done {
                                    finish_reason: reason,
                                    prompt_tokens: job.prompt_tokens.len(),
                                    cached_tokens,
                                    completion_tokens: 1,
                                    ttft_ms,
                                    decode_tok_s: 0.0,
                                    stop_sequence: stopped,
                                });
                                let _ = engine.reset_slot(slot_idx);
                                if let Some(ref mut df) = dflash {
                                    df.reset_batch_slot(slot_idx);
                                }
                                continue;
                            }
                            let mut init_closed =
                                job.policy.think_close_token_id == Some(first_tok);
                            let mut pending_forced = VecDeque::new();
                            if !init_closed
                                && !job.policy.think_force_close_tokens.is_empty()
                                && job.policy.thinking_budget.is_some_and(|b| 1 >= b)
                            {
                                init_closed = true;
                                pending_forced
                                    .extend(job.policy.think_force_close_tokens.iter().copied());
                            }
                            slots[slot_idx] = Some(ActiveQwen4SlotState::Chat {
                                tx: job.tx,
                                prompt_tokens: job.prompt_tokens.len(),
                                cached_tokens,
                                max_tokens: job.max_tokens,
                                policy: job.policy,
                                closed_thinking: init_closed,
                                pending_forced,
                                sampling: job.sampling,
                                sampler,
                                grammar: job.grammar,
                                generated_tokens: vec![first_tok],
                                next_tok: first_tok,
                                emitted: 1,
                                decoder,
                                stop_buf,
                                ttft_ms,
                                decode_start: Instant::now(),
                                _guard: guard,
                            });
                        }
                    }
                    Err(err) => {
                        let msg = err.to_string();
                        for (slot_idx, _, _, _, _, _) in chunk_items {
                            if let Some(ActiveQwen4SlotState::Prefilling { job, .. }) =
                                slots[slot_idx].take()
                            {
                                metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                                let _ = job.tx.send(StreamEvent::Error(msg.clone()));
                            }
                            let _ = engine.reset_slot(slot_idx);
                            if let Some(ref mut df) = dflash {
                                df.reset_batch_slot(slot_idx);
                            }
                        }
                    }
                }
            }
        }

        // ---- Phase C: Speculative (Batch DFlash2 / Adaptive Batch MTP) or CUDA-Graphed Batch Decode ----
        let mut active_pairs: Vec<(usize, u32)> = Vec::with_capacity(max_batch);
        let mut sample_params: Vec<Q4aSampleParam> = Vec::with_capacity(max_batch);
        let mut mask_arcs: Vec<Option<Arc<Vec<u32>>>> = Vec::with_capacity(max_batch);
        let mut all_greedy = true;
        let mut all_greedy_unmasked = true;
        let mut all_chat_dflash_ready = batch_dflash_on;
        let mut any_pending_forced = false;

        for (slot_idx, slot_opt) in slots.iter_mut().enumerate() {
            match slot_opt {
                Some(ActiveQwen4SlotState::Prefilling { .. }) => {}
                Some(ActiveQwen4SlotState::Chat {
                    tx,
                    next_tok,
                    policy,
                    closed_thinking,
                    pending_forced,
                    emitted,
                    sampling,
                    sampler,
                    grammar,
                    ..
                }) => {
                    if tx.is_closed() {
                        *slot_opt = None;
                        let _ = engine.reset_slot(slot_idx);
                        if let Some(ref mut df) = dflash {
                            df.reset_batch_slot(slot_idx);
                        }
                        continue;
                    }
                    if !pending_forced.is_empty()
                        || (!*closed_thinking
                            && !policy.think_force_close_tokens.is_empty()
                            && policy
                                .thinking_budget
                                .is_some_and(|b| emitted.saturating_add(7) >= b))
                    {
                        any_pending_forced = true;
                        all_chat_dflash_ready = false;
                    }
                    let mask_arc = grammar.as_ref().and_then(|g| g.current_mask());
                    if !sampling.is_greedy() {
                        all_greedy = false;
                        all_greedy_unmasked = false;
                        all_chat_dflash_ready = false;
                    } else if mask_arc.is_some() {
                        all_greedy_unmasked = false;
                    }
                    if slot_idx >= QWEN4_BATCH_DFLASH_MAX_SLOTS
                        || dflash
                            .as_ref()
                            .is_none_or(|df| df.batch_slot_ctx_len(slot_idx) == 0)
                    {
                        all_chat_dflash_ready = false;
                    }
                    let rng_u = if sampling.is_greedy() {
                        0.0
                    } else {
                        sampler.next_uniform_f32()
                    };
                    active_pairs.push((slot_idx, *next_tok));
                    sample_params.push(build_q4a_sample_param(sampling, rng_u));
                    mask_arcs.push(mask_arc);
                }
                Some(ActiveQwen4SlotState::Cascade { next_tok, .. }) => {
                    all_chat_dflash_ready = false;
                    active_pairs.push((slot_idx, *next_tok));
                    sample_params.push(Q4aSampleParam::default());
                    mask_arcs.push(None);
                }
                None => {}
            }
        }

        let any_prefilling = slots
            .iter()
            .any(|s| matches!(s, Some(ActiveQwen4SlotState::Prefilling { .. })));
        if active_pairs.is_empty() {
            sync_qwen4_telemetry(engine, metrics);
            if pending.is_empty() && !any_prefilling {
                break;
            }
            continue;
        }

        let n_act = active_pairs.len();
        let can_batch_dflash = all_chat_dflash_ready
            && all_greedy
            && (2..=QWEN4_BATCH_DFLASH_MAX_SLOTS).contains(&n_act);

        let step_tokens: Result<Vec<(usize, Vec<u32>)>, String> = if can_batch_dflash {
            // Confidence-gated ragged Batch DFlash2 across C = 2..=16:
            // Pipelined single-sync multi-slot drafting + global verify-token budget (`T_verify`)
            // allocated via `select_nth_unstable_by` on monotonic survival probabilities (no `min_k`
            // straggler truncation, and Tensor-Core MMQ + x16 handles n_ver = 4..64 cleanly!).
            let t_verify_cap = std::env::var("LOOPY_QWEN4_BATCH_DFLASH_MAX_TOK")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .unwrap_or_else(|| (n_act * 5).clamp(16, 64))
                .max(n_act + 1);
            let max_k = (QWEN4_BATCH_SPEC_MAX_CHECKPOINTS / n_act.max(1)).clamp(1, 7);
            let min_surv = std::env::var("LOOPY_QWEN4_BATCH_DFLASH_MIN_SURV")
                .ok()
                .and_then(|s| s.trim().parse::<f32>().ok())
                .unwrap_or(0.18);
            let conf_pow = std::env::var("LOOPY_QWEN4_DFLASH_CONF_POW")
                .ok()
                .and_then(|s| s.trim().parse::<f32>().ok())
                .unwrap_or(1.50);

            let mut raw_per_slot: Vec<(Vec<u32>, Vec<f32>)> = vec![(Vec::new(), Vec::new()); n_act];
            let mut need_dflash_indices: Vec<usize> = Vec::with_capacity(n_act);
            let mut need_dflash_anchors: Vec<(usize, u32)> = Vec::with_capacity(n_act);
            for (idx, &(sl, tok0)) in active_pairs.iter().enumerate() {
                let mut used_forced = false;
                if let Some(Some(ActiveQwen4SlotState::Chat {
                    grammar: Some(ref g),
                    ..
                })) = slots.get(sl)
                {
                    let forced = g.forced_draft_tokens(max_k);
                    if !forced.is_empty() {
                        let ones = vec![1.0f32; forced.len()];
                        raw_per_slot[idx] = (forced, ones);
                        used_forced = true;
                    }
                }
                if !used_forced {
                    need_dflash_indices.push(idx);
                    need_dflash_anchors.push((sl, tok0));
                }
            }

            let mut draft_ok = true;
            if !need_dflash_anchors.is_empty() {
                if let Some(ref mut df) = dflash {
                    match df.draft_batch_slots_pipelined(
                        engine.stream(),
                        &need_dflash_anchors,
                        max_k,
                    ) {
                        Ok(batch_out) => {
                            for (pos_i, pair) in need_dflash_indices.into_iter().zip(batch_out) {
                                raw_per_slot[pos_i] = pair;
                            }
                        }
                        Err(_) => {
                            draft_ok = false;
                        }
                    }
                } else {
                    draft_ok = false;
                }
            }

            let mut slot_drafts: Vec<(usize, u32, Vec<u32>)> = Vec::with_capacity(n_act);
            let mut slot_confs_vec: Vec<Vec<f32>> = Vec::with_capacity(n_act);
            let mut slot_caps: Vec<usize> = Vec::with_capacity(n_act);
            let mut slot_mask_chains: Vec<Vec<Option<Arc<Vec<u32>>>>> = Vec::with_capacity(n_act);
            let mut any_mask_chain = false;

            if draft_ok {
                for ((&(sl, tok0), (mut toks, mut confs)), _) in
                    active_pairs.iter().zip(raw_per_slot).zip(0..n_act)
                {
                    if let Some(Some(ActiveQwen4SlotState::Chat {
                        grammar: Some(ref g),
                        ..
                    })) = slots.get(sl)
                    {
                        let (vlen, mchain) = g.prepare_speculative_chain(&toks);
                        toks.truncate(vlen);
                        confs.truncate(vlen);
                        if mchain.iter().any(Option::is_some) {
                            any_mask_chain = true;
                        }
                        slot_mask_chains.push(mchain);
                    } else {
                        slot_mask_chains.push(Vec::new());
                    }
                    let cap_i = toks.len().min(max_k);
                    toks.truncate(cap_i);
                    confs.truncate(cap_i);
                    slot_caps.push(cap_i);
                    slot_confs_vec.push(confs);
                    slot_drafts.push((sl, tok0, toks));
                }
            }

            let conf_slices: Vec<&[f32]> = slot_confs_vec.iter().map(Vec::as_slice).collect();
            let ragged_keeps = loopy_engine::select_ragged_batch_drafts_by_survival(
                &conf_slices,
                &slot_caps,
                t_verify_cap,
                min_surv,
                conf_pow,
            );
            let mut total_kept_drafts = 0usize;
            for (i, s) in slot_drafts.iter_mut().enumerate() {
                let ki = ragged_keeps.get(i).copied().unwrap_or(0).min(s.2.len());
                s.2.truncate(ki);
                total_kept_drafts += ki;
            }

            if draft_ok && total_kept_drafts >= 1 {
                let mask_refs_owned: Vec<Vec<Option<&[u32]>>> = if any_mask_chain {
                    slot_mask_chains
                        .iter()
                        .enumerate()
                        .map(|(i, v)| {
                            let ki = slot_drafts[i].2.len();
                            (0..=ki)
                                .map(|j| v.get(j).and_then(|o| o.as_deref().map(Vec::as_slice)))
                                .collect()
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                let mask_arg = any_mask_chain.then_some(mask_refs_owned.as_slice());
                match engine.step_batch_spec_verify(&slot_drafts, mask_arg) {
                    Ok(out) => {
                        metrics
                            .spec_bdflash2_drafted
                            .fetch_add(out.total_drafted as u64, Ordering::Relaxed);
                        metrics
                            .spec_bdflash2_accepted
                            .fetch_add(out.total_accepted as u64, Ordering::Relaxed);
                        if let (Some(ref mut df), Ok(taps)) =
                            (dflash.as_mut(), engine.dflash_tap_ptrs())
                        {
                            for (((sl, toks), &(_, vstart)), &(_, tap_off)) in out
                                .slot_tokens
                                .iter()
                                .zip(out.slot_verify_starts.iter())
                                .zip(out.slot_tap_offsets.iter())
                            {
                                df.note_tokens(toks);
                                let _ = df.inject_batch_slot(
                                    engine.stream(),
                                    *sl,
                                    &taps,
                                    tap_off,
                                    vstart,
                                    toks.len(),
                                );
                            }
                        }
                        Ok(out.slot_tokens)
                    }
                    Err(e) => Err(e.to_string()),
                }
            } else if all_greedy_unmasked {
                engine
                    .step_batch(&active_pairs)
                    .map(|o| {
                        engine.record_plain_batch_step(n_act, o.wall_ms);
                        o.slot_tokens.into_iter().map(|(s, t)| (s, vec![t])).collect()
                    })
                    .map_err(|e| e.to_string())
            } else {
                let mask_refs: Vec<Option<&[u32]>> = mask_arcs
                    .iter()
                    .map(|m| m.as_deref().map(Vec::as_slice))
                    .collect();
                let hists: Vec<&[u32]> = active_pairs
                    .iter()
                    .map(|&(sl, _)| match slots[sl].as_ref() {
                        Some(ActiveQwen4SlotState::Chat { generated_tokens, .. }) => {
                            generated_tokens.as_slice()
                        }
                        _ => &[][..],
                    })
                    .collect();
                engine
                    .step_batch_sampled(&active_pairs, &sample_params, &mask_refs, &hists)
                    .map(|o| o.slot_tokens.into_iter().map(|(s, t)| (s, vec![t])).collect())
                    .map_err(|e| e.to_string())
            }
        } else if all_greedy_unmasked
            && !any_pending_forced
            && (2..=6).contains(&n_act)
            && engine.should_use_adaptive_batch_mtp(&active_pairs)
        {
            let k_draft = std::env::var("LOOPY_QWEN4_BATCH_MTP_K")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .unwrap_or_else(|| if n_act <= 2 { 2 } else { 1 });
            match engine.step_batch_mtp(&active_pairs, k_draft) {
                Ok(o) => {
                    let emitted_tot: usize = o.slot_tokens.iter().map(|(_, v)| v.len()).sum();
                    engine.record_mtp_batch_step(
                        n_act,
                        emitted_tot,
                        o.total_drafted,
                        o.total_accepted,
                        o.wall_ms,
                    );
                    Ok(o.slot_tokens)
                }
                Err(e) => Err(e.to_string()),
            }
        } else if all_greedy_unmasked {
            match engine.step_batch(&active_pairs) {
                Ok(o) => {
                    engine.record_plain_batch_step(n_act, o.wall_ms);
                    Ok(o.slot_tokens.into_iter().map(|(s, t)| (s, vec![t])).collect())
                }
                Err(e) => Err(e.to_string()),
            }
        } else {
            let mask_refs: Vec<Option<&[u32]>> = mask_arcs
                .iter()
                .map(|m| m.as_deref().map(Vec::as_slice))
                .collect();
            let hists: Vec<&[u32]> = active_pairs
                .iter()
                .map(|&(sl, _)| match slots[sl].as_ref() {
                    Some(ActiveQwen4SlotState::Chat { generated_tokens, .. }) => {
                        generated_tokens.as_slice()
                    }
                    _ => &[][..],
                })
                .collect();
            engine
                .step_batch_sampled(&active_pairs, &sample_params, &mask_refs, &hists)
                .map(|o| o.slot_tokens.into_iter().map(|(s, t)| (s, vec![t])).collect())
                .map_err(|e| e.to_string())
        };
        sync_qwen4_telemetry(engine, metrics);

        match step_tokens {
            Ok(pairs) => {
                for (slot_idx, toks) in pairs {
                    for tok in toks {
                        match slots[slot_idx].take() {
                            Some(ActiveQwen4SlotState::Cascade {
                                tx,
                                prompt_tokens_len,
                                cached_tokens,
                                max_tokens,
                                next_tok: _,
                                mut emitted,
                                mut raw_tokens,
                                spec,
                                s1_result,
                                s1_latency_ms,
                                start_time,
                                _guard,
                            }) => {
                                let done = if eog_ids.contains(&tok) {
                                    true
                                } else {
                                    emitted += 1;
                                    raw_tokens.push(tok);
                                    emitted >= max_tokens || tx.is_closed()
                                };
                                if done {
                                    let total_ms = start_time.elapsed().as_secs_f64() * 1000.0;
                                    let decode_secs = ((total_ms - s1_latency_ms) / 1000.0).max(0.0);
                                    let decode_tok_s = if decode_secs > 0.0 && emitted > 1 {
                                        ((emitted - 1) as f64) / decode_secs
                                    } else {
                                        0.0
                                    };
                                    metrics.record_completion(
                                        prompt_tokens_len,
                                        emitted,
                                        s1_latency_ms,
                                        decode_tok_s,
                                    );
                                    let n_lab = spec.labels.len();
                                    let s1_idx =
                                        (s1_result.best_label as usize).min(n_lab.saturating_sub(1));
                                    let s1_conf = s1_result.norm_probs[s1_idx];
                                    let (final_idx, parsed_ok, reasoning, rationale) =
                                        parse_qwen4_system2_cascade_output(
                                            tokenizer,
                                            &raw_tokens,
                                            &spec.labels,
                                            s1_idx,
                                        );
                                    let _ = spec.reply_tx.send(Ok(DecisionResultPayload {
                                        decision_index: final_idx,
                                        confidence: s1_result.norm_probs[final_idx],
                                        norm_probs: s1_result.norm_probs[..n_lab].to_vec(),
                                        raw_probs: s1_result.raw_probs[..n_lab].to_vec(),
                                        label_mass: s1_result.label_mass,
                                        vocab_entropy: s1_result.vocab_entropy,
                                        label_entropy: s1_result.label_entropy,
                                        top_vocab_token: s1_result.top_vocab_token,
                                        top_vocab_prob: s1_result.top_vocab_prob,
                                        system1_index: s1_idx,
                                        system1_confidence: s1_conf,
                                        system2_parsed: parsed_ok,
                                        tier: "system2_cascade",
                                        system2_reasoning: reasoning,
                                        system2_rationale: rationale,
                                        prompt_tokens: prompt_tokens_len,
                                        cached_tokens,
                                        completion_tokens: emitted,
                                        latency_ms: total_ms,
                                        system1_latency_ms: s1_latency_ms,
                                    }));
                                    let _ = engine.reset_slot(slot_idx);
                                    break;
                                } else {
                                    slots[slot_idx] = Some(ActiveQwen4SlotState::Cascade {
                                        tx,
                                        prompt_tokens_len,
                                        cached_tokens,
                                        max_tokens,
                                        next_tok: tok,
                                        emitted,
                                        raw_tokens,
                                        spec,
                                        s1_result,
                                        s1_latency_ms,
                                        start_time,
                                        _guard,
                                    });
                                }
                            }
                            Some(ActiveQwen4SlotState::Chat {
                                tx,
                                prompt_tokens,
                                cached_tokens,
                                max_tokens,
                                policy,
                                mut closed_thinking,
                                mut pending_forced,
                                sampling,
                                sampler,
                                mut grammar,
                                mut generated_tokens,
                                next_tok: _,
                                mut emitted,
                                mut decoder,
                                mut stop_buf,
                                ttft_ms,
                                decode_start,
                                _guard,
                            }) => {
                                let eff_tok = pending_forced.pop_front().unwrap_or(tok);
                                if eff_tok != tok {
                                    if let Some(ref mut df) = dflash {
                                        df.note_tokens(&[eff_tok]);
                                    }
                                }
                                if policy.think_close_token_id == Some(eff_tok) {
                                    closed_thinking = true;
                                }
                                if eog_ids.contains(&eff_tok) && !policy.suppress_stop(emitted) {
                                    let stopped =
                                        finish_stream_text(&tx, &mut decoder, &mut stop_buf, None);
                                    let decode_secs = decode_start.elapsed().as_secs_f64();
                                    let decode_tok_s = if decode_secs > 0.0 && emitted > 1 {
                                        ((emitted - 1) as f64) / decode_secs
                                    } else {
                                        0.0
                                    };
                                    let reason = if stopped.is_some() {
                                        StopReason::Stop
                                    } else {
                                        StopReason::Eos
                                    };
                                    metrics.record_completion(
                                        prompt_tokens,
                                        emitted,
                                        ttft_ms,
                                        decode_tok_s,
                                    );
                                    let _ = tx.send(StreamEvent::Done {
                                        finish_reason: reason,
                                        prompt_tokens,
                                        cached_tokens,
                                        completion_tokens: emitted,
                                        ttft_ms,
                                        decode_tok_s,
                                        stop_sequence: stopped,
                                    });
                                    let _ = engine.reset_slot(slot_idx);
                                    if let Some(ref mut df) = dflash {
                                        df.reset_batch_slot(slot_idx);
                                    }
                                    break;
                                }

                                if let Some(ref mut g) = grammar {
                                    g.advance_token(eff_tok);
                                }
                                emitted += 1;
                                generated_tokens.push(eff_tok);
                                let piece = if eog_ids.contains(&eff_tok) {
                                    String::new()
                                } else {
                                    decoder.push(eff_tok)
                                };
                                let mut stopped: Option<String> = None;
                                if !piece.is_empty() {
                                    let (emit, hit) = stop_buf.push(&piece);
                                    if !emit.is_empty() {
                                        let _ = tx.send(StreamEvent::Delta(emit));
                                    }
                                    if !policy.suppress_stop(emitted.saturating_sub(1)) {
                                        stopped = hit;
                                    }
                                }

                                if !closed_thinking
                                    && pending_forced.is_empty()
                                    && !policy.think_force_close_tokens.is_empty()
                                    && policy.thinking_budget.is_some_and(|b| emitted >= b)
                                {
                                    closed_thinking = true;
                                    pending_forced
                                        .extend(policy.think_force_close_tokens.iter().copied());
                                }

                                if emitted >= max_tokens || stopped.is_some() || tx.is_closed() {
                                    let stopped =
                                        finish_stream_text(&tx, &mut decoder, &mut stop_buf, stopped);
                                    let decode_secs = decode_start.elapsed().as_secs_f64();
                                    let decode_tok_s = if decode_secs > 0.0 && emitted > 1 {
                                        ((emitted - 1) as f64) / decode_secs
                                    } else {
                                        0.0
                                    };
                                    let reason = if stopped.is_some() {
                                        StopReason::Stop
                                    } else {
                                        StopReason::Length
                                    };
                                    metrics.record_completion(
                                        prompt_tokens,
                                        emitted,
                                        ttft_ms,
                                        decode_tok_s,
                                    );
                                    let _ = tx.send(StreamEvent::Done {
                                        finish_reason: reason,
                                        prompt_tokens,
                                        cached_tokens,
                                        completion_tokens: emitted,
                                        ttft_ms,
                                        decode_tok_s,
                                        stop_sequence: stopped,
                                    });
                                    let _ = engine.reset_slot(slot_idx);
                                    if let Some(ref mut df) = dflash {
                                        df.reset_batch_slot(slot_idx);
                                    }
                                    break;
                                } else {
                                    slots[slot_idx] = Some(ActiveQwen4SlotState::Chat {
                                        tx,
                                        prompt_tokens,
                                        cached_tokens,
                                        max_tokens,
                                        policy,
                                        closed_thinking,
                                        pending_forced,
                                        sampling,
                                        sampler,
                                        grammar,
                                        generated_tokens,
                                        next_tok: eff_tok,
                                        emitted,
                                        decoder,
                                        stop_buf,
                                        ttft_ms,
                                        decode_start,
                                        _guard,
                                    });
                                }
                            }
                            Some(ActiveQwen4SlotState::Prefilling { .. }) => break,
                            None => break,
                        }
                    }
                }
            }
            Err(err) => {
                for (slot_idx, slot_opt) in slots.iter_mut().enumerate() {
                    match slot_opt.take() {
                        Some(ActiveQwen4SlotState::Prefilling { job, .. }) => {
                            metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                            let _ = job.tx.send(StreamEvent::Error(err.clone()));
                            let _ = engine.reset_slot(slot_idx);
                            if let Some(ref mut df) = dflash {
                                df.reset_batch_slot(slot_idx);
                            }
                        }
                        Some(ActiveQwen4SlotState::Chat { tx, .. }) => {
                            metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                            let _ = tx.send(StreamEvent::Error(err.clone()));
                            let _ = engine.reset_slot(slot_idx);
                            if let Some(ref mut df) = dflash {
                                df.reset_batch_slot(slot_idx);
                            }
                        }
                        Some(ActiveQwen4SlotState::Cascade { spec, .. }) => {
                            metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                            let _ = spec.reply_tx.send(Err(err.clone()));
                            let _ = engine.reset_slot(slot_idx);
                        }
                        None => {}
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Inkling 2 hybrid scheduler: DSpark/plain single-stream + Continuous Batch
// ---------------------------------------------------------------------------

#[cfg(not(target_os = "macos"))]
fn finish_stream_text(
    tx: &UnboundedSender<StreamEvent>,
    decoder: &mut TokenStreamDecoder<'_>,
    stop_buf: &mut StopBuffer,
    mut stopped: Option<String>,
) -> Option<String> {
    if stopped.is_none() && !tx.is_closed() {
        let tail = decoder.finish();
        if !tail.is_empty() {
            let (emit, hit) = stop_buf.push(&tail);
            if !emit.is_empty() {
                let _ = tx.send(StreamEvent::Delta(emit));
            }
            stopped = hit;
        }
        if stopped.is_none() {
            let rem = stop_buf.finish();
            if !rem.is_empty() {
                let _ = tx.send(StreamEvent::Delta(rem));
            }
        }
    }
    stopped
}

#[cfg(not(target_os = "macos"))]
#[allow(clippy::too_many_arguments)]
pub fn spawn_inkling2_hybrid_worker(
    mut single_engine: CudaInkling2Engine,
    mut dspark: Option<CudaDSparkDrafter>,
    mut batch_engine: Option<BatchInkling2Engine>,
    tokenizer: Arc<Tokenizer>,
    spec_mode: SpecMode,
    draft_len: usize,
    runtime_opts: RuntimeOpts,
    metrics: Arc<ServerMetrics>,
) -> mpsc::Sender<InferenceJob> {
    let (tx, rx) = mpsc::channel::<InferenceJob>();
    std::thread::spawn(move || {
        let mut pending: VecDeque<InferenceJob> = VecDeque::new();
        let eog_ids = tokenizer.eog_token_ids().to_vec();
        let mut last_dspark: Option<DSparkRunStats> = None;

        loop {
            if pending.is_empty() {
                match rx.recv() {
                    Ok(first) => pending.push_back(first),
                    Err(_) => break,
                }
                if batch_engine.is_some() {
                    if let Ok(second) = rx.recv_timeout(Duration::from_millis(2)) {
                        pending.push_back(second);
                    }
                    while let Ok(more) = rx.try_recv() {
                        pending.push_back(more);
                    }
                }
            }

            let use_batch = batch_engine.is_some()
                && pending.len() >= 2
                && pending.iter().take(2).all(|j| j.sampling.is_greedy());
            if use_batch {
                if let Some(ref mut b_eng) = batch_engine {
                    run_inkling2_batch_drain(b_eng, &mut pending, &rx, &tokenizer, &eog_ids, &metrics);
                }
            } else if let Some(job) = pending.pop_front() {
                let guard = ActiveMetricGuard::acquire_from_queue(&metrics);
                run_inkling2_single_job(
                    &mut single_engine,
                    &mut dspark,
                    &mut last_dspark,
                    &tokenizer,
                    &eog_ids,
                    spec_mode,
                    draft_len,
                    &runtime_opts,
                    &metrics,
                    job,
                );
                drop(guard);
                while let Ok(more) = rx.try_recv() {
                    pending.push_back(more);
                }
            }
        }
    });
    tx
}

#[cfg(not(target_os = "macos"))]
#[allow(clippy::too_many_arguments)]
fn run_inkling2_single_job(
    engine: &mut CudaInkling2Engine,
    dspark: &mut Option<CudaDSparkDrafter>,
    last_dspark: &mut Option<DSparkRunStats>,
    tokenizer: &Tokenizer,
    eog_ids: &[u32],
    spec_mode: SpecMode,
    draft_len: usize,
    runtime_opts: &RuntimeOpts,
    metrics: &ServerMetrics,
    job: InferenceJob,
) {
    if job.tx.is_closed() {
        return;
    }
    if job.prompt_tokens.is_empty() {
        metrics.total_errors.fetch_add(1, Ordering::Relaxed);
        let _ = job
            .tx
            .send(StreamEvent::Error("prompt cannot be empty".to_string()));
        return;
    }
    let max_context = engine.max_context();
    let prompt_len = job.prompt_tokens.len();
    if prompt_len >= max_context {
        metrics.total_errors.fetch_add(1, Ordering::Relaxed);
        let _ = job.tx.send(StreamEvent::Error(format!(
            "prompt is {prompt_len} tokens but engine context is {max_context}; raise LOOPY_INKLING2_CTX"
        )));
        return;
    }
    let eff_max_tokens = job.max_tokens.max(1).min(max_context - prompt_len);

    let (eff_spec, eff_draft) = if job.sampling.is_greedy() {
        (spec_mode, draft_len)
    } else {
        (SpecMode::Off, 0)
    };

    let cfg = GenerateConfig {
        max_tokens: eff_max_tokens,
        sampling: job.sampling,
        spec_mode: eff_spec,
        auto_mtp_draft_len: eff_draft,
        draft_conf: runtime_opts.draft_conf,
        draft_shortlist: runtime_opts
            .draft_shortlist_or(crate::common::DEFAULT_INKLING2_DSPARK_SHORTLIST),
        chunk_size: engine.config().default_chunk_size,
        stop_token_ids: if job.policy.ignore_eos {
            Vec::new()
        } else {
            eog_ids.to_vec()
        },
        eos_token_id: if job.policy.ignore_eos {
            None
        } else {
            Some(tokenizer.eos_token_id())
        },
        prefix_cache: false,
    };

    let mut decoder = make_decoder(tokenizer, job.preserve_special_tags);
    let mut stop_buf = StopBuffer::new(job.stop_sequences.clone());
    let mut stopped_early: Option<String> = None;
    let mut emitted_tokens = 0usize;
    let policy = job.policy;

    let res = inkling2_generate(engine, dspark, last_dspark, &job.prompt_tokens, &cfg, |toks| {
        if job.tx.is_closed() || stopped_early.is_some() {
            return false;
        }
        for &tok in toks {
            let suppressing = policy.suppress_stop(emitted_tokens);
            if eog_ids.contains(&tok) {
                if suppressing {
                    emitted_tokens += 1;
                }
                continue;
            }
            emitted_tokens += 1;
            let piece = decoder.push(tok);
            if !piece.is_empty() {
                let (emit, hit) = stop_buf.push(&piece);
                if !emit.is_empty() && job.tx.send(StreamEvent::Delta(emit)).is_err() {
                    return false;
                }
                if let Some(matched) = hit {
                    if !policy.suppress_stop(emitted_tokens.saturating_sub(1)) {
                        stopped_early = Some(matched);
                        return false;
                    }
                }
            }
        }
        !job.tx.is_closed()
    });

    match res {
        Ok(out) => {
            if stopped_early.is_none() && !job.tx.is_closed() {
                let tail = decoder.finish();
                if !tail.is_empty() {
                    let (emit, hit) = stop_buf.push(&tail);
                    if !emit.is_empty() {
                        let _ = job.tx.send(StreamEvent::Delta(emit));
                    }
                    if !policy.suppress_stop(emitted_tokens) {
                        stopped_early = hit;
                    }
                }
                if stopped_early.is_none() {
                    let rem = stop_buf.finish();
                    if !rem.is_empty() {
                        let _ = job.tx.send(StreamEvent::Delta(rem));
                    }
                }
            }
            let finish_reason = if stopped_early.is_some() {
                StopReason::Stop
            } else {
                out.stop_reason
            };
            metrics.record_completion(prompt_len, emitted_tokens, out.ttft_ms, out.decode_tok_s);
            let _ = job.tx.send(StreamEvent::Done {
                finish_reason,
                prompt_tokens: prompt_len,
                cached_tokens: out.reused_prefix_tokens,
                completion_tokens: emitted_tokens,
                ttft_ms: out.ttft_ms,
                decode_tok_s: out.decode_tok_s,
                stop_sequence: stopped_early,
            });
        }
        Err(err) => {
            metrics.total_errors.fetch_add(1, Ordering::Relaxed);
            let _ = job.tx.send(StreamEvent::Error(err.to_string()));
        }
    }
}

#[cfg(not(target_os = "macos"))]
fn run_inkling2_batch_drain(
    engine: &mut BatchInkling2Engine,
    pending: &mut VecDeque<InferenceJob>,
    rx: &mpsc::Receiver<InferenceJob>,
    tokenizer: &Tokenizer,
    eog_ids: &[u32],
    metrics: &Arc<ServerMetrics>,
) {
    let max_batch = engine.max_batch();
    let max_context = engine.max_context();
    let mut slots: Vec<Option<ActiveQwen4Slot<'_>>> = (0..max_batch).map(|_| None).collect();

    loop {
        while let Ok(job) = rx.try_recv() {
            pending.push_back(job);
        }

        // BatchInkling2Engine only emits argmax tokens in step_batch, so leave non-greedy jobs
        // for single_engine once currently active greedy slots finish.
        for (slot_idx, slot_opt) in slots.iter_mut().enumerate() {
            if slot_opt.is_some() {
                continue;
            }
            if pending.front().is_some_and(|j| !j.sampling.is_greedy()) {
                break;
            }
            let Some(job) = pending.pop_front() else {
                break;
            };
            let guard = ActiveMetricGuard::acquire_from_queue(metrics);
            if job.tx.is_closed() {
                continue;
            }
            if job.prompt_tokens.is_empty() {
                metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                let _ = job
                    .tx
                    .send(StreamEvent::Error("prompt cannot be empty".to_string()));
                continue;
            }
            let prompt_len = job.prompt_tokens.len();
            if prompt_len >= max_context {
                metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                let _ = job.tx.send(StreamEvent::Error(format!(
                    "prompt is {prompt_len} tokens but engine context is {max_context}; raise LOOPY_INKLING2_CTX"
                )));
                continue;
            }
            let eff_max_tokens = job.max_tokens.max(1).min(max_context - prompt_len);

            let t_req = Instant::now();
            match engine.prefill_slot(slot_idx, &job.prompt_tokens, 1024, SamplingMode::Greedy) {
                Ok(out) => {
                    let ttft_ms = t_req.elapsed().as_secs_f64() * 1000.0;
                    let first_tok = out.next_token_id;
                    if eog_ids.contains(&first_tok) && !job.policy.suppress_stop(0) {
                        metrics.record_completion(prompt_len, 0, ttft_ms, 0.0);
                        let _ = job.tx.send(StreamEvent::Done {
                            finish_reason: StopReason::Eos,
                            prompt_tokens: prompt_len,
                            cached_tokens: 0,
                            completion_tokens: 0,
                            ttft_ms,
                            decode_tok_s: 0.0,
                            stop_sequence: None,
                        });
                        let _ = engine.reset_slot(slot_idx);
                        continue;
                    }

                    let mut decoder = make_decoder(tokenizer, job.preserve_special_tags);
                    let mut stop_buf = StopBuffer::new(job.stop_sequences);
                    let piece = if eog_ids.contains(&first_tok) {
                        String::new()
                    } else {
                        decoder.push(first_tok)
                    };
                    let mut stopped: Option<String> = None;
                    if !piece.is_empty() {
                        let (emit, hit) = stop_buf.push(&piece);
                        if !emit.is_empty() {
                            let _ = job.tx.send(StreamEvent::Delta(emit));
                        }
                        if !job.policy.suppress_stop(0) {
                            stopped = hit;
                        }
                    }

                    if eff_max_tokens <= 1 || stopped.is_some() {
                        let stopped =
                            finish_stream_text(&job.tx, &mut decoder, &mut stop_buf, stopped);
                        let reason = if stopped.is_some() {
                            StopReason::Stop
                        } else {
                            StopReason::Length
                        };
                        metrics.record_completion(prompt_len, 1, ttft_ms, 0.0);
                        let _ = job.tx.send(StreamEvent::Done {
                            finish_reason: reason,
                            prompt_tokens: prompt_len,
                            cached_tokens: 0,
                            completion_tokens: 1,
                            ttft_ms,
                            decode_tok_s: 0.0,
                            stop_sequence: stopped,
                        });
                        let _ = engine.reset_slot(slot_idx);
                        continue;
                    }

                    *slot_opt = Some(ActiveQwen4Slot {
                        tx: job.tx,
                        prompt_tokens: prompt_len,
                        max_tokens: eff_max_tokens,
                        policy: job.policy,
                        sampling: job.sampling,
                        sampler: Sampler::new(job.sampling),
                        generated_tokens: vec![first_tok],
                        next_tok: first_tok,
                        emitted: 1,
                        decoder,
                        stop_buf,
                        ttft_ms,
                        decode_start: Instant::now(),
                        _guard: guard,
                    });
                }
                Err(err) => {
                    metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                    let _ = job.tx.send(StreamEvent::Error(err.to_string()));
                    let _ = engine.reset_slot(slot_idx);
                }
            }
        }

        let mut active_pairs = Vec::with_capacity(max_batch);
        for (slot_idx, slot_opt) in slots.iter_mut().enumerate() {
            if let Some(s) = slot_opt {
                if s.tx.is_closed() {
                    *slot_opt = None;
                    let _ = engine.reset_slot(slot_idx);
                    continue;
                }
                active_pairs.push((slot_idx, s.next_tok));
            }
        }

        if active_pairs.is_empty() {
            break;
        }

        match engine.step_batch(&active_pairs) {
            Ok(step_out) => {
                for (slot_idx, tok) in step_out.slot_tokens {
                    let Some(mut s) = slots[slot_idx].take() else {
                        continue;
                    };

                    if eog_ids.contains(&tok) && !s.policy.suppress_stop(s.emitted) {
                        let stopped =
                            finish_stream_text(&s.tx, &mut s.decoder, &mut s.stop_buf, None);
                        let decode_secs = s.decode_start.elapsed().as_secs_f64();
                        let decode_tok_s = if decode_secs > 0.0 && s.emitted > 1 {
                            ((s.emitted - 1) as f64) / decode_secs
                        } else {
                            0.0
                        };
                        let reason = if stopped.is_some() {
                            StopReason::Stop
                        } else {
                            StopReason::Eos
                        };
                        metrics.record_completion(
                            s.prompt_tokens,
                            s.emitted,
                            s.ttft_ms,
                            decode_tok_s,
                        );
                        let _ = s.tx.send(StreamEvent::Done {
                            finish_reason: reason,
                            prompt_tokens: s.prompt_tokens,
                            cached_tokens: 0,
                            completion_tokens: s.emitted,
                            ttft_ms: s.ttft_ms,
                            decode_tok_s,
                            stop_sequence: stopped,
                        });
                        let _ = engine.reset_slot(slot_idx);
                        continue;
                    }

                    s.emitted += 1;
                    s.generated_tokens.push(tok);
                    s.next_tok = tok;
                    let piece = if eog_ids.contains(&tok) {
                        String::new()
                    } else {
                        s.decoder.push(tok)
                    };
                    let mut stopped: Option<String> = None;
                    if !piece.is_empty() {
                        let (emit, hit) = s.stop_buf.push(&piece);
                        if !emit.is_empty() {
                            let _ = s.tx.send(StreamEvent::Delta(emit));
                        }
                        if !s.policy.suppress_stop(s.emitted.saturating_sub(1)) {
                            stopped = hit;
                        }
                    }

                    if s.emitted >= s.max_tokens || stopped.is_some() || s.tx.is_closed() {
                        let stopped =
                            finish_stream_text(&s.tx, &mut s.decoder, &mut s.stop_buf, stopped);
                        let decode_secs = s.decode_start.elapsed().as_secs_f64();
                        let decode_tok_s = if decode_secs > 0.0 && s.emitted > 1 {
                            ((s.emitted - 1) as f64) / decode_secs
                        } else {
                            0.0
                        };
                        let reason = if stopped.is_some() {
                            StopReason::Stop
                        } else {
                            StopReason::Length
                        };
                        metrics.record_completion(
                            s.prompt_tokens,
                            s.emitted,
                            s.ttft_ms,
                            decode_tok_s,
                        );
                        let _ = s.tx.send(StreamEvent::Done {
                            finish_reason: reason,
                            prompt_tokens: s.prompt_tokens,
                            cached_tokens: 0,
                            completion_tokens: s.emitted,
                            ttft_ms: s.ttft_ms,
                            decode_tok_s,
                            stop_sequence: stopped,
                        });
                        let _ = engine.reset_slot(slot_idx);
                    } else {
                        slots[slot_idx] = Some(s);
                    }
                }
            }
            Err(err) => {
                let err_msg = err.to_string();
                for (slot_idx, slot_opt) in slots.iter_mut().enumerate() {
                    if let Some(s) = slot_opt.take() {
                        metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                        let _ = s.tx.send(StreamEvent::Error(err_msg.clone()));
                        let _ = engine.reset_slot(slot_idx);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Muse Glimmer 1.5 Hybrid CUDA worker:
//   * Concurrency == 1: DFlash-2 64-node Draft Tree + Copy Lookup + Prefix KV Reuse
//   * Concurrency >= 2: Multi-Slot Paged FP8 Continuous Batching + Chunked Prefill
//   * Seamless zero-re-prefill handoff of Slot 0 when concurrent requests arrive mid-stream!
// ---------------------------------------------------------------------------

#[cfg(not(target_os = "macos"))]
fn apply_bitmask_to_logits(logits: &mut [f32], mask_words: &[u32]) {
    for (v, val) in logits.iter_mut().enumerate() {
        let w = mask_words.get(v >> 5).copied().unwrap_or(0);
        if (w & (1u32 << (v & 31))) == 0 {
            *val = f32::NEG_INFINITY;
        }
    }
}

#[cfg(not(target_os = "macos"))]
enum GlimmerSlotState<'a> {
    Prefilling {
        tx: UnboundedSender<StreamEvent>,
        prompt_tokens: Vec<u32>,
        images: Vec<GlimmerImageSpan>,
        cached_tokens: usize,
        cursor: usize,
        max_tokens: usize,
        policy: GeneratePolicy,
        sampling: SamplingParams,
        sampler: Sampler,
        grammar: Option<JsonGrammarSession>,
        preserve_special_tags: bool,
        stop_sequences: Vec<String>,
        start_time: Instant,
        _guard: ActiveMetricGuard,
    },
    Decoding {
        tx: UnboundedSender<StreamEvent>,
        prompt_tokens_len: usize,
        cached_tokens: usize,
        max_tokens: usize,
        policy: GeneratePolicy,
        sampling: SamplingParams,
        sampler: Sampler,
        grammar: Option<JsonGrammarSession>,
        history: Vec<u32>,
        next_tok: u32,
        emitted: usize,
        decoder: TokenStreamDecoder<'a>,
        stop_buf: StopBuffer,
        ttft_ms: f64,
        decode_start: Instant,
        _guard: ActiveMetricGuard,
    },
    Deciding {
        tx: UnboundedSender<StreamEvent>,
        prompt_tokens: Vec<u32>,
        images: Vec<GlimmerImageSpan>,
        cursor: usize,
        radix_matched_tokens: usize,
        spec: DecisionJobSpec,
        start_time: Instant,
        _guard: ActiveMetricGuard,
    },
    CascadeDecoding {
        tx: UnboundedSender<StreamEvent>,
        prompt_tokens_len: usize,
        radix_matched_tokens: usize,
        max_tokens: usize,
        next_tok: u32,
        emitted: usize,
        raw_tokens: Vec<u32>,
        spec: DecisionJobSpec,
        s1_result: loopy_cuda::glimmer::GlmDecideResult,
        s1_latency_ms: f64,
        start_time: Instant,
        _guard: ActiveMetricGuard,
    },
}

#[cfg_attr(target_os = "macos", allow(dead_code))]
fn parse_system2_cascade_text(
    full: &str,
    labels: &[String],
    fallback_idx: usize,
) -> (usize, bool, Option<String>, Option<String>) {
    let (reasoning_raw, content_raw) = loopy_gguf::split_glimmer_response(full);
    let reasoning = {
        let r = reasoning_raw.trim();
        (!r.is_empty()).then(|| r.to_string())
    };
    let trimmed = content_raw.trim();
    if trimmed.is_empty() {
        return (fallback_idx, false, reasoning, None);
    }

    let clean = trimmed.trim_start_matches(['*', '[', '(', '"', '\'', '`', ' ', '\t', '\n']);
    let mut chars = clean.chars();
    if let Some(first_ch) = chars.next() {
        if first_ch.is_ascii_uppercase() {
            let idx = (first_ch as usize) - ('A' as usize);
            let next_ch = chars.next();
            let boundary_ok = match next_ch {
                None => true,
                Some(c) => !c.is_ascii_alphanumeric() && c != '_',
            };
            if idx < labels.len() && boundary_ok {
                let after = &clean[first_ch.len_utf8()..];
                let rat = after
                    .trim_start_matches([')', ']', '*', '"', '\'', '`', ' '])
                    .trim_start_matches(['|', ':', '-', '—', '.', ','])
                    .trim();
                let rationale = (!rat.is_empty()).then(|| rat.to_string());
                return (idx, true, reasoning, rationale);
            }
        }
    }

    // Secondary match: exact label prefix or substring (longest label first, case-insensitive).
    let lower = clean.to_lowercase();
    let mut order: Vec<usize> = (0..labels.len()).collect();
    order.sort_by(|&a, &b| labels[b].len().cmp(&labels[a].len()));
    for &idx in &order {
        let lab_low = labels[idx].to_lowercase();
        if !lab_low.is_empty() && lower.starts_with(&lab_low) {
            let after = &clean[labels[idx].len().min(clean.len())..];
            let rat = after
                .trim_start_matches(['|', ':', '-', '—', '.', ',', ' '])
                .trim();
            let rationale = (!rat.is_empty()).then(|| rat.to_string());
            return (idx, true, reasoning, rationale);
        }
    }
    for &idx in &order {
        let lab_low = labels[idx].to_lowercase();
        if !lab_low.is_empty() && lower.contains(&lab_low) {
            return (idx, true, reasoning, Some(trimmed.to_string()));
        }
    }

    (fallback_idx, false, reasoning, Some(trimmed.to_string()))
}

#[cfg(not(target_os = "macos"))]
fn parse_system2_cascade_output(
    tokenizer: &Tokenizer,
    raw_tokens: &[u32],
    labels: &[String],
    fallback_idx: usize,
) -> (usize, bool, Option<String>, Option<String>) {
    let mut dec = tokenizer.stream_decoder(false);
    let mut full = String::from("<|start|>assistant to=self<|message|>");
    for &t in raw_tokens {
        full.push_str(&dec.push(t));
    }
    full.push_str(&dec.finish());
    parse_system2_cascade_text(&full, labels, fallback_idx)
}

#[cfg(not(target_os = "macos"))]
fn encode_glimmer_images(
    engine: &mut CudaGlimmerEngine,
    raw_images: &[GlimmerRawImage],
) -> Result<Vec<GlimmerImageSpan>, String> {
    if raw_images.is_empty() {
        return Ok(Vec::new());
    }
    let encoded = engine
        .encode_media_batch(raw_images)
        .map_err(|e| format!("vision encoding failed: {e}"))?;
    if encoded.len() != raw_images.len() {
        return Err(format!(
            "vision batch count mismatch: expected {}, got {}",
            raw_images.len(),
            encoded.len()
        ));
    }
    let mut out = Vec::with_capacity(raw_images.len());
    for (img, (n_merged, embeds)) in raw_images.iter().zip(encoded) {
        if n_merged != img.n_merged {
            return Err(format!(
                "vision token count mismatch: header predicted {}, ViT produced {n_merged}",
                img.n_merged
            ));
        }
        out.push(GlimmerImageSpan {
            token_offset: img.token_offset,
            n_tokens: n_merged,
            embeds: Arc::new(embeds),
        });
    }
    Ok(out)
}

#[cfg(not(target_os = "macos"))]
fn flush_glimmer_stream(
    tx: &UnboundedSender<StreamEvent>,
    decoder: &mut TokenStreamDecoder<'_>,
    stop_buf: &mut StopBuffer,
    mut stopped: Option<String>,
) -> Option<String> {
    if stopped.is_none() && !tx.is_closed() {
        let tail = decoder.finish();
        if !tail.is_empty() {
            let (emit, hit) = stop_buf.push(&tail);
            if !emit.is_empty() {
                let _ = tx.send(StreamEvent::Delta(emit));
            }
            stopped = hit;
        }
        if stopped.is_none() {
            let rem = stop_buf.finish();
            if !rem.is_empty() {
                let _ = tx.send(StreamEvent::Delta(rem));
            }
        }
    }
    stopped
}

#[cfg(not(target_os = "macos"))]
pub fn spawn_glimmer_worker(
    mut engine: CudaGlimmerEngine,
    stop_ids: Vec<u32>,
    tokenizer: Arc<Tokenizer>,
    draft_len: usize,
    metrics: Arc<ServerMetrics>,
) -> mpsc::Sender<InferenceJob> {
    let (tx, rx) = mpsc::channel::<InferenceJob>();
    std::thread::Builder::new()
        .name("loopy-glimmer-hybrid".to_string())
        .spawn(move || {
            let mut pending: VecDeque<InferenceJob> = VecDeque::new();
            let max_slots = engine.max_slots() as usize;
            loop {
                while let Ok(j) = rx.try_recv() {
                    pending.push_back(j);
                }
                if pending.is_empty() {
                    match rx.recv() {
                        Ok(first) => {
                            pending.push_back(first);
                            while let Ok(more) = rx.try_recv() {
                                pending.push_back(more);
                            }
                        }
                        Err(_) => break,
                    }
                }

                let force_batch = pending
                    .front()
                    .is_some_and(|j| j.decision.is_some() || j.grammar.is_some());
                if !force_batch && (max_slots <= 1 || pending.len() == 1) {
                    let job = pending.pop_front().expect("checked non-empty");
                    let guard = ActiveMetricGuard::acquire_from_queue(&metrics);
                    let handoff = run_glimmer_single_or_handoff(
                        &mut engine,
                        &stop_ids,
                        &tokenizer,
                        draft_len,
                        max_slots,
                        &metrics,
                        &rx,
                        &mut pending,
                        job,
                        guard,
                    );
                    if let Some(slot0_state) = handoff {
                        run_glimmer_batch_drain(
                            &mut engine,
                            Some(slot0_state),
                            &mut pending,
                            &rx,
                            &stop_ids,
                            &tokenizer,
                            draft_len,
                            &metrics,
                        );
                    }
                } else {
                    run_glimmer_batch_drain(
                        &mut engine,
                        None,
                        &mut pending,
                        &rx,
                        &stop_ids,
                        &tokenizer,
                        draft_len,
                        &metrics,
                    );
                }
            }
        })
        .expect("failed to spawn Muse Glimmer hybrid worker thread");
    tx
}

#[cfg(not(target_os = "macos"))]
#[allow(clippy::too_many_arguments)]
fn run_glimmer_single_or_handoff<'a>(
    engine: &mut CudaGlimmerEngine,
    stop_ids: &[u32],
    tokenizer: &'a Tokenizer,
    draft_len: usize,
    max_slots: usize,
    metrics: &Arc<ServerMetrics>,
    rx: &mpsc::Receiver<InferenceJob>,
    pending: &mut VecDeque<InferenceJob>,
    job: InferenceJob,
    guard: ActiveMetricGuard,
) -> Option<GlimmerSlotState<'a>> {
    if job.tx.is_closed() {
        return None;
    }
    let prompt_len = job.prompt_tokens.len();
    let max_ctx = engine.options().ctx_len;
    if prompt_len + 17 > max_ctx {
        metrics.total_errors.fetch_add(1, Ordering::Relaxed);
        let _ = job.tx.send(StreamEvent::Error(format!(
            "prompt ({prompt_len} tokens) exceeds available Glimmer context ({max_ctx}); raise --ctx-size"
        )));
        return None;
    }
    let eff_max_tokens = job
        .max_tokens
        .max(1)
        .min(max_ctx.saturating_sub(prompt_len + 16));

    let t_req = Instant::now();
    if let Err(err) = engine.set_slot_lora(0, job.lora.0, job.lora.1) {
        metrics.total_errors.fetch_add(1, Ordering::Relaxed);
        let _ = job.tx.send(StreamEvent::Error(err.to_string()));
        return None;
    }
    let images = match encode_glimmer_images(engine, &job.glimmer_images) {
        Ok(v) => v,
        Err(msg) => {
            metrics.total_errors.fetch_add(1, Ordering::Relaxed);
            let _ = job.tx.send(StreamEvent::Error(msg));
            return None;
        }
    };

    let mut decoder = tokenizer.stream_decoder(!job.preserve_special_tags);
    let mut stop_buf = StopBuffer::new(job.stop_sequences);
    let mut stopped_early: Option<String> = None;
    let mut emitted_tokens = 0usize;
    let mut history = Vec::with_capacity(prompt_len + eff_max_tokens.min(1024));
    history.extend_from_slice(&job.prompt_tokens);
    let mut ttft_ms = 0.0f64;
    let mut decode_start: Option<Instant> = None;
    let mut handoff_tok: Option<u32> = None;

    let eff_stop_ids: &[u32] = if job.policy.ignore_eos { &[] } else { stop_ids };
    let policy = job.policy;
    let res = engine.generate_stream_with_images(
        &job.prompt_tokens,
        &images,
        eff_max_tokens,
        eff_stop_ids,
        job.sampling,
        draft_len,
        true,
        |tok| {
            if job.tx.is_closed() || stopped_early.is_some() {
                return false;
            }
            if decode_start.is_none() {
                ttft_ms = t_req.elapsed().as_secs_f64() * 1000.0;
                decode_start = Some(Instant::now());
            }
            emitted_tokens += 1;
            history.push(tok);
            let piece = decoder.push(tok);
            if !piece.is_empty() {
                let (emit, hit) = stop_buf.push(&piece);
                if !emit.is_empty() && job.tx.send(StreamEvent::Delta(emit)).is_err() {
                    return false;
                }
                if let Some(matched) = hit {
                    if !policy.suppress_stop(emitted_tokens.saturating_sub(1)) {
                        stopped_early = Some(matched);
                        return false;
                    }
                }
            }
            if job.tx.is_closed() {
                return false;
            }
            if max_slots > 1 && emitted_tokens < eff_max_tokens {
                while let Ok(next_job) = rx.try_recv() {
                    pending.push_back(next_job);
                }
                if !pending.is_empty() {
                    handoff_tok = Some(tok);
                    return false;
                }
            }
            true
        },
    );

    match res {
        Ok((_, stats, engine_reason)) => {
            if let Ok((u, m, ev, pr)) = engine.host_kv_stats() {
                metrics.update_host_kv(u, m, ev, pr);
            }
            let raw_cached = prompt_len.saturating_sub(stats.prompt_tokens);
            let cached_toks = if raw_cached >= policy.min_prefix_cache_tokens {
                raw_cached
            } else {
                0
            };
            if let Some(last_tok) = handoff_tok {
                engine.detach_single_stream_slot0();
                return Some(GlimmerSlotState::Decoding {
                    tx: job.tx,
                    prompt_tokens_len: prompt_len,
                    cached_tokens: cached_toks,
                    max_tokens: eff_max_tokens,
                    policy,
                    sampling: job.sampling,
                    sampler: Sampler::new(job.sampling),
                    grammar: None,
                    history,
                    next_tok: last_tok,
                    emitted: emitted_tokens,
                    decoder,
                    stop_buf,
                    ttft_ms,
                    decode_start: decode_start.unwrap_or_else(Instant::now),
                    _guard: guard,
                });
            }
            let stopped = flush_glimmer_stream(&job.tx, &mut decoder, &mut stop_buf, stopped_early);
            let finish_reason = if stopped.is_some() {
                StopReason::Stop
            } else {
                engine_reason
            };
            let final_ttft = if ttft_ms > 0.0 {
                ttft_ms
            } else {
                stats.prefill_secs * 1000.0
            };
            let decode_tok_s = stats.decode_tok_per_sec();
            metrics.record_completion(prompt_len, emitted_tokens, final_ttft, decode_tok_s);
            let _ = job.tx.send(StreamEvent::Done {
                finish_reason,
                prompt_tokens: prompt_len,
                cached_tokens: cached_toks,
                completion_tokens: emitted_tokens,
                ttft_ms: final_ttft,
                decode_tok_s,
                stop_sequence: stopped,
            });
            None
        }
        Err(err) => {
            metrics.total_errors.fetch_add(1, Ordering::Relaxed);
            let _ = job.tx.send(StreamEvent::Error(err.to_string()));
            None
        }
    }
}

#[cfg(not(target_os = "macos"))]
#[allow(clippy::too_many_arguments)]
fn run_glimmer_batch_drain<'a>(
    engine: &mut CudaGlimmerEngine,
    initial_slot0: Option<GlimmerSlotState<'a>>,
    pending: &mut VecDeque<InferenceJob>,
    rx: &mpsc::Receiver<InferenceJob>,
    stop_ids: &[u32],
    tokenizer: &'a Tokenizer,
    draft_len: usize,
    metrics: &Arc<ServerMetrics>,
) {
    let max_slots = engine.max_slots() as usize;
    let max_ctx = engine.options().ctx_len;
    let total_pages = engine.total_pages().unwrap_or(0) as usize;
    let mut slots: Vec<Option<GlimmerSlotState<'a>>> = (0..max_slots).map(|_| None).collect();
    if let Some(s0) = initial_slot0 {
        slots[0] = Some(s0);
    }

    let mut logits_scratch: Vec<f32> = Vec::new();
    let mut batch_slots: Vec<u32> = Vec::with_capacity(max_slots);
    let mut batch_in_toks: Vec<u32> = Vec::with_capacity(max_slots);
    let mut batch_rooms: Vec<usize> = Vec::with_capacity(max_slots);
    let mut batch_sample_params: Vec<loopy_cuda::glimmer::GlmSampleParam> = Vec::with_capacity(max_slots);
    let mut batch_out_toks: Vec<u32> = Vec::with_capacity(max_slots);
    let mut batch_spec_out: Vec<Vec<u32>> = Vec::with_capacity(16);
    let default_spec_c = (engine.dfl_max_slots() as usize).min(12);
    let batch_spec_max_c: usize = std::env::var("LOOPY_GLIMMER_BATCH_SPEC_MAX")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(default_spec_c);

    loop {
        while let Ok(job) = rx.try_recv() {
            pending.push_back(job);
        }

        // Drop disconnected active slots immediately to reclaim KV pages.
        for (slot_idx, slot_opt) in slots.iter_mut().enumerate() {
            let closed = match slot_opt {
                Some(GlimmerSlotState::Prefilling { tx, .. })
                | Some(GlimmerSlotState::Decoding { tx, .. })
                | Some(GlimmerSlotState::Deciding { tx, .. })
                | Some(GlimmerSlotState::CascadeDecoding { tx, .. }) => tx.is_closed(),
                None => false,
            };
            if closed {
                *slot_opt = None;
                let _ = engine.reset_slot(slot_idx as u32);
            }
        }

        // Admit queued requests into free slots while shared KV page pool has headroom,
        // coalescing all newly-admitted jobs' image/video temporal groups into minimal GPU ViT passes.
        let mut admitted: Vec<(usize, InferenceJob, ActiveMetricGuard, Instant)> = Vec::new();
        let mut staged_pages = 0usize;
        for slot_idx in 0..max_slots {
            if slots[slot_idx].is_some() {
                continue;
            }
            let Some(front) = pending.front() else {
                break;
            };
            if front.tx.is_closed() {
                let _ = pending.pop_front();
                let _g = ActiveMetricGuard::acquire_from_queue(metrics);
                continue;
            }
            let prompt_len = front.prompt_tokens.len();
            if prompt_len == 0 || prompt_len >= max_ctx {
                let bad = pending.pop_front().expect("checked front");
                let _g = ActiveMetricGuard::acquire_from_queue(metrics);
                metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                let msg = format!("prompt ({prompt_len} tokens) does not fit Glimmer context ({max_ctx})");
                if let Some(dspec) = bad.decision {
                    let _ = dspec.reply_tx.send(Err(msg));
                } else {
                    let _ = bad.tx.send(StreamEvent::Error(msg));
                }
                continue;
            }

            let needed_pages = prompt_len.div_ceil(256) + 2;
            if total_pages > 0 {
                if needed_pages > total_pages {
                    let bad = pending.pop_front().expect("checked front");
                    let _g = ActiveMetricGuard::acquire_from_queue(metrics);
                    metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                    let msg = format!(
                        "prompt requires {needed_pages} KV pages, exceeding GPU KV pool ({total_pages} pages)"
                    );
                    if let Some(dspec) = bad.decision {
                        let _ = dspec.reply_tx.send(Err(msg));
                    } else {
                        let _ = bad.tx.send(StreamEvent::Error(msg));
                    }
                    continue;
                }
                let reserved_prefill_pages: usize = slots
                    .iter()
                    .flatten()
                    .map(|s| match s {
                        GlimmerSlotState::Prefilling {
                            prompt_tokens,
                            cursor,
                            ..
                        }
                        | GlimmerSlotState::Deciding {
                            prompt_tokens,
                            cursor,
                            ..
                        } => prompt_tokens.len().saturating_sub(*cursor).div_ceil(256) + 1,
                        GlimmerSlotState::Decoding { .. }
                        | GlimmerSlotState::CascadeDecoding { .. } => 1,
                    })
                    .sum::<usize>()
                    + staged_pages;
                let free_pages = engine.free_pages().unwrap_or(0) as usize;
                let any_active = slots.iter().any(Option::is_some) || !admitted.is_empty();
                if any_active && free_pages < reserved_prefill_pages + needed_pages {
                    // Wait for an active slot to finish and free its KV pages.
                    break;
                }
            }

            let job = pending.pop_front().expect("checked front");
            let guard = ActiveMetricGuard::acquire_from_queue(metrics);
            let start_time = Instant::now();
            if let Err(err) = engine.reset_slot(slot_idx as u32) {
                metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                let msg = err.to_string();
                if let Some(dspec) = job.decision {
                    let _ = dspec.reply_tx.send(Err(msg));
                } else {
                    let _ = job.tx.send(StreamEvent::Error(msg));
                }
                continue;
            }
            if job.lora.0 != 0 && job.lora.1 != 0.0 {
                if let Err(err) = engine.set_slot_lora(slot_idx as u32, job.lora.0, job.lora.1) {
                    metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                    let msg = err.to_string();
                    if let Some(dspec) = job.decision {
                        let _ = dspec.reply_tx.send(Err(msg));
                    } else {
                        let _ = job.tx.send(StreamEvent::Error(msg));
                    }
                    continue;
                }
            }
            staged_pages += needed_pages;
            admitted.push((slot_idx, job, guard, start_time));
        }

        if !admitted.is_empty() {
            let total_media: usize = admitted.iter().map(|(_, j, _, _)| j.glimmer_images.len()).sum();
            let mut batch_spans: Option<std::vec::IntoIter<GlimmerImageSpan>> = if total_media > 0 {
                let mut flat_media = Vec::with_capacity(total_media);
                for (_, j, _, _) in &admitted {
                    flat_media.extend(j.glimmer_images.iter().cloned());
                }
                encode_glimmer_images(engine, &flat_media)
                    .ok()
                    .map(Vec::into_iter)
            } else {
                Some(Vec::new().into_iter())
            };

            for (slot_idx, job, guard, start_time) in admitted {
                let prompt_len = job.prompt_tokens.len();
                let n_media = job.glimmer_images.len();
                let images = if let Some(ref mut it) = batch_spans {
                    it.by_ref().take(n_media).collect::<Vec<_>>()
                } else {
                    match encode_glimmer_images(engine, &job.glimmer_images) {
                        Ok(v) => v,
                        Err(msg) => {
                            metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                            if let Some(dspec) = job.decision {
                                let _ = dspec.reply_tx.send(Err(msg));
                            } else {
                                let _ = job.tx.send(StreamEvent::Error(msg));
                            }
                            let _ = engine.reset_slot(slot_idx as u32);
                            continue;
                        }
                    }
                };
                if let Some(dspec) = job.decision {
                    let matched_prefix = engine
                        .match_slot_radix_prefix_no_dfl(slot_idx as u32, &job.prompt_tokens, &images)
                        .unwrap_or(0);
                    slots[slot_idx] = Some(GlimmerSlotState::Deciding {
                        tx: job.tx,
                        prompt_tokens: job.prompt_tokens,
                        images,
                        cursor: matched_prefix,
                        radix_matched_tokens: matched_prefix,
                        spec: dspec,
                        start_time,
                        _guard: guard,
                    });
                } else {
                    let eff_max_tokens = job
                        .max_tokens
                        .max(1)
                        .min(max_ctx.saturating_sub(prompt_len + 1));
                    let raw_matched_prefix = engine
                        .match_slot_radix_prefix(slot_idx as u32, &job.prompt_tokens, &images)
                        .unwrap_or(0);
                    let matched_prefix = if raw_matched_prefix < job.policy.min_prefix_cache_tokens {
                        let _ = engine.reset_slot(slot_idx as u32);
                        0
                    } else {
                        raw_matched_prefix
                    };
                    if let Ok((u, m, ev, pr)) = engine.host_kv_stats() {
                        metrics.update_host_kv(u, m, ev, pr);
                    }
                    slots[slot_idx] = Some(GlimmerSlotState::Prefilling {
                        tx: job.tx,
                        prompt_tokens: job.prompt_tokens,
                        images,
                        cached_tokens: matched_prefix,
                        cursor: matched_prefix,
                        max_tokens: eff_max_tokens,
                        policy: job.policy,
                        sampling: job.sampling,
                        sampler: Sampler::new(job.sampling),
                        grammar: job.grammar,
                        preserve_special_tags: job.preserve_special_tags,
                        stop_sequences: job.stop_sequences,
                        start_time,
                        _guard: guard,
                    });
                }
            }
        }

        // ---- Decision Engine Phase A: Cold-start Radix Coalescing + Interior Chunks (`GlmHead::None`, `0` Drafter) ----
        // If multiple concurrent decision slots arrive on a cold cache sharing a >=256-token system policy,
        // advance one leader slot to `radix_anchor` first so all sibling slots immediately bind the shared
        // Copy-on-Write KV pages without redundant rulebook prefill.
        let max_pass_tok = engine.options().max_tok;
        let cold_leader = slots.iter().position(|s| match s {
            Some(GlimmerSlotState::Deciding {
                prompt_tokens,
                cursor,
                spec,
                ..
            }) => *cursor == 0 && spec.radix_anchor >= 16 && spec.radix_anchor < prompt_tokens.len(),
            _ => false,
        });
        if let Some(leader_idx) = cold_leader {
            let mut failed_msg: Option<String> = None;
            loop {
                let (cur, anchor, plen) = match slots[leader_idx].as_ref() {
                    Some(GlimmerSlotState::Deciding {
                        prompt_tokens,
                        cursor,
                        spec,
                        ..
                    }) => (*cursor, (spec.radix_anchor / 16) * 16, prompt_tokens.len()),
                    _ => break,
                };
                if cur >= anchor || anchor < 16 || cur >= plen.saturating_sub(1) {
                    break;
                }
                let step_res = match slots[leader_idx].as_ref() {
                    Some(GlimmerSlotState::Deciding {
                        prompt_tokens,
                        images,
                        cursor,
                        spec,
                        ..
                    }) => engine.prefill_slot_chunk_no_head_no_dfl(
                        leader_idx as u32,
                        prompt_tokens,
                        *cursor,
                        images,
                        spec.radix_anchor,
                    ),
                    _ => break,
                };
                match step_res {
                    Ok(new_cur) => {
                        if let Some(GlimmerSlotState::Deciding { cursor, .. }) =
                            slots[leader_idx].as_mut()
                        {
                            *cursor = new_cur;
                        }
                        if new_cur >= anchor {
                            break;
                        }
                    }
                    Err(e) => {
                        failed_msg = Some(e.to_string());
                        break;
                    }
                }
            }
            if let Some(msg) = failed_msg {
                if let Some(GlimmerSlotState::Deciding { spec, .. }) = slots[leader_idx].take() {
                    metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                    let _ = spec.reply_tx.send(Err(msg));
                }
                let _ = engine.reset_slot(leader_idx as u32);
            } else {
                // Fast-forward all other cold `cursor == 0` decision slots onto the newly cached CoW pages!
                for sl_idx in 0..max_slots {
                    if sl_idx == leader_idx {
                        continue;
                    }
                    let try_match = match slots[sl_idx].as_ref() {
                        Some(GlimmerSlotState::Deciding {
                            prompt_tokens,
                            images,
                            cursor,
                            spec,
                            ..
                        }) if *cursor == 0 && spec.radix_anchor >= 16 => Some(
                            engine
                                .match_slot_radix_prefix_no_dfl(
                                    sl_idx as u32,
                                    prompt_tokens,
                                    images,
                                )
                                .unwrap_or(0),
                        ),
                        _ => None,
                    };
                    if let Some(matched) = try_match {
                        if matched > 0 {
                            if let Some(GlimmerSlotState::Deciding {
                                cursor,
                                radix_matched_tokens,
                                ..
                            }) = slots[sl_idx].as_mut()
                            {
                                *cursor = matched;
                                *radix_matched_tokens = matched;
                            }
                        }
                    }
                }
            }
        }

        // Advance interior chunks for any `Deciding` slots whose remaining suffix still exceeds `max_pass_tok`
        // (or hasn't crossed `radix_anchor` yet).
        let currently_decoding_any = slots.iter().any(|s| {
            matches!(
                s,
                Some(GlimmerSlotState::Decoding { .. } | GlimmerSlotState::CascadeDecoding { .. })
            )
        });
        let decide_interior_budget = if currently_decoding_any { 8usize } else { 64usize };
        let mut decide_interior_ran = 0usize;
        let mut any_deciding_active = false;
        for slot_idx in 0..max_slots {
            loop {
                let need_interior = match slots[slot_idx].as_ref() {
                    Some(GlimmerSlotState::Deciding {
                        prompt_tokens,
                        images,
                        cursor,
                        spec,
                        ..
                    }) => {
                        let rem = prompt_tokens.len().saturating_sub(*cursor);
                        let first_img = images
                            .iter()
                            .map(|s| s.token_offset)
                            .min()
                            .unwrap_or(usize::MAX);
                        let eff_anchor =
                            ((spec.radix_anchor.min(prompt_tokens.len().saturating_sub(1)).min(first_img))
                                / 16)
                                * 16;
                        rem > max_pass_tok || (eff_anchor >= 16 && *cursor < eff_anchor)
                    }
                    _ => false,
                };
                if !need_interior {
                    break;
                }
                if decide_interior_ran >= decide_interior_budget {
                    any_deciding_active = true;
                    break;
                }
                decide_interior_ran += 1;
                let step_res = match slots[slot_idx].as_ref() {
                    Some(GlimmerSlotState::Deciding {
                        prompt_tokens,
                        images,
                        cursor,
                        spec,
                        ..
                    }) => engine.prefill_slot_chunk_no_head_no_dfl(
                        slot_idx as u32,
                        prompt_tokens,
                        *cursor,
                        images,
                        spec.radix_anchor,
                    ),
                    _ => break,
                };
                match step_res {
                    Ok(new_cur) => {
                        if let Some(GlimmerSlotState::Deciding { cursor, .. }) =
                            slots[slot_idx].as_mut()
                        {
                            *cursor = new_cur;
                        }
                    }
                    Err(err) => {
                        if let Some(GlimmerSlotState::Deciding { spec, .. }) =
                            slots[slot_idx].take()
                        {
                            metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                            let _ = spec.reply_tx.send(Err(err.to_string()));
                        }
                        let _ = engine.reset_slot(slot_idx as u32);
                        break;
                    }
                }
            }
        }

        // ---- Decision Engine Phase B: Multi-Slot Packed Decision Pass (`loopy_glm_decide_batch`) ----
        let max_decide_packs_per_tick = if currently_decoding_any { 2usize } else { 96usize };
        let mut decide_packs_ran = 0usize;
        let mut decide_results: Vec<loopy_cuda::glimmer::GlmDecideResult> = Vec::new();
        while decide_packs_ran < max_decide_packs_per_tick {
            let mut packed_slots: Vec<usize> = Vec::new();
            let mut packed_toks = 0usize;
            for (slot_idx, slot_opt) in slots.iter().enumerate() {
                if let Some(GlimmerSlotState::Deciding {
                    prompt_tokens,
                    images,
                    cursor,
                    spec,
                    ..
                }) = slot_opt
                {
                    let rem = prompt_tokens.len().saturating_sub(*cursor);
                    let first_img = images
                        .iter()
                        .map(|s| s.token_offset)
                        .min()
                        .unwrap_or(usize::MAX);
                    let eff_anchor =
                        ((spec.radix_anchor.min(prompt_tokens.len().saturating_sub(1)).min(first_img))
                            / 16)
                            * 16;
                    if rem == 0 || rem > max_pass_tok || (eff_anchor >= 16 && *cursor < eff_anchor)
                    {
                        any_deciding_active = true;
                        continue;
                    }
                    if packed_toks + rem <= max_pass_tok {
                        packed_slots.push(slot_idx);
                        packed_toks += rem;
                        if packed_toks == max_pass_tok {
                            break;
                        }
                    } else {
                        any_deciding_active = true;
                    }
                }
            }
            if packed_slots.is_empty() {
                break;
            }
            decide_packs_ran += 1;

            let batch_res = {
                let mut inputs: Vec<GlimmerDecideSlotInput<'_>> =
                    Vec::with_capacity(packed_slots.len());
                for &sl_idx in &packed_slots {
                    if let Some(GlimmerSlotState::Deciding {
                        prompt_tokens,
                        images,
                        cursor,
                        spec,
                        ..
                    }) = slots[sl_idx].as_ref()
                    {
                        inputs.push(GlimmerDecideSlotInput {
                            slot: sl_idx as u32,
                            prompt: prompt_tokens.as_slice(),
                            offset: *cursor,
                            images: images.as_slice(),
                            radix_anchor: spec.radix_anchor,
                            spec: loopy_cuda::glimmer::GlmDecideSpec {
                                n_labels: spec.labels.len() as u32,
                                temperature: spec.temperature,
                                cand_counts: spec.cand_counts,
                                cand_ids: spec.cand_ids,
                            },
                        });
                    }
                }
                engine.decide_slots_batch(&inputs, &mut decide_results)
            };

            match batch_res {
                Ok(()) => {
                    for (bi, &sl_idx) in packed_slots.iter().enumerate() {
                        let Some(GlimmerSlotState::Deciding {
                            tx,
                            prompt_tokens,
                            images: _,
                            cursor: _,
                            radix_matched_tokens,
                            spec,
                            start_time,
                            _guard,
                        }) = slots[sl_idx].take()
                        else {
                            continue;
                        };
                        let res = decide_results[bi];
                        let n_lab = spec.labels.len();
                        let s1_idx = (res.best_label as usize).min(n_lab.saturating_sub(1));
                        let s1_conf = res.norm_probs[s1_idx];
                        let s1_ms = start_time.elapsed().as_secs_f64() * 1000.0;
                        let prompt_len = prompt_tokens.len();

                        let need_cascade = spec.cascade_max_tokens > 0
                            && spec.rollback_tokens > 0
                            && spec.rollback_tokens < prompt_len
                            && ((spec.cascade_threshold > 0.0 && s1_conf < spec.cascade_threshold)
                                || (spec.cascade_max_entropy > 0.0
                                    && res.label_entropy > spec.cascade_max_entropy)
                                || (spec.cascade_min_label_mass > 0.0
                                    && res.label_mass < spec.cascade_min_label_mass));

                        if !need_cascade {
                            metrics.record_completion(prompt_len, 0, s1_ms, 0.0);
                            let _ = spec.reply_tx.send(Ok(DecisionResultPayload {
                                decision_index: s1_idx,
                                confidence: s1_conf,
                                norm_probs: res.norm_probs[..n_lab].to_vec(),
                                raw_probs: res.raw_probs[..n_lab].to_vec(),
                                label_mass: res.label_mass,
                                vocab_entropy: res.vocab_entropy,
                                label_entropy: res.label_entropy,
                                top_vocab_token: res.top_vocab_token,
                                top_vocab_prob: res.top_vocab_prob,
                                system1_index: s1_idx,
                                system1_confidence: s1_conf,
                                system2_parsed: false,
                                tier: "system1_0decode",
                                system2_reasoning: None,
                                system2_rationale: None,
                                prompt_tokens: prompt_len,
                                cached_tokens: radix_matched_tokens,
                                completion_tokens: 0,
                                latency_ms: s1_ms,
                                system1_latency_ms: s1_ms,
                            }));
                            let _ = engine.reset_slot(sl_idx as u32);
                        } else {
                            let rollback_len = prompt_len - spec.rollback_tokens;
                            match engine.truncate_slot_no_dfl(sl_idx as u32, rollback_len) {
                                Ok(()) => {
                                    let eff_max = spec
                                        .cascade_max_tokens
                                        .min(max_ctx.saturating_sub(rollback_len + 2))
                                        .max(1);
                                    slots[sl_idx] = Some(GlimmerSlotState::CascadeDecoding {
                                        tx,
                                        prompt_tokens_len: prompt_len,
                                        radix_matched_tokens,
                                        max_tokens: eff_max,
                                        next_tok: spec.open_self_msg_token,
                                        emitted: 0,
                                        raw_tokens: Vec::with_capacity(eff_max.min(256)),
                                        spec,
                                        s1_result: res,
                                        s1_latency_ms: s1_ms,
                                        start_time,
                                        _guard,
                                    });
                                }
                                Err(err) => {
                                    metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                                    let _ = spec.reply_tx.send(Err(err.to_string()));
                                    let _ = engine.reset_slot(sl_idx as u32);
                                }
                            }
                        }
                    }
                }
                Err(err) => {
                    let msg = err.to_string();
                    for &sl_idx in &packed_slots {
                        if let Some(GlimmerSlotState::Deciding { spec, .. }) = slots[sl_idx].take() {
                            metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                            let _ = spec.reply_tx.send(Err(msg.clone()));
                        }
                        let _ = engine.reset_slot(sl_idx as u32);
                    }
                    break;
                }
            }
        }
        if slots
            .iter()
            .any(|s| matches!(s, Some(GlimmerSlotState::Deciding { .. })))
        {
            any_deciding_active = true;
        }

        // Interleaved chunked prefill: bound prefill chunks per decode tick when slots are already
        // decoding so large arrival bursts do not stall active streams, while still admitting rapidly.
        let currently_decoding = slots
            .iter()
            .filter(|s| {
                matches!(
                    s,
                    Some(GlimmerSlotState::Decoding { .. } | GlimmerSlotState::CascadeDecoding { .. })
                )
            })
            .count();
        let prefill_budget = if currently_decoding == 0 { 16usize } else { 4usize };
        let mut prefill_ran = 0usize;
        let mut any_prefilling = false;
        for slot_idx in 0..max_slots {
            let is_prefill = matches!(slots[slot_idx], Some(GlimmerSlotState::Prefilling { .. }));
            if !is_prefill {
                continue;
            }
            if prefill_ran >= prefill_budget {
                any_prefilling = true;
                continue;
            }
            prefill_ran += 1;
            let Some(GlimmerSlotState::Prefilling {
                tx,
                prompt_tokens,
                images,
                cached_tokens,
                cursor,
                max_tokens,
                policy,
                sampling,
                mut sampler,
                mut grammar,
                preserve_special_tags,
                stop_sequences,
                start_time,
                _guard,
            }) = slots[slot_idx].take()
            else {
                unreachable!()
            };

            let will_finish_prefill = cursor + engine.options().max_tok >= prompt_tokens.len();
            let first_mask = if will_finish_prefill {
                grammar.as_ref().and_then(|g| g.current_mask())
            } else {
                None
            };
            if let Some(ref mask_words) = first_mask {
                if !sampling.has_penalties() {
                    if let Err(err) = engine.set_logit_mask(slot_idx as u32, mask_words) {
                        metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                        let _ = tx.send(StreamEvent::Error(err.to_string()));
                        let _ = engine.reset_slot(slot_idx as u32);
                        continue;
                    }
                }
            }
            let gpu_sample_first =
                will_finish_prefill && !sampling.has_penalties() && (!sampling.is_greedy() || first_mask.is_some());
            let sp_first = if gpu_sample_first {
                Some(loopy_cuda::glimmer::GlmSampleParam {
                    temp: if sampling.is_greedy() { 0.0 } else { sampling.temperature },
                    top_p: sampling.top_p,
                    min_p: sampling.min_p,
                    top_k: sampling.top_k as u32,
                    rng_u: if sampling.is_greedy() {
                        0.0
                    } else {
                        sampler.next_uniform_f32()
                    },
                    has_mask: u32::from(first_mask.is_some()),
                    mask_slot: slot_idx as u32,
                })
            } else {
                None
            };

            match engine.prefill_slot_chunk_sampled(
                slot_idx as u32,
                &prompt_tokens,
                cursor,
                &images,
                sp_first.as_ref(),
            ) {
                Ok((new_cursor, None)) => {
                    if let Ok((u, m, ev, pr)) = engine.host_kv_stats() {
                        metrics.update_host_kv(u, m, ev, pr);
                    }
                    any_prefilling = true;
                    slots[slot_idx] = Some(GlimmerSlotState::Prefilling {
                        tx,
                        prompt_tokens,
                        images,
                        cached_tokens,
                        cursor: new_cursor,
                        max_tokens,
                        policy,
                        sampling,
                        sampler,
                        grammar,
                        preserve_special_tags,
                        stop_sequences,
                        start_time,
                        _guard,
                    });
                }
                Ok((new_cursor, Some(device_first))) => {
                    if let Ok((u, m, ev, pr)) = engine.host_kv_stats() {
                        metrics.update_host_kv(u, m, ev, pr);
                    }
                    let ttft_ms = start_time.elapsed().as_secs_f64() * 1000.0;
                    let chunk_len = new_cursor - cursor;
                    let first_tok = if !sampling.has_penalties() && (sampling.is_greedy() || gpu_sample_first) {
                        device_first
                    } else {
                        match engine.read_last_logits_into((chunk_len - 1) as u32, &mut logits_scratch) {
                            Ok(()) => {
                                if let Some(ref mask_words) = first_mask {
                                    apply_bitmask_to_logits(&mut logits_scratch, mask_words);
                                }
                                sampler.sample_with_history(&logits_scratch, &prompt_tokens)
                            }
                            Err(err) => {
                                metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                                let _ = tx.send(StreamEvent::Error(err.to_string()));
                                let _ = engine.reset_slot(slot_idx as u32);
                                continue;
                            }
                        }
                    };

                    let prompt_len = prompt_tokens.len();
                    if stop_ids.contains(&first_tok) && !policy.suppress_stop(0) {
                        metrics.record_completion(prompt_len, 0, ttft_ms, 0.0);
                        let _ = tx.send(StreamEvent::Done {
                            finish_reason: StopReason::Eos,
                            prompt_tokens: prompt_len,
                            cached_tokens,
                            completion_tokens: 0,
                            ttft_ms,
                            decode_tok_s: 0.0,
                            stop_sequence: None,
                        });
                        let _ = engine.reset_slot(slot_idx as u32);
                        continue;
                    }
                    if let Some(ref mut g) = grammar {
                        g.advance_token(first_tok);
                    }

                    let mut decoder = tokenizer.stream_decoder(!preserve_special_tags);
                    let mut stop_buf = StopBuffer::new(stop_sequences);
                    let piece = decoder.push(first_tok);
                    let mut stopped: Option<String> = None;
                    if !piece.is_empty() {
                        let (emit, hit) = stop_buf.push(&piece);
                        if !emit.is_empty() {
                            let _ = tx.send(StreamEvent::Delta(emit));
                        }
                        if !policy.suppress_stop(0) {
                            stopped = hit;
                        }
                    }

                    if max_tokens <= 1 || stopped.is_some() || tx.is_closed() {
                        let stopped = flush_glimmer_stream(&tx, &mut decoder, &mut stop_buf, stopped);
                        let reason = if stopped.is_some() {
                            StopReason::Stop
                        } else {
                            StopReason::Length
                        };
                        metrics.record_completion(prompt_len, 1, ttft_ms, 0.0);
                        let _ = tx.send(StreamEvent::Done {
                            finish_reason: reason,
                            prompt_tokens: prompt_len,
                            cached_tokens,
                            completion_tokens: 1,
                            ttft_ms,
                            decode_tok_s: 0.0,
                            stop_sequence: stopped,
                        });
                        let _ = engine.reset_slot(slot_idx as u32);
                        continue;
                    }

                    let mut history = prompt_tokens;
                    history.push(first_tok);
                    slots[slot_idx] = Some(GlimmerSlotState::Decoding {
                        tx,
                        prompt_tokens_len: prompt_len,
                        cached_tokens,
                        max_tokens,
                        policy,
                        sampling,
                        sampler,
                        grammar,
                        history,
                        next_tok: first_tok,
                        emitted: 1,
                        decoder,
                        stop_buf,
                        ttft_ms,
                        decode_start: Instant::now(),
                        _guard,
                    });
                }
                Err(err) => {
                    metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                    let _ = tx.send(StreamEvent::Error(err.to_string()));
                    let _ = engine.reset_slot(slot_idx as u32);
                }
            }
        }

        // Collect all Decoding slots for a single GPU decode launch (`step_batch_spec_auto` for C<=16,
        // `step_batch_sampled` for C>16).
        batch_slots.clear();
        batch_in_toks.clear();
        batch_rooms.clear();
        batch_sample_params.clear();
        let mut any_gpu_sample = false;
        let mut any_has_penalties = false;
        for (slot_idx, slot_opt) in slots.iter_mut().enumerate() {
            match slot_opt {
                Some(GlimmerSlotState::Decoding {
                    next_tok,
                    sampling,
                    sampler,
                    emitted,
                    max_tokens,
                    ..
                }) => {
                    batch_slots.push(slot_idx as u32);
                    batch_in_toks.push(*next_tok);
                    batch_rooms.push(max_tokens.saturating_sub(*emitted).max(1));
                    if sampling.has_penalties() {
                        any_has_penalties = true;
                    }
                    if !sampling.is_greedy() && !sampling.has_penalties() {
                        any_gpu_sample = true;
                        batch_sample_params.push(loopy_cuda::glimmer::GlmSampleParam {
                            temp: sampling.temperature,
                            top_p: sampling.top_p,
                            min_p: sampling.min_p,
                            top_k: sampling.top_k as u32,
                            rng_u: sampler.next_uniform_f32(),
                            has_mask: 0,
                            mask_slot: 0,
                        });
                    } else {
                        batch_sample_params.push(loopy_cuda::glimmer::GlmSampleParam::default());
                    }
                }
                Some(GlimmerSlotState::CascadeDecoding {
                    next_tok,
                    emitted,
                    max_tokens,
                    ..
                }) => {
                    batch_slots.push(slot_idx as u32);
                    batch_in_toks.push(*next_tok);
                    batch_rooms.push(max_tokens.saturating_sub(*emitted).max(1));
                    batch_sample_params.push(loopy_cuda::glimmer::GlmSampleParam::default());
                }
                _ => {}
            }
        }

        if batch_slots.is_empty() {
            if any_prefilling || any_deciding_active || !pending.is_empty() {
                continue;
            }
            break;
        }

        let use_batch_spec = draft_len > 0
            && batch_spec_max_c > 0
            && batch_slots.len() <= batch_spec_max_c
            && !any_has_penalties
            && batch_rooms.iter().any(|&r| r > 1);

        if !use_batch_spec {
            for (bi, &sl_u32) in batch_slots.iter().enumerate() {
                if let Some(GlimmerSlotState::Decoding {
                    sampling,
                    grammar: Some(ref g),
                    ..
                }) = slots[sl_u32 as usize].as_ref()
                {
                    if !sampling.has_penalties() {
                        if let Some(mask_words) = g.current_mask() {
                            if engine.set_logit_mask(bi as u32, &mask_words).is_ok() {
                                batch_sample_params[bi].has_mask = 1;
                                batch_sample_params[bi].mask_slot = bi as u32;
                                any_gpu_sample = true;
                            }
                        }
                    }
                }
            }
        }

        let sp_slice = if any_gpu_sample {
            Some(batch_sample_params.as_slice())
        } else {
            None
        };

        let step_res: Result<(), loopy_engine::EngineError> = if use_batch_spec {
            let histories: Vec<&[u32]> = batch_slots
                .iter()
                .map(|&sl| match slots[sl as usize].as_ref() {
                    Some(GlimmerSlotState::Decoding { history, .. }) => history.as_slice(),
                    _ => &[][..],
                })
                .collect();
            let slot_grammars: Vec<Option<&JsonGrammarSession>> = batch_slots
                .iter()
                .map(|&sl| match slots[sl as usize].as_ref() {
                    Some(GlimmerSlotState::Decoding {
                        grammar: Some(ref g),
                        ..
                    }) => Some(g),
                    _ => None,
                })
                .collect();
            engine.step_batch_spec_auto_with_masks(
                &batch_slots,
                &batch_in_toks,
                &histories,
                &batch_rooms,
                sp_slice,
                draft_len,
                |bi, drafts| match slot_grammars[bi] {
                    Some(g) => g.prepare_speculative_chain(drafts),
                    None => (drafts.len(), Vec::new()),
                },
                &mut batch_spec_out,
            )
        } else {
            engine.step_batch_sampled(&batch_slots, &batch_in_toks, sp_slice, &mut batch_out_toks)
        };

        match step_res {
            Ok(()) => {
                for (bi, &slot_u32) in batch_slots.iter().enumerate() {
                    let slot_idx = slot_u32 as usize;
                    match slots[slot_idx].take() {
                        Some(GlimmerSlotState::CascadeDecoding {
                            tx,
                            prompt_tokens_len,
                            radix_matched_tokens,
                            max_tokens,
                            next_tok: _,
                            mut emitted,
                            mut raw_tokens,
                            spec,
                            s1_result,
                            s1_latency_ms,
                            start_time,
                            _guard,
                        }) => {
                            let single_fb: [u32; 1];
                            let emitted_seq: &[u32] = if use_batch_spec {
                                batch_spec_out[bi].as_slice()
                            } else {
                                single_fb = [batch_out_toks[bi]];
                                &single_fb
                            };
                            let mut last_tok = 0u32;
                            let mut done = false;
                            for &tok in emitted_seq {
                                if stop_ids.contains(&tok) {
                                    done = true;
                                    break;
                                }
                                emitted += 1;
                                raw_tokens.push(tok);
                                last_tok = tok;
                                if emitted >= max_tokens || tx.is_closed() {
                                    done = true;
                                    break;
                                }
                            }
                            if done {
                                let total_ms = start_time.elapsed().as_secs_f64() * 1000.0;
                                let decode_secs = ((total_ms - s1_latency_ms) / 1000.0).max(0.0);
                                let decode_tok_s = if decode_secs > 0.0 && emitted > 1 {
                                    ((emitted - 1) as f64) / decode_secs
                                } else {
                                    0.0
                                };
                                metrics.record_completion(
                                    prompt_tokens_len,
                                    emitted,
                                    s1_latency_ms,
                                    decode_tok_s,
                                );
                                let n_lab = spec.labels.len();
                                let s1_idx =
                                    (s1_result.best_label as usize).min(n_lab.saturating_sub(1));
                                let s1_conf = s1_result.norm_probs[s1_idx];
                                let (final_idx, parsed_ok, reasoning, rationale) =
                                    parse_system2_cascade_output(
                                        tokenizer,
                                        &raw_tokens,
                                        &spec.labels,
                                        s1_idx,
                                    );
                                let _ = spec.reply_tx.send(Ok(DecisionResultPayload {
                                    decision_index: final_idx,
                                    confidence: s1_result.norm_probs[final_idx],
                                    norm_probs: s1_result.norm_probs[..n_lab].to_vec(),
                                    raw_probs: s1_result.raw_probs[..n_lab].to_vec(),
                                    label_mass: s1_result.label_mass,
                                    vocab_entropy: s1_result.vocab_entropy,
                                    label_entropy: s1_result.label_entropy,
                                    top_vocab_token: s1_result.top_vocab_token,
                                    top_vocab_prob: s1_result.top_vocab_prob,
                                    system1_index: s1_idx,
                                    system1_confidence: s1_conf,
                                    system2_parsed: parsed_ok,
                                    tier: "system2_cascade",
                                    system2_reasoning: reasoning,
                                    system2_rationale: rationale,
                                    prompt_tokens: prompt_tokens_len,
                                    cached_tokens: radix_matched_tokens,
                                    completion_tokens: emitted,
                                    latency_ms: total_ms,
                                    system1_latency_ms: s1_latency_ms,
                                }));
                                let _ = engine.reset_slot(slot_u32);
                            } else {
                                slots[slot_idx] = Some(GlimmerSlotState::CascadeDecoding {
                                    tx,
                                    prompt_tokens_len,
                                    radix_matched_tokens,
                                    max_tokens,
                                    next_tok: last_tok,
                                    emitted,
                                    raw_tokens,
                                    spec,
                                    s1_result,
                                    s1_latency_ms,
                                    start_time,
                                    _guard,
                                });
                            }
                            continue;
                        }
                        Some(GlimmerSlotState::Decoding {
                            tx,
                            prompt_tokens_len,
                            cached_tokens,
                            max_tokens,
                            policy,
                            sampling,
                            mut sampler,
                            mut grammar,
                            mut history,
                            next_tok: _,
                            mut emitted,
                            mut decoder,
                            mut stop_buf,
                            ttft_ms,
                            decode_start,
                            _guard,
                        }) => {
                            let single_fallback: [u32; 1];
                            let emitted_seq: &[u32] = if use_batch_spec {
                                batch_spec_out[bi].as_slice()
                            } else if !sampling.has_penalties() {
                                single_fallback = [batch_out_toks[bi]];
                                &single_fallback
                            } else {
                                match engine.read_last_logits_into(bi as u32, &mut logits_scratch) {
                                    Ok(()) => {
                                        if let Some(mask_words) =
                                            grammar.as_ref().and_then(|g| g.current_mask())
                                        {
                                            apply_bitmask_to_logits(&mut logits_scratch, &mask_words);
                                        }
                                        single_fallback = [
                                            sampler.sample_with_history(&logits_scratch, &history),
                                        ];
                                        &single_fallback
                                    }
                                    Err(err) => {
                                        metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                                        let _ = tx.send(StreamEvent::Error(err.to_string()));
                                        let _ = engine.reset_slot(slot_u32);
                                        continue;
                                    }
                                }
                            };

                            let mut last_tok = 0u32;
                            let mut finished_reason: Option<(StopReason, Option<String>)> = None;
                            for &tok in emitted_seq {
                                if stop_ids.contains(&tok) && !policy.suppress_stop(emitted) {
                                    let stopped =
                                        flush_glimmer_stream(&tx, &mut decoder, &mut stop_buf, None);
                                    let reason = if stopped.is_some() {
                                        StopReason::Stop
                                    } else {
                                        StopReason::Eos
                                    };
                                    finished_reason = Some((reason, stopped));
                                    break;
                                }
                                if let Some(ref mut g) = grammar {
                                    g.advance_token(tok);
                                }

                                emitted += 1;
                                history.push(tok);
                                last_tok = tok;
                                let piece = decoder.push(tok);
                                let mut stopped: Option<String> = None;
                                if !piece.is_empty() {
                                    let (emit, hit) = stop_buf.push(&piece);
                                    if !emit.is_empty() {
                                        let _ = tx.send(StreamEvent::Delta(emit));
                                    }
                                    if !policy.suppress_stop(emitted.saturating_sub(1)) {
                                        stopped = hit;
                                    }
                                }

                                if emitted >= max_tokens || stopped.is_some() || tx.is_closed() {
                                    let stopped = flush_glimmer_stream(
                                        &tx,
                                        &mut decoder,
                                        &mut stop_buf,
                                        stopped,
                                    );
                                    let reason = if stopped.is_some() {
                                        StopReason::Stop
                                    } else {
                                        StopReason::Length
                                    };
                                    finished_reason = Some((reason, stopped));
                                    break;
                                }
                            }

                            if let Some((reason, stopped)) = finished_reason {
                                let decode_secs = decode_start.elapsed().as_secs_f64();
                                let decode_tok_s = if decode_secs > 0.0 && emitted > 1 {
                                    ((emitted - 1) as f64) / decode_secs
                                } else {
                                    0.0
                                };
                                metrics.record_completion(
                                    prompt_tokens_len,
                                    emitted,
                                    ttft_ms,
                                    decode_tok_s,
                                );
                                let _ = tx.send(StreamEvent::Done {
                                    finish_reason: reason,
                                    prompt_tokens: prompt_tokens_len,
                                    cached_tokens,
                                    completion_tokens: emitted,
                                    ttft_ms,
                                    decode_tok_s,
                                    stop_sequence: stopped,
                                });
                                let _ = engine.reset_slot(slot_u32);
                            } else {
                                slots[slot_idx] = Some(GlimmerSlotState::Decoding {
                                    tx,
                                    prompt_tokens_len,
                                    cached_tokens,
                                    max_tokens,
                                    policy,
                                    sampling,
                                    sampler,
                                    grammar,
                                    history,
                                    next_tok: last_tok,
                                    emitted,
                                    decoder,
                                    stop_buf,
                                    ttft_ms,
                                    decode_start,
                                    _guard,
                                });
                            }
                        }
                        other => {
                            slots[slot_idx] = other;
                        }
                    }
                }
            }
            Err(err) => {
                let msg = err.to_string();
                for (slot_idx, slot_opt) in slots.iter_mut().enumerate() {
                    if let Some(st) = slot_opt.take() {
                        metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                        match st {
                            GlimmerSlotState::Prefilling { tx, .. }
                            | GlimmerSlotState::Decoding { tx, .. } => {
                                let _ = tx.send(StreamEvent::Error(msg.clone()));
                            }
                            GlimmerSlotState::Deciding { spec, .. }
                            | GlimmerSlotState::CascadeDecoding { spec, .. } => {
                                let _ = spec.reply_tx.send(Err(msg.clone()));
                            }
                        }
                        let _ = engine.reset_slot(slot_idx as u32);
                    }
                }
            }
        }
    }
}

#[cfg(not(target_os = "macos"))]
/// Spawns the dedicated Fast Decision Brain worker (SenseNova-Decision-4B) with dynamic
/// micro-batching so concurrent `/v1/decisions`, `/v1/moderations`, and `/v1/rerank` calls
/// pack into ONE 32-layer ragged GPU forward pass (`C = 1..max_batch`).
pub fn spawn_qwen35_decision_worker(
    mut engine: CudaQwen35DecisionEngine,
    max_batch: usize,
    metrics: Arc<ServerMetrics>,
) -> mpsc::Sender<FastDecisionJob> {
    let (tx, rx) = mpsc::channel::<FastDecisionJob>();
    let batch_cap = max_batch.max(1);
    let wait_us: u64 = std::env::var("LOOPY_DECISION_BATCH_WAIT_US")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(500);

    std::thread::Builder::new()
        .name("loopy-qwen35-decision".to_string())
        .spawn(move || {
            let mut pending: VecDeque<FastDecisionJob> = VecDeque::new();
            loop {
                let first = match pending.pop_front() {
                    Some(j) => j,
                    None => match rx.recv() {
                        Ok(j) => j,
                        Err(_) => break,
                    },
                };

                let mut jobs: Vec<FastDecisionJob> = vec![first];
                let mut total_items: usize = jobs[0].inputs.len();

                // Drain immediately available jobs first.
                while total_items < batch_cap {
                    if let Some(next) = pending.pop_front() {
                        if total_items + next.inputs.len() > batch_cap && !jobs.is_empty() {
                            pending.push_front(next);
                            break;
                        }
                        total_items += next.inputs.len();
                        jobs.push(next);
                        continue;
                    }
                    match rx.try_recv() {
                        Ok(next) => {
                            if total_items + next.inputs.len() > batch_cap && !jobs.is_empty() {
                                pending.push_back(next);
                                break;
                            }
                            total_items += next.inputs.len();
                            jobs.push(next);
                        }
                        Err(_) => break,
                    }
                }

                // Short coalescing window when under batch_cap so concurrent HTTP bursts pack together.
                if wait_us > 0 && batch_cap > 1 && total_items < batch_cap && pending.is_empty() {
                    let deadline = Instant::now() + Duration::from_micros(wait_us);
                    while total_items < batch_cap {
                        let now = Instant::now();
                        if now >= deadline {
                            break;
                        }
                        match rx.recv_timeout(deadline - now) {
                            Ok(next) => {
                                if total_items + next.inputs.len() > batch_cap && !jobs.is_empty() {
                                    pending.push_back(next);
                                    break;
                                }
                                total_items += next.inputs.len();
                                jobs.push(next);
                            }
                            Err(mpsc::RecvTimeoutError::Timeout) => break,
                            Err(mpsc::RecvTimeoutError::Disconnected) => break,
                        }
                    }
                }

                // Pack all inputs from coalesced jobs into ONE GPU `decide_batch` pass!
                let mut packed = Vec::with_capacity(total_items);
                let mut counts = Vec::with_capacity(jobs.len());
                for j in &mut jobs {
                    counts.push(j.inputs.len());
                    packed.append(&mut j.inputs);
                }

                metrics
                    .decision_fast_batches_total
                    .fetch_add(1, Ordering::Relaxed);
                metrics
                    .decision_fast_batch_items_total
                    .fetch_add(packed.len() as u64, Ordering::Relaxed);
                metrics
                    .decision_fast_requests_total
                    .fetch_add(packed.len() as u64, Ordering::Relaxed);

                match engine.decide_batch(&packed) {
                    Ok(mut all_outputs) => {
                        let mut drain = all_outputs.drain(..);
                        for (job, cnt) in jobs.into_iter().zip(counts.into_iter()) {
                            let slice: Vec<Qwen35DecisionOutput> =
                                drain.by_ref().take(cnt).collect();
                            let _ = job.reply_tx.send(Ok(slice));
                        }
                    }
                    Err(e) => {
                        let msg = format!("Qwen3.5 decision engine error: {e}");
                        for job in jobs {
                            let _ = job.reply_tx.send(Err(msg.clone()));
                        }
                    }
                }
            }
        })
        .expect("failed to spawn loopy-qwen35-decision worker thread");

    tx
}

#[cfg(test)]
mod tests {
    use super::parse_system2_cascade_text;

    #[test]
    fn parses_system2_codebook_and_longest_label_fallbacks() {
        let labels = vec![
            "PASS".to_string(),
            "REJECT".to_string(),
            "REJECT_FRAUD".to_string(),
            "GRAY_REVIEW".to_string(),
        ];

        // 1. Standard codebook output with self-reasoning + rationale (`C | ...`)
        let raw_c = "<|start|>assistant to=self<|message|>Image 3 embeds a casino WeChat banner.<|eom|><|start|>assistant to=user<|message|>C | Unlicensed gambling banner in image 3";
        let (idx, ok, reasoning, rationale) = parse_system2_cascade_text(raw_c, &labels, 0);
        assert_eq!(idx, 2);
        assert!(ok);
        assert_eq!(
            reasoning.as_deref(),
            Some("Image 3 embeds a casino WeChat banner.")
        );
        assert_eq!(
            rationale.as_deref(),
            Some("Unlicensed gambling banner in image 3")
        );

        // 2. Word starting with 'A' ("After reviewing...") must NOT falsely match option A;
        //    longest label `REJECT_FRAUD` must win over `REJECT`.
        let raw_word = "<|start|>assistant to=self<|message|>Check policy 2.1.<|eom|><|start|>assistant to=user<|message|>After reviewing the claim, verdict is REJECT_FRAUD.";
        let (idx2, ok2, _, rat2) = parse_system2_cascade_text(raw_word, &labels, 0);
        assert_eq!(idx2, 2);
        assert!(ok2);
        assert!(rat2.unwrap().contains("REJECT_FRAUD"));

        // 3. Truncated cascade before `to=user` falls back cleanly to System-1 index while preserving partial reasoning.
        let raw_trunc = "<|start|>assistant to=self<|message|>Still analyzing clause 4...";
        let (idx3, ok3, reasoning3, rat3) = parse_system2_cascade_text(raw_trunc, &labels, 3);
        assert_eq!(idx3, 3);
        assert!(!ok3);
        assert_eq!(reasoning3.as_deref(), Some("Still analyzing clause 4..."));
        assert!(rat3.is_none());
    }
}
