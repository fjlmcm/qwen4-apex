pub mod assistant;
pub mod batch;
pub mod gemma4;
pub mod glimmer;
pub mod glimmer_vision;
pub mod inkling2;
pub mod inkling2_batch;
pub mod inkling2_dspark;
pub mod inkling2_prefill;
pub mod inkling2_weights;
pub mod kv_cache;
pub mod qwen35_decision;
pub mod qwen35_weights;
pub mod qwen4;
pub mod qwen4_audio;
pub mod qwen4_batch;
pub mod qwen4_dflash;
pub mod qwen4_paged_kv;
pub mod qwen4_tp;
pub mod qwen4_vision;
pub mod qwen4_weights;
pub mod weights;

pub type PipelineCache = loopy_cuda::CudaDevice;

pub use assistant::{
    Gemma4Assistant, DEFAULT_MTP_DRAFT_CONF, DEFAULT_MTP_K_MAX, MAX_ASSISTANT_DRAFT_LEN,
};
pub use batch::{
    BatchEngineConfig, BatchGemma4Engine, BatchRunStats, BatchStepOutput, BatchStreamOutput,
    MAX_BATCH_SEQS,
};
pub use gemma4::{EngineConfig, ForwardWindowOutput, Gemma4Engine, PrefillOutput, SamplingMode};
pub use glimmer::{
    draft_tree as glimmer_draft_tree, lookup_continuation as glimmer_lookup_continuation,
    parse_glimmer_lora_spec, CudaGlimmerEngine, GlimmerCudaOptions, GlimmerDecideSlotInput,
    GlimmerLoraSpec, GlimmerRunStats,
};
pub use glimmer_vision::CudaGlimmerVision;
pub use inkling2::{CudaInkling2Engine, INKLING2_MAX_WINDOW};
pub use inkling2_batch::{BatchInkling2Engine, INKLING2_MAX_BATCH_SEQS};
pub use inkling2_dspark::{
    dspark_policy_from_env, dspark_policy_from_env_with, generate_dspark, generate_dspark_with,
    warmup_dspark, CudaDSparkDrafter, DSparkCudaOptions, DSparkRunStats,
};
pub use inkling2_prefill::{Inkling2FastPrefill, Inkling2PrefillSlot};
pub use inkling2_weights::{
    Inkling2LayerWeights, Inkling2LoopWeights, Inkling2RepackMode, Inkling2Weights,
};
pub use kv_cache::{BatchedKvCache, KvCache, DEFAULT_SWA_SLACK};
pub use qwen35_decision::{
    CudaQwen35DecisionEngine, Qwen35DecisionInput, Qwen35DecisionOutput, Qwen35DecisionTaskKind,
};
pub use qwen35_weights::{Qwen35DecisionWeights, Qwen35ScalarHeadWeights};
pub use qwen4::{CudaQwen4Engine, UnifiedMtpStepResult};
pub use qwen4_batch::{
    BatchMtpMode, BatchMtpStepOutput, BatchQwen4Engine, BatchSpecVerifyOutput, Qwen4BatchOptions,
    Qwen4DecideSlotInput, QWEN4_BATCH_MTP_MAX_K, QWEN4_BATCH_MTP_MAX_SLOTS,
    QWEN4_BATCH_SPEC_MAX_CHECKPOINTS, QWEN4_MAX_BATCH_SEQS,
};
pub use qwen4_paged_kv::{
    Qwen4KvBits, Qwen4PagedQsaPool, Qwen4PrefixCache, Qwen4PrefixCacheTelemetry,
    Qwen4PrefixHitTier, Qwen4PrefixSnapshot,
};
pub use qwen4_dflash::{
    generate_qwen4_dflash2, generate_qwen4_dflash2_with_vision,
    generate_qwen4_dflash2_with_vision_and_grammar,
    generate_qwen4_dflash2_with_vision_and_grammar_and_policy,
    select_ragged_batch_drafts_by_survival, warmup_qwen4_dflash2, CudaQwen4DFlash2Drafter,
    Q4DFlashDebugOut, Q4DFlashOptions, Q4DFlashRunStats, SpecGrammarHook,
    QWEN4_BATCH_DFLASH_MAX_SLOTS,
};
pub use qwen4_audio::CudaQwen4Audio;
pub use qwen4_tp::{
    can_tp2_symmetric, make_tp2_local_config, Qwen4TpPeer, Qwen4TpPeerLayer, Qwen4TpPeerShexp,
    Qwen4TpScratch, TpSingleGdnMode,
};
pub use qwen4_vision::CudaQwen4Vision;
pub use qwen4_weights::Qwen4Weights;
pub use weights::{AssistantWeights, LoadOptions, ModelWeights};
