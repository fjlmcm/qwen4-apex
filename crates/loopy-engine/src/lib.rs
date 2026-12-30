pub mod error;
pub mod glimmer_mm;
pub mod glimmer_spec;
pub mod profiler;
pub mod qwen4_audio_fe;
pub mod qwen4_mm;
pub mod qwen4_spec_policy;
pub mod speculative;

#[cfg(target_os = "macos")]
pub mod assistant;
#[cfg(target_os = "macos")]
pub mod batch;
#[cfg(target_os = "macos")]
pub mod gemma4;
#[cfg(target_os = "macos")]
pub mod kv_cache;
#[cfg(target_os = "macos")]
pub mod kv_offload;
#[cfg(target_os = "macos")]
pub mod weights;
#[cfg(target_os = "macos")]
pub mod inkling2;
#[cfg(target_os = "macos")]
pub mod inkling2_batch;
#[cfg(target_os = "macos")]
pub mod inkling2_dspark;
#[cfg(target_os = "macos")]
pub mod inkling2_weights;
#[cfg(target_os = "macos")]
pub mod qwen4;
#[cfg(target_os = "macos")]
pub mod qwen4_batch;
#[cfg(target_os = "macos")]
pub mod qwen4_weights;

#[cfg(not(target_os = "macos"))]
pub mod cuda;

#[cfg(target_os = "macos")]
pub type Device = loopy_metal::MetalDevice;
#[cfg(not(target_os = "macos"))]
pub type Device = loopy_cuda::CudaDevice;

#[cfg(target_os = "macos")]
pub use assistant::{
    Gemma4Assistant, DEFAULT_MTP_DRAFT_CONF, DEFAULT_MTP_K_MAX, MAX_ASSISTANT_DRAFT_LEN,
};
#[cfg(target_os = "macos")]
pub use batch::{
    BatchEngineConfig, BatchGemma4Engine, BatchRunStats, BatchStepOutput, BatchStreamOutput,
    MAX_BATCH_SEQS,
};
#[cfg(target_os = "macos")]
pub use gemma4::{EngineConfig, ForwardWindowOutput, Gemma4Engine, PrefillOutput, SamplingMode};
#[cfg(target_os = "macos")]
pub use inkling2::MetalInkling2Engine;
#[cfg(target_os = "macos")]
pub use inkling2_batch::BatchInkling2Engine;
#[cfg(target_os = "macos")]
pub use inkling2_dspark::{DSparkWeights, MetalDSparkDrafter};
#[cfg(target_os = "macos")]
pub use inkling2_weights::Inkling2Weights;
#[cfg(target_os = "macos")]
pub use kv_offload::{KvOffloadStats, KvOffloadTarget};
#[cfg(target_os = "macos")]
pub use qwen4::MetalQwen4Engine;
#[cfg(target_os = "macos")]
pub use qwen4_batch::BatchQwen4Engine;
#[cfg(target_os = "macos")]
pub use qwen4_weights::Qwen4Weights;
#[cfg(target_os = "macos")]
pub use kv_cache::{BatchedKvCache, KvCache, DEFAULT_SWA_SLACK};
#[cfg(target_os = "macos")]
pub use weights::{
    AssistantLayerWeights, AssistantWeights, LoadOptions, MainLayerWeights, ModelWeights,
    MoeGateUpWeight, MoeLayerWeights, PackedMoeQ4_0Parts, PackedQ4_0Parts, PackedQ6KParts,
    PleGlobalWeights, PleLayerWeights, QuantWeight,
};

#[cfg(not(target_os = "macos"))]
pub use cuda::{
    dspark_policy_from_env, dspark_policy_from_env_with, generate_dspark, generate_dspark_with,
    generate_qwen4_dflash2, generate_qwen4_dflash2_with_vision,
    generate_qwen4_dflash2_with_vision_and_grammar,
    generate_qwen4_dflash2_with_vision_and_grammar_and_policy, glimmer_draft_tree,
    glimmer_lookup_continuation, parse_glimmer_lora_spec, warmup_dspark, warmup_qwen4_dflash2,
    AssistantWeights, BatchEngineConfig, BatchGemma4Engine, BatchInkling2Engine, BatchMtpMode,
    BatchMtpStepOutput, BatchQwen4Engine, BatchRunStats, BatchSpecVerifyOutput, BatchStepOutput,
    BatchStreamOutput, BatchedKvCache, CudaDSparkDrafter, CudaGlimmerEngine, CudaGlimmerVision,
    CudaInkling2Engine, CudaQwen35DecisionEngine, CudaQwen4Audio, CudaQwen4DFlash2Drafter,
    CudaQwen4Engine, CudaQwen4Vision, DSparkCudaOptions, DSparkRunStats, EngineConfig,
    ForwardWindowOutput, Gemma4Assistant, Gemma4Engine, GlimmerCudaOptions, GlimmerDecideSlotInput,
    GlimmerLoraSpec, GlimmerRunStats, Inkling2RepackMode, Inkling2Weights, KvCache, LoadOptions,
    ModelWeights, PrefillOutput, Q4DFlashDebugOut, Q4DFlashOptions, Q4DFlashRunStats,
    Qwen35DecisionInput, Qwen35DecisionOutput, Qwen35DecisionTaskKind, Qwen35DecisionWeights,
    Qwen35ScalarHeadWeights, Qwen4BatchOptions, Qwen4DecideSlotInput,
    Qwen4KvBits, Qwen4PagedQsaPool, Qwen4PrefixCache, Qwen4PrefixCacheTelemetry,
    Qwen4PrefixHitTier, Qwen4PrefixSnapshot, Qwen4Weights, SamplingMode, SpecGrammarHook,
    UnifiedMtpStepResult, can_tp2_symmetric, make_tp2_local_config,
    select_ragged_batch_drafts_by_survival, DEFAULT_MTP_DRAFT_CONF, DEFAULT_MTP_K_MAX,
    DEFAULT_SWA_SLACK,
    INKLING2_MAX_BATCH_SEQS, INKLING2_MAX_WINDOW, MAX_ASSISTANT_DRAFT_LEN, MAX_BATCH_SEQS,
    QWEN4_BATCH_DFLASH_MAX_SLOTS, QWEN4_BATCH_MTP_MAX_K, QWEN4_BATCH_MTP_MAX_SLOTS,
    QWEN4_BATCH_SPEC_MAX_CHECKPOINTS, QWEN4_MAX_BATCH_SEQS,
};

pub use error::{EngineError, Result};
pub use glimmer_mm::{
    decode_data_url_image, decode_data_url_video, decode_glimmer_rgb, decode_glimmer_rgb_batch,
    decode_glimmer_video_frames_groups, decode_glimmer_video_groups,
    default_glimmer_max_image_tokens, inspect_glimmer_image_tokens, prepare_glimmer_image,
    smart_resize, sparse_window_permutation, GlimmerDecodedRgb, GlimmerImageSpan,
    GlimmerPreparedImage, GlimmerRawImage, GlimmerTemporalPair, GlimmerVideoGroup,
    GlimmerVideoOptions,
};
pub use profiler::{EngineProfile, StageProfile};
pub use qwen4_audio_fe::{
    compute_whisper_log_mel_128, decode_audio_to_16k_mono, decode_data_url_or_base64_audio,
    qwen4_aut_output_tokens, QWEN4_AUDIO_END_ID, QWEN4_AUDIO_PAD_ID, QWEN4_AUDIO_START_ID,
};
pub use qwen4_mm::{
    build_qwen4_mrope_positions, build_qwen4_prefix_cache_key_raw,
    build_qwen4_prefix_cache_key_spans, build_sensenova_video_from_rgb_frames, decode_qwen4_rgb,
    decode_sensenova_video, default_qwen4_max_image_tokens, default_qwen4_max_video_frame_tokens,
    inspect_qwen4_image_tokens, inspect_qwen4_video_frame_tokens, qwen4_media_content_hash,
    qwen4_smart_resize, qwen4_span_content_hash, render_sensenova_video_prompt_block,
    sensenova_video_resize, sensenova_video_tier_frames, Qwen4DecodedRgb, Qwen4ImageSpan,
    Qwen4RawMedia, SenseNovaPreparedVideo, QWEN4_IMAGE_PAD_ID, QWEN4_VIDEO_PAD_ID,
    QWEN4_VISION_END_ID, QWEN4_VISION_START_ID, SENSENOVA_VIDEO_BASE_DURATION_SECS,
    SENSENOVA_VIDEO_BASE_FRAMES, SENSENOVA_VIDEO_MAX_DURATION_SECS, SENSENOVA_VIDEO_MAX_FRAMES,
    SENSENOVA_VIDEO_MAX_PIXELS, SENSENOVA_VIDEO_MAX_TOTAL_TOKENS, SENSENOVA_VIDEO_MIN_PIXELS,
};
pub use speculative::{
    generate_until_with_policy, generate_with_callback, GenerateConfig, GeneratePolicy,
    GenerationOutput, SpecMode, SpecStats, SpeculativeSession, StepTokens, StopReason,
};
