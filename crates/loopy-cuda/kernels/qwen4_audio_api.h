#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Q4AudContext Q4AudContext;

typedef struct Q4AudDesc {
    uint32_t n_layers;         // 32
    uint32_t d_model;          // 1280
    uint32_t n_heads;          // 20
    uint32_t head_dim;         // 64
    uint32_t ffn_dim;          // 5120
    uint32_t ds_hidden;        // 480
    uint32_t num_mel_bins;     // 128
    uint32_t n_window;         // 50
    uint32_t n_window_infer;   // 800
    uint32_t output_dim;       // 2048
    uint32_t proj_hidden;      // 4096
    uint32_t llm_dim;          // 2048
    uint32_t max_mel_frames;   // e.g. 6000 (60 seconds @ 100 Hz)
    float proj_res_alpha;
    float proj_rms_scale;
} Q4AudDesc;

enum Q4AudMatKind {
    Q4A_MAT_CONV_OUT  = 0,  // [1280, 7680] bf16
    Q4A_MAT_QKV       = 1,  // [3840, 1280] bf16 (per-layer)
    Q4A_MAT_OUT       = 2,  // [1280, 1280] bf16 (per-layer)
    Q4A_MAT_FC1       = 3,  // [5120, 1280] bf16 (per-layer)
    Q4A_MAT_FC2       = 4,  // [1280, 5120] bf16 (per-layer)
    Q4A_MAT_PROJ1     = 5,  // [1280, 1280] bf16
    Q4A_MAT_PROJ2     = 6,  // [2048, 1280] bf16
    Q4A_MAT_P_FC1     = 7,  // [4096, 2048] bf16
    Q4A_MAT_P_FC2     = 8,  // [2048, 4096] bf16
};

enum Q4AudF32Kind {
    Q4A_F32_CONV1_W    = 0,  // [480, 1, 3, 3] f32
    Q4A_F32_CONV1_B    = 1,  // [480] f32
    Q4A_F32_CONV2_W    = 2,  // [480, 480, 3, 3] f32
    Q4A_F32_CONV2_B    = 3,  // [480] f32
    Q4A_F32_CONV3_W    = 4,  // [480, 480, 3, 3] f32
    Q4A_F32_CONV3_B    = 5,  // [480] f32
    Q4A_F32_LN1_W      = 6,  // [1280] (per-layer)
    Q4A_F32_LN1_B      = 7,  // [1280] (per-layer)
    Q4A_F32_QKV_B      = 8,  // [3840] (per-layer)
    Q4A_F32_OUT_B      = 9,  // [1280] (per-layer)
    Q4A_F32_LN2_W      = 10, // [1280] (per-layer)
    Q4A_F32_LN2_B      = 11, // [1280] (per-layer)
    Q4A_F32_FC1_B      = 12, // [5120] (per-layer)
    Q4A_F32_FC2_B      = 13, // [1280] (per-layer)
    Q4A_F32_LN_POST_W  = 14, // [1280]
    Q4A_F32_LN_POST_B  = 15, // [1280]
    Q4A_F32_PROJ1_B    = 16, // [1280]
    Q4A_F32_PROJ2_B    = 17, // [2048]
    Q4A_F32_P_IN_NORM  = 18, // [2048]
    Q4A_F32_P_FC1_B    = 19, // [4096]
    Q4A_F32_P_FC2_B    = 20, // [2048]
    Q4A_F32_P_OUT_NORM = 21, // [2048]
};

int32_t loopy_q4a_audio_create(Q4AudContext** out, const Q4AudDesc* desc);
void loopy_q4a_audio_destroy(Q4AudContext* ctx);
uint64_t loopy_q4a_audio_vram_bytes(const Q4AudContext* ctx);

int32_t loopy_q4a_audio_upload_bf16(
    Q4AudContext* ctx, uint32_t kind, uint32_t layer, const uint16_t* data, uint64_t count
);
int32_t loopy_q4a_audio_upload_f32(
    Q4AudContext* ctx, uint32_t kind, uint32_t layer, const float* data, uint64_t count
);

// Encodes one 128-bin log-mel spectrogram [128, n_mel_frames] (row-major by mel bin, matching HF)
// into [n_out_tokens, llm_dim] F32 audio embeddings ready for Qwen4 <|audio_pad|> injection!
int32_t loopy_q4a_audio_encode(
    Q4AudContext* ctx,
    const float* mel_128_by_t,
    uint32_t n_mel_frames,
    float* out_embeds_f32,
    uint32_t* out_n_tokens
);

#ifdef __cplusplus
}
#endif
