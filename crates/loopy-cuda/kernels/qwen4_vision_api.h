// C ABI for Qwen4-35B-A3B Native Multimodal Vision Encoder & Projector (mmproj-BF16.gguf).
// 27-layer BF16 Tensor-Core ViT (d=1152, heads=16, head_dim=72, ff=4304->4352, patch=16, merge=2x2, out=2048)
// with GPU bicubic RGB8 patchify (static images & 2-frame video tubelets), align_corners=True 2D pos_emb,
// exact Qwen3-VL/Qwen4 Vision 2D RoPE, and head_dim=72 BF16 Tensor-Core FlashAttention-2.
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Q4VisContext Q4VisContext;

typedef struct {
    uint32_t n_layers;      // 27
    uint32_t hidden;        // 1152
    uint32_t ff_raw;        // 4304
    uint32_t ff_pad;        // 4352 (padded to multiple of 64 for MMA GEMM)
    uint32_t n_heads;       // 16
    uint32_t head_dim;      // 72
    uint32_t patch_size;    // 16
    uint32_t merge_size;    // 2
    uint32_t pos_grid;      // 48 (48x48 = 2304)
    uint32_t proj_dim;      // 4608 (1152 * 4)
    uint32_t llm_dim;       // 2048
    uint32_t max_patches;   // e.g. 8192 (2048 merged tokens)
    float ln_eps;           // 1e-6
    float rope_theta;       // 10000.0
} Q4VisDesc;

typedef struct {
    const uint8_t* rgb_t0;  // [orig_h * orig_w * 3] RGB8
    const uint8_t* rgb_t1;  // nullptr for static image, or [orig_h * orig_w * 3] for 2-frame video tubelet
    uint32_t orig_h;
    uint32_t orig_w;
    uint32_t grid_h;        // multiple of 2 (H / 16)
    uint32_t grid_w;        // multiple of 2 (W / 16)
} Q4VisBatchItem;

// Matrix upload IDs (BF16 row-major [rows, cols]):
#define Q4V_MAT_PATCH_STATIC 0u  // [hidden, 768]    (W_p0 + W_p1)
#define Q4V_MAT_PATCH_T0     1u  // [hidden, 768]    (W_p0)
#define Q4V_MAT_PATCH_T1     2u  // [hidden, 768]    (W_p1)
#define Q4V_MAT_QKV          3u  // [3*hidden, hidden]
#define Q4V_MAT_OUT          4u  // [hidden, hidden]
#define Q4V_MAT_FFN_UP       5u  // [ff_pad, hidden]
#define Q4V_MAT_FFN_DN       6u  // [hidden, ff_pad]
#define Q4V_MAT_MM0          7u  // [proj_dim, proj_dim]
#define Q4V_MAT_MM2          8u  // [llm_dim, proj_dim]

// F32 vector upload IDs:
#define Q4V_F32_PATCH_B      0u  // [hidden]
#define Q4V_F32_POS_TABLE    1u  // [pos_grid * pos_grid * hidden]
#define Q4V_F32_LN1_W        2u  // [hidden]
#define Q4V_F32_LN1_B        3u  // [hidden]
#define Q4V_F32_QKV_B        4u  // [3*hidden]
#define Q4V_F32_OUT_B        5u  // [hidden]
#define Q4V_F32_LN2_W        6u  // [hidden]
#define Q4V_F32_LN2_B        7u  // [hidden]
#define Q4V_F32_FFN_UP_B     8u  // [ff_pad]
#define Q4V_F32_FFN_DN_B     9u  // [hidden]
#define Q4V_F32_POST_LN_W    10u // [hidden]
#define Q4V_F32_POST_LN_B    11u // [hidden]
#define Q4V_F32_MM0_B        12u // [proj_dim]
#define Q4V_F32_MM2_B        13u // [llm_dim]

int32_t loopy_q4v_create(Q4VisContext** out, const Q4VisDesc* desc);
void loopy_q4v_destroy(Q4VisContext* ctx);
uint64_t loopy_q4v_vram_bytes(const Q4VisContext* ctx);

int32_t loopy_q4v_upload_bf16(
    Q4VisContext* ctx,
    uint32_t kind,
    uint32_t layer,
    const uint16_t* data,
    uint64_t count
);

int32_t loopy_q4v_upload_f32(
    Q4VisContext* ctx,
    uint32_t kind,
    uint32_t layer,
    const float* data,
    uint64_t count
);

// Encodes 1..N static images and/or 2-frame video tubelets in one batched GPU ViT pass.
// `out_embeds_f32` receives concatenated [sum(grid_h*grid_w/4), llm_dim] F32 visual token embeddings.
int32_t loopy_q4v_encode_batch(
    Q4VisContext* ctx,
    const Q4VisBatchItem* items,
    uint32_t n_items,
    float* out_embeds_f32
);

// Zero-bounce device-direct ViT batch encoding: writes [sum(grid_h*grid_w/4), llm_dim] F32 visual
// embeddings directly into `dst_dev_f32` and synchronizes asynchronously with `dst_stream`.
int32_t loopy_q4v_encode_batch_to_device(
    Q4VisContext* ctx,
    const Q4VisBatchItem* items,
    uint32_t n_items,
    uint64_t dst_dev_f32,
    uint64_t dst_stream
);

#ifdef __cplusplus
}
#endif
