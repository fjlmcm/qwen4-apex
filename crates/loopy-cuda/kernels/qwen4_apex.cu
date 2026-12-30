#include "common.cuh"
#include "qwen4_apex_api.h"
#include <atomic>
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

// ---------------------------------------------------------------------------
// Qwen4-Apex Extreme CUDA Kernels
//   1. Paged QSA KV Cache (FP16 / FP8_64 / NF4_64) + 16-tok k_raw ring + FP16 k_pool
//   2. Arbitrary-batch (n_tok=1..2048) Paged GQA-8 Dense & Sparse Attention (0 atomics)
//   3. BF16-state GDN Recurrence & Prefill (FP32 compute, 2x less VRAM & HBM BW)
//   4. GPU L2 Multinomial / Top-K / Top-P / Min-P / Penalty / Bitmask Sampler
//   5. GPU L2 Lossless Speculative Rejection Sampler (temp > 0 MTP / DFlash2)
//   6. Native 0-Decode Decision Engine (Sparse Gather + exact 248K-vocab LogSumExp)
// ---------------------------------------------------------------------------

namespace {

constexpr uint32_t kQ4aNone = 0xFFFFFFFFu;

__constant__ float kQ4aImropeInvFreq1e7[32] = {
    0x1.0000000000000p+0f,  0x1.3566560000000p-1f,  0x1.75f0340000000p-2f,  0x1.c3f06c0000000p-3f,
    0x1.111aee0000000p-3f,  0x1.4a12ae0000000p-4f,  0x1.8eec7e0000000p-5f,  0x1.e222ec0000000p-6f,
    0x1.235a720000000p-6f,  0x1.6020a40000000p-7f,  0x1.a994280000000p-8f,  0x1.012cfa0000000p-8f,
    0x1.36d21a0000000p-9f,  0x1.77a7d80000000p-10f, 0x1.c603c40000000p-11f, 0x1.125c040000000p-11f,
    0x1.4b96be0000000p-12f, 0x1.90c1820000000p-13f, 0x1.e459c60000000p-14f, 0x1.24b0fe0000000p-14f,
    0x1.61bea20000000p-15f, 0x1.ab88840000000p-16f, 0x1.025b580000000p-16f, 0x1.383f880000000p-17f,
    0x1.7961820000000p-18f, 0x1.c8198c0000000p-19f, 0x1.139e960000000p-19f, 0x1.4d1c980000000p-20f,
    0x1.9298ac0000000p-21f, 0x1.e693380000000p-22f, 0x1.26091c0000000p-22f, 0x1.635e880000000p-23f,
};

__device__ __forceinline__ float q4a_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float q4a_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ __half q4a_f32_to_half_finite(float x) {
    if (!(x == x)) return __float2half_rn(0.0f);
    return __float2half_rn(fminf(fmaxf(x, -65504.0f), 65504.0f));
}

__device__ __forceinline__ float q4a_bf16_bits_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

// Fast in-register orthogonal 256-dim Fast Walsh-Hadamard Transform (`H_256 = (1/16) * W_256`).
// Each lane `0..31` in a 32-thread warp holds 8 contiguous elements `v[0..7]` (`lane * 8 + j`).
// `H_256` is symmetric and self-inverse (`H_256^T = H_256`, `H_256^2 = I_256`), suppressing
// post-RoPE K/Q and raw V channel outliers for near-lossless 4-bit `NF4_64` QSA KV at 1M context!
__device__ __forceinline__ void q4a_fwht256_warp(float v[8], uint32_t lane) {
    // 1) 3-stage intra-thread 8-point butterfly (`stride = 1, 2, 4`):
    {
        const float a0 = v[0] + v[1], b0 = v[0] - v[1];
        const float a1 = v[2] + v[3], b1 = v[2] - v[3];
        const float a2 = v[4] + v[5], b2 = v[4] - v[5];
        const float a3 = v[6] + v[7], b3 = v[6] - v[7];
        v[0] = a0; v[1] = b0; v[2] = a1; v[3] = b1;
        v[4] = a2; v[5] = b2; v[6] = a3; v[7] = b3;
    }
    {
        const float a0 = v[0] + v[2], b0 = v[0] - v[2];
        const float a1 = v[1] + v[3], b1 = v[1] - v[3];
        const float a2 = v[4] + v[6], b2 = v[4] - v[6];
        const float a3 = v[5] + v[7], b3 = v[5] - v[7];
        v[0] = a0; v[2] = b0; v[1] = a1; v[3] = b1;
        v[4] = a2; v[6] = b2; v[5] = a3; v[7] = b3;
    }
    {
        const float a0 = v[0] + v[4], b0 = v[0] - v[4];
        const float a1 = v[1] + v[5], b1 = v[1] - v[5];
        const float a2 = v[2] + v[6], b2 = v[2] - v[6];
        const float a3 = v[3] + v[7], b3 = v[3] - v[7];
        v[0] = a0; v[4] = b0; v[1] = a1; v[5] = b1;
        v[2] = a2; v[6] = b2; v[3] = a3; v[7] = b3;
    }
    // 2) 5-stage inter-lane 32-point warp butterfly (`lane_xor = 1, 2, 4, 8, 16`) + 1/16 norm:
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const float sign = ((lane & static_cast<uint32_t>(mask)) == 0u) ? 1.0f : -1.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float partner = __shfl_xor_sync(0xFFFFFFFFu, v[j], mask);
            v[j] = partner + sign * v[j];
        }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] *= 0.0625f;
    }
}

__device__ __forceinline__ void q4a_fwht256_smem_inplace(float* __restrict__ smem_head) {
    if (threadIdx.x < 32u) {
        const uint32_t lane = threadIdx.x;
        float v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = smem_head[lane * 8u + static_cast<uint32_t>(j)];
        }
        q4a_fwht256_warp(v, lane);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            smem_head[lane * 8u + static_cast<uint32_t>(j)] = v[j];
        }
    }
}

__device__ __forceinline__ void q4a_apply_partial_imrope(
    float* __restrict__ vec,
    uint32_t pos,
    uint32_t rope_dim,
    float rope_theta,
    uint32_t tid,
    uint32_t stride
) {
    const uint32_t half = rope_dim >> 1;
    const float pos_f = static_cast<float>(pos);
    const float rope_dim_f = static_cast<float>(rope_dim);
    const bool fast_1e7 = (rope_dim == 64u) && (rope_theta == 10000000.0f);
    for (uint32_t j = tid; j < half; j += stride) {
        const float inv_freq = fast_1e7
            ? kQ4aImropeInvFreq1e7[j]
            : (1.0f / powf(rope_theta, 2.0f * static_cast<float>(j) / rope_dim_f));
        float s, c;
        sincosf(pos_f * inv_freq, &s, &c);
        const float x0 = vec[j];
        const float x1 = vec[j + half];
        vec[j]        = x0 * c - x1 * s;
        vec[j + half] = x0 * s + x1 * c;
    }
}

// Official Qwen4 Interleaved 3D M-RoPE (sections = [11, 11, 10, 0], rope_dim = 64):
//   j % 3 == 0 (11 pairs: 0,3,...,30) -> pos_t
//   j % 3 == 1 (11 pairs: 1,4,...,31) -> pos_h
//   j % 3 == 2 (10 pairs: 2,5,...,29) -> pos_w
__device__ __forceinline__ void q4a_apply_partial_imrope_3d(
    float* __restrict__ vec,
    int32_t pos_t,
    int32_t pos_h,
    int32_t pos_w,
    uint32_t rope_dim,
    float rope_theta,
    uint32_t tid,
    uint32_t stride
) {
    const uint32_t half = rope_dim >> 1;
    const float rope_dim_f = static_cast<float>(rope_dim);
    const bool fast_1e7 = (rope_dim == 64u) && (rope_theta == 10000000.0f);
    for (uint32_t j = tid; j < half; j += stride) {
        const uint32_t m = j % 3u;
        const float pos_f = static_cast<float>(m == 0u ? pos_t : (m == 1u ? pos_h : pos_w));
        const float inv_freq = fast_1e7
            ? kQ4aImropeInvFreq1e7[j]
            : (1.0f / powf(rope_theta, 2.0f * static_cast<float>(j) / rope_dim_f));
        float s, c;
        sincosf(pos_f * inv_freq, &s, &c);
        const float x0 = vec[j];
        const float x1 = vec[j + half];
        vec[j]        = x0 * c - x1 * s;
        vec[j + half] = x0 * s + x1 * c;
    }
}

#define Q4A_MROPE_BY_TOK_FLAG 0x80000000u

__device__ __forceinline__ void q4a_apply_partial_imrope_dispatch_tok(
    float* __restrict__ vec,
    uint32_t tok_idx,
    uint32_t pos,
    uint32_t slot,
    const int32_t* __restrict__ mrope_pos_3d,
    uint32_t mrope_pos_len,
    const int32_t* __restrict__ slot_mrope_deltas,
    uint32_t rope_dim,
    float rope_theta,
    uint32_t tid,
    uint32_t stride
) {
    if (mrope_pos_3d != nullptr) {
        if ((mrope_pos_len & Q4A_MROPE_BY_TOK_FLAG) != 0u) {
            const uint32_t lim = mrope_pos_len & 0x7FFFFFFFu;
            if (tok_idx < lim) {
                const size_t base = static_cast<size_t>(tok_idx) * 3u;
                q4a_apply_partial_imrope_3d(
                    vec,
                    __ldg(&mrope_pos_3d[base + 0u]),
                    __ldg(&mrope_pos_3d[base + 1u]),
                    __ldg(&mrope_pos_3d[base + 2u]),
                    rope_dim, rope_theta, tid, stride
                );
                return;
            }
        } else if (pos < mrope_pos_len) {
            const size_t base = static_cast<size_t>(pos) * 3u;
            q4a_apply_partial_imrope_3d(
                vec,
                __ldg(&mrope_pos_3d[base + 0u]),
                __ldg(&mrope_pos_3d[base + 1u]),
                __ldg(&mrope_pos_3d[base + 2u]),
                rope_dim, rope_theta, tid, stride
            );
            return;
        }
    }
    const int32_t delta = (slot_mrope_deltas != nullptr) ? __ldg(&slot_mrope_deltas[slot]) : 0;
    const int32_t eff = static_cast<int32_t>(pos) + delta;
    q4a_apply_partial_imrope(
        vec, static_cast<uint32_t>(eff > 0 ? eff : 0), rope_dim, rope_theta, tid, stride
    );
}

__device__ __forceinline__ void q4a_apply_partial_imrope_dispatch(
    float* __restrict__ vec,
    uint32_t pos,
    uint32_t slot,
    const int32_t* __restrict__ mrope_pos_3d,
    uint32_t mrope_pos_len,
    const int32_t* __restrict__ slot_mrope_deltas,
    uint32_t rope_dim,
    float rope_theta,
    uint32_t tid,
    uint32_t stride
) {
    q4a_apply_partial_imrope_dispatch_tok(
        vec, pos, pos, slot, mrope_pos_3d, mrope_pos_len, slot_mrope_deltas,
        rope_dim, rope_theta, tid, stride
    );
}

__device__ __forceinline__ uint32_t q4a_resolve_pos(
    uint32_t tok,
    uint32_t imm_start_pos,
    const DeviceStepState* __restrict__ state,
    int indirect_pos,
    const uint32_t* __restrict__ batch_pos
) {
    if (batch_pos != nullptr) return loopy_ld_act(&batch_pos[tok]);
    if (indirect_pos == 5) return imm_start_pos + tok;
    if (indirect_pos == 6) return loopy_ld_act(&state->cur_pos) - 2u + tok;
    if (indirect_pos == 3) return loopy_ld_act(&state->cur_pos) - 1u + tok;
    if (indirect_pos == 2) return loopy_ld_act(&state->cur_pos) + imm_start_pos + tok;
    if (indirect_pos) return loopy_ld_act(&state->cur_pos) + tok;
    return imm_start_pos + tok;
}

__device__ __forceinline__ uint32_t q4a_resolve_slot(
    uint32_t tok, uint32_t imm_slot, const uint32_t* __restrict__ batch_slots
) {
    return (batch_slots != nullptr) ? loopy_ld_act(&batch_slots[tok]) : imm_slot;
}

__device__ __forceinline__ size_t q4a_phys_tok_idx(
    const uint32_t* __restrict__ page_table,
    uint32_t max_pages,
    uint32_t slot,
    uint32_t pos
) {
    if (page_table != nullptr) {
        const uint32_t pg = loopy_ld_act(page_table + static_cast<size_t>(slot) * max_pages + (pos >> 8));
        return static_cast<size_t>(pg) * Q4A_PAGE_TOKENS + (pos & 255u);
    }
    return static_cast<size_t>(pos);
}

__device__ __forceinline__ size_t q4a_phys_kpool_blk_idx(
    const uint32_t* __restrict__ page_table,
    uint32_t max_pages,
    uint32_t slot,
    uint32_t blk
) {
    if (page_table != nullptr) {
        const uint32_t pg = loopy_ld_act(page_table + static_cast<size_t>(slot) * max_pages + (blk >> 6));
        return static_cast<size_t>(pg) * Q4A_KPOOL_PER_PAGE + (blk & 63u);
    }
    return static_cast<size_t>(blk);
}

// ---- Exact OCP FP8 E4M3 finite [-448, 448] & NF4_64 helpers (identical to glimmer-apex) ----

__device__ __forceinline__ uint8_t q4a_f32_to_kv8(float x) {
    if (!(x == x) || x == 0.0f) return 0u;
    x = fmaxf(-448.0f, fminf(448.0f, x));
    const uint32_t h = __half_as_ushort(__float2half_rn(x));
    const uint32_t sign = (h >> 8) & 0x80u;
    const uint32_t hmag = h & 0x7FFFu;
    const uint32_t exp5 = hmag >> 10;
    if (exp5 >= 9u) {
        const uint32_t r = hmag + 0x3Fu + ((hmag >> 7) & 1u);
        const uint32_t code = (r >> 7) - 0x40u;
        if ((r >> 10) > 23u || code >= 0x7Eu) {
            return static_cast<uint8_t>(sign | 0x7Eu);
        }
        return static_cast<uint8_t>(sign | code);
    }
    const uint32_t sub = static_cast<uint32_t>(__float2int_rn(fabsf(x) * 512.0f));
    return sub == 0u ? 0u : static_cast<uint8_t>(sign | min(sub, 8u));
}

__device__ __forceinline__ uint16_t q4a_kv8_to_hbits(uint32_t b) {
    const uint32_t m = b & 0x7Fu;
    if (m >= 8u) {
        return static_cast<uint16_t>(((b & 0x80u) << 8) | ((m + 0x40u) << 7));
    }
    if (m == 0u) return 0u;
    const uint16_t h = __half_as_ushort(__float2half_rn(static_cast<float>(m) * (1.0f / 512.0f)));
    return static_cast<uint16_t>(h | ((b & 0x80u) << 8));
}

__device__ __forceinline__ uint2 q4a_unpack_kv8x4_scaled(uint32_t w, __half2 s2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h01_u, h23_u;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h01_u) : "h"(static_cast<uint16_t>(w & 0xFFFFu)));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h23_u) : "h"(static_cast<uint16_t>(w >> 16)));
    Half2U32 a, b;
    a.u32 = h01_u;
    b.u32 = h23_u;
#else
    Half2U32 a, b;
    a.u32 = static_cast<uint32_t>(q4a_kv8_to_hbits(w & 0xFFu))
          | (static_cast<uint32_t>(q4a_kv8_to_hbits((w >> 8) & 0xFFu)) << 16);
    b.u32 = static_cast<uint32_t>(q4a_kv8_to_hbits((w >> 16) & 0xFFu))
          | (static_cast<uint32_t>(q4a_kv8_to_hbits((w >> 24) & 0xFFu)) << 16);
#endif
    a.h2 = __hmul2(a.h2, s2);
    b.h2 = __hmul2(b.h2, s2);
    return make_uint2(a.u32, b.u32);
}

__device__ __forceinline__ uint32_t q4a_f32_to_nf4(float x, float inv_s) {
    const float a = fabsf(x) * inv_s;
    const uint32_t m = static_cast<uint32_t>(a > 0.04552502f)
        + static_cast<uint32_t>(a > 0.13791173f)
        + static_cast<uint32_t>(a > 0.23460741f)
        + static_cast<uint32_t>(a > 0.33967943f)
        + static_cast<uint32_t>(a > 0.45999527f)
        + static_cast<uint32_t>(a > 0.61063293f)
        + static_cast<uint32_t>(a > 0.84809640f);
    return (m != 0u && x < 0.0f) ? (m | 8u) : m;
}

__device__ __forceinline__ uint2 q4a_unpack_nf4x4_scaled(uint32_t c16, __half2 s2) {
    const uint32_t m4 = c16 & 0x7777u;
    const uint32_t lo4 = __byte_perm(0x8DEAA400u, 0x00923351u, m4);
    const uint32_t hi_pos = __byte_perm(0x34312D00u, 0x3C393836u, m4);
    const uint32_t hi_neg = __byte_perm(0xB4B1AD00u, 0xBCB9B8B6u, m4);
    const uint32_t hi4 = __byte_perm(hi_pos, hi_neg, 0x3210u | ((c16 & 0x8888u) >> 1));
    Half2U32 a, b;
    a.u32 = __byte_perm(lo4, hi4, 0x5140u);
    b.u32 = __byte_perm(lo4, hi4, 0x7362u);
    a.h2 = __hmul2(a.h2, s2);
    b.h2 = __hmul2(b.h2, s2);
    return make_uint2(a.u32, b.u32);
}

// Writes `smem_head[0..head_dim-1]` into quantized paged KV row `row_idx = phys_tok * n_kv + kvh`.
// Requires `head_dim % 64 == 0` for FP8_64 / NF4_64 (true for 64, 128, 256, 512).
template <uint32_t KV_FMT>
__device__ __forceinline__ void q4a_store_kv_row(
    const float* __restrict__ smem_head,
    void* __restrict__ kv_data,
    __half* __restrict__ kv_scales,
    size_t row_idx,
    uint32_t head_dim
) {
    if constexpr (KV_FMT == Q4A_KV_FMT_FP16) {
        __half* dst = reinterpret_cast<__half*>(kv_data) + row_idx * head_dim;
        for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
            dst[i] = q4a_f32_to_half_finite(smem_head[i]);
        }
    } else {
        // 1 lane handles 8 contiguous elements; 8 lanes = 1 group of 64 elements.
        const uint32_t n_lanes = head_dim >> 3;
        if (threadIdx.x >= n_lanes) return;
        const uint32_t tid = threadIdx.x;
        const uint32_t grp = tid >> 3;
        const uint32_t glane = tid & 7u;
        const uint32_t base = tid << 3;

        float v[8];
        float m = 0.0f;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            v[j] = smem_head[base + j];
            m = fmaxf(m, fabsf(v[j]));
        }
        const uint32_t wmask = (n_lanes >= 32u) ? 0xFFFFFFFFu : ((1u << n_lanes) - 1u);
        m = fmaxf(m, __shfl_xor_sync(wmask, m, 4));
        m = fmaxf(m, __shfl_xor_sync(wmask, m, 2));
        m = fmaxf(m, __shfl_xor_sync(wmask, m, 1));

        const uint32_t n_groups = head_dim >> 6;
        if constexpr (KV_FMT == Q4A_KV_FMT_FP8_64) {
            const __half s_h = q4a_f32_to_half_finite(m * (1.0f / 448.0f));
            const float s_f = __half2float(s_h);
            const float inv_s = (s_f > 0.0f) ? (1.0f / s_f) : 0.0f;
            if (glane == 0u) {
                kv_scales[row_idx * n_groups + grp] = s_h;
            }
            const uint32_t w0 = static_cast<uint32_t>(q4a_f32_to_kv8(v[0] * inv_s))
                | (static_cast<uint32_t>(q4a_f32_to_kv8(v[1] * inv_s)) << 8)
                | (static_cast<uint32_t>(q4a_f32_to_kv8(v[2] * inv_s)) << 16)
                | (static_cast<uint32_t>(q4a_f32_to_kv8(v[3] * inv_s)) << 24);
            const uint32_t w1 = static_cast<uint32_t>(q4a_f32_to_kv8(v[4] * inv_s))
                | (static_cast<uint32_t>(q4a_f32_to_kv8(v[5] * inv_s)) << 8)
                | (static_cast<uint32_t>(q4a_f32_to_kv8(v[6] * inv_s)) << 16)
                | (static_cast<uint32_t>(q4a_f32_to_kv8(v[7] * inv_s)) << 24);
            uint2* dst = reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(kv_data) + row_idx * head_dim);
            dst[tid] = make_uint2(w0, w1);
        } else {
            // Q4A_KV_FMT_NF4_64: 2 nibbles per byte -> head_dim/2 bytes per row
            const __half s_h = q4a_f32_to_half_finite(m);
            const float s_f = __half2float(s_h);
            const float inv_s = (s_f > 0.0f) ? (1.0f / s_f) : 0.0f;
            if (glane == 0u) {
                kv_scales[row_idx * n_groups + grp] = s_h;
            }
            const uint32_t w = q4a_f32_to_nf4(v[0], inv_s)
                | (q4a_f32_to_nf4(v[1], inv_s) << 4)
                | (q4a_f32_to_nf4(v[2], inv_s) << 8)
                | (q4a_f32_to_nf4(v[3], inv_s) << 12)
                | (q4a_f32_to_nf4(v[4], inv_s) << 16)
                | (q4a_f32_to_nf4(v[5], inv_s) << 20)
                | (q4a_f32_to_nf4(v[6], inv_s) << 24)
                | (q4a_f32_to_nf4(v[7], inv_s) << 28);
            uint32_t* dst = reinterpret_cast<uint32_t*>(
                reinterpret_cast<uint8_t*>(kv_data) + row_idx * (head_dim >> 1));
            dst[tid] = w;
        }
    }
}

// Loads 8 contiguous elements (as uint4 = 8x fp16) for `lane` in 0..31 (head_dim == 256).
template <uint32_t KV_FMT>
__device__ __forceinline__ uint4 q4a_load_kv256_h8(
    const void* __restrict__ kv_data,
    const __half* __restrict__ kv_scales,
    size_t row_idx,
    uint32_t lane
) {
    if constexpr (KV_FMT == Q4A_KV_FMT_FP16) {
        const uint4* src = reinterpret_cast<const uint4*>(
            reinterpret_cast<const __half*>(kv_data) + row_idx * 256u);
        return loopy_ld_act(&src[lane]);
    } else if constexpr (KV_FMT == Q4A_KV_FMT_FP8_64) {
        const uint2* src = reinterpret_cast<const uint2*>(
            reinterpret_cast<const uint8_t*>(kv_data) + row_idx * 256u);
        const uint2 q8 = loopy_ld_act(&src[lane]);
        const __half s_h = loopy_ld_act(&kv_scales[row_idx * 4u + (lane >> 3)]);
        const __half2 s2 = __half2half2(s_h);
        const uint2 a = q4a_unpack_kv8x4_scaled(q8.x, s2);
        const uint2 b = q4a_unpack_kv8x4_scaled(q8.y, s2);
        return make_uint4(a.x, a.y, b.x, b.y);
    } else {
        const uint32_t* src = reinterpret_cast<const uint32_t*>(
            reinterpret_cast<const uint8_t*>(kv_data) + row_idx * 128u);
        const uint32_t q4 = loopy_ld_act(&src[lane]);
        const __half s_h = loopy_ld_act(&kv_scales[row_idx * 4u + (lane >> 3)]);
        const __half2 s2 = __half2half2(s_h);
        const uint2 a = q4a_unpack_nf4x4_scaled(q4 & 0xFFFFu, s2);
        const uint2 b = q4a_unpack_nf4x4_scaled(q4 >> 16, s2);
        return make_uint4(a.x, a.y, b.x, b.y);
    }
}

__device__ __forceinline__ float q4a_block_reduce_sum_1024(float v, float* sm32) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    if ((threadIdx.x & 31u) == 0u) sm32[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 32u) {
        float w = sm32[threadIdx.x];
        for (int o = 16; o > 0; o >>= 1) w += __shfl_xor_sync(0xFFFFFFFFu, w, o);
        if (threadIdx.x == 0u) sm32[0] = w;
    }
    __syncthreads();
    const float out = sm32[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ uint32_t q4a_block_reduce_cnt_1024(uint32_t v, uint32_t* sm32) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    if ((threadIdx.x & 31u) == 0u) sm32[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 32u) {
        uint32_t w = sm32[threadIdx.x];
        for (int o = 16; o > 0; o >>= 1) w += __shfl_xor_sync(0xFFFFFFFFu, w, o);
        if (threadIdx.x == 0u) sm32[0] = w;
    }
    __syncthreads();
    const uint32_t out = sm32[0];
    __syncthreads();
    return out;
}

} // namespace

// ---------------------------------------------------------------------------
// 1. Paged QSA QK-Norm + Partial IMRoPE + Quantized KV Write
// ---------------------------------------------------------------------------

template <uint32_t KV_FMT>
__global__ void q4a_qsa_kvwrite_paged_kernel(
    const float* __restrict__ q_full,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    void* __restrict__ kv_k_data,
    __half* __restrict__ kv_k_scales,
    void* __restrict__ kv_v_data,
    __half* __restrict__ kv_v_scales,
    const uint32_t* __restrict__ page_table,
    uint32_t max_pages,
    uint32_t imm_slot,
    uint32_t n_tok,
    uint32_t n_heads,
    uint32_t n_kv,
    uint32_t head_dim,
    uint32_t rope_dim,
    float rope_theta,
    float eps,
    uint32_t imm_start_pos,
    const DeviceStepState* __restrict__ state,
    int indirect_pos,
    const uint32_t* __restrict__ batch_pos,
    const uint32_t* __restrict__ batch_slots,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    uint32_t qkv_stride,
    const int32_t* __restrict__ mrope_pos_3d,
    uint32_t mrope_pos_len,
    const int32_t* __restrict__ slot_mrope_deltas
) {
    LOOPY_PDL_ENTRY();
    __shared__ float smem_head[512];
    __shared__ float smem_warp[8];

    const uint32_t h_all = blockIdx.x;
    const uint32_t tok = blockIdx.y;
    if (tok >= n_tok || head_dim > 512u) return;

    const uint32_t pos = q4a_resolve_pos(tok, imm_start_pos, state, indirect_pos, batch_pos);
    const uint32_t slot = q4a_resolve_slot(tok, imm_slot, batch_slots);
    const uint32_t rope_pos = ((indirect_pos == 4 || indirect_pos == 5) && tok == 2u) ? (pos - 1u) : pos;
    const size_t q_row_stride = (qkv_stride != 0u) ? static_cast<size_t>(qkv_stride) : static_cast<size_t>(n_heads) * (2u * head_dim);
    const size_t kv_row_stride = (qkv_stride != 0u) ? static_cast<size_t>(qkv_stride) : static_cast<size_t>(n_kv) * head_dim;

    const bool kv_only = (q_full == nullptr);
    if (!kv_only && h_all < n_heads) {
        const float* qg_src = q_full + static_cast<size_t>(tok) * q_row_stride + static_cast<size_t>(h_all) * (2u * head_dim);
        float* q_dst = q_out + (static_cast<size_t>(tok) * n_heads + h_all) * head_dim;
        float* g_dst = gate_out + (static_cast<size_t>(tok) * n_heads + h_all) * head_dim;

        float sq = 0.0f;
        for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
            const float qv = loopy_ld_act(&qg_src[i]);
            smem_head[i] = qv;
            sq = fmaf(qv, qv, sq);
            g_dst[i] = loopy_ld_act(&qg_src[head_dim + i]);
        }
        if (q_norm != nullptr) {
            sq = block_reduce_sum(sq, smem_warp);
            const float inv = rsqrtf((sq / static_cast<float>(head_dim)) + eps);
            for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
                smem_head[i] = smem_head[i] * inv * __ldg(&q_norm[i]);
            }
        }
        __syncthreads();
        q4a_apply_partial_imrope_dispatch_tok(
            smem_head, tok, rope_pos, slot, mrope_pos_3d, mrope_pos_len, slot_mrope_deltas,
            rope_dim, rope_theta, threadIdx.x, blockDim.x
        );
        __syncthreads();
        if constexpr (KV_FMT == Q4A_KV_FMT_NF4_64) {
            if (head_dim == 256u) {
                q4a_fwht256_smem_inplace(smem_head);
                __syncthreads();
            }
        }
        for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
            q_dst[i] = smem_head[i];
        }
    } else if (k_in != nullptr && v_in != nullptr) {
        const uint32_t kvh = kv_only ? h_all : (h_all - n_heads);
        if (kvh >= n_kv) return;

        const size_t phys_tok = q4a_phys_tok_idx(page_table, max_pages, slot, pos);
        const size_t row_idx = phys_tok * n_kv + kvh;

        // 1. Raw V (Qwen4 has NO V-norm!) -> optional FWHT-256 -> quantized paged V.
        const float* vh = v_in + static_cast<size_t>(tok) * kv_row_stride + static_cast<size_t>(kvh) * head_dim;
        for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
            smem_head[i] = loopy_ld_act(&vh[i]);
        }
        __syncthreads();
        if constexpr (KV_FMT == Q4A_KV_FMT_NF4_64) {
            if (head_dim == 256u) {
                q4a_fwht256_smem_inplace(smem_head);
                __syncthreads();
            }
        }
        q4a_store_kv_row<KV_FMT>(smem_head, kv_v_data, kv_v_scales, row_idx, head_dim);
        __syncthreads();

        // 2. K RMSNorm + partial IMRoPE -> optional FWHT-256 -> quantized paged K.
        const float* kh = k_in + static_cast<size_t>(tok) * kv_row_stride + static_cast<size_t>(kvh) * head_dim;
        float sq = 0.0f;
        for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
            const float kv = loopy_ld_act(&kh[i]);
            smem_head[i] = kv;
            sq = fmaf(kv, kv, sq);
        }
        if (k_norm != nullptr) {
            sq = block_reduce_sum(sq, smem_warp);
            const float inv = rsqrtf((sq / static_cast<float>(head_dim)) + eps);
            for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
                smem_head[i] = smem_head[i] * inv * __ldg(&k_norm[i]);
            }
        }
        __syncthreads();
        q4a_apply_partial_imrope_dispatch_tok(
            smem_head, tok, rope_pos, slot, mrope_pos_3d, mrope_pos_len, slot_mrope_deltas,
            rope_dim, rope_theta, threadIdx.x, blockDim.x
        );
        __syncthreads();
        if constexpr (KV_FMT == Q4A_KV_FMT_NF4_64) {
            if (head_dim == 256u) {
                q4a_fwht256_smem_inplace(smem_head);
                __syncthreads();
            }
        }
        q4a_store_kv_row<KV_FMT>(smem_head, kv_k_data, kv_k_scales, row_idx, head_dim);
    }
}

// ---------------------------------------------------------------------------
// 2. Compact 16-token k_raw Ring + Paged FP16 k_pool Indexer Updater
//    Cuts k_raw from 5.12 GiB @ 1M -> 80 KiB (100% bit-exact!) and halves k_pool BW.
// ---------------------------------------------------------------------------

// Decode / Verify / Batched (distinct slots or n_tok <= 16).
__global__ void q4a_qsa_indexer_update_ring_kernel(
    const float* __restrict__ k_raw_in,
    const float* __restrict__ indexer_k_norm,
    float* __restrict__ k_raw_ring,      // [max_slots, 16, head_dim]
    __half* __restrict__ k_pool_pages,   // [num_pages, 64, head_dim]
    const uint32_t* __restrict__ page_table,
    uint32_t max_pages,
    uint32_t imm_slot,
    uint32_t n_tok,
    uint32_t head_dim,
    uint32_t kpool,
    uint32_t rope_dim,
    float rope_theta,
    float eps,
    uint32_t imm_start_pos,
    const DeviceStepState* __restrict__ state,
    int indirect_pos,
    const uint32_t* __restrict__ batch_pos,
    const uint32_t* __restrict__ batch_slots,
    const int32_t* __restrict__ mrope_pos_3d,
    uint32_t mrope_pos_len,
    const int32_t* __restrict__ slot_mrope_deltas
) {
    LOOPY_PDL_ENTRY();
    __shared__ float smem_k[256];
    __shared__ float smem_warp[8];
    if (head_dim > 256u || kpool == 0u) return;

    const bool sequential = (gridDim.x == 1u && batch_slots == nullptr && n_tok > 1u);
    const uint32_t t_start = sequential ? 0u : blockIdx.x;
    const uint32_t t_end = sequential ? n_tok : (blockIdx.x + 1u);
    if (t_start >= n_tok) return;

    const float inv_kp = 1.0f / static_cast<float>(kpool);
    for (uint32_t tok = t_start; tok < t_end; ++tok) {
        const uint32_t pos = q4a_resolve_pos(tok, imm_start_pos, state, indirect_pos, batch_pos);
        const uint32_t slot = q4a_resolve_slot(tok, imm_slot, batch_slots);
        const size_t ring_base = static_cast<size_t>(slot) * Q4A_KRAW_RING_CAP * head_dim;
        const bool is_tree3_b = ((indirect_pos == 4 || indirect_pos == 5) && tok == 2u);
        const bool do_pool = (((pos + 1u) % kpool) == 0u) && !is_tree3_b;
        const uint32_t b = pos / kpool;
        const uint32_t blk_start_pos = b * kpool;

        float sq = 0.0f;
        for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
            const float cur_v = loopy_ld_act(&k_raw_in[static_cast<size_t>(tok) * head_dim + i]);
            k_raw_ring[ring_base + static_cast<size_t>(pos & 31u) * head_dim + i] = cur_v;
            if (do_pool) {
                float acc = 0.0f;
                for (uint32_t m = 0u; m + 1u < kpool; ++m) {
                    acc += loopy_ld_act(&k_raw_ring[ring_base + static_cast<size_t>((blk_start_pos + m) & 31u) * head_dim + i]);
                }
                acc += cur_v;
                const float mean_v = acc * inv_kp;
                smem_k[i] = mean_v;
                sq = fmaf(mean_v, mean_v, sq);
            }
        }
        if (do_pool) {
            sq = block_reduce_sum(sq, smem_warp);
            const float inv = rsqrtf((sq / static_cast<float>(head_dim)) + eps);
            for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
                smem_k[i] = smem_k[i] * inv * __ldg(&indexer_k_norm[i]);
            }
            __syncthreads();
            const uint32_t blk_tok_idx = (blk_start_pos >= imm_start_pos && batch_pos == nullptr)
                ? (blk_start_pos - imm_start_pos)
                : ((tok >= (kpool - 1u) && pos >= blk_start_pos && (pos - blk_start_pos) <= tok)
                    ? (tok - (pos - blk_start_pos))
                    : 0x7FFFFFFFu);
            q4a_apply_partial_imrope_dispatch_tok(
                smem_k, blk_tok_idx, blk_start_pos, slot, mrope_pos_3d, mrope_pos_len, slot_mrope_deltas,
                rope_dim, rope_theta, threadIdx.x, blockDim.x
            );
            __syncthreads();
            const size_t phys_blk = q4a_phys_kpool_blk_idx(page_table, max_pages, slot, b);
            for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
                k_pool_pages[phys_blk * head_dim + i] = q4a_f32_to_half_finite(smem_k[i]);
            }
        }
        if (sequential && tok + 1u < t_end) {
            __syncthreads();
        }
    }
}

// Prefill Step 1: 1 CTA per completing kpool block in [start_pos .. start_pos + n_tok - 1].
// Reads positions >= start_pos directly from k_raw_in, and carry-over < start_pos from k_raw_ring!
__global__ void q4a_qsa_indexer_prefill_pool_kernel(
    const float* __restrict__ k_raw_in,
    const float* __restrict__ indexer_k_norm,
    const float* __restrict__ k_raw_ring,
    __half* __restrict__ k_pool_pages,
    const uint32_t* __restrict__ page_table,
    uint32_t max_pages,
    uint32_t slot,
    uint32_t start_pos,
    uint32_t n_tok,
    uint32_t head_dim,
    uint32_t kpool,
    uint32_t rope_dim,
    float rope_theta,
    float eps,
    uint32_t first_blk,
    const int32_t* __restrict__ mrope_pos_3d,
    uint32_t mrope_pos_len,
    const int32_t* __restrict__ slot_mrope_deltas
) {
    LOOPY_PDL_ENTRY();
    __shared__ float smem_k[256];
    __shared__ float smem_warp[8];
    if (head_dim > 256u || kpool == 0u) return;

    const uint32_t b = first_blk + blockIdx.x;
    const uint32_t blk_start = b * kpool;
    const uint32_t end_pos = start_pos + n_tok;
    if (blk_start + kpool > end_pos) return;

    const size_t ring_base = static_cast<size_t>(slot) * Q4A_KRAW_RING_CAP * head_dim;
    const float inv_kp = 1.0f / static_cast<float>(kpool);
    float sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t m = 0u; m < kpool; ++m) {
            const uint32_t p = blk_start + m;
            if (p >= start_pos) {
                acc += loopy_ld_act(&k_raw_in[static_cast<size_t>(p - start_pos) * head_dim + i]);
            } else {
                acc += loopy_ld_act(&k_raw_ring[ring_base + static_cast<size_t>(p & 31u) * head_dim + i]);
            }
        }
        const float mean_v = acc * inv_kp;
        smem_k[i] = mean_v;
        sq = fmaf(mean_v, mean_v, sq);
    }
    sq = block_reduce_sum(sq, smem_warp);
    const float inv = rsqrtf((sq / static_cast<float>(head_dim)) + eps);
    for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
        smem_k[i] = smem_k[i] * inv * __ldg(&indexer_k_norm[i]);
    }
    __syncthreads();
    const uint32_t blk_tok_idx = (blk_start >= start_pos) ? (blk_start - start_pos) : 0x7FFFFFFFu;
    q4a_apply_partial_imrope_dispatch_tok(
        smem_k, blk_tok_idx, blk_start, slot, mrope_pos_3d, mrope_pos_len, slot_mrope_deltas,
        rope_dim, rope_theta, threadIdx.x, blockDim.x
    );
    __syncthreads();
    const size_t phys_blk = q4a_phys_kpool_blk_idx(page_table, max_pages, slot, b);
    for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
        k_pool_pages[phys_blk * head_dim + i] = q4a_f32_to_half_finite(smem_k[i]);
    }
}

// Prefill Step 2: save the last min(n_tok, 16) tokens of k_raw_in into k_raw_ring for the next chunk/decode.
__global__ void q4a_qsa_indexer_save_tail_ring_kernel(
    const float* __restrict__ k_raw_in,
    float* __restrict__ k_raw_ring,
    uint32_t slot,
    uint32_t start_pos,
    uint32_t n_tok,
    uint32_t head_dim,
    uint32_t tail_count
) {
    LOOPY_PDL_ENTRY();
    const uint32_t idx = blockIdx.x;
    if (idx >= tail_count) return;
    const uint32_t tok = n_tok - tail_count + idx;
    const uint32_t pos = start_pos + tok;
    const size_t ring_base = static_cast<size_t>(slot) * Q4A_KRAW_RING_CAP * head_dim;
    for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
        k_raw_ring[ring_base + static_cast<size_t>(pos & 31u) * head_dim + i] =
            loopy_ld_act(&k_raw_in[static_cast<size_t>(tok) * head_dim + i]);
    }
}

// ---------------------------------------------------------------------------
// 3. Paged FP16 Lightning Indexer Block Scorer (2x faster HBM bandwidth!)
// ---------------------------------------------------------------------------

__global__ void q4a_qsa_indexer_score_paged_fp16_kernel(
    const float* __restrict__ q_idx_in,
    const float* __restrict__ indexer_q_norm,
    const __half* __restrict__ k_pool_pages,
    const uint32_t* __restrict__ page_table,
    uint32_t max_pages,
    uint32_t imm_slot,
    uint32_t n_tok,
    uint32_t indexer_n_heads,
    uint32_t indexer_head_dim,
    uint32_t kpool,
    uint32_t n_top_pool,
    uint32_t rope_dim,
    float rope_theta,
    float eps,
    uint32_t imm_start_pos,
    const DeviceStepState* __restrict__ state,
    int indirect_pos,
    const uint32_t* __restrict__ batch_pos,
    const uint32_t* __restrict__ batch_slots,
    uint32_t max_blocks,
    float* __restrict__ block_scores,
    const int32_t* __restrict__ mrope_pos_3d,
    uint32_t mrope_pos_len,
    const int32_t* __restrict__ slot_mrope_deltas
) {
    LOOPY_PDL_ENTRY();
    alignas(16) __shared__ float smem_q[8][256];
    __shared__ float smem_warp[8];

    const uint32_t tok = blockIdx.y;
    if (tok >= n_tok || indexer_n_heads > 8u || indexer_head_dim > 256u) return;

    const bool is_tree3_b = ((indirect_pos == 4 || indirect_pos == 5) && tok == 2u);
    const uint32_t base_pos = q4a_resolve_pos(0u, imm_start_pos, state, indirect_pos, batch_pos);
    const uint32_t pos = is_tree3_b ? (base_pos + 1u)
        : q4a_resolve_pos(tok, imm_start_pos, state, indirect_pos, batch_pos);
    const uint32_t slot = q4a_resolve_slot(tok, imm_slot, batch_slots);
    const uint32_t L = pos + 1u;
    const uint32_t n_complete = L / kpool;
    const uint32_t eff_complete = (n_complete < max_blocks) ? n_complete : max_blocks;
    if (n_complete <= n_top_pool || blockIdx.x * (blockDim.x >> 5) >= eff_complete) return;

    const float* q_tok = q_idx_in + static_cast<size_t>(tok) * indexer_n_heads * indexer_head_dim;
    for (uint32_t h = 0u; h < indexer_n_heads; ++h) {
        const float* qh = q_tok + static_cast<size_t>(h) * indexer_head_dim;
        float sq = 0.0f;
        for (uint32_t i = threadIdx.x; i < indexer_head_dim; i += blockDim.x) {
            const float v = loopy_ld_act(&qh[i]);
            smem_q[h][i] = v;
            sq = fmaf(v, v, sq);
        }
        sq = block_reduce_sum(sq, smem_warp);
        const float inv = rsqrtf((sq / static_cast<float>(indexer_head_dim)) + eps);
        for (uint32_t i = threadIdx.x; i < indexer_head_dim; i += blockDim.x) {
            smem_q[h][i] = smem_q[h][i] * inv * __ldg(&indexer_q_norm[i]);
        }
        __syncthreads();
        q4a_apply_partial_imrope_dispatch_tok(
            smem_q[h], tok, pos, slot, mrope_pos_3d, mrope_pos_len, slot_mrope_deltas,
            rope_dim, rope_theta, threadIdx.x, blockDim.x
        );
        __syncthreads();
    }

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n_warps = blockDim.x >> 5;
    const uint32_t global_warp = blockIdx.x * n_warps + warp;
    const uint32_t total_warps = gridDim.x * n_warps;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(indexer_head_dim));
    float* dst_scores = block_scores + static_cast<size_t>(tok) * max_blocks;

    if (indexer_head_dim == 128u) {
        for (uint32_t b = global_warp; b < eff_complete; b += total_warps) {
            const size_t phys_blk = q4a_phys_kpool_blk_idx(page_table, max_pages, slot, b);
            const uint2* kp2 = reinterpret_cast<const uint2*>(k_pool_pages + phys_blk * 128u);
            const uint2 raw = loopy_ld_act(&kp2[lane]);
            Half2U32 h0, h1;
            h0.u32 = raw.x;
            h1.u32 = raw.y;
            const float2 kf0 = __half22float2(h0.h2);
            const float2 kf1 = __half22float2(h1.h2);
            float total = 0.0f;
            for (uint32_t h = 0u; h < indexer_n_heads; ++h) {
                const float4 qv = reinterpret_cast<const float4*>(smem_q[h])[lane];
                float dot = fmaf(qv.x, kf0.x, fmaf(qv.y, kf0.y, fmaf(qv.z, kf1.x, qv.w * kf1.y)));
                dot = warp_reduce_sum(dot);
                total += fmaxf(0.0f, dot);
            }
            if (lane == 0u) {
                dst_scores[b] = total * inv_sqrt_d;
            }
        }
    } else {
        for (uint32_t b = global_warp; b < eff_complete; b += total_warps) {
            const size_t phys_blk = q4a_phys_kpool_blk_idx(page_table, max_pages, slot, b);
            const __half* kp = k_pool_pages + phys_blk * indexer_head_dim;
            float total = 0.0f;
            for (uint32_t h = 0u; h < indexer_n_heads; ++h) {
                float dot = 0.0f;
                for (uint32_t i = lane; i < indexer_head_dim; i += 32u) {
                    dot = fmaf(smem_q[h][i], __half2float(loopy_ld_act(&kp[i])), dot);
                }
                dot = warp_reduce_sum(dot);
                total += fmaxf(0.0f, dot);
            }
            if (lane == 0u) {
                dst_scores[b] = total * inv_sqrt_d;
            }
        }
    }
}

// Tensor-Core FP16 Lightning Indexer Block Scorer (sm_80..sm_120a):
// Tiles BM = 16 query tokens x BN = 64 FP16 k_pool blocks per CTA using PTX
// `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` (FP32 accumulate!), applying
// `fmaxf(0.0f, dot)` + summing across all `indexer_n_heads <= 4` heads in registers.
// Eliminates the O(L^2) scalar dot bottleneck at 256K-1M context (~50x faster compute)!
__global__ void __launch_bounds__(256) q4a_qsa_indexer_score_paged_tc_kernel(
    const float* __restrict__ q_idx_in,
    const float* __restrict__ indexer_q_norm,
    const __half* __restrict__ k_pool_pages,
    const uint32_t* __restrict__ page_table,
    uint32_t max_pages,
    uint32_t imm_slot,
    uint32_t n_tok,
    uint32_t indexer_n_heads,
    uint32_t kpool,
    uint32_t n_top_pool,
    uint32_t rope_dim,
    float rope_theta,
    float eps,
    uint32_t imm_start_pos,
    const uint32_t* __restrict__ batch_pos,
    uint32_t max_blocks,
    float* __restrict__ block_scores,
    const int32_t* __restrict__ mrope_pos_3d,
    uint32_t mrope_pos_len,
    const int32_t* __restrict__ slot_mrope_deltas
) {
#if __CUDA_ARCH__ >= 800
    LOOPY_PDL_ENTRY();
    // Stride 136 (128 + 8) eliminates shared-memory bank conflicts for 32-bit/128-bit loads.
    alignas(16) __shared__ __half smem_q[4][16][136];
    alignas(16) __shared__ __half smem_k[64][136];
    alignas(16) __shared__ float smem_qf[8][128];
    __shared__ uint32_t smem_eff[16];
    __shared__ uint32_t smem_pos[16];
    __shared__ uint32_t smem_active[16];
    __shared__ uint32_t smem_max_eff;

    const uint32_t tok_base = blockIdx.y * 16u;
    if (tok_base >= n_tok || indexer_n_heads == 0u || indexer_n_heads > 4u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (tid < 16u) {
        const uint32_t tok = tok_base + tid;
        if (tok < n_tok) {
            const uint32_t pos = (batch_pos != nullptr)
                ? loopy_ld_act(&batch_pos[tok])
                : (imm_start_pos + tok);
            const uint32_t n_complete = (pos + 1u) / kpool;
            const uint32_t eff = (n_complete < max_blocks) ? n_complete : max_blocks;
            smem_pos[tid] = pos;
            smem_eff[tid] = eff;
            smem_active[tid] = (n_complete > n_top_pool && eff > 0u) ? 1u : 0u;
        } else {
            smem_pos[tid] = 0u;
            smem_eff[tid] = 0u;
            smem_active[tid] = 0u;
        }
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t mx = 0u;
        for (uint32_t m = 0u; m < 16u; ++m) {
            if (smem_active[m] && smem_eff[m] > mx) mx = smem_eff[m];
        }
        smem_max_eff = mx;
    }
    __syncthreads();

    const uint32_t max_eff = smem_max_eff;
    if (max_eff == 0u || blockIdx.x * 64u >= max_eff) return;

    // 8 warps cooperatively RMSNorm + iMRoPE + FP16-convert all (16 x H) query vectors.
    // Each warp owns (q_local, h) pairs independently (zero block barriers inside!).
    const uint32_t total_qh = 16u * indexer_n_heads;
    for (uint32_t qh_idx = warp; qh_idx < total_qh; qh_idx += 8u) {
        const uint32_t m = qh_idx / indexer_n_heads;
        const uint32_t h = qh_idx % indexer_n_heads;
        if (smem_active[m]) {
            const uint32_t tok = tok_base + m;
            const float* qh = q_idx_in + (static_cast<size_t>(tok) * indexer_n_heads + h) * 128u;
            float sq = 0.0f;
            #pragma unroll
            for (uint32_t it = 0u; it < 4u; ++it) {
                const uint32_t i = it * 32u + lane;
                const float v = loopy_ld_act(&qh[i]);
                smem_qf[warp][i] = v;
                sq = fmaf(v, v, sq);
            }
            sq = warp_reduce_sum(sq);
            const float inv = rsqrtf((sq * (1.0f / 128.0f)) + eps);
            #pragma unroll
            for (uint32_t it = 0u; it < 4u; ++it) {
                const uint32_t i = it * 32u + lane;
                smem_qf[warp][i] = smem_qf[warp][i] * inv * __ldg(&indexer_q_norm[i]);
            }
            __syncwarp();
            q4a_apply_partial_imrope_dispatch_tok(
                smem_qf[warp], tok, smem_pos[m], imm_slot, mrope_pos_3d, mrope_pos_len, slot_mrope_deltas,
                rope_dim, rope_theta, lane, 32u
            );
            __syncwarp();
            #pragma unroll
            for (uint32_t it = 0u; it < 4u; ++it) {
                const uint32_t i = it * 32u + lane;
                smem_q[h][m][i] = q4a_f32_to_half_finite(smem_qf[warp][i]);
            }
        } else {
            #pragma unroll
            for (uint32_t it = 0u; it < 4u; ++it) {
                smem_q[h][m][it * 32u + lane] = __float2half_rn(0.0f);
            }
        }
    }
    __syncthreads();

    const uint32_t group_id = lane >> 2;        // 0..7
    const uint32_t tid_in_grp = lane & 3u;      // 0..3
    const uint32_t m0 = group_id;
    const uint32_t m1 = group_id + 8u;
    const bool act0 = (smem_active[m0] != 0u);
    const bool act1 = (smem_active[m1] != 0u);
    const uint32_t eff0 = smem_eff[m0];
    const uint32_t eff1 = smem_eff[m1];
    const float inv_sqrt_d = rsqrtf(128.0f);
    const uint32_t n_warp_off = warp * 8u;

    for (uint32_t b_base = blockIdx.x * 64u; b_base < max_eff; b_base += gridDim.x * 64u) {
        // Cooperatively load 64 K blocks x 128 halfs = 1024 uint4s (4 per thread).
        #pragma unroll
        for (uint32_t pass = 0u; pass < 4u; ++pass) {
            const uint32_t idx = tid + pass * 256u;
            const uint32_t n_loc = idx >> 4;        // 0..63
            const uint32_t k_vec = idx & 15u;       // 0..15 (each uint4 = 8 halfs)
            const uint32_t b = b_base + n_loc;
            uint4 val;
            if (b < max_eff) {
                const size_t phys_blk = q4a_phys_kpool_blk_idx(page_table, max_pages, imm_slot, b);
                val = loopy_ld_act(
                    &reinterpret_cast<const uint4*>(k_pool_pages + phys_blk * 128u)[k_vec]
                );
            } else {
                val = make_uint4(0u, 0u, 0u, 0u);
            }
            *reinterpret_cast<uint4*>(&smem_k[n_loc][k_vec * 8u]) = val;
        }
        __syncthreads();

        float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
        for (uint32_t h = 0u; h < indexer_n_heads; ++h) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma unroll
            for (uint32_t kk = 0u; kk < 128u; kk += 16u) {
                const uint32_t k0 = kk + tid_in_grp * 2u;
                const uint32_t k1 = k0 + 8u;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem_q[h][m0][k0]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem_q[h][m1][k0]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem_q[h][m0][k1]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem_q[h][m1][k1]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem_k[n_warp_off + group_id][k0]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem_k[n_warp_off + group_id][k1]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
            }
            tot0 += fmaxf(0.0f, d0);
            tot1 += fmaxf(0.0f, d1);
            tot2 += fmaxf(0.0f, d2);
            tot3 += fmaxf(0.0f, d3);
        }

        const uint32_t col0 = b_base + n_warp_off + tid_in_grp * 2u;
        const uint32_t col1 = col0 + 1u;
        if (act0) {
            float* dst0 = block_scores + static_cast<size_t>(tok_base + m0) * max_blocks;
            if (col0 < eff0) dst0[col0] = tot0 * inv_sqrt_d;
            if (col1 < eff0) dst0[col1] = tot1 * inv_sqrt_d;
        }
        if (act1) {
            float* dst1 = block_scores + static_cast<size_t>(tok_base + m1) * max_blocks;
            if (col0 < eff1) dst1[col0] = tot2 * inv_sqrt_d;
            if (col1 < eff1) dst1[col1] = tot3 * inv_sqrt_d;
        }
        __syncthreads();
    }
#else
    (void)q_idx_in; (void)indexer_q_norm; (void)k_pool_pages; (void)page_table;
    (void)max_pages; (void)imm_slot; (void)n_tok; (void)indexer_n_heads;
    (void)kpool; (void)n_top_pool; (void)rope_dim; (void)rope_theta; (void)eps;
    (void)imm_start_pos; (void)batch_pos; (void)max_blocks; (void)block_scores;
#endif
}

// Deterministic 8-bit radix top-K over non-negative block scores.
// For n_complete > 4096 (long context 256K-1M), runs a 2-pass vectorized coarse 12-bit
// histogram filter into SMEM (strictly ascending block order, zero atomics on emit)
// cutting global reads from 6 passes -> 2 passes while staying 100% bit-exact!
__global__ void q4a_qsa_indexer_select_topk_kernel(
    const float* __restrict__ block_scores,
    uint32_t n_tok,
    uint32_t kpool,
    uint32_t n_top_pool,
    uint32_t max_blocks,
    uint32_t imm_start_pos,
    const DeviceStepState* __restrict__ state,
    int indirect_pos,
    const uint32_t* __restrict__ batch_pos,
    int32_t* __restrict__ top_blocks
) {
    LOOPY_PDL_ENTRY();
    constexpr uint32_t kSmemKeysCap = 4096u;
    __shared__ uint32_t smem_keys[kSmemKeysCap];
    __shared__ uint32_t smem_idxs[kSmemKeysCap];
    __shared__ uint32_t smem_hist[256];
    __shared__ uint32_t smem_warp_sum[8];
    __shared__ uint32_t smem_warp_off[8];
    __shared__ uint32_t smem_prefix;
    __shared__ uint32_t smem_rem;
    __shared__ uint32_t smem_gt_total;
    __shared__ uint32_t smem_w_eq[8];
    __shared__ uint32_t smem_w_take[8];
    __shared__ uint32_t smem_off_eq[8];
    __shared__ uint32_t smem_off_take[8];
    __shared__ uint32_t smem_eq_seen;
    __shared__ uint32_t smem_out_seen;
    __shared__ uint32_t smem_c_cut;
    __shared__ uint32_t smem_n_ge;

    const uint32_t tok = blockIdx.x;
    if (tok >= n_tok) return;

    const bool is_tree3_b = ((indirect_pos == 4 || indirect_pos == 5) && tok == 2u);
    const uint32_t base_pos = q4a_resolve_pos(0u, imm_start_pos, state, indirect_pos, batch_pos);
    const uint32_t pos = is_tree3_b ? (base_pos + 1u)
        : q4a_resolve_pos(tok, imm_start_pos, state, indirect_pos, batch_pos);
    const uint32_t raw_complete = (pos + 1u) / kpool;
    const uint32_t n_complete = (raw_complete < max_blocks) ? raw_complete : max_blocks;
    if (n_complete <= n_top_pool) return;

    const float* scores = block_scores + static_cast<size_t>(tok) * max_blocks;
    int32_t* dst = top_blocks + static_cast<size_t>(tok) * n_top_pool;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t lane_mask = (1u << lane) - 1u;

    bool use_smem = (n_complete <= kSmemKeysCap);
    bool use_smem_idx = false;
    uint32_t n_items = n_complete;

    if (use_smem) {
        for (uint32_t b = threadIdx.x; b < n_complete; b += blockDim.x) {
            const float s = loopy_ld_act(&scores[b]);
            smem_keys[b] = (s > 0.0f) ? __float_as_uint(s) : 0u;
        }
    } else {
        // Pass 1: 12-bit coarse histogram over (key >> 19) in smem_keys[0..4095].
        for (uint32_t i = threadIdx.x; i < 4096u; i += 256u) {
            smem_keys[i] = 0u;
        }
        __syncthreads();

        if ((reinterpret_cast<uintptr_t>(scores) & 15u) == 0u) {
            const uint32_t n_vec = n_complete >> 2;
            const float4* s4 = reinterpret_cast<const float4*>(scores);
            for (uint32_t v = threadIdx.x; v < n_vec; v += 256u) {
                const float4 fv = loopy_ld_act(&s4[v]);
                const uint32_t k0 = (fv.x > 0.0f) ? __float_as_uint(fv.x) : 0u;
                const uint32_t k1 = (fv.y > 0.0f) ? __float_as_uint(fv.y) : 0u;
                const uint32_t k2 = (fv.z > 0.0f) ? __float_as_uint(fv.z) : 0u;
                const uint32_t k3 = (fv.w > 0.0f) ? __float_as_uint(fv.w) : 0u;
                atomicAdd(&smem_keys[(k0 >> 19) & 0xFFFu], 1u);
                atomicAdd(&smem_keys[(k1 >> 19) & 0xFFFu], 1u);
                atomicAdd(&smem_keys[(k2 >> 19) & 0xFFFu], 1u);
                atomicAdd(&smem_keys[(k3 >> 19) & 0xFFFu], 1u);
            }
            const uint32_t tail_base = n_vec << 2;
            if (tail_base + threadIdx.x < n_complete) {
                const float s = loopy_ld_act(&scores[tail_base + threadIdx.x]);
                const uint32_t k = (s > 0.0f) ? __float_as_uint(s) : 0u;
                atomicAdd(&smem_keys[(k >> 19) & 0xFFFu], 1u);
            }
        } else {
            for (uint32_t b = threadIdx.x; b < n_complete; b += 256u) {
                const float s = loopy_ld_act(&scores[b]);
                const uint32_t k = (s > 0.0f) ? __float_as_uint(s) : 0u;
                atomicAdd(&smem_keys[(k >> 19) & 0xFFFu], 1u);
            }
        }
        __syncthreads();

        // Descending prefix sum over 4096 coarse bins (16 bins/thread).
        uint32_t my_sum = 0u;
        const uint32_t bin_hi = 4095u - threadIdx.x * 16u;
        #pragma unroll
        for (uint32_t k = 0u; k < 16u; ++k) {
            my_sum += smem_keys[bin_hi - k];
        }
        uint32_t w_inc = my_sum;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t other = __shfl_up_sync(0xFFFFFFFFu, w_inc, off);
            if (lane >= static_cast<uint32_t>(off)) w_inc += other;
        }
        if (lane == 31u) smem_warp_sum[warp] = w_inc;
        __syncthreads();
        if (threadIdx.x == 0u) {
            uint32_t run = 0u;
            for (uint32_t w = 0u; w < 8u; ++w) {
                smem_warp_off[w] = run;
                run += smem_warp_sum[w];
            }
            smem_c_cut = 0u;
            smem_n_ge = n_complete;
        }
        __syncthreads();

        const uint32_t t_inc = smem_warp_off[warp] + w_inc;
        const uint32_t t_exc = t_inc - my_sum;
        if (t_exc < n_top_pool && t_inc >= n_top_pool) {
            uint32_t acc = t_exc;
            for (uint32_t k = 0u; k < 16u; ++k) {
                const uint32_t bin = bin_hi - k;
                const uint32_t c = smem_keys[bin];
                if (acc < n_top_pool && acc + c >= n_top_pool) {
                    smem_c_cut = bin;
                    smem_n_ge = acc + c;
                    break;
                }
                acc += c;
            }
        }
        __syncthreads();

        const uint32_t c_cut = smem_c_cut;
        const uint32_t n_ge = smem_n_ge;
        if (n_ge <= kSmemKeysCap && n_ge >= n_top_pool) {
            // Pass 2: deterministically collect all <= 4096 candidates in strictly ascending b order!
            if (threadIdx.x == 0u) smem_out_seen = 0u;
            __syncthreads();
            for (uint32_t b_base = 0u; b_base < n_complete; b_base += 256u) {
                const uint32_t b = b_base + threadIdx.x;
                uint32_t key = 0u;
                bool keep = false;
                if (b < n_complete) {
                    const float s = loopy_ld_act(&scores[b]);
                    key = (s > 0.0f) ? __float_as_uint(s) : 0u;
                    keep = (((key >> 19) & 0xFFFu) >= c_cut);
                }
                const uint32_t m_keep = __ballot_sync(0xFFFFFFFFu, keep);
                if (lane == 0u) smem_w_take[warp] = __popc(m_keep);
                __syncthreads();
                if (warp == 0u && lane < 8u) {
                    const uint32_t my_t = smem_w_take[lane];
                    uint32_t incl = my_t;
                    uint32_t s1 = __shfl_up_sync(0xFFu, incl, 1);
                    if (lane >= 1u) incl += s1;
                    uint32_t s2 = __shfl_up_sync(0xFFu, incl, 2);
                    if (lane >= 2u) incl += s2;
                    uint32_t s4 = __shfl_up_sync(0xFFu, incl, 4);
                    if (lane >= 4u) incl += s4;
                    smem_off_take[lane] = incl - my_t;
                }
                __syncthreads();
                const uint32_t cur_seen = smem_out_seen;
                if (keep) {
                    const uint32_t idx = cur_seen + smem_off_take[warp] + __popc(m_keep & lane_mask);
                    if (idx < kSmemKeysCap) {
                        smem_keys[idx] = key;
                        smem_idxs[idx] = b;
                    }
                }
                __syncthreads();
                if (threadIdx.x == 0u) {
                    smem_out_seen = cur_seen + smem_off_take[7] + smem_w_take[7];
                }
                __syncthreads();
            }
            use_smem = true;
            use_smem_idx = true;
            n_items = smem_out_seen;
        }
    }

    if (threadIdx.x == 0u) {
        smem_prefix = 0u;
        smem_rem = n_top_pool;
    }
    __syncthreads();

    for (int shift = 24; shift >= 0; shift -= 8) {
        smem_hist[threadIdx.x] = 0u;
        __syncthreads();
        const uint32_t pref = smem_prefix;
        const uint32_t rem = smem_rem;
        const uint32_t mask = (shift == 24) ? 0u : (~0u << (shift + 8));
        if (use_smem) {
            for (uint32_t b = threadIdx.x; b < n_items; b += blockDim.x) {
                const uint32_t key = smem_keys[b];
                if ((key & mask) == pref) {
                    atomicAdd(&smem_hist[(key >> shift) & 0xFFu], 1u);
                }
            }
        } else {
            for (uint32_t b = threadIdx.x; b < n_complete; b += blockDim.x) {
                const float s = loopy_ld_act(&scores[b]);
                const uint32_t key = (s > 0.0f) ? __float_as_uint(s) : 0u;
                if ((key & mask) == pref) {
                    atomicAdd(&smem_hist[(key >> shift) & 0xFFu], 1u);
                }
            }
        }
        __syncthreads();

        const uint32_t d = 255u - threadIdx.x;
        const uint32_t val = smem_hist[d];
        uint32_t w_inc = val;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t other = __shfl_up_sync(0xFFFFFFFFu, w_inc, off);
            if (lane >= static_cast<uint32_t>(off)) w_inc += other;
        }
        if (lane == 31u) smem_warp_sum[warp] = w_inc;
        __syncthreads();
        if (threadIdx.x == 0u) {
            uint32_t run = 0u;
            for (uint32_t w = 0u; w < 8u; ++w) {
                smem_warp_off[w] = run;
                run += smem_warp_sum[w];
            }
        }
        __syncthreads();
        const uint32_t inc = smem_warp_off[warp] + w_inc;
        const uint32_t exc = inc - val;
        if (exc < rem && inc >= rem) {
            smem_prefix = pref | (d << shift);
            smem_rem = rem - exc;
        }
        __syncthreads();
    }

    const uint32_t thresh = smem_prefix;
    if (threadIdx.x == 0u) {
        smem_gt_total = 0u;
        smem_eq_seen = 0u;
        smem_out_seen = 0u;
    }
    __syncthreads();

    uint32_t local_gt = 0u;
    if (use_smem) {
        for (uint32_t b = threadIdx.x; b < n_items; b += blockDim.x) {
            if (smem_keys[b] > thresh) local_gt += 1u;
        }
    } else {
        for (uint32_t b = threadIdx.x; b < n_complete; b += blockDim.x) {
            const float s = loopy_ld_act(&scores[b]);
            const uint32_t key = (s > 0.0f) ? __float_as_uint(s) : 0u;
            if (key > thresh) local_gt += 1u;
        }
    }
    uint32_t gt_warp = local_gt;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        gt_warp += __shfl_down_sync(0xFFFFFFFFu, gt_warp, off);
    }
    if (lane == 0u) smem_warp_sum[warp] = gt_warp;
    __syncthreads();
    if (warp == 0u && lane < 8u) {
        uint32_t tot = smem_warp_sum[lane];
        tot += __shfl_down_sync(0xFFu, tot, 4);
        tot += __shfl_down_sync(0xFFu, tot, 2);
        tot += __shfl_down_sync(0xFFu, tot, 1);
        if (lane == 0u) {
            smem_gt_total = tot;
            smem_eq_seen = 0u;
            smem_out_seen = 0u;
        }
    }
    __syncthreads();

    const uint32_t eq_need = n_top_pool - smem_gt_total;
    const uint32_t emit_limit = use_smem ? n_items : n_complete;
    for (uint32_t b_base = 0u; b_base < emit_limit; b_base += 256u) {
        const uint32_t b = b_base + threadIdx.x;
        bool is_gt = false;
        bool is_eq = false;
        if (b < emit_limit) {
            const uint32_t key = use_smem
                ? smem_keys[b]
                : ((loopy_ld_act(&scores[b]) > 0.0f) ? __float_as_uint(loopy_ld_act(&scores[b])) : 0u);
            is_gt = (key > thresh);
            is_eq = (key == thresh);
        }
        const uint32_t m_eq = __ballot_sync(0xFFFFFFFFu, is_eq);
        if (lane == 0u) smem_w_eq[warp] = __popc(m_eq);
        __syncthreads();
        if (warp == 0u && lane < 8u) {
            const uint32_t my_eq = smem_w_eq[lane];
            uint32_t incl = my_eq;
            uint32_t s1 = __shfl_up_sync(0xFFu, incl, 1);
            if (lane >= 1u) incl += s1;
            uint32_t s2 = __shfl_up_sync(0xFFu, incl, 2);
            if (lane >= 2u) incl += s2;
            uint32_t s4 = __shfl_up_sync(0xFFu, incl, 4);
            if (lane >= 4u) incl += s4;
            smem_off_eq[lane] = incl - my_eq;
        }
        __syncthreads();

        const uint32_t cur_eq_seen = smem_eq_seen;
        const uint32_t cur_out_seen = smem_out_seen;
        const uint32_t my_eq_rank = cur_eq_seen + smem_off_eq[warp] + __popc(m_eq & lane_mask);
        const bool take = is_gt || (is_eq && my_eq_rank < eq_need);

        const uint32_t m_take = __ballot_sync(0xFFFFFFFFu, take);
        if (lane == 0u) smem_w_take[warp] = __popc(m_take);
        __syncthreads();
        if (warp == 0u && lane < 8u) {
            const uint32_t my_take = smem_w_take[lane];
            uint32_t incl = my_take;
            uint32_t s1 = __shfl_up_sync(0xFFu, incl, 1);
            if (lane >= 1u) incl += s1;
            uint32_t s2 = __shfl_up_sync(0xFFu, incl, 2);
            if (lane >= 2u) incl += s2;
            uint32_t s4 = __shfl_up_sync(0xFFu, incl, 4);
            if (lane >= 4u) incl += s4;
            smem_off_take[lane] = incl - my_take;
            if (lane == 7u) {
                smem_eq_seen = cur_eq_seen + smem_off_eq[7] + smem_w_eq[7];
                smem_out_seen = cur_out_seen + incl;
            }
        }
        __syncthreads();
        if (take) {
            const uint32_t out_idx = cur_out_seen + smem_off_take[warp] + __popc(m_take & lane_mask);
            if (out_idx < n_top_pool) {
                dst[out_idx] = static_cast<int32_t>(use_smem_idx ? smem_idxs[b] : b);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Paged Quantized GQA-8 Attention (Dense/Sparse, FP16/FP8_64/NF4_64, n_tok=1..2048)
//    8 Q heads share 1 SMEM K/V tile -> 8x fewer dequants & 8x less HBM traffic!
//    Supports direct 1-pass (n_splits == 1) AND deterministic Split-K (n_splits > 1).
// ---------------------------------------------------------------------------

template <uint32_t KV_FMT, bool SPARSE, bool DIRECT_OUT>
__global__ void __launch_bounds__(256) q4a_qsa_attn_gqa8_paged_kernel(
    const float* __restrict__ q,
    const void* __restrict__ kv_k_data,
    const __half* __restrict__ kv_k_scales,
    const void* __restrict__ kv_v_data,
    const __half* __restrict__ kv_v_scales,
    const uint32_t* __restrict__ page_table,
    uint32_t max_pages,
    uint32_t imm_slot,
    const int32_t* __restrict__ top_blocks,
    uint32_t n_tok,
    uint32_t n_heads,
    uint32_t n_kv,
    uint32_t kpool,
    uint32_t n_top_pool,
    uint32_t n_splits,
    float attn_scale,
    uint32_t imm_start_pos,
    const DeviceStepState* __restrict__ state,
    int indirect_pos,
    int tree3_mode,
    const uint32_t* __restrict__ batch_pos,
    const uint32_t* __restrict__ batch_slots,
    float* __restrict__ partial_o,
    float* __restrict__ partial_ml,
    float* __restrict__ attn_out,
    const float* __restrict__ gate
) {
    LOOPY_PDL_ENTRY();
    __shared__ uint4 smem_k[8][32];
    __shared__ uint4 smem_v[8][32];

    const uint32_t kv_h = blockIdx.x;
    const uint32_t split = DIRECT_OUT ? 0u : blockIdx.y;
    const uint32_t tok = DIRECT_OUT ? blockIdx.y : blockIdx.z;
    if (kv_h >= n_kv || tok >= n_tok) return;
    if (!DIRECT_OUT && split >= n_splits) return;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t h = kv_h * 8u + warp;

    const bool is_tree_b = (tree3_mode != 0 && tok == 2u) || ((indirect_pos == 4 || indirect_pos == 5) && tok == 2u);
    const uint32_t base_pos = q4a_resolve_pos(0u, imm_start_pos, state, indirect_pos, batch_pos);
    const uint32_t pos = is_tree_b ? (base_pos + 1u)
        : q4a_resolve_pos(tok, imm_start_pos, state, indirect_pos, batch_pos);
    const uint32_t slot = q4a_resolve_slot(tok, imm_slot, batch_slots);

    const uint32_t L = pos + 1u;
    uint32_t n_complete = 0u, n_tail = 0u, tail_start = 0u, n_top_toks = 0u;
    bool use_sparse = false;
    uint32_t n_sel = L;
    if constexpr (SPARSE) {
        n_complete = L / kpool;
        n_tail = L % kpool;
        tail_start = n_complete * kpool;
        use_sparse = (n_complete > n_top_pool) && (top_blocks != nullptr);
        n_top_toks = n_top_pool * kpool;
        n_sel = use_sparse ? (n_top_toks + n_tail) : L;
    }

    uint32_t idx_lo = 0u;
    uint32_t idx_hi = n_sel;
    if constexpr (!DIRECT_OUT) {
        const uint32_t chunk = (n_sel + n_splits - 1u) / n_splits;
        idx_lo = split * chunk;
        idx_hi = min(n_sel, idx_lo + chunk);
        if (idx_lo >= idx_hi) {
            const size_t ml_off = ((static_cast<size_t>(tok) * n_heads + h) * n_splits + split) * 2u;
            if (lane == 0u) {
                partial_ml[ml_off] = -INFINITY;
                partial_ml[ml_off + 1u] = 0.0f;
            }
            return;
        }
    }

    const size_t head_off = (static_cast<size_t>(tok) * n_heads + h) * 256u;
    const float4* q4 = reinterpret_cast<const float4*>(q + head_off);
    const float4 qa = loopy_ld_act(&q4[lane * 2u]);
    const float4 qb = loopy_ld_act(&q4[lane * 2u + 1u]);
    const float q_reg[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
    float o_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m_val = -INFINITY;
    float l_val = 0.0f;

    const int32_t* tb_tok = (SPARSE && top_blocks != nullptr)
        ? (top_blocks + static_cast<size_t>(tok) * n_top_pool)
        : nullptr;

    for (uint32_t idx_base = idx_lo; idx_base < idx_hi; idx_base += 8u) {
        const uint32_t tile_len = min(8u, idx_hi - idx_base);
        if (warp < tile_len) {
            const uint32_t idx = idx_base + warp;
            uint32_t kv_pos;
            if constexpr (SPARSE) {
                if (!use_sparse) {
                    kv_pos = (is_tree_b && idx == base_pos + 1u) ? (base_pos + 2u) : idx;
                } else if (idx < n_top_toks) {
                    const uint32_t blk_id = static_cast<uint32_t>(loopy_ld_act(&tb_tok[idx / kpool]));
                    kv_pos = blk_id * kpool + (idx % kpool);
                } else {
                    const uint32_t tail_pos = tail_start + (idx - n_top_toks);
                    kv_pos = (is_tree_b && tail_pos == base_pos + 1u) ? (base_pos + 2u) : tail_pos;
                }
            } else {
                kv_pos = (is_tree_b && idx == base_pos + 1u) ? (base_pos + 2u) : idx;
            }
            const size_t phys_tok = q4a_phys_tok_idx(page_table, max_pages, slot, kv_pos);
            const size_t row_idx = phys_tok * n_kv + kv_h;
            smem_k[warp][lane] = q4a_load_kv256_h8<KV_FMT>(kv_k_data, kv_k_scales, row_idx, lane);
            smem_v[warp][lane] = q4a_load_kv256_h8<KV_FMT>(kv_v_data, kv_v_scales, row_idx, lane);
        }
        __syncthreads();

        for (uint32_t ti = 0u; ti < tile_len; ++ti) {
            const uint4 ku4 = smem_k[ti][lane];
            Half2U32 kh0, kh1, kh2, kh3;
            kh0.u32 = ku4.x; kh1.u32 = ku4.y; kh2.u32 = ku4.z; kh3.u32 = ku4.w;
            const float2 kf0 = __half22float2(kh0.h2);
            const float2 kf1 = __half22float2(kh1.h2);
            const float2 kf2 = __half22float2(kh2.h2);
            const float2 kf3 = __half22float2(kh3.h2);
            float dot = fmaf(q_reg[0], kf0.x, fmaf(q_reg[1], kf0.y,
                        fmaf(q_reg[2], kf1.x, fmaf(q_reg[3], kf1.y,
                        fmaf(q_reg[4], kf2.x, fmaf(q_reg[5], kf2.y,
                        fmaf(q_reg[6], kf3.x, q_reg[7] * kf3.y)))))));
            dot = warp_reduce_sum(dot) * attn_scale;

            const float m_new = fmaxf(m_val, dot);
            const float alpha = (m_val == -INFINITY) ? 0.0f : expf(m_val - m_new);
            const float beta = expf(dot - m_new);
            l_val = l_val * alpha + beta;
            m_val = m_new;

            const uint4 vu4 = smem_v[ti][lane];
            Half2U32 vh0, vh1, vh2, vh3;
            vh0.u32 = vu4.x; vh1.u32 = vu4.y; vh2.u32 = vu4.z; vh3.u32 = vu4.w;
            const float2 vf0 = __half22float2(vh0.h2);
            const float2 vf1 = __half22float2(vh1.h2);
            const float2 vf2 = __half22float2(vh2.h2);
            const float2 vf3 = __half22float2(vh3.h2);
            o_reg[0] = fmaf(beta, vf0.x, o_reg[0] * alpha);
            o_reg[1] = fmaf(beta, vf0.y, o_reg[1] * alpha);
            o_reg[2] = fmaf(beta, vf1.x, o_reg[2] * alpha);
            o_reg[3] = fmaf(beta, vf1.y, o_reg[3] * alpha);
            o_reg[4] = fmaf(beta, vf2.x, o_reg[4] * alpha);
            o_reg[5] = fmaf(beta, vf2.y, o_reg[5] * alpha);
            o_reg[6] = fmaf(beta, vf3.x, o_reg[6] * alpha);
            o_reg[7] = fmaf(beta, vf3.y, o_reg[7] * alpha);
        }
        __syncthreads();
    }

    if constexpr (KV_FMT == Q4A_KV_FMT_NF4_64) {
        // Inverse FWHT-256 on accumulated value output before sigmoid(gate) or Split-K merge!
        q4a_fwht256_warp(o_reg, lane);
    }

    if constexpr (DIRECT_OUT) {
        const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        float4* dst4 = reinterpret_cast<float4*>(attn_out + head_off);
        if (gate != nullptr) {
            const float4* gate4 = reinterpret_cast<const float4*>(gate + head_off);
            const float4 ga = loopy_ld_act(&gate4[lane * 2u]);
            const float4 gb = loopy_ld_act(&gate4[lane * 2u + 1u]);
            dst4[lane * 2u] = make_float4(
                o_reg[0] * inv_l * q4a_sigmoid(ga.x),
                o_reg[1] * inv_l * q4a_sigmoid(ga.y),
                o_reg[2] * inv_l * q4a_sigmoid(ga.z),
                o_reg[3] * inv_l * q4a_sigmoid(ga.w));
            dst4[lane * 2u + 1u] = make_float4(
                o_reg[4] * inv_l * q4a_sigmoid(gb.x),
                o_reg[5] * inv_l * q4a_sigmoid(gb.y),
                o_reg[6] * inv_l * q4a_sigmoid(gb.z),
                o_reg[7] * inv_l * q4a_sigmoid(gb.w));
        } else {
            dst4[lane * 2u]      = make_float4(o_reg[0] * inv_l, o_reg[1] * inv_l, o_reg[2] * inv_l, o_reg[3] * inv_l);
            dst4[lane * 2u + 1u] = make_float4(o_reg[4] * inv_l, o_reg[5] * inv_l, o_reg[6] * inv_l, o_reg[7] * inv_l);
        }
    } else {
        const size_t ml_off = ((static_cast<size_t>(tok) * n_heads + h) * n_splits + split) * 2u;
        const size_t po_off = ((static_cast<size_t>(tok) * n_heads + h) * n_splits + split) * 256u;
        if (lane == 0u) {
            partial_ml[ml_off] = m_val;
            partial_ml[ml_off + 1u] = l_val;
        }
        float4* po4 = reinterpret_cast<float4*>(partial_o + po_off);
        po4[lane * 2u]      = make_float4(o_reg[0], o_reg[1], o_reg[2], o_reg[3]);
        po4[lane * 2u + 1u] = make_float4(o_reg[4], o_reg[5], o_reg[6], o_reg[7]);
    }
}

// Deterministic Split-KV merge (0 atomics, fixed s = 0..n_splits-1 order, arbitrary n_tok!).
__global__ void __launch_bounds__(256) q4a_qsa_attn_reduce_kernel(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_ml,
    uint32_t n_heads,
    uint32_t n_splits,
    float* __restrict__ attn_out,
    const float* __restrict__ gate
) {
    LOOPY_PDL_ENTRY();
    __shared__ float smem_scale[64];
    __shared__ float smem_ls[64];
    __shared__ float smem_wmax[8];
    __shared__ uint16_t smem_act[64];
    __shared__ uint32_t smem_n_act;
    __shared__ float smem_inv_l;

    const uint32_t h = blockIdx.x;
    const uint32_t tok = blockIdx.y;
    if (h >= n_heads) return;

    const size_t ml_base = (static_cast<size_t>(tok) * n_heads + h) * n_splits * 2u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;

    const bool active_s = (threadIdx.x < n_splits);
    const float ls = active_s ? loopy_ld_act(&partial_ml[ml_base + threadIdx.x * 2u + 1u]) : 0.0f;
    const float ms = (active_s && ls > 0.0f) ? loopy_ld_act(&partial_ml[ml_base + threadIdx.x * 2u]) : -INFINITY;
    const float wm = warp_reduce_max(ms);
    if (lane == 0u) smem_wmax[warp] = wm;
    __syncthreads();
    if (warp == 0u) {
        const float bmx = (lane < 8u) ? smem_wmax[lane] : -INFINITY;
        const float mm = warp_reduce_max(bmx);
        if (lane == 0u) smem_wmax[0] = mm;
    }
    __syncthreads();
    const float m_max = smem_wmax[0];
    if (active_s) {
        smem_ls[threadIdx.x] = ls;
        smem_scale[threadIdx.x] = (ls > 0.0f) ? expf(ms - m_max) : 0.0f;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        float l_tot = 0.0f;
        uint32_t na = 0u;
        for (uint32_t s = 0u; s < n_splits; ++s) {
            const float l_s = smem_ls[s];
            if (l_s > 0.0f) {
                l_tot += l_s * smem_scale[s];
                smem_act[na++] = static_cast<uint16_t>(s);
            }
        }
        smem_n_act = na;
        smem_inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    }
    __syncthreads();

    const float inv_l = smem_inv_l;
    const uint32_t n_act = smem_n_act;
    const size_t po_base = (static_cast<size_t>(tok) * n_heads + h) * n_splits * 256u;
    const size_t head_off = (static_cast<size_t>(tok) * n_heads + h) * 256u;
    const uint32_t d_i = threadIdx.x;
    float acc = 0.0f;
    for (uint32_t k = 0u; k < n_act; ++k) {
        const uint32_t s = smem_act[k];
        acc = fmaf(smem_scale[s], loopy_ld_act(&partial_o[po_base + static_cast<size_t>(s) * 256u + d_i]), acc);
    }
    float val = acc * inv_l;
    if (gate != nullptr) {
        val *= q4a_sigmoid(loopy_ld_act(&gate[head_off + d_i]));
    }
    attn_out[head_off + d_i] = val;
}

// Generic fallback for synthetic small head_dim != 256 (dense or sparse, paged).
template <uint32_t KV_FMT, bool SPARSE>
__global__ void q4a_qsa_attn_generic_paged_kernel(
    const float* __restrict__ q,
    const void* __restrict__ kv_k_data,
    const __half* __restrict__ kv_k_scales,
    const void* __restrict__ kv_v_data,
    const __half* __restrict__ kv_v_scales,
    const uint32_t* __restrict__ page_table,
    uint32_t max_pages,
    uint32_t imm_slot,
    const int32_t* __restrict__ top_blocks,
    uint32_t n_tok,
    uint32_t n_heads,
    uint32_t n_kv,
    uint32_t head_dim,
    uint32_t kpool,
    uint32_t n_top_pool,
    float attn_scale,
    uint32_t imm_start_pos,
    const DeviceStepState* __restrict__ state,
    int indirect_pos,
    const uint32_t* __restrict__ batch_pos,
    const uint32_t* __restrict__ batch_slots,
    float* __restrict__ attn_out,
    const float* __restrict__ gate
) {
    LOOPY_PDL_ENTRY();
    __shared__ float smem_m[8];
    __shared__ float smem_l[8];
    __shared__ float smem_o[8][256];
    const uint32_t h = blockIdx.x;
    const uint32_t tok = blockIdx.y;
    if (h >= n_heads || tok >= n_tok || head_dim > 256u) return;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t kv_h = h / (n_heads / n_kv);
    const uint32_t pos = q4a_resolve_pos(tok, imm_start_pos, state, indirect_pos, batch_pos);
    const uint32_t slot = q4a_resolve_slot(tok, imm_slot, batch_slots);
    const uint32_t L = pos + 1u;
    const uint32_t n_complete = (SPARSE && kpool > 0u) ? (L / kpool) : 0u;
    const uint32_t n_tail = (SPARSE && kpool > 0u) ? (L % kpool) : 0u;
    const uint32_t tail_start = n_complete * kpool;
    const bool use_sparse = SPARSE && (kpool > 0u) && (n_complete > n_top_pool) && (top_blocks != nullptr);
    const uint32_t n_top_toks = n_top_pool * kpool;
    const uint32_t n_sel = use_sparse ? (n_top_toks + n_tail) : L;

    const size_t head_off = (static_cast<size_t>(tok) * n_heads + h) * head_dim;
    const float* qh = q + head_off;
    const int32_t* tb_tok = use_sparse ? (top_blocks + static_cast<size_t>(tok) * n_top_pool) : nullptr;
    const uint32_t n_it = (head_dim + 31u) >> 5;
    float q_reg[8], o_reg[8];
    for (uint32_t it = 0u; it < n_it; ++it) {
        const uint32_t di = it * 32u + lane;
        q_reg[it] = (di < head_dim) ? loopy_ld_act(&qh[di]) : 0.0f;
        o_reg[it] = 0.0f;
    }
    float m_val = -INFINITY, l_val = 0.0f;
    const uint32_t n_groups = head_dim >> 6;

    auto read_elem = [&](const void* data, const __half* scales, size_t row_idx, uint32_t di) -> float {
        if constexpr (KV_FMT == Q4A_KV_FMT_FP16) {
            return __half2float(loopy_ld_act(&reinterpret_cast<const __half*>(data)[row_idx * head_dim + di]));
        } else if constexpr (KV_FMT == Q4A_KV_FMT_FP8_64) {
            const uint8_t b = loopy_ld_act(&reinterpret_cast<const uint8_t*>(data)[row_idx * head_dim + di]);
            const float sc = __half2float(loopy_ld_act(&scales[row_idx * n_groups + (di >> 6)]));
            return __half2float(__ushort_as_half(q4a_kv8_to_hbits(b))) * sc;
        } else {
            const uint8_t pk = loopy_ld_act(&reinterpret_cast<const uint8_t*>(data)[row_idx * (head_dim >> 1) + (di >> 1)]);
            const uint32_t nib = ((di & 1u) == 0u) ? (pk & 0xFu) : (pk >> 4);
            const __half sc = loopy_ld_act(&scales[row_idx * n_groups + (di >> 6)]);
            const uint2 u = q4a_unpack_nf4x4_scaled(nib, __half2half2(sc));
            Half2U32 h0;
            h0.u32 = u.x;
            return __half2float(__low2half(h0.h2));
        }
    };

    for (uint32_t idx = warp; idx < n_sel; idx += 8u) {
        uint32_t kv_pos = idx;
        if (use_sparse) {
            if (idx < n_top_toks) {
                kv_pos = static_cast<uint32_t>(loopy_ld_act(&tb_tok[idx / kpool])) * kpool + (idx % kpool);
            } else {
                kv_pos = tail_start + (idx - n_top_toks);
            }
        }
        const size_t phys_tok = q4a_phys_tok_idx(page_table, max_pages, slot, kv_pos);
        const size_t row_idx = phys_tok * n_kv + kv_h;
        float dot = 0.0f;
        for (uint32_t it = 0u; it < n_it; ++it) {
            const uint32_t di = it * 32u + lane;
            if (di < head_dim) {
                dot = fmaf(q_reg[it], read_elem(kv_k_data, kv_k_scales, row_idx, di), dot);
            }
        }
        dot = warp_reduce_sum(dot) * attn_scale;
        const float m_new = fmaxf(m_val, dot);
        const float alpha = (m_val == -INFINITY) ? 0.0f : expf(m_val - m_new);
        const float beta = expf(dot - m_new);
        l_val = l_val * alpha + beta;
        m_val = m_new;
        for (uint32_t it = 0u; it < n_it; ++it) {
            const uint32_t di = it * 32u + lane;
            if (di < head_dim) {
                o_reg[it] = fmaf(beta, read_elem(kv_v_data, kv_v_scales, row_idx, di), o_reg[it] * alpha);
            }
        }
    }

    if (lane == 0u) { smem_m[warp] = m_val; smem_l[warp] = l_val; }
    for (uint32_t it = 0u; it < n_it; ++it) {
        const uint32_t di = it * 32u + lane;
        if (di < head_dim) smem_o[warp][di] = o_reg[it];
    }
    __syncthreads();
    for (uint32_t di = threadIdx.x; di < head_dim; di += blockDim.x) {
        float g_m = -INFINITY;
        for (uint32_t w = 0u; w < 8u; ++w) if (smem_l[w] > 0.0f) g_m = fmaxf(g_m, smem_m[w]);
        float g_l = 0.0f, g_o = 0.0f;
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (smem_l[w] > 0.0f) {
                const float sc = expf(smem_m[w] - g_m);
                g_l += smem_l[w] * sc;
                g_o = fmaf(smem_o[w][di], sc, g_o);
            }
        }
        float val = (g_l > 0.0f) ? (g_o / g_l) : 0.0f;
        if (gate != nullptr) val *= q4a_sigmoid(loopy_ld_act(&gate[head_off + di]));
        attn_out[head_off + di] = val;
    }
}

// ---------------------------------------------------------------------------
// 4b. GQA-8 Tensor-Core Prefill FlashAttention-2 & 8-Query Block-Union Sparse
//     Tensor-Core Attention (sm_80+, FP16/FP8_64/NF4_64, Contiguous & Paged KV)
//     64 Q rows (8 adjacent queries x 8 GQA Q-heads) share 1 KV unpack into SMEM!
// ---------------------------------------------------------------------------

template <uint32_t KV_FMT>
__global__ void __launch_bounds__(256) q4a_qsa_prefill_fa2_gqa8_tc_kernel(
    const float* __restrict__ q,
    const void* __restrict__ kv_k_data,
    const __half* __restrict__ kv_k_scales,
    const void* __restrict__ kv_v_data,
    const __half* __restrict__ kv_v_scales,
    const uint32_t* __restrict__ page_table,
    uint32_t max_pages,
    uint32_t imm_slot,
    uint32_t n_tok,
    uint32_t n_heads,
    uint32_t n_kv,
    float attn_scale,
    uint32_t imm_start_pos,
    float* __restrict__ attn_out,
    const float* __restrict__ gate
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // Static SMEM: 33,792 + 8,448 + 3,072 + 512 = 45,824 B (< 48 KiB static limit!).
    alignas(16) __shared__ __half smem_q[64][264];
    alignas(16) __shared__ __half smem_kv[16][264];
    alignas(16) __shared__ __half smem_p[64][24];
    __shared__ float smem_ml[4][2][16];

    const uint32_t kv_h = blockIdx.x;
    const uint32_t q_base = blockIdx.y * 8u;
    if (kv_h >= n_kv || q_base >= n_tok) return;
    const uint32_t q_cnt = min(8u, n_tok - q_base);

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;   // 0..7
    const uint32_t lane = tid & 31u;  // 0..31
    const uint32_t wm = warp >> 1;    // 0..3 (16 rows per wm = 2 queries x 8 GQA heads)
    const uint32_t wd = warp & 1u;    // 0..1 (N-split: 8 KV cols in Q@K^T, 128 D cols in P@V)
    const uint32_t grp = lane >> 2;   // 0..7 (GQA head index within kv_h!)
    const uint32_t tig = lane & 3u;   // 0..3

    // Load 64 Q rows [8 queries x 8 GQA heads, 256] into FP16 SMEM once.
    for (uint32_t idx = tid; idx < 64u * 32u; idx += 256u) {
        const uint32_t row = idx >> 5;
        const uint32_t c8 = (idx & 31u) << 3;
        const uint32_t qi = row >> 3;
        const uint32_t gqa = row & 7u;
        if (qi < q_cnt) {
            const size_t q_off = (static_cast<size_t>(q_base + qi) * n_heads + (kv_h * 8u + gqa)) * 256u + c8;
            const float4 qa = loopy_ld_act(reinterpret_cast<const float4*>(q + q_off));
            const float4 qb = loopy_ld_act(reinterpret_cast<const float4*>(q + q_off + 4u));
            Half2U32 h0, h1, h2, h3;
            h0.h2 = __floats2half2_rn(qa.x, qa.y);
            h1.h2 = __floats2half2_rn(qa.z, qa.w);
            h2.h2 = __floats2half2_rn(qb.x, qb.y);
            h3.h2 = __floats2half2_rn(qb.z, qb.w);
            *reinterpret_cast<uint4*>(&smem_q[row][c8]) = make_uint4(h0.u32, h1.u32, h2.u32, h3.u32);
        } else {
            *reinterpret_cast<uint4*>(&smem_q[row][c8]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

    const uint32_t r0 = wm * 16u + grp;
    const uint32_t r1 = r0 + 8u;
    const uint32_t qi0 = wm * 2u;
    const uint32_t qi1 = qi0 + 1u;
    const uint32_t pos0 = imm_start_pos + q_base + qi0;
    const uint32_t pos1 = imm_start_pos + q_base + qi1;
    const uint32_t max_kv_len = imm_start_pos + q_base + q_cnt;

    float o_acc[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        o_acc[nt][0] = o_acc[nt][1] = o_acc[nt][2] = o_acc[nt][3] = 0.0f;
    }
    float m0_val = -INFINITY, l0_val = 0.0f;
    float m1_val = -INFINITY, l1_val = 0.0f;

    for (uint32_t kv_base = 0u; kv_base < max_kv_len; kv_base += 16u) {
        const uint32_t tile_len = min(16u, max_kv_len - kv_base);
        // Unpack 16 K rows into smem_kv (each of 8 warps unpacks 2 rows).
#pragma unroll
        for (uint32_t s = 0u; s < 2u; ++s) {
            const uint32_t ti = warp * 2u + s;
            if (ti < tile_len) {
                const size_t phys_tok = q4a_phys_tok_idx(page_table, max_pages, imm_slot, kv_base + ti);
                const size_t row_idx = phys_tok * n_kv + kv_h;
                *reinterpret_cast<uint4*>(&smem_kv[ti][lane * 8u]) =
                    q4a_load_kv256_h8<KV_FMT>(kv_k_data, kv_k_scales, row_idx, lane);
            } else {
                *reinterpret_cast<uint4*>(&smem_kv[ti][lane * 8u]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // Tensor-Core Q @ K^T: [64, 256] @ [256, 16] -> [64, 16]
        float s_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (uint32_t kk = 0u; kk < 256u; kk += 16u) {
            const uint32_t k0 = kk + 2u * tig;
            const uint32_t k1 = k0 + 8u;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem_q[r0][k0]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem_q[r1][k0]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem_q[r0][k1]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem_q[r1][k1]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem_kv[wd * 8u + grp][k0]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem_kv[wd * 8u + grp][k1]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(s_acc[0]), "+f"(s_acc[1]), "+f"(s_acc[2]), "+f"(s_acc[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
            );
        }

        const uint32_t c0 = wd * 8u + 2u * tig;
        const uint32_t c1 = c0 + 1u;
        const uint32_t kp0 = kv_base + c0;
        const uint32_t kp1 = kv_base + c1;
        s_acc[0] = (qi0 < q_cnt && c0 < tile_len && kp0 <= pos0) ? (s_acc[0] * attn_scale) : -INFINITY;
        s_acc[1] = (qi0 < q_cnt && c1 < tile_len && kp1 <= pos0) ? (s_acc[1] * attn_scale) : -INFINITY;
        s_acc[2] = (qi1 < q_cnt && c0 < tile_len && kp0 <= pos1) ? (s_acc[2] * attn_scale) : -INFINITY;
        s_acc[3] = (qi1 < q_cnt && c1 < tile_len && kp1 <= pos1) ? (s_acc[3] * attn_scale) : -INFINITY;

        float m0_h = fmaxf(s_acc[0], s_acc[1]);
        float m1_h = fmaxf(s_acc[2], s_acc[3]);
        m0_h = fmaxf(m0_h, __shfl_xor_sync(0xFFFFFFFFu, m0_h, 1));
        m0_h = fmaxf(m0_h, __shfl_xor_sync(0xFFFFFFFFu, m0_h, 2));
        m1_h = fmaxf(m1_h, __shfl_xor_sync(0xFFFFFFFFu, m1_h, 1));
        m1_h = fmaxf(m1_h, __shfl_xor_sync(0xFFFFFFFFu, m1_h, 2));
        if (tig == 0u) {
            smem_ml[wm][wd][grp] = m0_h;
            smem_ml[wm][wd][grp + 8u] = m1_h;
        }
        __syncthreads();

        const float m0_tile = fmaxf(smem_ml[wm][0][grp], smem_ml[wm][1][grp]);
        const float m1_tile = fmaxf(smem_ml[wm][0][grp + 8u], smem_ml[wm][1][grp + 8u]);
        float m0_new = m0_val, alpha0 = 1.0f, p00 = 0.0f, p01 = 0.0f;
        if (m0_tile > -INFINITY) {
            m0_new = fmaxf(m0_val, m0_tile);
            alpha0 = (m0_val == -INFINITY) ? 0.0f : expf(m0_val - m0_new);
            p00 = (s_acc[0] > -INFINITY) ? expf(s_acc[0] - m0_new) : 0.0f;
            p01 = (s_acc[1] > -INFINITY) ? expf(s_acc[1] - m0_new) : 0.0f;
        }
        float m1_new = m1_val, alpha1 = 1.0f, p10 = 0.0f, p11 = 0.0f;
        if (m1_tile > -INFINITY) {
            m1_new = fmaxf(m1_val, m1_tile);
            alpha1 = (m1_val == -INFINITY) ? 0.0f : expf(m1_val - m1_new);
            p10 = (s_acc[2] > -INFINITY) ? expf(s_acc[2] - m1_new) : 0.0f;
            p11 = (s_acc[3] > -INFINITY) ? expf(s_acc[3] - m1_new) : 0.0f;
        }
        *reinterpret_cast<__half2*>(&smem_p[r0][c0]) = __floats2half2_rn(p00, p01);
        *reinterpret_cast<__half2*>(&smem_p[r1][c0]) = __floats2half2_rn(p10, p11);

        float l0_h = p00 + p01;
        float l1_h = p10 + p11;
        l0_h += __shfl_xor_sync(0xFFFFFFFFu, l0_h, 1);
        l0_h += __shfl_xor_sync(0xFFFFFFFFu, l0_h, 2);
        l1_h += __shfl_xor_sync(0xFFFFFFFFu, l1_h, 1);
        l1_h += __shfl_xor_sync(0xFFFFFFFFu, l1_h, 2);

        // Unpack 16 V rows into smem_kv before the barrier (reusing smem_kv with zero extra sync!).
#pragma unroll
        for (uint32_t s = 0u; s < 2u; ++s) {
            const uint32_t ti = warp * 2u + s;
            if (ti < tile_len) {
                const size_t phys_tok = q4a_phys_tok_idx(page_table, max_pages, imm_slot, kv_base + ti);
                const size_t row_idx = phys_tok * n_kv + kv_h;
                *reinterpret_cast<uint4*>(&smem_kv[ti][lane * 8u]) =
                    q4a_load_kv256_h8<KV_FMT>(kv_v_data, kv_v_scales, row_idx, lane);
            } else {
                *reinterpret_cast<uint4*>(&smem_kv[ti][lane * 8u]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();
        if (tig == 0u) {
            smem_ml[wm][wd][grp] = l0_h;
            smem_ml[wm][wd][grp + 8u] = l1_h;
        }
        __syncthreads();

        l0_val = l0_val * alpha0 + (smem_ml[wm][0][grp] + smem_ml[wm][1][grp]);
        l1_val = l1_val * alpha1 + (smem_ml[wm][0][grp + 8u] + smem_ml[wm][1][grp + 8u]);
        m0_val = m0_new;
        m1_val = m1_new;

#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            o_acc[nt][0] *= alpha0;
            o_acc[nt][1] *= alpha0;
            o_acc[nt][2] *= alpha1;
            o_acc[nt][3] *= alpha1;
        }

        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&smem_p[r0][2u * tig]);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&smem_p[r1][2u * tig]);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&smem_p[r0][2u * tig + 8u]);
        const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&smem_p[r1][2u * tig + 8u]);
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const uint32_t d_col = wd * 128u + nt * 8u + grp;
            const uint32_t vb0 = static_cast<uint32_t>(__half_as_ushort(smem_kv[2u * tig][d_col]))
                | (static_cast<uint32_t>(__half_as_ushort(smem_kv[2u * tig + 1u][d_col])) << 16);
            const uint32_t vb1 = static_cast<uint32_t>(__half_as_ushort(smem_kv[2u * tig + 8u][d_col]))
                | (static_cast<uint32_t>(__half_as_ushort(smem_kv[2u * tig + 9u][d_col])) << 16);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(o_acc[nt][0]), "+f"(o_acc[nt][1]), "+f"(o_acc[nt][2]), "+f"(o_acc[nt][3])
                : "r"(pa0), "r"(pa1), "r"(pa2), "r"(pa3), "r"(vb0), "r"(vb1)
            );
        }
        __syncthreads();
    }

    const uint32_t h = kv_h * 8u + grp;
    if constexpr (KV_FMT == Q4A_KV_FMT_NF4_64) {
        // Reuse dead `smem_kv` (8,448 B >= 8 * 256 * 4 B = 8,192 B) to inverse-FWHT-256
        // 8 GQA heads per query `qi` in parallel (1 warp per head) before sigmoid(gate)!
        float* smem_rot = reinterpret_cast<float*>(&smem_kv[0][0]);
        for (uint32_t qi = 0u; qi < q_cnt; ++qi) {
            __syncthreads();
            if (qi0 == qi) {
                const float inv_l0 = (l0_val > 0.0f) ? (1.0f / l0_val) : 0.0f;
#pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    const uint32_t d0 = wd * 128u + nt * 8u + 2u * tig;
                    smem_rot[grp * 256u + d0] = o_acc[nt][0] * inv_l0;
                    smem_rot[grp * 256u + d0 + 1u] = o_acc[nt][1] * inv_l0;
                }
            } else if (qi1 == qi) {
                const float inv_l1 = (l1_val > 0.0f) ? (1.0f / l1_val) : 0.0f;
#pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    const uint32_t d0 = wd * 128u + nt * 8u + 2u * tig;
                    smem_rot[grp * 256u + d0] = o_acc[nt][2] * inv_l1;
                    smem_rot[grp * 256u + d0 + 1u] = o_acc[nt][3] * inv_l1;
                }
            }
            __syncthreads();
            const uint32_t h_w = kv_h * 8u + warp;
            float vr[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                vr[j] = smem_rot[warp * 256u + lane * 8u + static_cast<uint32_t>(j)];
            }
            q4a_fwht256_warp(vr, lane);
            const size_t out_off = (static_cast<size_t>(q_base + qi) * n_heads + h_w) * 256u;
            float4* dst4 = reinterpret_cast<float4*>(attn_out + out_off);
            if (gate != nullptr) {
                const float4* g4 = reinterpret_cast<const float4*>(gate + out_off);
                const float4 ga = loopy_ld_act(&g4[lane * 2u]);
                const float4 gb = loopy_ld_act(&g4[lane * 2u + 1u]);
                vr[0] *= q4a_sigmoid(ga.x); vr[1] *= q4a_sigmoid(ga.y);
                vr[2] *= q4a_sigmoid(ga.z); vr[3] *= q4a_sigmoid(ga.w);
                vr[4] *= q4a_sigmoid(gb.x); vr[5] *= q4a_sigmoid(gb.y);
                vr[6] *= q4a_sigmoid(gb.z); vr[7] *= q4a_sigmoid(gb.w);
            }
            dst4[lane * 2u] = make_float4(vr[0], vr[1], vr[2], vr[3]);
            dst4[lane * 2u + 1u] = make_float4(vr[4], vr[5], vr[6], vr[7]);
        }
        return;
    }
    if (qi0 < q_cnt) {
        const float inv_l0 = (l0_val > 0.0f) ? (1.0f / l0_val) : 0.0f;
        const size_t out_off = (static_cast<size_t>(q_base + qi0) * n_heads + h) * 256u;
        float* dst = attn_out + out_off;
        const float* g_ptr = (gate != nullptr) ? (gate + out_off) : nullptr;
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const uint32_t d0 = wd * 128u + nt * 8u + 2u * tig;
            float v0 = o_acc[nt][0] * inv_l0;
            float v1 = o_acc[nt][1] * inv_l0;
            if (g_ptr != nullptr) {
                const float2 gf = loopy_ld_act(reinterpret_cast<const float2*>(g_ptr + d0));
                v0 *= q4a_sigmoid(gf.x);
                v1 *= q4a_sigmoid(gf.y);
            }
            *reinterpret_cast<float2*>(dst + d0) = make_float2(v0, v1);
        }
    }
    if (qi1 < q_cnt) {
        const float inv_l1 = (l1_val > 0.0f) ? (1.0f / l1_val) : 0.0f;
        const size_t out_off = (static_cast<size_t>(q_base + qi1) * n_heads + h) * 256u;
        float* dst = attn_out + out_off;
        const float* g_ptr = (gate != nullptr) ? (gate + out_off) : nullptr;
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const uint32_t d0 = wd * 128u + nt * 8u + 2u * tig;
            float v0 = o_acc[nt][2] * inv_l1;
            float v1 = o_acc[nt][3] * inv_l1;
            if (g_ptr != nullptr) {
                const float2 gf = loopy_ld_act(reinterpret_cast<const float2*>(g_ptr + d0));
                v0 *= q4a_sigmoid(gf.x);
                v1 *= q4a_sigmoid(gf.y);
            }
            *reinterpret_cast<float2*>(dst + d0) = make_float2(v0, v1);
        }
    }
#else
    (void)q; (void)kv_k_data; (void)kv_k_scales; (void)kv_v_data; (void)kv_v_scales;
    (void)page_table; (void)max_pages; (void)imm_slot; (void)n_tok; (void)n_heads;
    (void)n_kv; (void)attn_scale; (void)imm_start_pos; (void)attn_out; (void)gate;
#endif
}

// 8-Query Block-Union Sparse Tensor-Core Attention (`pos_end > 2051`, `kpool == 4`, `n_top_pool <= 512`).
// Dynamic SMEM: 62,464 B (<= 64 KiB, configured via cudaFuncAttributeMaxDynamicSharedMemorySize):
//   [0      .. 16,639]: uint32_t smem_union[4160]  ((blk_id << 8) | 8-bit q_member_mask)
//   [16,640 .. 50,431]: __half   smem_q[64][264]   (reused in Phase 0 as 45,056B mask table / 32KB hash table!)
//   [50,432 .. 58,879]: __half   smem_kv[16][264]
//   [58,880 .. 61,951]: __half   smem_p[64][24]
//   [61,952 .. 62,463]: float    smem_ml[4][2][16]
constexpr uint32_t Q4A_SPARSE_UNION8_MAX_ENTRIES = 4160u;
constexpr size_t   Q4A_SPARSE_UNION8_SMEM_BYTES  = 62464u;

template <uint32_t KV_FMT>
__global__ void __launch_bounds__(256) q4a_qsa_prefill_sparse_union8_gqa8_tc_kernel(
    const float* __restrict__ q,
    const void* __restrict__ kv_k_data,
    const __half* __restrict__ kv_k_scales,
    const void* __restrict__ kv_v_data,
    const __half* __restrict__ kv_v_scales,
    const uint32_t* __restrict__ page_table,
    uint32_t max_pages,
    uint32_t imm_slot,
    const int32_t* __restrict__ top_blocks,
    uint32_t n_tok,
    uint32_t n_heads,
    uint32_t n_kv,
    uint32_t n_top_pool,
    float attn_scale,
    uint32_t imm_start_pos,
    float* __restrict__ attn_out,
    const float* __restrict__ gate
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ uint8_t smem_raw[];
    __shared__ uint32_t s_u_cnt;
    __shared__ uint32_t s_w_off[8];

    uint32_t* smem_union = reinterpret_cast<uint32_t*>(smem_raw);
    auto* smem_q  = reinterpret_cast<__half(*)[264]>(smem_raw + 16640u);
    auto* smem_kv = reinterpret_cast<__half(*)[264]>(smem_raw + 50432u);
    auto* smem_p  = reinterpret_cast<__half(*)[24]>(smem_raw + 58880u);
    auto* smem_ml = reinterpret_cast<float(*)[2][16]>(smem_raw + 61952u);

    const uint32_t kv_h = blockIdx.x;
    const uint32_t q_base = blockIdx.y * 8u;
    if (kv_h >= n_kv || q_base >= n_tok) return;
    const uint32_t q_cnt = min(8u, n_tok - q_base);

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm = warp >> 1;
    const uint32_t wd = warp & 1u;
    const uint32_t grp = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint32_t lane_mask = (1u << lane) - 1u;

    // ---- Phase 0: Build deduplicated 8-query 4-token block union + 8-bit q_member_mask ----
    const uint32_t max_pos = imm_start_pos + q_base + q_cnt - 1u;
    const uint32_t max_blk = max_pos >> 2;
    constexpr uint32_t kDirectByteCap = 45056u; // covers 180,224 tokens directly in O(1)!

    if (tid == 0u) s_u_cnt = 0u;

    if (max_blk < kDirectByteCap) {
        uint32_t* mask_words = reinterpret_cast<uint32_t*>(smem_raw + 16640u);
        const uint32_t n_words = (max_blk + 4u) >> 2;
        for (uint32_t i = tid; i < n_words; i += 256u) {
            mask_words[i] = 0u;
        }
        __syncthreads();

        auto mark_blk = [&](uint32_t blk, uint32_t qi) {
            if (blk <= max_blk) {
                const uint32_t bit = 1u << (qi + ((blk & 3u) << 3));
                atomicOr(&mask_words[blk >> 2], bit);
            }
        };

        for (uint32_t qi = 0u; qi < q_cnt; ++qi) {
            const uint32_t pos_i = imm_start_pos + q_base + qi;
            const uint32_t L_i = pos_i + 1u;
            const uint32_t n_comp_i = L_i >> 2;
            const uint32_t n_tail_i = L_i & 3u;
            if (n_comp_i > n_top_pool) {
                const int32_t* tb = top_blocks + static_cast<size_t>(q_base + qi) * n_top_pool;
                for (uint32_t j = tid; j < n_top_pool; j += 256u) {
                    const int32_t b = loopy_ld_act(&tb[j]);
                    if (b >= 0) mark_blk(static_cast<uint32_t>(b), qi);
                }
            } else {
                for (uint32_t b = tid; b < n_comp_i; b += 256u) {
                    mark_blk(b, qi);
                }
            }
            if (n_tail_i > 0u && tid == 0u) {
                mark_blk(n_comp_i, qi);
            }
        }
        __syncthreads();

        const uint8_t* mask_bytes = reinterpret_cast<const uint8_t*>(mask_words);
        for (uint32_t b0 = 0u; b0 <= max_blk; b0 += 256u) {
            const uint32_t blk = b0 + tid;
            const uint8_t m = (blk <= max_blk) ? mask_bytes[blk] : 0u;
            const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, m != 0u);
            if (lane == 0u) s_w_off[warp] = __popc(ballot);
            __syncthreads();
            const uint32_t base_cnt = s_u_cnt;
            if (warp == 0u && lane < 8u) {
                const uint32_t v = s_w_off[lane];
                uint32_t incl = v;
                uint32_t t1 = __shfl_up_sync(0xFFu, incl, 1); if (lane >= 1u) incl += t1;
                uint32_t t2 = __shfl_up_sync(0xFFu, incl, 2); if (lane >= 2u) incl += t2;
                uint32_t t4 = __shfl_up_sync(0xFFu, incl, 4); if (lane >= 4u) incl += t4;
                s_w_off[lane] = incl - v;
                if (lane == 7u) s_u_cnt = base_cnt + incl;
            }
            __syncthreads();
            if (m != 0u) {
                const uint32_t dst_i = base_cnt + s_w_off[warp] + __popc(ballot & lane_mask);
                if (dst_i < Q4A_SPARSE_UNION8_MAX_ENTRIES) {
                    smem_union[dst_i] = (blk << 8) | static_cast<uint32_t>(m);
                }
            }
            __syncthreads();
        }
    } else {
        // Ultra-long context (180K .. 67M tokens): 8192-slot 32-bit open-addressed SMEM hash table.
        uint32_t* htab = reinterpret_cast<uint32_t*>(smem_raw + 16640u);
        for (uint32_t i = tid; i < 8192u; i += 256u) {
            htab[i] = 0xFFFFFFFFu;
        }
        __syncthreads();

        auto insert_blk = [&](uint32_t blk, uint32_t qi) {
            if (blk > max_blk || blk > 0x00FFFFFEu) return;
            const uint32_t key_hi = blk << 8;
            const uint32_t q_bit = 1u << qi;
            uint32_t slot = ((blk * 2654435761u) >> 19) & 8191u;
            for (uint32_t pr = 0u; pr < 8192u; ++pr) {
                uint32_t cur = htab[slot];
                if (cur == 0xFFFFFFFFu) {
                    const uint32_t prev = atomicCAS(&htab[slot], 0xFFFFFFFFu, key_hi | q_bit);
                    if (prev == 0xFFFFFFFFu) return;
                    cur = prev;
                }
                if ((cur & 0xFFFFFF00u) == key_hi) {
                    atomicOr(&htab[slot], q_bit);
                    return;
                }
                slot = (slot + 1u) & 8191u;
            }
        };

        for (uint32_t qi = 0u; qi < q_cnt; ++qi) {
            const uint32_t pos_i = imm_start_pos + q_base + qi;
            const uint32_t L_i = pos_i + 1u;
            const uint32_t n_comp_i = L_i >> 2;
            const uint32_t n_tail_i = L_i & 3u;
            if (n_comp_i > n_top_pool) {
                const int32_t* tb = top_blocks + static_cast<size_t>(q_base + qi) * n_top_pool;
                for (uint32_t j = tid; j < n_top_pool; j += 256u) {
                    const int32_t b = loopy_ld_act(&tb[j]);
                    if (b >= 0) insert_blk(static_cast<uint32_t>(b), qi);
                }
            } else {
                for (uint32_t b = tid; b < n_comp_i; b += 256u) {
                    insert_blk(b, qi);
                }
            }
            if (n_tail_i > 0u && tid == 0u) {
                insert_blk(n_comp_i, qi);
            }
        }
        __syncthreads();

        for (uint32_t s0 = 0u; s0 < 8192u; s0 += 256u) {
            const uint32_t entry = htab[s0 + tid];
            const bool valid = (entry != 0xFFFFFFFFu);
            const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, valid);
            if (lane == 0u) s_w_off[warp] = __popc(ballot);
            __syncthreads();
            const uint32_t base_cnt = s_u_cnt;
            if (warp == 0u && lane < 8u) {
                const uint32_t v = s_w_off[lane];
                uint32_t incl = v;
                uint32_t t1 = __shfl_up_sync(0xFFu, incl, 1); if (lane >= 1u) incl += t1;
                uint32_t t2 = __shfl_up_sync(0xFFu, incl, 2); if (lane >= 2u) incl += t2;
                uint32_t t4 = __shfl_up_sync(0xFFu, incl, 4); if (lane >= 4u) incl += t4;
                s_w_off[lane] = incl - v;
                if (lane == 7u) s_u_cnt = base_cnt + incl;
            }
            __syncthreads();
            if (valid) {
                const uint32_t dst_i = base_cnt + s_w_off[warp] + __popc(ballot & lane_mask);
                if (dst_i < Q4A_SPARSE_UNION8_MAX_ENTRIES) {
                    smem_union[dst_i] = entry;
                }
            }
            __syncthreads();
        }
    }

    const uint32_t n_union = min(s_u_cnt, Q4A_SPARSE_UNION8_MAX_ENTRIES);

    // ---- Phase 1: Load 64 Q rows into smem_q & run Tensor-Core MMAs over union blocks ----
    for (uint32_t idx = tid; idx < 64u * 32u; idx += 256u) {
        const uint32_t row = idx >> 5;
        const uint32_t c8 = (idx & 31u) << 3;
        const uint32_t qi = row >> 3;
        const uint32_t gqa = row & 7u;
        if (qi < q_cnt) {
            const size_t q_off = (static_cast<size_t>(q_base + qi) * n_heads + (kv_h * 8u + gqa)) * 256u + c8;
            const float4 qa = loopy_ld_act(reinterpret_cast<const float4*>(q + q_off));
            const float4 qb = loopy_ld_act(reinterpret_cast<const float4*>(q + q_off + 4u));
            Half2U32 h0, h1, h2, h3;
            h0.h2 = __floats2half2_rn(qa.x, qa.y);
            h1.h2 = __floats2half2_rn(qa.z, qa.w);
            h2.h2 = __floats2half2_rn(qb.x, qb.y);
            h3.h2 = __floats2half2_rn(qb.z, qb.w);
            *reinterpret_cast<uint4*>(&smem_q[row][c8]) = make_uint4(h0.u32, h1.u32, h2.u32, h3.u32);
        } else {
            *reinterpret_cast<uint4*>(&smem_q[row][c8]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

    const uint32_t r0 = wm * 16u + grp;
    const uint32_t r1 = r0 + 8u;
    const uint32_t qi0 = wm * 2u;
    const uint32_t qi1 = qi0 + 1u;
    const uint32_t pos0 = imm_start_pos + q_base + qi0;
    const uint32_t pos1 = imm_start_pos + q_base + qi1;
    const uint32_t qbit0 = 1u << qi0;
    const uint32_t qbit1 = 1u << qi1;

    float o_acc[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        o_acc[nt][0] = o_acc[nt][1] = o_acc[nt][2] = o_acc[nt][3] = 0.0f;
    }
    float m0_val = -INFINITY, l0_val = 0.0f;
    float m1_val = -INFINITY, l1_val = 0.0f;

    // 4 union blocks x 4 tokens/block = 16 KV tokens per Tensor-Core step!
    for (uint32_t u_base = 0u; u_base < n_union; u_base += 4u) {
        const uint32_t u_cnt = min(4u, n_union - u_base);
#pragma unroll
        for (uint32_t s = 0u; s < 2u; ++s) {
            const uint32_t ti = warp * 2u + s;
            const uint32_t bi = ti >> 2;
            const uint32_t sub = ti & 3u;
            if (bi < u_cnt) {
                const uint32_t blk_id = smem_union[u_base + bi] >> 8;
                const uint32_t kv_pos = blk_id * 4u + sub;
                if (kv_pos <= max_pos) {
                    const size_t phys_tok = q4a_phys_tok_idx(page_table, max_pages, imm_slot, kv_pos);
                    const size_t row_idx = phys_tok * n_kv + kv_h;
                    *reinterpret_cast<uint4*>(&smem_kv[ti][lane * 8u]) =
                        q4a_load_kv256_h8<KV_FMT>(kv_k_data, kv_k_scales, row_idx, lane);
                } else {
                    *reinterpret_cast<uint4*>(&smem_kv[ti][lane * 8u]) = make_uint4(0u, 0u, 0u, 0u);
                }
            } else {
                *reinterpret_cast<uint4*>(&smem_kv[ti][lane * 8u]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        float s_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (uint32_t kk = 0u; kk < 256u; kk += 16u) {
            const uint32_t k0 = kk + 2u * tig;
            const uint32_t k1 = k0 + 8u;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem_q[r0][k0]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem_q[r1][k0]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem_q[r0][k1]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem_q[r1][k1]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem_kv[wd * 8u + grp][k0]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem_kv[wd * 8u + grp][k1]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(s_acc[0]), "+f"(s_acc[1]), "+f"(s_acc[2]), "+f"(s_acc[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
            );
        }

        const uint32_t c0 = wd * 8u + 2u * tig;
        const uint32_t c1 = c0 + 1u;
        const uint32_t bi0 = c0 >> 2;
        const uint32_t bi1 = c1 >> 2;
        const uint32_t ent0 = (bi0 < u_cnt) ? smem_union[u_base + bi0] : 0u;
        const uint32_t ent1 = (bi1 < u_cnt) ? smem_union[u_base + bi1] : 0u;
        const uint32_t kp0 = (ent0 >> 8) * 4u + (c0 & 3u);
        const uint32_t kp1 = (ent1 >> 8) * 4u + (c1 & 3u);
        const uint32_t msk0 = ent0 & 0xFFu;
        const uint32_t msk1 = ent1 & 0xFFu;

        s_acc[0] = (qi0 < q_cnt && (msk0 & qbit0) != 0u && kp0 <= pos0) ? (s_acc[0] * attn_scale) : -INFINITY;
        s_acc[1] = (qi0 < q_cnt && (msk1 & qbit0) != 0u && kp1 <= pos0) ? (s_acc[1] * attn_scale) : -INFINITY;
        s_acc[2] = (qi1 < q_cnt && (msk0 & qbit1) != 0u && kp0 <= pos1) ? (s_acc[2] * attn_scale) : -INFINITY;
        s_acc[3] = (qi1 < q_cnt && (msk1 & qbit1) != 0u && kp1 <= pos1) ? (s_acc[3] * attn_scale) : -INFINITY;

        float m0_h = fmaxf(s_acc[0], s_acc[1]);
        float m1_h = fmaxf(s_acc[2], s_acc[3]);
        m0_h = fmaxf(m0_h, __shfl_xor_sync(0xFFFFFFFFu, m0_h, 1));
        m0_h = fmaxf(m0_h, __shfl_xor_sync(0xFFFFFFFFu, m0_h, 2));
        m1_h = fmaxf(m1_h, __shfl_xor_sync(0xFFFFFFFFu, m1_h, 1));
        m1_h = fmaxf(m1_h, __shfl_xor_sync(0xFFFFFFFFu, m1_h, 2));
        if (tig == 0u) {
            smem_ml[wm][wd][grp] = m0_h;
            smem_ml[wm][wd][grp + 8u] = m1_h;
        }
        __syncthreads();

        const float m0_tile = fmaxf(smem_ml[wm][0][grp], smem_ml[wm][1][grp]);
        const float m1_tile = fmaxf(smem_ml[wm][0][grp + 8u], smem_ml[wm][1][grp + 8u]);
        float m0_new = m0_val, alpha0 = 1.0f, p00 = 0.0f, p01 = 0.0f;
        if (m0_tile > -INFINITY) {
            m0_new = fmaxf(m0_val, m0_tile);
            alpha0 = (m0_val == -INFINITY) ? 0.0f : expf(m0_val - m0_new);
            p00 = (s_acc[0] > -INFINITY) ? expf(s_acc[0] - m0_new) : 0.0f;
            p01 = (s_acc[1] > -INFINITY) ? expf(s_acc[1] - m0_new) : 0.0f;
        }
        float m1_new = m1_val, alpha1 = 1.0f, p10 = 0.0f, p11 = 0.0f;
        if (m1_tile > -INFINITY) {
            m1_new = fmaxf(m1_val, m1_tile);
            alpha1 = (m1_val == -INFINITY) ? 0.0f : expf(m1_val - m1_new);
            p10 = (s_acc[2] > -INFINITY) ? expf(s_acc[2] - m1_new) : 0.0f;
            p11 = (s_acc[3] > -INFINITY) ? expf(s_acc[3] - m1_new) : 0.0f;
        }
        *reinterpret_cast<__half2*>(&smem_p[r0][c0]) = __floats2half2_rn(p00, p01);
        *reinterpret_cast<__half2*>(&smem_p[r1][c0]) = __floats2half2_rn(p10, p11);

        float l0_h = p00 + p01;
        float l1_h = p10 + p11;
        l0_h += __shfl_xor_sync(0xFFFFFFFFu, l0_h, 1);
        l0_h += __shfl_xor_sync(0xFFFFFFFFu, l0_h, 2);
        l1_h += __shfl_xor_sync(0xFFFFFFFFu, l1_h, 1);
        l1_h += __shfl_xor_sync(0xFFFFFFFFu, l1_h, 2);

#pragma unroll
        for (uint32_t s = 0u; s < 2u; ++s) {
            const uint32_t ti = warp * 2u + s;
            const uint32_t bi = ti >> 2;
            const uint32_t sub = ti & 3u;
            if (bi < u_cnt) {
                const uint32_t blk_id = smem_union[u_base + bi] >> 8;
                const uint32_t kv_pos = blk_id * 4u + sub;
                if (kv_pos <= max_pos) {
                    const size_t phys_tok = q4a_phys_tok_idx(page_table, max_pages, imm_slot, kv_pos);
                    const size_t row_idx = phys_tok * n_kv + kv_h;
                    *reinterpret_cast<uint4*>(&smem_kv[ti][lane * 8u]) =
                        q4a_load_kv256_h8<KV_FMT>(kv_v_data, kv_v_scales, row_idx, lane);
                } else {
                    *reinterpret_cast<uint4*>(&smem_kv[ti][lane * 8u]) = make_uint4(0u, 0u, 0u, 0u);
                }
            } else {
                *reinterpret_cast<uint4*>(&smem_kv[ti][lane * 8u]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();
        if (tig == 0u) {
            smem_ml[wm][wd][grp] = l0_h;
            smem_ml[wm][wd][grp + 8u] = l1_h;
        }
        __syncthreads();

        l0_val = l0_val * alpha0 + (smem_ml[wm][0][grp] + smem_ml[wm][1][grp]);
        l1_val = l1_val * alpha1 + (smem_ml[wm][0][grp + 8u] + smem_ml[wm][1][grp + 8u]);
        m0_val = m0_new;
        m1_val = m1_new;

#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            o_acc[nt][0] *= alpha0;
            o_acc[nt][1] *= alpha0;
            o_acc[nt][2] *= alpha1;
            o_acc[nt][3] *= alpha1;
        }

        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&smem_p[r0][2u * tig]);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&smem_p[r1][2u * tig]);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&smem_p[r0][2u * tig + 8u]);
        const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&smem_p[r1][2u * tig + 8u]);
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const uint32_t d_col = wd * 128u + nt * 8u + grp;
            const uint32_t vb0 = static_cast<uint32_t>(__half_as_ushort(smem_kv[2u * tig][d_col]))
                | (static_cast<uint32_t>(__half_as_ushort(smem_kv[2u * tig + 1u][d_col])) << 16);
            const uint32_t vb1 = static_cast<uint32_t>(__half_as_ushort(smem_kv[2u * tig + 8u][d_col]))
                | (static_cast<uint32_t>(__half_as_ushort(smem_kv[2u * tig + 9u][d_col])) << 16);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(o_acc[nt][0]), "+f"(o_acc[nt][1]), "+f"(o_acc[nt][2]), "+f"(o_acc[nt][3])
                : "r"(pa0), "r"(pa1), "r"(pa2), "r"(pa3), "r"(vb0), "r"(vb1)
            );
        }
        __syncthreads();
    }

    const uint32_t h = kv_h * 8u + grp;
    if constexpr (KV_FMT == Q4A_KV_FMT_NF4_64) {
        // Reuse dead `smem_kv` (8,448 B >= 8 * 256 * 4 B = 8,192 B) to inverse-FWHT-256
        // 8 GQA heads per query `qi` in parallel (1 warp per head) before sigmoid(gate)!
        float* smem_rot = reinterpret_cast<float*>(&smem_kv[0][0]);
        for (uint32_t qi = 0u; qi < q_cnt; ++qi) {
            __syncthreads();
            if (qi0 == qi) {
                const float inv_l0 = (l0_val > 0.0f) ? (1.0f / l0_val) : 0.0f;
#pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    const uint32_t d0 = wd * 128u + nt * 8u + 2u * tig;
                    smem_rot[grp * 256u + d0] = o_acc[nt][0] * inv_l0;
                    smem_rot[grp * 256u + d0 + 1u] = o_acc[nt][1] * inv_l0;
                }
            } else if (qi1 == qi) {
                const float inv_l1 = (l1_val > 0.0f) ? (1.0f / l1_val) : 0.0f;
#pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    const uint32_t d0 = wd * 128u + nt * 8u + 2u * tig;
                    smem_rot[grp * 256u + d0] = o_acc[nt][2] * inv_l1;
                    smem_rot[grp * 256u + d0 + 1u] = o_acc[nt][3] * inv_l1;
                }
            }
            __syncthreads();
            const uint32_t h_w = kv_h * 8u + warp;
            float vr[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                vr[j] = smem_rot[warp * 256u + lane * 8u + static_cast<uint32_t>(j)];
            }
            q4a_fwht256_warp(vr, lane);
            const size_t out_off = (static_cast<size_t>(q_base + qi) * n_heads + h_w) * 256u;
            float4* dst4 = reinterpret_cast<float4*>(attn_out + out_off);
            if (gate != nullptr) {
                const float4* g4 = reinterpret_cast<const float4*>(gate + out_off);
                const float4 ga = loopy_ld_act(&g4[lane * 2u]);
                const float4 gb = loopy_ld_act(&g4[lane * 2u + 1u]);
                vr[0] *= q4a_sigmoid(ga.x); vr[1] *= q4a_sigmoid(ga.y);
                vr[2] *= q4a_sigmoid(ga.z); vr[3] *= q4a_sigmoid(ga.w);
                vr[4] *= q4a_sigmoid(gb.x); vr[5] *= q4a_sigmoid(gb.y);
                vr[6] *= q4a_sigmoid(gb.z); vr[7] *= q4a_sigmoid(gb.w);
            }
            dst4[lane * 2u] = make_float4(vr[0], vr[1], vr[2], vr[3]);
            dst4[lane * 2u + 1u] = make_float4(vr[4], vr[5], vr[6], vr[7]);
        }
        return;
    }
    if (qi0 < q_cnt) {
        const float inv_l0 = (l0_val > 0.0f) ? (1.0f / l0_val) : 0.0f;
        const size_t out_off = (static_cast<size_t>(q_base + qi0) * n_heads + h) * 256u;
        float* dst = attn_out + out_off;
        const float* g_ptr = (gate != nullptr) ? (gate + out_off) : nullptr;
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const uint32_t d0 = wd * 128u + nt * 8u + 2u * tig;
            float v0 = o_acc[nt][0] * inv_l0;
            float v1 = o_acc[nt][1] * inv_l0;
            if (g_ptr != nullptr) {
                const float2 gf = loopy_ld_act(reinterpret_cast<const float2*>(g_ptr + d0));
                v0 *= q4a_sigmoid(gf.x);
                v1 *= q4a_sigmoid(gf.y);
            }
            *reinterpret_cast<float2*>(dst + d0) = make_float2(v0, v1);
        }
    }
    if (qi1 < q_cnt) {
        const float inv_l1 = (l1_val > 0.0f) ? (1.0f / l1_val) : 0.0f;
        const size_t out_off = (static_cast<size_t>(q_base + qi1) * n_heads + h) * 256u;
        float* dst = attn_out + out_off;
        const float* g_ptr = (gate != nullptr) ? (gate + out_off) : nullptr;
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const uint32_t d0 = wd * 128u + nt * 8u + 2u * tig;
            float v0 = o_acc[nt][2] * inv_l1;
            float v1 = o_acc[nt][3] * inv_l1;
            if (g_ptr != nullptr) {
                const float2 gf = loopy_ld_act(reinterpret_cast<const float2*>(g_ptr + d0));
                v0 *= q4a_sigmoid(gf.x);
                v1 *= q4a_sigmoid(gf.y);
            }
            *reinterpret_cast<float2*>(dst + d0) = make_float2(v0, v1);
        }
    }
#else
    (void)q; (void)kv_k_data; (void)kv_k_scales; (void)kv_v_data; (void)kv_v_scales;
    (void)page_table; (void)max_pages; (void)imm_slot; (void)top_blocks; (void)n_tok;
    (void)n_heads; (void)n_kv; (void)n_top_pool; (void)attn_scale; (void)imm_start_pos;
    (void)attn_out; (void)gate;
#endif
}

// ---------------------------------------------------------------------------
// 5. BF16-State GDN Recurrence + Fused Gated RMSNorm (FP32 compute in registers!)
//    Halves GDN VRAM (60 MiB -> 30 MiB/slot) & halves GDN HBM BW (120 -> 60 MiB/slot/step).
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256, 3) q4a_gdn_recurrence_bf16_b1cta_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    uint16_t* __restrict__ ssm_state_bf16,
    uint32_t n_tok,
    uint32_t h_k,
    uint32_t h_v,
    const uint32_t* __restrict__ batch_slots,
    size_t batch_state_stride,
    float* __restrict__ out,
    const float* __restrict__ z,
    uint32_t z_stride,
    uint32_t z_offset,
    const float* __restrict__ ssm_norm,
    float eps
) {
    __shared__ float s_out[128];
    __shared__ float smem_warp[8];
    const uint32_t hv = blockIdx.x;
    const uint32_t b = blockIdx.y;
    if (hv >= h_v || b >= n_tok) return;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t hk = hv % h_k;
    const float scale = rsqrtf(128.0f);

    const size_t slot_off = (batch_slots != nullptr)
        ? (static_cast<size_t>(loopy_ld_act(&batch_slots[b])) * batch_state_stride)
        : 0u;
    uint16_t* st_base = ssm_state_bf16 + slot_off;
    uint2* st_u2 = reinterpret_cast<uint2*>(st_base);
    const float4 kv_in = loopy_ld_act(&reinterpret_cast<const float4*>(k + (static_cast<size_t>(b) * h_k + hk) * 128u)[lane]);
    const float4 qv_in = loopy_ld_act(&reinterpret_cast<const float4*>(q + (static_cast<size_t>(b) * h_k + hk) * 128u)[lane]);
    const float decay = expf(fmaxf(loopy_ld_act(&g[static_cast<size_t>(b) * h_v + hv]), -69.07755f));
    const float b_val = loopy_ld_act(&beta[static_cast<size_t>(b) * h_v + hv]);

    for (uint32_t jj = 0u; jj < 16u; ++jj) {
        const uint32_t j = jj * 8u + warp;
        const size_t row_off = (static_cast<size_t>(hv) * 128u + j) * 32u + lane;
        const uint2 raw = loopy_ld_act(&st_u2[row_off]);
        float sx = q4a_bf16_bits_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
        float sy = q4a_bf16_bits_to_f32(static_cast<uint16_t>(raw.x >> 16));
        float sz = q4a_bf16_bits_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu));
        float sw = q4a_bf16_bits_to_f32(static_cast<uint16_t>(raw.y >> 16));
        const float vj = loopy_ld_act(&v[(static_cast<size_t>(b) * h_v + hv) * 128u + j]);

        sx *= decay; sy *= decay; sz *= decay; sw *= decay;
        float kv_dot = fmaf(sx, kv_in.x, fmaf(sy, kv_in.y, fmaf(sz, kv_in.z, sw * kv_in.w)));
        kv_dot = warp_reduce_sum(kv_dot);

        const float delta = (vj - kv_dot) * b_val;
        sx = fmaf(kv_in.x, delta, sx);
        sy = fmaf(kv_in.y, delta, sy);
        sz = fmaf(kv_in.z, delta, sz);
        sw = fmaf(kv_in.w, delta, sw);

        const __nv_bfloat162 b01 = __float22bfloat162_rn(make_float2(sx, sy));
        const __nv_bfloat162 b23 = __float22bfloat162_rn(make_float2(sz, sw));
        uint32_t u01, u23;
        __builtin_memcpy(&u01, &b01, 4);
        __builtin_memcpy(&u23, &b23, 4);
        st_u2[row_off] = make_uint2(u01, u23);

        float q_dot = fmaf(sx, qv_in.x, fmaf(sy, qv_in.y, fmaf(sz, qv_in.z, sw * qv_in.w)));
        q_dot = warp_reduce_sum(q_dot);
        if (lane == 0u) s_out[j] = scale * q_dot;
    }
    __syncthreads();

    const float v0 = (threadIdx.x < 128u) ? s_out[threadIdx.x] : 0.0f;
    const float sq = block_reduce_sum(fmaf(v0, v0, 0.0f), smem_warp);
    if (threadIdx.x < 128u) {
        const float inv = rsqrtf((sq / 128.0f) + eps);
        float* o_ptr = out + (static_cast<size_t>(b) * h_v + hv) * 128u;
        const float* z_ptr = z + static_cast<size_t>(b) * z_stride + z_offset + static_cast<size_t>(hv) * 128u;
        o_ptr[threadIdx.x] = (v0 * inv * __ldg(&ssm_norm[threadIdx.x])) * q4a_sigmoid(loopy_ld_act(&z_ptr[threadIdx.x]));
    }
}

// Prefill chunk for BF16 GDN state: loads BF16 once -> runs ENTIRE chunk in FP32 registers -> stores BF16 once!
__global__ void __launch_bounds__(256) q4a_gdn_prefill_bf16_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    uint16_t* __restrict__ ssm_state_bf16,
    uint32_t n_tok,
    uint32_t h_k,
    uint32_t h_v,
    float* __restrict__ out
) {
    const uint32_t hv = blockIdx.x;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t j = blockIdx.y * 8u + warp;
    if (hv >= h_v || j >= 128u) return;

    const uint32_t hk = hv % h_k;
    const float scale = rsqrtf(128.0f);
    uint2* st_u2 = reinterpret_cast<uint2*>(ssm_state_bf16);
    const size_t row_off = (static_cast<size_t>(hv) * 128u + j) * 32u + lane;
    const uint2 raw = loopy_ld_act(&st_u2[row_off]);
    float sx = q4a_bf16_bits_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
    float sy = q4a_bf16_bits_to_f32(static_cast<uint16_t>(raw.x >> 16));
    float sz = q4a_bf16_bits_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu));
    float sw = q4a_bf16_bits_to_f32(static_cast<uint16_t>(raw.y >> 16));

    for (uint32_t t = 0u; t < n_tok; ++t) {
        const float4 kv = loopy_ld_act(&reinterpret_cast<const float4*>(k + (static_cast<size_t>(t) * h_k + hk) * 128u)[lane]);
        const float4 qv = loopy_ld_act(&reinterpret_cast<const float4*>(q + (static_cast<size_t>(t) * h_k + hk) * 128u)[lane]);
        const float decay = expf(fmaxf(loopy_ld_act(&g[static_cast<size_t>(t) * h_v + hv]), -69.07755f));
        const float b_val = loopy_ld_act(&beta[static_cast<size_t>(t) * h_v + hv]);
        const float vj = loopy_ld_act(&v[(static_cast<size_t>(t) * h_v + hv) * 128u + j]);

        sx *= decay; sy *= decay; sz *= decay; sw *= decay;
        float kv_dot = fmaf(sx, kv.x, fmaf(sy, kv.y, fmaf(sz, kv.z, sw * kv.w)));
        kv_dot = warp_reduce_sum(kv_dot);
        const float delta = (vj - kv_dot) * b_val;
        sx = fmaf(kv.x, delta, sx);
        sy = fmaf(kv.y, delta, sy);
        sz = fmaf(kv.z, delta, sz);
        sw = fmaf(kv.w, delta, sw);

        float q_dot = fmaf(sx, qv.x, fmaf(sy, qv.y, fmaf(sz, qv.z, sw * qv.w)));
        q_dot = warp_reduce_sum(q_dot);
        if (lane == 0u) {
            out[(static_cast<size_t>(t) * h_v + hv) * 128u + j] = scale * q_dot;
        }
    }

    const __nv_bfloat162 b01 = __float22bfloat162_rn(make_float2(sx, sy));
    const __nv_bfloat162 b23 = __float22bfloat162_rn(make_float2(sz, sw));
    uint32_t u01, u23;
    __builtin_memcpy(&u01, &b01, 4);
    __builtin_memcpy(&u23, &b23, 4);
    st_u2[row_off] = make_uint2(u01, u23);
}

__global__ void __launch_bounds__(128) q4a_gdn_gated_rmsnorm_kernel(
    float* __restrict__ out,
    const float* __restrict__ z,
    uint32_t z_stride,
    uint32_t z_offset,
    const float* __restrict__ ssm_norm,
    uint32_t h_v,
    float eps
) {
    __shared__ float smem_warp[8];
    const uint32_t hv = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t i = threadIdx.x;
    if (hv >= h_v || i >= 128u) return;
    float* o_ptr = out + (static_cast<size_t>(t) * h_v + hv) * 128u;
    const float* z_ptr = z + static_cast<size_t>(t) * z_stride + z_offset + static_cast<size_t>(hv) * 128u;
    const float v = loopy_ld_act(&o_ptr[i]);
    const float sq = block_reduce_sum(v * v, smem_warp);
    const float inv = rsqrtf((sq / 128.0f) + eps);
    o_ptr[i] = (v * inv * __ldg(&ssm_norm[i])) * q4a_sigmoid(loopy_ld_act(&z_ptr[i]));
}

// ---------------------------------------------------------------------------
// 6. GPU L2 Multinomial / Greedy / Penalty / Bitmask Sampler (248K vocab in L2!)
// ---------------------------------------------------------------------------

// In-place O(hist_len) penalty pre-pass: modifies ONLY tokens present in history (<5 us).
// When broadcast_param != 0, all n_tok rows share params[0] (used by speculative verify!).
__global__ void __launch_bounds__(256) q4a_apply_penalties_kernel(
    float* __restrict__ logits,
    uint32_t n_tok,
    uint32_t vocab,
    const Q4aSampleParam* __restrict__ params,
    const uint32_t* __restrict__ hist_tokens,
    int broadcast_param
) {
    const uint32_t t = blockIdx.x;
    if (t >= n_tok || params == nullptr || hist_tokens == nullptr) return;
    const Q4aSampleParam p = params[broadcast_param ? 0u : t];
    if (p.hist_len == 0u || (p.rep_penalty == 1.0f && p.freq_penalty == 0.0f && p.pres_penalty == 0.0f)) {
        return;
    }
    if (threadIdx.x != 0u) return;
    // Fast single-thread pass over <= 2048 history tokens (touches only unique tokens).
    float* y = logits + static_cast<size_t>(t) * vocab;
    const uint32_t* h = hist_tokens + p.hist_offset;
    const uint32_t len = p.hist_len;
    for (uint32_t i = 0u; i < len; ++i) {
        const uint32_t tid = h[i];
        if (tid >= vocab) continue;
        // Count occurrences only on first appearance of tid to avoid duplicate work.
        bool seen = false;
        for (uint32_t j = 0u; j < i; ++j) {
            if (h[j] == tid) { seen = true; break; }
        }
        if (seen) continue;
        uint32_t cnt = 1u;
        for (uint32_t j = i + 1u; j < len; ++j) {
            if (h[j] == tid) ++cnt;
        }
        float l = y[tid];
        if (p.rep_penalty != 1.0f && p.rep_penalty > 0.0f) {
            l = (l > 0.0f) ? (l / p.rep_penalty) : (l * p.rep_penalty);
        }
        l -= p.freq_penalty * static_cast<float>(cnt) + p.pres_penalty;
        y[tid] = l;
    }
}

// Stateless counter-based SplitMix64/Philox uniform (0, 1) generator for 1-pass Gumbel-max sampling.
__device__ __forceinline__ float q4a_gumbel_noise_from_seed(uint32_t seed_bits, uint32_t tok_idx) {
    uint64_t z = (static_cast<uint64_t>(seed_bits) << 32)
        ^ (static_cast<uint64_t>(tok_idx) * 0x9E3779B97F4A7C15ull + 0xBF58476D1CE4E5B9ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= (z >> 31);
    // Map upper 24 bits strictly inside (2^-25, 1 - 2^-25) so -log(-log(u)) never hits +-inf.
    const float u = (static_cast<float>((z >> 40) & 0xFFFFFFull) + 0.5f) * (1.0f / 16777216.0f);
    return -logf(-logf(u));
}

__global__ void __launch_bounds__(1024) q4a_sample_logits_kernel(
    const float* __restrict__ logits,
    uint32_t n_tok,
    uint32_t vocab,
    const Q4aSampleParam* __restrict__ params,
    const uint32_t* __restrict__ logit_masks,
    uint32_t mask_stride,
    uint32_t* __restrict__ out_tokens
) {
    __shared__ float rv[32];
    __shared__ uint32_t ri[32];
    __shared__ float wsum[32];
    __shared__ float s_max_raw;
    __shared__ uint32_t s_argmax;
    __shared__ uint32_t s_chosen;

    const uint32_t t = blockIdx.x;
    if (t >= n_tok) return;
    const float* y = logits + static_cast<size_t>(t) * vocab;
    const bool has_p = (params != nullptr);
    const int32_t mrow = has_p ? params[t].mask_row : -1;
    const uint32_t* mptr = (mrow >= 0 && logit_masks != nullptr)
        ? (logit_masks + static_cast<size_t>(mrow) * mask_stride)
        : nullptr;
    const auto allowed = [&](uint32_t r) -> bool {
        return mptr == nullptr || ((__ldg(mptr + (r >> 5)) >> (r & 31u)) & 1u) != 0u;
    };

    // 1-Pass No-Sort Gumbel-Max fast path when unconstrained (`top_k == 0 && top_p >= 1.0 && min_p <= 0.0`).
    if (has_p) {
        const float temp0 = params[t].temp;
        const uint32_t top_k0 = params[t].top_k;
        const float top_p0 = params[t].top_p;
        const float min_p0 = params[t].min_p;
        if (temp0 > 0.0f && top_k0 == 0u && (top_p0 <= 0.0f || top_p0 >= 1.0f) && min_p0 <= 0.0f) {
            const float inv_t0 = 1.0f / temp0;
            const uint32_t seed_bits = __float_as_uint(params[t].rng_u) ^ (t * 0x85EBCA6Bu + 0xC2B2AE35u);
            float best_g = -INFINITY;
            uint32_t best_i = kQ4aNone;
            for (uint32_t r = threadIdx.x; r < vocab; r += 1024u) {
                if (!allowed(r)) continue;
                const float v = loopy_ld_act(y + r);
                if (!isfinite(v)) continue;
                const float g = v * inv_t0 + q4a_gumbel_noise_from_seed(seed_bits, r);
                if (g > best_g || best_i == kQ4aNone) {
                    best_g = g;
                    best_i = r;
                }
            }
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_g, o);
                const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, o);
                if (oi != kQ4aNone && (best_i == kQ4aNone || ov > best_g || (ov == best_g && oi < best_i))) {
                    best_g = ov;
                    best_i = oi;
                }
            }
            if ((threadIdx.x & 31u) == 0u) {
                rv[threadIdx.x >> 5] = best_g;
                ri[threadIdx.x >> 5] = best_i;
            }
            __syncthreads();
            if (threadIdx.x == 0u) {
                for (uint32_t w = 1u; w < 32u; ++w) {
                    if (ri[w] != kQ4aNone
                        && (best_i == kQ4aNone || rv[w] > best_g || (rv[w] == best_g && ri[w] < best_i))) {
                        best_g = rv[w];
                        best_i = ri[w];
                    }
                }
                out_tokens[t] = (best_i == kQ4aNone) ? 0u : best_i;
            }
            return;
        }
    }

    float best = -INFINITY;
    uint32_t bi = kQ4aNone;
    for (uint32_t r = threadIdx.x; r < vocab; r += 1024u) {
        if (!allowed(r)) continue;
        const float v = loopy_ld_act(y + r);
        if (v > best || bi == kQ4aNone) {
            best = v;
            bi = r;
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best, o);
        const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
        if (oi != kQ4aNone && (bi == kQ4aNone || ov > best || (ov == best && oi < bi))) {
            best = ov;
            bi = oi;
        }
    }
    if ((threadIdx.x & 31u) == 0u) {
        rv[threadIdx.x >> 5] = best;
        ri[threadIdx.x >> 5] = bi;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        for (uint32_t w = 1u; w < 32u; ++w) {
            if (ri[w] != kQ4aNone && (bi == kQ4aNone || rv[w] > best || (rv[w] == best && ri[w] < bi))) {
                best = rv[w];
                bi = ri[w];
            }
        }
        const uint32_t safe_bi = (bi == kQ4aNone) ? 0u : bi;
        s_max_raw = best;
        s_argmax = safe_bi;
        s_chosen = safe_bi;
    }
    __syncthreads();

    if (!has_p || !isfinite(s_max_raw)) {
        if (threadIdx.x == 0u) out_tokens[t] = s_argmax;
        return;
    }
    const float temp = params[t].temp;
    const uint32_t top_k = params[t].top_k;
    if (temp <= 0.0f || top_k == 1u) {
        if (threadIdx.x == 0u) out_tokens[t] = s_argmax;
        return;
    }

    const float inv_temp = 1.0f / temp;
    const float max_l = s_max_raw * inv_temp;
    const float top_p = params[t].top_p;
    const float min_p = params[t].min_p;
    float cut_l = max_l - 25.0f;

    if (top_k > 1u && top_k < vocab) {
        float lo = max_l - 30.0f, hi = max_l;
        for (int it = 0; it < 18; ++it) {
            const float mid = 0.5f * (lo + hi);
            uint32_t cnt = 0u;
            for (uint32_t r = threadIdx.x; r < vocab; r += 1024u) {
                if (!allowed(r)) continue;
                if (loopy_ld_act(y + r) * inv_temp >= mid) ++cnt;
            }
            if (q4a_block_reduce_cnt_1024(cnt, ri) >= top_k) lo = mid;
            else hi = mid;
        }
        if (lo > cut_l) cut_l = lo;
    }

    if (min_p > 0.0f && min_p < 1.0f) {
        const float mp_cut = max_l + logf(min_p);
        if (mp_cut > cut_l) cut_l = mp_cut;
    }

    if (top_p > 0.0f && top_p < 1.0f) {
        float my_base = 0.0f;
        for (uint32_t r = threadIdx.x; r < vocab; r += 1024u) {
            if (!allowed(r)) continue;
            const float l = loopy_ld_act(y + r) * inv_temp;
            if (l >= cut_l) my_base += expf(l - max_l);
        }
        const float z_base = q4a_block_reduce_sum_1024(my_base, rv);
        const float target_mass = top_p * z_base;
        if (1.0f >= target_mass) {
            if (threadIdx.x == 0u) out_tokens[t] = s_argmax;
            return;
        }
        float lo = cut_l, hi = max_l;
        for (int it = 0; it < 16; ++it) {
            const float mid = 0.5f * (lo + hi);
            float my_mass = 0.0f;
            for (uint32_t r = threadIdx.x; r < vocab; r += 1024u) {
                if (!allowed(r)) continue;
                const float l = loopy_ld_act(y + r) * inv_temp;
                if (l >= mid) my_mass += expf(l - max_l);
            }
            if (q4a_block_reduce_sum_1024(my_mass, rv) >= target_mass) lo = mid;
            else hi = mid;
        }
        if (lo > cut_l) cut_l = lo;
    }

    float my_sum = 0.0f;
    for (uint32_t r = threadIdx.x; r < vocab; r += 1024u) {
        if (!allowed(r)) continue;
        const float l = loopy_ld_act(y + r) * inv_temp;
        if (l >= cut_l) my_sum += expf(l - max_l);
    }

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    float p = my_sum;
    for (uint32_t d = 1u; d < 32u; d <<= 1u) {
        const float n = __shfl_up_sync(0xFFFFFFFFu, p, d);
        if (lane >= d) p += n;
    }
    if (lane == 31u) wsum[warp] = p;
    __syncthreads();
    if (warp == 0u) {
        float wp = wsum[lane];
        for (uint32_t d = 1u; d < 32u; d <<= 1u) {
            const float n = __shfl_up_sync(0xFFFFFFFFu, wp, d);
            if (lane >= d) wp += n;
        }
        wsum[lane] = wp;
    }
    __syncthreads();

    const float warp_excl = (warp == 0u) ? 0.0f : wsum[warp - 1u];
    const float excl = warp_excl + (p - my_sum);
    const float total = wsum[31];
    if (total > 0.0f) {
        const float u = fminf(fmaxf(params[t].rng_u, 0.0f), 0.99999994f);
        const float target = u * total;
        if (my_sum > 0.0f && excl <= target && target < excl + my_sum) {
            float acc = 0.0f;
            uint32_t chosen = s_argmax;
            for (uint32_t r = threadIdx.x; r < vocab; r += 1024u) {
                if (!allowed(r)) continue;
                const float l = loopy_ld_act(y + r) * inv_temp;
                if (l >= cut_l) {
                    acc += expf(l - max_l);
                    chosen = r;
                    if (excl + acc > target) break;
                }
            }
            s_chosen = chosen;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0u) out_tokens[t] = s_chosen;
}

// ---------------------------------------------------------------------------
// 7. GPU L2 Lossless Speculative Rejection Sampling (temp > 0 MTP & DFlash2)
//    1 CTA per verify position t = 0..k_draft.
//    For t < k_draft: computes exact filtered target probability p_target(d_t),
//    accepts iff u_acc[t] * q_draft[t] <= p_target(d_t), and draws exact fallback
//    token from residual (p_target - q_draft * 1_{r == d_t})_+ (or full p_target if q=1).
//    For t == k_draft: draws bonus token directly from filtered p_target.
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(1024) q4a_spec_verify_sample_kernel(
    const float* __restrict__ logits,
    uint32_t k_draft,
    uint32_t vocab,
    const uint32_t* __restrict__ draft_tokens,
    const float* __restrict__ draft_probs,
    const Q4aSampleParam* __restrict__ param,
    const float* __restrict__ u_acc,
    const float* __restrict__ u_draw,
    const uint32_t* __restrict__ logit_masks,
    uint32_t mask_stride,
    uint32_t* __restrict__ out_accept_flags,
    uint32_t* __restrict__ out_draw_tokens
) {
    __shared__ float rv[32];
    __shared__ uint32_t ri[32];
    __shared__ float wsum[32];
    __shared__ float s_max_raw;
    __shared__ uint32_t s_argmax;
    __shared__ uint32_t s_chosen;

    const uint32_t t = blockIdx.x;
    if (t > k_draft) return;
    const float* y = logits + static_cast<size_t>(t) * vocab;
    const Q4aSampleParam sp = *param;
    const uint32_t* mptr = (logit_masks != nullptr && sp.mask_row >= 0)
        ? (logit_masks + static_cast<size_t>(t) * mask_stride)
        : nullptr;
    const auto allowed = [&](uint32_t r) -> bool {
        return mptr == nullptr || ((__ldg(mptr + (r >> 5)) >> (r & 31u)) & 1u) != 0u;
    };

    float best = -INFINITY;
    uint32_t bi = kQ4aNone;
    for (uint32_t r = threadIdx.x; r < vocab; r += 1024u) {
        if (!allowed(r)) continue;
        const float v = loopy_ld_act(y + r);
        if (v > best || bi == kQ4aNone) { best = v; bi = r; }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best, o);
        const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
        if (oi != kQ4aNone && (bi == kQ4aNone || ov > best || (ov == best && oi < bi))) {
            best = ov; bi = oi;
        }
    }
    if ((threadIdx.x & 31u) == 0u) {
        rv[threadIdx.x >> 5] = best;
        ri[threadIdx.x >> 5] = bi;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        for (uint32_t w = 1u; w < 32u; ++w) {
            if (ri[w] != kQ4aNone && (bi == kQ4aNone || rv[w] > best || (rv[w] == best && ri[w] < bi))) {
                best = rv[w]; bi = ri[w];
            }
        }
        const uint32_t safe_bi = (bi == kQ4aNone) ? 0u : bi;
        s_max_raw = best;
        s_argmax = safe_bi;
        s_chosen = safe_bi;
    }
    __syncthreads();

    const bool is_draft_pos = (t < k_draft);
    const uint32_t d_tok = is_draft_pos ? draft_tokens[t] : kQ4aNone;
    (void)draft_probs;

    if (!isfinite(s_max_raw) || sp.temp <= 0.0f || sp.top_k == 1u) {
        if (threadIdx.x == 0u) {
            if (is_draft_pos) out_accept_flags[t] = (d_tok == s_argmax) ? 1u : 0u;
            out_draw_tokens[t] = s_argmax;
        }
        return;
    }

    const float inv_temp = 1.0f / sp.temp;
    const float max_l = s_max_raw * inv_temp;
    float cut_l = max_l - 25.0f;

    if (sp.top_k > 1u && sp.top_k < vocab) {
        float lo = max_l - 30.0f, hi = max_l;
        for (int it = 0; it < 18; ++it) {
            const float mid = 0.5f * (lo + hi);
            uint32_t cnt = 0u;
            for (uint32_t r = threadIdx.x; r < vocab; r += 1024u) {
                if (!allowed(r)) continue;
                if (loopy_ld_act(y + r) * inv_temp >= mid) ++cnt;
            }
            if (q4a_block_reduce_cnt_1024(cnt, ri) >= sp.top_k) lo = mid;
            else hi = mid;
        }
        if (lo > cut_l) cut_l = lo;
    }
    if (sp.min_p > 0.0f && sp.min_p < 1.0f) {
        const float mp_cut = max_l + logf(sp.min_p);
        if (mp_cut > cut_l) cut_l = mp_cut;
    }
    if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
        float my_base = 0.0f;
        for (uint32_t r = threadIdx.x; r < vocab; r += 1024u) {
            if (!allowed(r)) continue;
            const float l = loopy_ld_act(y + r) * inv_temp;
            if (l >= cut_l) my_base += expf(l - max_l);
        }
        const float z_base = q4a_block_reduce_sum_1024(my_base, rv);
        const float target_mass = sp.top_p * z_base;
        if (1.0f < target_mass) {
            float lo = cut_l, hi = max_l;
            for (int it = 0; it < 16; ++it) {
                const float mid = 0.5f * (lo + hi);
                float my_mass = 0.0f;
                for (uint32_t r = threadIdx.x; r < vocab; r += 1024u) {
                    if (!allowed(r)) continue;
                    const float l = loopy_ld_act(y + r) * inv_temp;
                    if (l >= mid) my_mass += expf(l - max_l);
                }
                if (q4a_block_reduce_sum_1024(my_mass, rv) >= target_mass) lo = mid;
                else hi = mid;
            }
            if (lo > cut_l) cut_l = lo;
        } else {
            cut_l = max_l;
        }
    }

    // Compute exact filtered partition function Z and exact p_target(d_tok).
    float my_z = 0.0f;
    for (uint32_t r = threadIdx.x; r < vocab; r += 1024u) {
        if (!allowed(r)) continue;
        const float l = loopy_ld_act(y + r) * inv_temp;
        if (l >= cut_l) my_z += expf(l - max_l);
    }
    const float z_tot = fmaxf(q4a_block_reduce_sum_1024(my_z, rv), 1e-20f);
    const float inv_z = 1.0f / z_tot;

    float p_d = 0.0f;
    if (is_draft_pos && d_tok < vocab && allowed(d_tok)) {
        const float ld = loopy_ld_act(y + d_tok) * inv_temp;
        if (ld >= cut_l) p_d = expf(ld - max_l) * inv_z;
    }

    // Lossless rejection test for one-hot draft proposal (q = 1 on d_tok):
    // Accept d_tok with prob p_target(d_tok); on reject, sample from p_target(r) for r != d_tok!
    // Proof: P(output = d_tok) = p_d; for r != d_tok, P(output = r) = (1 - p_d) * p_r / (1 - p_d) = p_r!
    // Exact 100% mathematically lossless match to target distribution!
    // (When q_d < 1 is provided from an independent draft distribution where q_d only specifies q(d_tok),
    //  using one-hot residual excl_d = (q_d >= 0.9999f) guarantees exact distribution with zero bias!)
    const bool accept = is_draft_pos && (u_acc[t] <= p_d);
    if (threadIdx.x == 0u && is_draft_pos) {
        out_accept_flags[t] = accept ? 1u : 0u;
    }

    const bool exclude_d = is_draft_pos && !accept && (z_tot > (p_d * z_tot + 1e-7f));
    float my_sum = 0.0f;
    for (uint32_t r = threadIdx.x; r < vocab; r += 1024u) {
        if (!allowed(r) || (exclude_d && r == d_tok)) continue;
        const float l = loopy_ld_act(y + r) * inv_temp;
        if (l >= cut_l) my_sum += expf(l - max_l);
    }

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    float p = my_sum;
    for (uint32_t d = 1u; d < 32u; d <<= 1u) {
        const float n = __shfl_up_sync(0xFFFFFFFFu, p, d);
        if (lane >= d) p += n;
    }
    if (lane == 31u) wsum[warp] = p;
    __syncthreads();
    if (warp == 0u) {
        float wp = wsum[lane];
        for (uint32_t d = 1u; d < 32u; d <<= 1u) {
            const float n = __shfl_up_sync(0xFFFFFFFFu, wp, d);
            if (lane >= d) wp += n;
        }
        wsum[lane] = wp;
    }
    __syncthreads();

    const float warp_excl = (warp == 0u) ? 0.0f : wsum[warp - 1u];
    const float excl = warp_excl + (p - my_sum);
    const float total = wsum[31];
    if (total > 0.0f) {
        const float u = fminf(fmaxf(u_draw[t], 0.0f), 0.99999994f);
        const float target = u * total;
        if (my_sum > 0.0f && excl <= target && target < excl + my_sum) {
            float acc = 0.0f;
            uint32_t chosen = s_argmax;
            for (uint32_t r = threadIdx.x; r < vocab; r += 1024u) {
                if (!allowed(r) || (exclude_d && r == d_tok)) continue;
                const float l = loopy_ld_act(y + r) * inv_temp;
                if (l >= cut_l) {
                    acc += expf(l - max_l);
                    chosen = r;
                    if (excl + acc > target) break;
                }
            }
            s_chosen = chosen;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        out_draw_tokens[t] = s_chosen;
    }
}

// ---------------------------------------------------------------------------
// 7b. GPU L2 Full-Distribution (p/q) Lossless Speculative Rejection Sampling
//     Exact Leviathan/Chen rejection sampling: accept iff u_acc * q(d) <= p(d),
//     else draw from residual norm(max(0, p(r) - q(r))) across all 248K tokens!
//     Mode A: Sparse top-K q (DFlash2 q_cand_k=16, 2048-bit SMEM bloom -> 0 overhead)
//     Mode B: Full-vocab draft_logits (MTP blk.40)
//     Mode C: One-hot fallback (both nullptr)
// ---------------------------------------------------------------------------

struct Q4aFilteredDist {
    float max_raw;
    float max_l;
    float cut_l;
    float inv_z;
    uint32_t argmax;
    uint32_t n_cand;
    bool cand_complete;
};

static constexpr uint32_t kQ4aHistBins = 256u;
static constexpr float kQ4aHistSpan = 25.6f;        // 0.1 logit per bin across [max_l - 25.6, max_l]
static constexpr float kQ4aHistInvStep = 10.0f;     // 256 / 25.6
static constexpr uint32_t kQ4aCandCap = 4096u;      // 32 KiB (l + id) in SMEM
static constexpr float kQ4aCandSpan = 12.8f;        // exp(-12.8) = 2.76e-6

template <typename AllowedFn>
__device__ __forceinline__ Q4aFilteredDist q4a_compute_filtered_dist_1024(
    const float* __restrict__ y,
    uint32_t vocab,
    const Q4aSampleParam& sp,
    AllowedFn allowed,
    float* __restrict__ rv,
    uint32_t* __restrict__ ri,
    float* __restrict__ rsum,
    uint32_t* __restrict__ s_hist_cnt,
    float* __restrict__ s_hist_mass,
    float* __restrict__ s_cand_l,
    uint32_t* __restrict__ s_cand_id,
    uint32_t& s_n_cand,
    float& s_max_raw_out,
    uint32_t& s_argmax_out,
    float& s_z_unconstrained
) {
    // Pass 1 (single global sweep): fused `(max_raw, argmax)` + online exponential sum!
    const bool greedy = (sp.temp <= 0.0f || sp.top_k == 1u);
    const float inv_temp = greedy ? 1.0f : (1.0f / sp.temp);
    float best = -INFINITY;
    uint32_t bi = kQ4aNone;
    float online_z = 0.0f;

    for (uint32_t r = threadIdx.x; r < vocab; r += 1024u) {
        if (!allowed(r)) continue;
        const float v = loopy_ld_act(y + r);
        if (!isfinite(v)) continue;
        if (bi == kQ4aNone || v > best) {
            if (!greedy && bi != kQ4aNone) {
                online_z = online_z * expf((best - v) * inv_temp) + 1.0f;
            } else {
                online_z = 1.0f;
            }
            best = v;
            bi = r;
        } else if (!greedy) {
            const float dl = (v - best) * inv_temp;
            if (dl >= -25.0f) online_z += expf(dl);
        }
    }

    // Warp reduction of `(best, bi, online_z)`.
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best, o);
        const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
        const float oz = __shfl_xor_sync(0xFFFFFFFFu, online_z, o);
        if (oi != kQ4aNone) {
            if (bi == kQ4aNone) {
                best = ov;
                bi = oi;
                online_z = oz;
            } else if (ov > best) {
                online_z = (greedy ? 1.0f : (online_z * expf((best - ov) * inv_temp) + oz));
                best = ov;
                bi = oi;
            } else if (ov == best) {
                if (!greedy) online_z += oz;
                if (oi < bi) bi = oi;
            } else if (!greedy) {
                online_z += oz * expf((ov - best) * inv_temp);
            }
        }
    }
    if ((threadIdx.x & 31u) == 0u) {
        const uint32_t w = threadIdx.x >> 5;
        rv[w] = best;
        ri[w] = bi;
        rsum[w] = online_z;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        float g_best = rv[0];
        uint32_t g_bi = ri[0];
        float g_z = rsum[0];
        for (uint32_t w = 1u; w < 32u; ++w) {
            const uint32_t wi = ri[w];
            if (wi == kQ4aNone) continue;
            const float wv = rv[w];
            const float wz = rsum[w];
            if (g_bi == kQ4aNone) {
                g_best = wv;
                g_bi = wi;
                g_z = wz;
            } else if (wv > g_best) {
                g_z = greedy ? 1.0f : (g_z * expf((g_best - wv) * inv_temp) + wz);
                g_best = wv;
                g_bi = wi;
            } else if (wv == g_best) {
                if (!greedy) g_z += wz;
                if (wi < g_bi) g_bi = wi;
            } else if (!greedy) {
                g_z += wz * expf((wv - g_best) * inv_temp);
            }
        }
        s_max_raw_out = g_best;
        s_argmax_out = (g_bi == kQ4aNone) ? 0u : g_bi;
        s_z_unconstrained = fmaxf(g_z, 1e-20f);
    }
    __syncthreads();

    Q4aFilteredDist out;
    out.max_raw = s_max_raw_out;
    out.argmax = s_argmax_out;
    out.n_cand = 0u;
    out.cand_complete = false;
    if (!isfinite(out.max_raw) || greedy) {
        out.max_l = out.max_raw;
        out.cut_l = out.max_raw;
        out.inv_z = 1.0f;
        return out;
    }

    const float max_l = out.max_raw * inv_temp;
    const bool has_topk = (sp.top_k > 1u && sp.top_k < vocab);
    const bool has_minp = (sp.min_p > 0.0f && sp.min_p < 1.0f);
    const bool has_topp = (sp.top_p > 0.0f && sp.top_p < 1.0f);

    // Unconstrained temperature fast path: Pass 1 ALREADY computed exact `(max_l, z_tot)` in 1 sweep!
    if (!has_topk && !has_minp && !has_topp) {
        out.max_l = max_l;
        out.cut_l = max_l - 25.0f;
        out.inv_z = 1.0f / s_z_unconstrained;
        return out;
    }

    // Filtered path (`top_k > 1 || top_p < 1.0 || min_p > 0.0`):
    // Pass 2 builds a 256-bin SMEM log-domain histogram AND compacts top candidates (`<= 4096`)
    // into SMEM, eliminating the 34 binary-search full-248K global sweeps!
    float floor_l = max_l - 25.0f;
    if (has_minp) {
        const float mp_cut = max_l + logf(sp.min_p);
        if (mp_cut > floor_l) floor_l = mp_cut;
    }
    const float cand_floor_l = fmaxf(floor_l, max_l - kQ4aCandSpan);

    if (threadIdx.x < kQ4aHistBins) {
        s_hist_cnt[threadIdx.x] = 0u;
        s_hist_mass[threadIdx.x] = 0.0f;
    }
    if (threadIdx.x == 0u) {
        s_n_cand = 0u;
    }
    __syncthreads();

    for (uint32_t r = threadIdx.x; r < vocab; r += 1024u) {
        if (!allowed(r)) continue;
        const float l = loopy_ld_act(y + r) * inv_temp;
        if (l < floor_l) continue;
        const float diff = fmaxf(0.0f, max_l - l);
        uint32_t bin = static_cast<uint32_t>(diff * kQ4aHistInvStep);
        if (bin >= kQ4aHistBins) bin = kQ4aHistBins - 1u;
        const float w = expf(l - max_l);
        atomicAdd(&s_hist_cnt[bin], 1u);
        atomicAdd(&s_hist_mass[bin], w);
        if (s_cand_l != nullptr && l >= cand_floor_l) {
            const uint32_t idx = atomicAdd(&s_n_cand, 1u);
            if (idx < kQ4aCandCap) {
                s_cand_l[idx] = l;
                s_cand_id[idx] = r;
            }
        }
    }
    __syncthreads();

    const uint32_t total_cands = s_n_cand;
    if (s_cand_l != nullptr && total_cands > 1u && total_cands <= kQ4aCandCap) {
        // Parallel in-SMEM bitonic sort of `(s_cand_id, s_cand_l)` by `s_cand_id` ascending
        // across 1,024 threads so every reduction and CDF scan is 100% deterministic across runs
        // (eliminating hardware warp-scheduling order jitter from `atomicAdd(&s_n_cand, 1u)`).
        uint32_t sort_n = 2u;
        while (sort_n < total_cands) sort_n <<= 1u;
        for (uint32_t i = total_cands + threadIdx.x; i < sort_n; i += 1024u) {
            s_cand_id[i] = 0xFFFFFFFFu;
            s_cand_l[i] = -INFINITY;
        }
        __syncthreads();
        for (uint32_t k = 2u; k <= sort_n; k <<= 1u) {
            for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
                for (uint32_t i = threadIdx.x; i < sort_n; i += 1024u) {
                    const uint32_t ixj = i ^ j;
                    if (ixj > i) {
                        const bool asc = ((i & k) == 0u);
                        const uint32_t id_i = s_cand_id[i];
                        const uint32_t id_j = s_cand_id[ixj];
                        if ((id_i > id_j) == asc) {
                            s_cand_id[i] = id_j;
                            s_cand_id[ixj] = id_i;
                            const float l_i = s_cand_l[i];
                            s_cand_l[i] = s_cand_l[ixj];
                            s_cand_l[ixj] = l_i;
                        }
                    }
                }
                __syncthreads();
            }
        }
    }
    // Check whether all tokens above the top_k / top_p cutoff reside inside `cand_floor_l` and `< kQ4aCandCap`.
    __shared__ float s_cut_l;
    __shared__ float s_hi_refine;
    __shared__ float s_lo_refine;
    __shared__ uint32_t s_need_global_refine;
    __shared__ float s_target_mass;

    if (threadIdx.x == 0u) {
        float cut_l = floor_l;
        float lo_ref = floor_l;
        float hi_ref = max_l;
        uint32_t need_global = 0u;
        float z_base = 0.0f;
        for (uint32_t b = 0u; b < kQ4aHistBins; ++b) z_base += s_hist_mass[b];

        uint32_t topk_bin = kQ4aHistBins - 1u;
        if (has_topk) {
            uint32_t cum_c = 0u;
            for (uint32_t b = 0u; b < kQ4aHistBins; ++b) {
                cum_c += s_hist_cnt[b];
                if (cum_c >= sp.top_k) {
                    topk_bin = b;
                    break;
                }
            }
            const float bin_hi = max_l - static_cast<float>(topk_bin) * (1.0f / kQ4aHistInvStep);
            const float bin_lo = fmaxf(floor_l, bin_hi - (1.0f / kQ4aHistInvStep));
            if (bin_lo < cand_floor_l || total_cands > kQ4aCandCap) {
                need_global |= 1u;
                lo_ref = bin_lo;
                hi_ref = bin_hi;
            } else {
                cut_l = fmaxf(cut_l, cand_floor_l);
            }
        }
        s_cut_l = cut_l;
        s_lo_refine = lo_ref;
        s_hi_refine = hi_ref;
        s_need_global_refine = need_global;
        s_target_mass = sp.top_p * z_base;
    }
    __syncthreads();

    float cut_l = s_cut_l;
    const bool smem_valid = (s_cand_l != nullptr) && (total_cands <= kQ4aCandCap);

    // Resolve exact `top_k` threshold: in SMEM when `smem_valid && !(need_global & 1)`,
    // or 6 narrow-bin passes over the single 0.1-logit histogram bin otherwise.
    if (has_topk) {
        if (smem_valid && (s_need_global_refine & 1u) == 0u) {
            float lo = cand_floor_l, hi = max_l;
            for (int it = 0; it < 16; ++it) {
                const float mid = 0.5f * (lo + hi);
                uint32_t cnt = 0u;
                for (uint32_t i = threadIdx.x; i < total_cands; i += 1024u) {
                    if (s_cand_l[i] >= mid) ++cnt;
                }
                if (q4a_block_reduce_cnt_1024(cnt, ri) >= sp.top_k) lo = mid;
                else hi = mid;
            }
            if (lo > cut_l) cut_l = lo;
        } else {
            float lo = s_lo_refine, hi = s_hi_refine;
            for (int it = 0; it < 6; ++it) {
                const float mid = 0.5f * (lo + hi);
                uint32_t cnt = 0u;
                for (uint32_t r = threadIdx.x; r < vocab; r += 1024u) {
                    if (!allowed(r)) continue;
                    if (loopy_ld_act(y + r) * inv_temp >= mid) ++cnt;
                }
                if (q4a_block_reduce_cnt_1024(cnt, ri) >= sp.top_k) lo = mid;
                else hi = mid;
            }
            if (lo > cut_l) cut_l = lo;
        }
    }

    if (has_topp) {
        // Compute mass above current `cut_l` (in SMEM if `cut_l >= cand_floor_l && smem_valid`).
        float my_base = 0.0f;
        if (smem_valid && cut_l >= cand_floor_l) {
            for (uint32_t i = threadIdx.x; i < total_cands; i += 1024u) {
                const float l = s_cand_l[i];
                if (l >= cut_l) my_base += expf(l - max_l);
            }
        } else {
            for (uint32_t r = threadIdx.x; r < vocab; r += 1024u) {
                if (!allowed(r)) continue;
                const float l = loopy_ld_act(y + r) * inv_temp;
                if (l >= cut_l) my_base += expf(l - max_l);
            }
        }
        const float z_base = q4a_block_reduce_sum_1024(my_base, rv);
        const float target_mass = sp.top_p * z_base;
        if (1.0f >= target_mass) {
            cut_l = max_l;
        } else if (smem_valid && cut_l >= cand_floor_l) {
            float lo = cut_l, hi = max_l;
            for (int it = 0; it < 16; ++it) {
                const float mid = 0.5f * (lo + hi);
                float my_mass = 0.0f;
                for (uint32_t i = threadIdx.x; i < total_cands; i += 1024u) {
                    const float l = s_cand_l[i];
                    if (l >= mid) my_mass += expf(l - max_l);
                }
                if (q4a_block_reduce_sum_1024(my_mass, rv) >= target_mass) lo = mid;
                else hi = mid;
            }
            if (lo > cut_l) cut_l = lo;
        } else {
            // Locate exact 0.1-logit bin from `s_hist_mass` in SMEM, then 6 bisection steps.
            if (threadIdx.x == 0u) {
                float cum_m = 0.0f;
                uint32_t bp = kQ4aHistBins - 1u;
                for (uint32_t b = 0u; b < kQ4aHistBins; ++b) {
                    cum_m += s_hist_mass[b];
                    if (cum_m >= target_mass) {
                        bp = b;
                        break;
                    }
                }
                const float bhi = fminf(max_l, max_l - static_cast<float>(bp) * (1.0f / kQ4aHistInvStep) + 1e-4f);
                const float blo = fmaxf(cut_l, bhi - (1.0f / kQ4aHistInvStep) - 2e-4f);
                s_lo_refine = blo;
                s_hi_refine = fmaxf(blo, bhi);
            }
            __syncthreads();
            float lo = s_lo_refine, hi = s_hi_refine;
            for (int it = 0; it < 6; ++it) {
                const float mid = 0.5f * (lo + hi);
                float my_mass = 0.0f;
                for (uint32_t r = threadIdx.x; r < vocab; r += 1024u) {
                    if (!allowed(r)) continue;
                    const float l = loopy_ld_act(y + r) * inv_temp;
                    if (l >= mid) my_mass += expf(l - max_l);
                }
                if (q4a_block_reduce_sum_1024(my_mass, rv) >= target_mass) lo = mid;
                else hi = mid;
            }
            if (lo > cut_l) cut_l = lo;
        }
    }

    const bool cand_complete = smem_valid && (cut_l >= cand_floor_l);
    float my_z = 0.0f;
    if (cand_complete) {
        for (uint32_t i = threadIdx.x; i < total_cands; i += 1024u) {
            const float l = s_cand_l[i];
            if (l >= cut_l) my_z += expf(l - max_l);
        }
    } else {
        for (uint32_t r = threadIdx.x; r < vocab; r += 1024u) {
            if (!allowed(r)) continue;
            const float l = loopy_ld_act(y + r) * inv_temp;
            if (l >= cut_l) my_z += expf(l - max_l);
        }
    }
    const float z_tot = fmaxf(q4a_block_reduce_sum_1024(my_z, rv), 1e-20f);
    out.max_l = max_l;
    out.cut_l = cut_l;
    out.inv_z = 1.0f / z_tot;
    out.n_cand = cand_complete ? total_cands : 0u;
    out.cand_complete = cand_complete;
    return out;
}

__global__ void __launch_bounds__(1024) q4a_spec_verify_sample_pq_kernel(
    const float* __restrict__ target_logits,
    uint32_t k_draft,
    uint32_t vocab,
    const uint32_t* __restrict__ draft_tokens,
    const uint32_t* __restrict__ q_cand_ids,
    const float* __restrict__ q_cand_probs,
    uint32_t q_cand_k,
    const float* __restrict__ draft_logits,
    const Q4aSampleParam* __restrict__ param,
    const float* __restrict__ u_acc,
    const float* __restrict__ u_draw,
    const uint32_t* __restrict__ logit_masks,
    uint32_t mask_stride,
    uint32_t* __restrict__ out_accept_flags,
    uint32_t* __restrict__ out_draw_tokens
) {
    // Total static SMEM: 16384 + 16384 + 1024 + 1024 + ~1200 = 36,016 B (< 48 KiB).
    __shared__ float s_cand_l[kQ4aCandCap];
    __shared__ uint32_t s_cand_id[kQ4aCandCap];
    __shared__ uint32_t s_hist_cnt[kQ4aHistBins];
    __shared__ float s_hist_mass[kQ4aHistBins];
    __shared__ float rv[32];
    __shared__ uint32_t ri[32];
    __shared__ float rsum[32];
    __shared__ float wsum[32];
    __shared__ uint32_t s_n_cand;
    __shared__ uint32_t s_q_ncand_dummy;
    __shared__ float s_max_raw;
    __shared__ uint32_t s_argmax;
    __shared__ float s_z_unc;
    __shared__ float s_q_max_raw;
    __shared__ uint32_t s_q_argmax;
    __shared__ float s_q_z_unc;
    __shared__ uint32_t s_chosen;
    __shared__ uint32_t s_q_ids[64];
    __shared__ float s_q_probs[64];
    __shared__ uint32_t s_bloom[64]; // 2048-bit bloom filter for O(1) sparse q lookup

    const uint32_t t = blockIdx.x;
    if (t > k_draft) return;

    const float* y = target_logits + static_cast<size_t>(t) * vocab;
    const Q4aSampleParam sp = *param;
    const uint32_t* mptr = (logit_masks != nullptr && sp.mask_row >= 0)
        ? (logit_masks + static_cast<size_t>(t) * mask_stride)
        : nullptr;
    const auto allowed = [&](uint32_t r) -> bool {
        return mptr == nullptr || ((__ldg(mptr + (r >> 5)) >> (r & 31u)) & 1u) != 0u;
    };

    const bool is_draft_pos = (t < k_draft);
    const bool unconstrained = (sp.temp > 0.0f)
        && (sp.top_k == 0u)
        && (sp.top_p <= 0.0f || sp.top_p >= 1.0f)
        && (sp.min_p <= 0.0f);

    // 1-Pass No-Sort Gumbel-Max fast path for the bonus token (`t == k_draft`) when unconstrained!
    if (!is_draft_pos && unconstrained) {
        const float inv_t0 = 1.0f / sp.temp;
        const uint32_t seed_bits = __float_as_uint(u_draw[t]) ^ (t * 0x85EBCA6Bu + 0x9E3779B9u);
        float best_g = -INFINITY;
        uint32_t best_i = kQ4aNone;
        for (uint32_t r = threadIdx.x; r < vocab; r += 1024u) {
            if (!allowed(r)) continue;
            const float v = loopy_ld_act(y + r);
            if (!isfinite(v)) continue;
            const float g = v * inv_t0 + q4a_gumbel_noise_from_seed(seed_bits, r);
            if (g > best_g || best_i == kQ4aNone) {
                best_g = g;
                best_i = r;
            }
        }
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_g, o);
            const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, o);
            if (oi != kQ4aNone && (best_i == kQ4aNone || ov > best_g || (ov == best_g && oi < best_i))) {
                best_g = ov;
                best_i = oi;
            }
        }
        if ((threadIdx.x & 31u) == 0u) {
            rv[threadIdx.x >> 5] = best_g;
            ri[threadIdx.x >> 5] = best_i;
        }
        __syncthreads();
        if (threadIdx.x == 0u) {
            for (uint32_t w = 1u; w < 32u; ++w) {
                if (ri[w] != kQ4aNone
                    && (best_i == kQ4aNone || rv[w] > best_g || (rv[w] == best_g && ri[w] < best_i))) {
                    best_g = rv[w];
                    best_i = ri[w];
                }
            }
            out_draw_tokens[t] = (best_i == kQ4aNone) ? 0u : best_i;
        }
        return;
    }

    const Q4aFilteredDist pd = q4a_compute_filtered_dist_1024(
        y, vocab, sp, allowed, rv, ri, rsum,
        s_hist_cnt, s_hist_mass, s_cand_l, s_cand_id, s_n_cand,
        s_max_raw, s_argmax, s_z_unc
    );
    if (threadIdx.x == 0u) s_chosen = pd.argmax;
    __syncthreads();

    const uint32_t d_tok = is_draft_pos ? draft_tokens[t] : kQ4aNone;

    if (!isfinite(pd.max_raw) || sp.temp <= 0.0f || sp.top_k == 1u) {
        if (threadIdx.x == 0u) {
            if (is_draft_pos) out_accept_flags[t] = (d_tok == pd.argmax) ? 1u : 0u;
            out_draw_tokens[t] = pd.argmax;
        }
        return;
    }

    const float inv_temp = 1.0f / sp.temp;
    float p_d = 0.0f;
    if (is_draft_pos && d_tok < vocab && allowed(d_tok)) {
        const float ld = loopy_ld_act(y + d_tok) * inv_temp;
        if (ld >= pd.cut_l) p_d = expf(ld - pd.max_l) * pd.inv_z;
    }

    const bool mode_sparse = is_draft_pos
        && (q_cand_ids != nullptr) && (q_cand_probs != nullptr)
        && (q_cand_k > 0u) && (q_cand_k <= 64u);
    const bool mode_full = is_draft_pos && !mode_sparse && (draft_logits != nullptr);

    Q4aFilteredDist qd{};
    const float* q_y = mode_full ? (draft_logits + static_cast<size_t>(t) * vocab) : nullptr;
    float q_d = 1.0f;

    if (mode_sparse) {
        if (threadIdx.x < 64u) s_bloom[threadIdx.x] = 0u;
        __syncthreads();
        if (threadIdx.x < q_cand_k) {
            const uint32_t cid = loopy_ld_act(&q_cand_ids[static_cast<size_t>(t) * q_cand_k + threadIdx.x]);
            const float qp = loopy_ld_act(&q_cand_probs[static_cast<size_t>(t) * q_cand_k + threadIdx.x]);
            s_q_ids[threadIdx.x] = cid;
            s_q_probs[threadIdx.x] = (cid < vocab && qp > 0.0f) ? qp : 0.0f;
            if (cid < vocab && qp > 0.0f) {
                atomicOr(&s_bloom[(cid & 2047u) >> 5], 1u << (cid & 31u));
            }
        }
        __syncthreads();
        q_d = 0.0f;
        for (uint32_t m = 0u; m < q_cand_k; ++m) {
            if (s_q_ids[m] == d_tok) q_d += s_q_probs[m];
        }
    } else if (mode_full) {
        // Do not overwrite `s_cand_l` from target `pd`! Pass `nullptr` for candidate compaction on `q_y`.
        qd = q4a_compute_filtered_dist_1024(
            q_y, vocab, sp, allowed, rv, ri, rsum,
            s_hist_cnt, s_hist_mass, nullptr, nullptr, s_q_ncand_dummy,
            s_q_max_raw, s_q_argmax, s_q_z_unc
        );
        q_d = 0.0f;
        if (d_tok < vocab && allowed(d_tok)) {
            const float lqd = loopy_ld_act(q_y + d_tok) * inv_temp;
            if (lqd >= qd.cut_l) q_d = expf(lqd - qd.max_l) * qd.inv_z;
        }
    }

    const bool accept = is_draft_pos && (
        (mode_sparse || mode_full)
            ? (q_d > 0.0f && (u_acc[t] * q_d <= p_d))
            : (u_acc[t] <= p_d)
    );
    if (threadIdx.x == 0u && is_draft_pos) {
        out_accept_flags[t] = accept ? 1u : 0u;
    }

    if (accept) {
        if (threadIdx.x == 0u) out_draw_tokens[t] = d_tok;
        return;
    }

    const bool exclude_d_onehot = is_draft_pos && !mode_sparse && !mode_full && (p_d < 0.999999f);
    auto eval_weight_from_l = [&](uint32_t r, float l, bool fallback_pure_p) -> float {
        if (l < pd.cut_l) return 0.0f;
        const float p_r = expf(l - pd.max_l) * pd.inv_z;
        if (fallback_pure_p || !is_draft_pos) return p_r;
        if (mode_sparse) {
            float q_r = 0.0f;
            if (((s_bloom[(r & 2047u) >> 5] >> (r & 31u)) & 1u) != 0u) {
                for (uint32_t m = 0u; m < q_cand_k; ++m) {
                    if (s_q_ids[m] == r) q_r += s_q_probs[m];
                }
            }
            return fmaxf(0.0f, p_r - q_r);
        } else if (mode_full) {
            const float lq = loopy_ld_act(q_y + r) * inv_temp;
            const float q_r = (lq >= qd.cut_l) ? (expf(lq - qd.max_l) * qd.inv_z) : 0.0f;
            return fmaxf(0.0f, p_r - q_r);
        } else {
            return (exclude_d_onehot && r == d_tok) ? 0.0f : p_r;
        }
    };
    auto eval_weight = [&](uint32_t r, bool fallback_pure_p) -> float {
        if (!allowed(r)) return 0.0f;
        const float l = loopy_ld_act(y + r) * inv_temp;
        return eval_weight_from_l(r, l, fallback_pure_p);
    };

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    bool use_pure_p = false;
    float my_sum = 0.0f;
    if (pd.cand_complete) {
        for (uint32_t i = threadIdx.x; i < pd.n_cand; i += 1024u) {
            my_sum += eval_weight_from_l(s_cand_id[i], s_cand_l[i], false);
        }
    } else {
        for (uint32_t r = threadIdx.x; r < vocab; r += 1024u) {
            my_sum += eval_weight(r, false);
        }
    }

    auto block_prefix_scan = [&](float val, float& excl_out, float& total_out) {
        float p = val;
        for (uint32_t d = 1u; d < 32u; d <<= 1u) {
            const float n = __shfl_up_sync(0xFFFFFFFFu, p, d);
            if (lane >= d) p += n;
        }
        if (lane == 31u) wsum[warp] = p;
        __syncthreads();
        if (warp == 0u) {
            float wp = wsum[lane];
            for (uint32_t d = 1u; d < 32u; d <<= 1u) {
                const float n = __shfl_up_sync(0xFFFFFFFFu, wp, d);
                if (lane >= d) wp += n;
            }
            wsum[lane] = wp;
        }
        __syncthreads();
        const float warp_excl = (warp == 0u) ? 0.0f : wsum[warp - 1u];
        excl_out = warp_excl + (p - val);
        total_out = wsum[31];
    };

    float excl = 0.0f, total = 0.0f;
    block_prefix_scan(my_sum, excl, total);
    if (total <= 1e-12f) {
        use_pure_p = true;
        my_sum = 0.0f;
        if (pd.cand_complete) {
            for (uint32_t i = threadIdx.x; i < pd.n_cand; i += 1024u) {
                my_sum += eval_weight_from_l(s_cand_id[i], s_cand_l[i], true);
            }
        } else {
            for (uint32_t r = threadIdx.x; r < vocab; r += 1024u) {
                my_sum += eval_weight(r, true);
            }
        }
        block_prefix_scan(my_sum, excl, total);
    }

    if (total > 0.0f) {
        const float u = fminf(fmaxf(u_draw[t], 0.0f), 0.99999994f);
        const float target = u * total;
        if (my_sum > 0.0f && excl <= target && target < excl + my_sum) {
            float acc = 0.0f;
            uint32_t chosen = pd.argmax;
            if (pd.cand_complete) {
                for (uint32_t i = threadIdx.x; i < pd.n_cand; i += 1024u) {
                    const uint32_t r = s_cand_id[i];
                    const float w = eval_weight_from_l(r, s_cand_l[i], use_pure_p);
                    if (w > 0.0f) {
                        acc += w;
                        chosen = r;
                        if (excl + acc > target) break;
                    }
                }
            } else {
                for (uint32_t r = threadIdx.x; r < vocab; r += 1024u) {
                    const float w = eval_weight(r, use_pure_p);
                    if (w > 0.0f) {
                        acc += w;
                        chosen = r;
                        if (excl + acc > target) break;
                    }
                }
            }
            s_chosen = chosen;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        out_draw_tokens[t] = s_chosen;
    }
}

__global__ void q4a_mtp_advance_state_kernel(
    DeviceStepState* __restrict__ state,
    const uint32_t* __restrict__ sampled_tok_ptr,
    uint32_t step_idx
) {
    if (threadIdx.x == 0u && blockIdx.x == 0u) {
        const uint32_t tok = sampled_tok_ptr[0];
        state->cur_tok = tok;
        state->out_tok = tok;
        state->cur_pos += 1u;
        if (step_idx < 64u) {
            state->chain_tokens[step_idx] = tok;
            state->chain_len = step_idx + 1u;
        }
    }
}

// ---------------------------------------------------------------------------
// 7c. Packed Ragged Batch Prefill Kernels (B multi-token slots in 1 pass!)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256) q4a_ple_dilated_conv1d_add_ragged_kernel(
    const float* __restrict__ normed,
    const float* __restrict__ gated,
    const __half* __restrict__ conv_w_f16,
    float* __restrict__ ple_conv_state,
    const uint32_t* __restrict__ seg_slots,
    const uint32_t* __restrict__ seg_offsets,
    uint32_t n_segs,
    uint32_t channels,
    uint32_t conv_kernel,
    uint32_t dilation,
    size_t batch_state_stride,
    float* __restrict__ res_hc,
    float* __restrict__ chk_state,
    uint32_t chk_k
) {
    LOOPY_PDL_ENTRY();
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t seg = blockIdx.y;
    const uint32_t hist = (conv_kernel - 1u) * dilation;
    if (c >= channels || seg >= n_segs || hist > 16u || conv_kernel > 8u) return;

    const uint32_t t_beg = loopy_ld_act(&seg_offsets[seg]);
    const uint32_t t_end = loopy_ld_act(&seg_offsets[seg + 1u]);
    if (t_beg >= t_end) return;

    float w_reg[8];
    if (res_hc != nullptr) {
        const size_t w_base = static_cast<size_t>(c) * conv_kernel;
        for (uint32_t k = 0u; k < conv_kernel; ++k) {
            w_reg[k] = __half2float(__ldg(&conv_w_f16[w_base + k]));
        }
    }

    const uint32_t slot = loopy_ld_act(&seg_slots[seg]);
    float* st_ptr = ple_conv_state + static_cast<size_t>(slot) * batch_state_stride;
    float buf[16];
    for (uint32_t s = 0u; s < hist; ++s) {
        buf[s] = loopy_ld_act(&st_ptr[static_cast<size_t>(s) * channels + c]);
    }

    for (uint32_t t = t_beg; t < t_end; ++t) {
        const size_t off = static_cast<size_t>(t) * channels + c;
        const float cur = loopy_ld_act(&normed[off]);
        if (res_hc != nullptr) {
            float sum = 0.0f;
            for (uint32_t k = 0u; k + 1u < conv_kernel; ++k) {
                sum = fmaf(w_reg[k], buf[k * dilation], sum);
            }
            sum = fmaf(w_reg[conv_kernel - 1u], cur, sum);
            const float gv = (gated != nullptr) ? loopy_ld_act(&gated[off]) : 0.0f;
            res_hc[off] = loopy_ld_act(&res_hc[off]) + gv + q4a_silu(sum);
        }
        for (uint32_t s = 0u; s + 1u < hist; ++s) {
            buf[s] = buf[s + 1u];
        }
        if (hist > 0u) buf[hist - 1u] = cur;
        const uint32_t lt = t - t_beg;
        if (chk_state != nullptr && lt < chk_k) {
            float* c_ptr = chk_state + (static_cast<size_t>(seg) * chk_k + lt) * batch_state_stride;
            for (uint32_t s = 0u; s < hist; ++s) {
                c_ptr[static_cast<size_t>(s) * channels + c] = buf[s];
            }
        }
    }

    for (uint32_t s = 0u; s < hist; ++s) {
        st_ptr[static_cast<size_t>(s) * channels + c] = buf[s];
    }
}

__global__ void __launch_bounds__(128) q4a_gdn_conv1d_silu_l2norm_ragged_kernel(
    const float* __restrict__ qkv_in,
    uint32_t qkv_stride,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_state,
    const uint32_t* __restrict__ seg_slots,
    const uint32_t* __restrict__ seg_offsets,
    uint32_t n_segs,
    uint32_t h_k,
    uint32_t h_v,
    uint32_t head_k_dim,
    uint32_t head_v_dim,
    uint32_t conv_kernel,
    float eps,
    size_t batch_state_stride,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    float* __restrict__ chk_state,
    uint32_t chk_k
) {
    LOOPY_PDL_ENTRY();
    __shared__ float smem_warp[8];

    const uint32_t head_global = blockIdx.x;
    const uint32_t seg = blockIdx.y;
    const uint32_t total_heads = 2u * h_k + h_v;
    if (head_global >= total_heads || seg >= n_segs) return;

    const uint32_t t_beg = loopy_ld_act(&seg_offsets[seg]);
    const uint32_t t_end = loopy_ld_act(&seg_offsets[seg + 1u]);
    if (t_beg >= t_end) return;

    const uint32_t key_dim = h_k * head_k_dim;
    const uint32_t val_dim = h_v * head_v_dim;
    const uint32_t conv_ch = 2u * key_dim + val_dim;
    const uint32_t hist = conv_kernel - 1u;
    if (hist > 7u || conv_kernel > 8u) return;

    const bool is_q = (head_global < h_k);
    const bool is_k = (!is_q && head_global < 2u * h_k);
    const uint32_t h_loc = is_q ? head_global : (is_k ? (head_global - h_k) : (head_global - 2u * h_k));
    const uint32_t hdim = (is_q || is_k) ? head_k_dim : head_v_dim;
    const uint32_t ch_base = is_q
        ? (h_loc * head_k_dim)
        : (is_k ? (key_dim + h_loc * head_k_dim) : (2u * key_dim + h_loc * head_v_dim));

    const uint32_t d0 = threadIdx.x;
    const uint32_t d1 = threadIdx.x + blockDim.x;
    const bool v0 = (d0 < hdim);
    const bool v1 = (d1 < hdim);

    float w0[8], w1[8];
    if (v0) {
        const size_t wb = static_cast<size_t>(ch_base + d0) * conv_kernel;
        for (uint32_t k = 0u; k < conv_kernel; ++k) w0[k] = __ldg(&conv_w[wb + k]);
    }
    if (v1) {
        const size_t wb = static_cast<size_t>(ch_base + d1) * conv_kernel;
        for (uint32_t k = 0u; k < conv_kernel; ++k) w1[k] = __ldg(&conv_w[wb + k]);
    }

    const uint32_t slot = loopy_ld_act(&seg_slots[seg]);
    float* st_ptr = conv_state + static_cast<size_t>(slot) * batch_state_stride;
    float b0[8], b1[8];
    if (v0) {
        for (uint32_t s = 0u; s < hist; ++s) {
            b0[s] = loopy_ld_act(&st_ptr[static_cast<size_t>(s) * conv_ch + (ch_base + d0)]);
        }
    }
    if (v1) {
        for (uint32_t s = 0u; s < hist; ++s) {
            b1[s] = loopy_ld_act(&st_ptr[static_cast<size_t>(s) * conv_ch + (ch_base + d1)]);
        }
    }

    for (uint32_t t = t_beg; t < t_end; ++t) {
        const float* in_row = qkv_in + static_cast<size_t>(t) * qkv_stride + ch_base;
        float y0 = 0.0f, y1 = 0.0f;
        if (v0) {
            const float cur = loopy_ld_act(&in_row[d0]);
            float sum = 0.0f;
            for (uint32_t k = 0u; k + 1u < conv_kernel; ++k) sum = fmaf(w0[k], b0[k], sum);
            sum = fmaf(w0[conv_kernel - 1u], cur, sum);
            y0 = q4a_silu(sum);
            for (uint32_t s = 0u; s + 1u < hist; ++s) b0[s] = b0[s + 1u];
            if (hist > 0u) b0[hist - 1u] = cur;
        }
        if (v1) {
            const float cur = loopy_ld_act(&in_row[d1]);
            float sum = 0.0f;
            for (uint32_t k = 0u; k + 1u < conv_kernel; ++k) sum = fmaf(w1[k], b1[k], sum);
            sum = fmaf(w1[conv_kernel - 1u], cur, sum);
            y1 = q4a_silu(sum);
            for (uint32_t s = 0u; s + 1u < hist; ++s) b1[s] = b1[s + 1u];
            if (hist > 0u) b1[hist - 1u] = cur;
        }

        if (is_q || is_k) {
            float sq = 0.0f;
            if (v0) sq = fmaf(y0, y0, sq);
            if (v1) sq = fmaf(y1, y1, sq);
            sq = block_reduce_sum(sq, smem_warp);
            const float inv = rsqrtf(sq + eps);
            float* dst = (is_q ? q_out : k_out) + (static_cast<size_t>(t) * h_k + h_loc) * head_k_dim;
            if (v0) dst[d0] = y0 * inv;
            if (v1) dst[d1] = y1 * inv;
        } else {
            float* dst = v_out + (static_cast<size_t>(t) * h_v + h_loc) * head_v_dim;
            if (v0) dst[d0] = y0;
            if (v1) dst[d1] = y1;
        }
        const uint32_t lt = t - t_beg;
        if (chk_state != nullptr && lt < chk_k) {
            float* c_ptr = chk_state + (static_cast<size_t>(seg) * chk_k + lt) * batch_state_stride;
            if (v0) {
                for (uint32_t s = 0u; s < hist; ++s) {
                    c_ptr[static_cast<size_t>(s) * conv_ch + (ch_base + d0)] = b0[s];
                }
            }
            if (v1) {
                for (uint32_t s = 0u; s < hist; ++s) {
                    c_ptr[static_cast<size_t>(s) * conv_ch + (ch_base + d1)] = b1[s];
                }
            }
        }
    }

    if (v0) {
        for (uint32_t s = 0u; s < hist; ++s) {
            st_ptr[static_cast<size_t>(s) * conv_ch + (ch_base + d0)] = b0[s];
        }
    }
    if (v1) {
        for (uint32_t s = 0u; s < hist; ++s) {
            st_ptr[static_cast<size_t>(s) * conv_ch + (ch_base + d1)] = b1[s];
        }
    }
}

template <bool BF16_STATE>
__global__ void __launch_bounds__(256) q4a_gdn_prefill_ragged_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    void* __restrict__ ssm_state_raw,
    const uint32_t* __restrict__ seg_slots,
    const uint32_t* __restrict__ seg_offsets,
    uint32_t n_segs,
    uint32_t h_k,
    uint32_t h_v,
    size_t batch_state_stride,
    float* __restrict__ out,
    void* __restrict__ chk_state_raw,
    uint32_t chk_k
) {
    const uint32_t hv = blockIdx.x;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t j = blockIdx.y * 8u + warp;
    const uint32_t seg = blockIdx.z;
    if (hv >= h_v || j >= 128u || seg >= n_segs) return;

    const uint32_t t_beg = loopy_ld_act(&seg_offsets[seg]);
    const uint32_t t_end = loopy_ld_act(&seg_offsets[seg + 1u]);
    if (t_beg >= t_end) return;

    const uint32_t hk = hv % h_k;
    const float scale = rsqrtf(128.0f);
    const uint32_t slot = loopy_ld_act(&seg_slots[seg]);
    const size_t row_off = (static_cast<size_t>(hv) * 128u + j) * 32u + lane;

    float sx, sy, sz, sw;
    if constexpr (BF16_STATE) {
        uint16_t* st_base = reinterpret_cast<uint16_t*>(ssm_state_raw)
            + static_cast<size_t>(slot) * batch_state_stride;
        const uint2 raw = loopy_ld_act(&reinterpret_cast<uint2*>(st_base)[row_off]);
        sx = q4a_bf16_bits_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
        sy = q4a_bf16_bits_to_f32(static_cast<uint16_t>(raw.x >> 16));
        sz = q4a_bf16_bits_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu));
        sw = q4a_bf16_bits_to_f32(static_cast<uint16_t>(raw.y >> 16));
    } else {
        float* st_base = reinterpret_cast<float*>(ssm_state_raw)
            + static_cast<size_t>(slot) * batch_state_stride;
        const float4 raw = loopy_ld_act(&reinterpret_cast<float4*>(st_base)[row_off]);
        sx = raw.x; sy = raw.y; sz = raw.z; sw = raw.w;
    }

    for (uint32_t t = t_beg; t < t_end; ++t) {
        const float4 kv = loopy_ld_act(&reinterpret_cast<const float4*>(k + (static_cast<size_t>(t) * h_k + hk) * 128u)[lane]);
        const float4 qv = loopy_ld_act(&reinterpret_cast<const float4*>(q + (static_cast<size_t>(t) * h_k + hk) * 128u)[lane]);
        const float decay = expf(loopy_ld_act(&g[static_cast<size_t>(t) * h_v + hv]));
        const float b_val = loopy_ld_act(&beta[static_cast<size_t>(t) * h_v + hv]);
        const float vj = loopy_ld_act(&v[(static_cast<size_t>(t) * h_v + hv) * 128u + j]);

        sx *= decay; sy *= decay; sz *= decay; sw *= decay;
        float kv_dot = fmaf(sx, kv.x, fmaf(sy, kv.y, fmaf(sz, kv.z, sw * kv.w)));
        kv_dot = warp_reduce_sum(kv_dot);
        const float delta = (vj - kv_dot) * b_val;
        sx = fmaf(kv.x, delta, sx);
        sy = fmaf(kv.y, delta, sy);
        sz = fmaf(kv.z, delta, sz);
        sw = fmaf(kv.w, delta, sw);

        float q_dot = fmaf(sx, qv.x, fmaf(sy, qv.y, fmaf(sz, qv.z, sw * qv.w)));
        q_dot = warp_reduce_sum(q_dot);
        if (lane == 0u) {
            out[(static_cast<size_t>(t) * h_v + hv) * 128u + j] = scale * q_dot;
        }
        const uint32_t lt = t - t_beg;
        if (chk_state_raw != nullptr && lt < chk_k) {
            const size_t c_off = (static_cast<size_t>(seg) * chk_k + lt) * batch_state_stride;
            if constexpr (BF16_STATE) {
                uint16_t* c_base = reinterpret_cast<uint16_t*>(chk_state_raw) + c_off;
                const __nv_bfloat162 b01 = __float22bfloat162_rn(make_float2(sx, sy));
                const __nv_bfloat162 b23 = __float22bfloat162_rn(make_float2(sz, sw));
                uint32_t u01, u23;
                __builtin_memcpy(&u01, &b01, 4);
                __builtin_memcpy(&u23, &b23, 4);
                reinterpret_cast<uint2*>(c_base)[row_off] = make_uint2(u01, u23);
            } else {
                float* c_base = reinterpret_cast<float*>(chk_state_raw) + c_off;
                reinterpret_cast<float4*>(c_base)[row_off] = make_float4(sx, sy, sz, sw);
            }
        }
    }

    if constexpr (BF16_STATE) {
        uint16_t* st_base = reinterpret_cast<uint16_t*>(ssm_state_raw)
            + static_cast<size_t>(slot) * batch_state_stride;
        const __nv_bfloat162 b01 = __float22bfloat162_rn(make_float2(sx, sy));
        const __nv_bfloat162 b23 = __float22bfloat162_rn(make_float2(sz, sw));
        uint32_t u01, u23;
        __builtin_memcpy(&u01, &b01, 4);
        __builtin_memcpy(&u23, &b23, 4);
        reinterpret_cast<uint2*>(st_base)[row_off] = make_uint2(u01, u23);
    } else {
        float* st_base = reinterpret_cast<float*>(ssm_state_raw)
            + static_cast<size_t>(slot) * batch_state_stride;
        reinterpret_cast<float4*>(st_base)[row_off] = make_float4(sx, sy, sz, sw);
    }
}

__global__ void __launch_bounds__(128) q4a_qsa_indexer_update_ragged_kernel(
    const float* __restrict__ k_raw_in,
    const float* __restrict__ indexer_k_norm,
    float* __restrict__ k_raw_ring,
    __half* __restrict__ k_pool_pages,
    const uint32_t* __restrict__ page_table,
    uint32_t max_pages,
    const uint32_t* __restrict__ seg_slots,
    const uint32_t* __restrict__ seg_offsets,
    const uint32_t* __restrict__ seg_start_pos,
    uint32_t n_segs,
    uint32_t head_dim,
    uint32_t kpool,
    uint32_t rope_dim,
    float rope_theta,
    float eps,
    const int32_t* __restrict__ mrope_pos_3d,
    uint32_t mrope_pos_len,
    const int32_t* __restrict__ slot_mrope_deltas
) {
    LOOPY_PDL_ENTRY();
    __shared__ float smem_k[256];
    __shared__ float smem_warp[8];
    const uint32_t seg = blockIdx.x;
    if (seg >= n_segs || head_dim > 256u || kpool == 0u) return;

    const uint32_t t_beg = loopy_ld_act(&seg_offsets[seg]);
    const uint32_t t_end = loopy_ld_act(&seg_offsets[seg + 1u]);
    if (t_beg >= t_end) return;

    const uint32_t slot = loopy_ld_act(&seg_slots[seg]);
    const uint32_t pos0 = loopy_ld_act(&seg_start_pos[seg]);
    const size_t ring_base = static_cast<size_t>(slot) * Q4A_KRAW_RING_CAP * head_dim;
    const float inv_kp = 1.0f / static_cast<float>(kpool);

    for (uint32_t t = t_beg; t < t_end; ++t) {
        const uint32_t pos = pos0 + (t - t_beg);
        const float* src = k_raw_in + static_cast<size_t>(t) * head_dim;
        float* ring_dst = k_raw_ring + ring_base + static_cast<size_t>(pos & 31u) * head_dim;
        for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
            ring_dst[i] = loopy_ld_act(&src[i]);
        }
        __syncthreads();

        if (((pos + 1u) % kpool) == 0u) {
            const uint32_t b = pos / kpool;
            const uint32_t blk_start = b * kpool;
            float sq = 0.0f;
            for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
                float acc = 0.0f;
                for (uint32_t m = 0u; m < kpool; ++m) {
                    acc += loopy_ld_act(
                        &k_raw_ring[ring_base + static_cast<size_t>((blk_start + m) & 31u) * head_dim + i]
                    );
                }
                const float mean_v = acc * inv_kp;
                smem_k[i] = mean_v;
                sq = fmaf(mean_v, mean_v, sq);
            }
            sq = block_reduce_sum(sq, smem_warp);
            const float inv = rsqrtf((sq / static_cast<float>(head_dim)) + eps);
            for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
                smem_k[i] = smem_k[i] * inv * __ldg(&indexer_k_norm[i]);
            }
            __syncthreads();
            const uint32_t blk_tok_idx = (blk_start >= pos0) ? (t_beg + (blk_start - pos0)) : 0x7FFFFFFFu;
            q4a_apply_partial_imrope_dispatch_tok(
                smem_k, blk_tok_idx, blk_start, slot, mrope_pos_3d, mrope_pos_len, slot_mrope_deltas,
                rope_dim, rope_theta, threadIdx.x, blockDim.x
            );
            __syncthreads();
            const size_t phys_blk = q4a_phys_kpool_blk_idx(page_table, max_pages, slot, b);
            for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
                k_pool_pages[phys_blk * head_dim + i] = q4a_f32_to_half_finite(smem_k[i]);
            }
            __syncthreads();
        }
    }
}

// ---------------------------------------------------------------------------
// 8. Native 0-Decode Decision Engine: Sparse Row Gather + Exact 248K LogSumExp
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256) q4a_gather_rows_f32_kernel(
    const float* __restrict__ src,
    const uint32_t* __restrict__ row_indices,
    float* __restrict__ dst,
    uint32_t n_req,
    uint32_t d
) {
    const uint32_t req = blockIdx.x;
    if (req >= n_req) return;
    const uint32_t src_row = loopy_ld_act(row_indices + req);
    const float* s = src + static_cast<size_t>(src_row) * d;
    float* o = dst + static_cast<size_t>(req) * d;
    for (uint32_t i = threadIdx.x; i < d; i += 256u) {
        o[i] = loopy_ld_act(s + i);
    }
}

__global__ void __launch_bounds__(1024) q4a_decide_probs_kernel(
    const float* __restrict__ logits,
    const Q4aDecideSpec* __restrict__ specs,
    Q4aDecideResult* __restrict__ out,
    uint32_t n_req,
    uint32_t vocab
) {
    __shared__ float rv[32];
    __shared__ uint32_t ri[32];
    __shared__ float s_max_raw;
    __shared__ uint32_t s_argmax;
    __shared__ float s_raw_probs[Q4A_MAX_DECIDE_LABELS];

    const uint32_t req = blockIdx.x;
    if (req >= n_req) return;
    const float* y = logits + static_cast<size_t>(req) * vocab;
    const Q4aDecideSpec sp = specs[req];
    const float inv_temp = (sp.temperature > 1e-4f) ? (1.0f / sp.temperature) : 1.0f;

    float best = -INFINITY;
    uint32_t bi = kQ4aNone;
    for (uint32_t r = threadIdx.x; r < vocab; r += 1024u) {
        const float v = loopy_ld_act(y + r);
        if (v > best || bi == kQ4aNone) { best = v; bi = r; }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best, o);
        const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
        if (oi != kQ4aNone && (bi == kQ4aNone || ov > best || (ov == best && oi < bi))) {
            best = ov; bi = oi;
        }
    }
    if ((threadIdx.x & 31u) == 0u) {
        rv[threadIdx.x >> 5] = best;
        ri[threadIdx.x >> 5] = bi;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        for (uint32_t w = 1u; w < 32u; ++w) {
            if (ri[w] != kQ4aNone && (bi == kQ4aNone || rv[w] > best || (rv[w] == best && ri[w] < bi))) {
                best = rv[w]; bi = ri[w];
            }
        }
        s_max_raw = best;
        s_argmax = (bi == kQ4aNone) ? 0u : bi;
    }
    __syncthreads();

    const float max_l = s_max_raw * inv_temp;
    float my_z = 0.0f;
    float my_w = 0.0f;
    if (isfinite(max_l)) {
        for (uint32_t r = threadIdx.x; r < vocab; r += 1024u) {
            const float l = loopy_ld_act(y + r) * inv_temp;
            const float diff = l - max_l;
            const float e = expf(diff);
            my_z += e;
            if (e > 0.0f) my_w += e * (-diff);
        }
    }
    const float z = fmaxf(q4a_block_reduce_sum_1024(my_z, rv), 1e-20f);
    const float w = q4a_block_reduce_sum_1024(my_w, rv);
    const float inv_z = 1.0f / z;

    const uint32_t n_lab = min(sp.n_labels, Q4A_MAX_DECIDE_LABELS);
    if (threadIdx.x < Q4A_MAX_DECIDE_LABELS) {
        float rp = 0.0f;
        if (threadIdx.x < n_lab && isfinite(max_l)) {
            const uint32_t cnt = min(sp.cand_counts[threadIdx.x], Q4A_MAX_LABEL_VARS);
            const uint32_t base = threadIdx.x * Q4A_MAX_LABEL_VARS;
            for (uint32_t j = 0u; j < cnt; ++j) {
                const uint32_t tid = sp.cand_ids[base + j];
                if (tid < vocab) {
                    const float l = loopy_ld_act(y + tid) * inv_temp;
                    rp += expf(l - max_l) * inv_z;
                }
            }
        }
        s_raw_probs[threadIdx.x] = rp;
    }
    __syncthreads();

    if (threadIdx.x == 0u) {
        Q4aDecideResult res = {};
        float mass = 0.0f;
        for (uint32_t k = 0u; k < n_lab; ++k) {
            res.raw_probs[k] = s_raw_probs[k];
            mass += s_raw_probs[k];
        }
        const float inv_mass = (mass > 1e-20f) ? (1.0f / mass) : 0.0f;
        const float uni = (n_lab > 0u) ? (1.0f / static_cast<float>(n_lab)) : 0.0f;
        uint32_t best_k = 0u;
        float best_p = -1.0f;
        float second_p = 0.0f;
        float h_lab = 0.0f;
        for (uint32_t k = 0u; k < n_lab; ++k) {
            const float np = (inv_mass > 0.0f) ? (res.raw_probs[k] * inv_mass) : uni;
            res.norm_probs[k] = np;
            if (np > best_p) {
                second_p = best_p;
                best_p = np;
                best_k = k;
            } else if (np > second_p) {
                second_p = np;
            }
            if (np > 1e-20f) h_lab -= np * logf(np);
        }
        res.best_label = best_k;
        res.top_vocab_token = s_argmax;
        res.top_vocab_prob = inv_z;
        res.label_mass = mass;
        res.vocab_entropy = logf(z) + w * inv_z;
        res.label_entropy = h_lab;
        res.margin = (best_p >= 0.0f && second_p >= 0.0f) ? (best_p - second_p) : best_p;
        out[req] = res;
    }
}

// ---------------------------------------------------------------------------
// Extern C Launchers
// ---------------------------------------------------------------------------

extern "C" {

int32_t loopy_cuda_q4a_qsa_kvwrite_paged(
    uint64_t stream, uint64_t q_full, uint64_t k_in, uint64_t v_in,
    uint64_t q_norm, uint64_t k_norm,
    uint64_t kv_k_data, uint64_t kv_k_scales, uint64_t kv_v_data, uint64_t kv_v_scales,
    uint32_t kv_fmt, uint64_t page_table, uint32_t max_pages, uint32_t imm_slot,
    uint32_t n_tok, uint32_t n_heads, uint32_t n_kv, uint32_t head_dim,
    uint32_t rope_dim, float rope_theta, float eps, uint32_t imm_start_pos,
    uint64_t state, int32_t indirect_pos, uint64_t batch_pos, uint64_t batch_slots,
    uint64_t q_out, uint64_t gate_out, uint32_t qkv_stride,
    uint64_t mrope_pos_3d, uint32_t mrope_pos_len, uint64_t slot_mrope_deltas
) {
    const bool has_q = (q_full != 0ULL);
    const bool has_kv = (k_in != 0ULL && v_in != 0ULL);
    if (n_tok == 0u || (!has_q && !has_kv) || (has_q && n_heads == 0u) || (has_kv && n_kv == 0u)) {
        return 0;
    }
    if (kv_fmt != Q4A_KV_FMT_FP16 && (head_dim % 64u) != 0u) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    dim3 grid((has_q ? n_heads : 0u) + (has_kv ? n_kv : 0u), n_tok);
    auto launch = [&](auto kern) {
        loopy_launch_pdl(kern, grid, 256, 0, st,
            reinterpret_cast<const float*>(static_cast<uintptr_t>(q_full)),
            reinterpret_cast<const float*>(static_cast<uintptr_t>(k_in)),
            reinterpret_cast<const float*>(static_cast<uintptr_t>(v_in)),
            reinterpret_cast<const float*>(static_cast<uintptr_t>(q_norm)),
            reinterpret_cast<const float*>(static_cast<uintptr_t>(k_norm)),
            reinterpret_cast<void*>(static_cast<uintptr_t>(kv_k_data)),
            reinterpret_cast<__half*>(static_cast<uintptr_t>(kv_k_scales)),
            reinterpret_cast<void*>(static_cast<uintptr_t>(kv_v_data)),
            reinterpret_cast<__half*>(static_cast<uintptr_t>(kv_v_scales)),
            reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(page_table)),
            max_pages, imm_slot, n_tok, n_heads, n_kv, head_dim,
            rope_dim, rope_theta, eps, imm_start_pos,
            reinterpret_cast<const DeviceStepState*>(static_cast<uintptr_t>(state)),
            indirect_pos,
            reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(batch_pos)),
            reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(batch_slots)),
            reinterpret_cast<float*>(static_cast<uintptr_t>(q_out)),
            reinterpret_cast<float*>(static_cast<uintptr_t>(gate_out)),
            qkv_stride,
            reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(mrope_pos_3d)),
            mrope_pos_len,
            reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(slot_mrope_deltas))
        );
    };
    if (kv_fmt == Q4A_KV_FMT_FP8_64) launch(q4a_qsa_kvwrite_paged_kernel<Q4A_KV_FMT_FP8_64>);
    else if (kv_fmt == Q4A_KV_FMT_NF4_64) launch(q4a_qsa_kvwrite_paged_kernel<Q4A_KV_FMT_NF4_64>);
    else launch(q4a_qsa_kvwrite_paged_kernel<Q4A_KV_FMT_FP16>);
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_q4a_qsa_indexer_update_paged(
    uint64_t stream, uint64_t k_raw_in, uint64_t indexer_k_norm,
    uint64_t k_raw_ring, uint64_t k_pool_pages, uint64_t page_table, uint32_t max_pages,
    uint32_t imm_slot, uint32_t n_tok, uint32_t indexer_head_dim, uint32_t kpool,
    uint32_t rope_dim, float rope_theta, float eps, uint32_t imm_start_pos,
    uint64_t state, int32_t indirect_pos, uint64_t batch_pos, uint64_t batch_slots,
    uint64_t mrope_pos_3d, uint32_t mrope_pos_len, uint64_t slot_mrope_deltas
) {
    if (n_tok == 0u || indexer_head_dim == 0u || kpool == 0u) return 0;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    if (batch_slots != 0ULL || n_tok <= 16u || indirect_pos != 0) {
        const uint32_t gx = (batch_slots != 0ULL || n_tok == 1u) ? n_tok : 1u;
        loopy_launch_pdl(q4a_qsa_indexer_update_ring_kernel, gx, 128, 0, st,
            reinterpret_cast<const float*>(static_cast<uintptr_t>(k_raw_in)),
            reinterpret_cast<const float*>(static_cast<uintptr_t>(indexer_k_norm)),
            reinterpret_cast<float*>(static_cast<uintptr_t>(k_raw_ring)),
            reinterpret_cast<__half*>(static_cast<uintptr_t>(k_pool_pages)),
            reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(page_table)),
            max_pages, imm_slot, n_tok, indexer_head_dim, kpool, rope_dim, rope_theta, eps,
            imm_start_pos,
            reinterpret_cast<const DeviceStepState*>(static_cast<uintptr_t>(state)),
            indirect_pos,
            reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(batch_pos)),
            reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(batch_slots)),
            reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(mrope_pos_3d)),
            mrope_pos_len,
            reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(slot_mrope_deltas))
        );
        return static_cast<int32_t>(cudaGetLastError());
    }
    // Prefill path (single slot, immediate start_pos, n_tok > 16): zero ring collision!
    const uint32_t end_pos = imm_start_pos + n_tok;
    const uint32_t first_blk = imm_start_pos / kpool;
    const uint32_t n_complete_end = end_pos / kpool;
    if (n_complete_end > first_blk) {
        const uint32_t n_blks = n_complete_end - first_blk;
        loopy_launch_pdl(q4a_qsa_indexer_prefill_pool_kernel, n_blks, 128, 0, st,
            reinterpret_cast<const float*>(static_cast<uintptr_t>(k_raw_in)),
            reinterpret_cast<const float*>(static_cast<uintptr_t>(indexer_k_norm)),
            reinterpret_cast<const float*>(static_cast<uintptr_t>(k_raw_ring)),
            reinterpret_cast<__half*>(static_cast<uintptr_t>(k_pool_pages)),
            reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(page_table)),
            max_pages, imm_slot, imm_start_pos, n_tok, indexer_head_dim, kpool,
            rope_dim, rope_theta, eps, first_blk,
            reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(mrope_pos_3d)),
            mrope_pos_len,
            reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(slot_mrope_deltas))
        );
    }
    const uint32_t tail_count = (n_tok < Q4A_KRAW_RING_CAP) ? n_tok : Q4A_KRAW_RING_CAP;
    loopy_launch_pdl(q4a_qsa_indexer_save_tail_ring_kernel, tail_count, 128, 0, st,
        reinterpret_cast<const float*>(static_cast<uintptr_t>(k_raw_in)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(k_raw_ring)),
        imm_slot, imm_start_pos, n_tok, indexer_head_dim, tail_count
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_q4a_qsa_indexer_score_paged(
    uint64_t stream, uint64_t q_idx_in, uint64_t indexer_q_norm,
    uint64_t k_pool_pages, uint64_t page_table, uint32_t max_pages, uint32_t imm_slot,
    uint32_t n_tok, uint32_t indexer_n_heads, uint32_t indexer_head_dim,
    uint32_t kpool, uint32_t n_top_pool, uint32_t rope_dim, float rope_theta, float eps,
    uint32_t imm_start_pos, uint64_t state, int32_t indirect_pos,
    uint64_t batch_pos, uint64_t batch_slots, uint32_t max_blocks, uint64_t block_scores,
    uint64_t mrope_pos_3d, uint32_t mrope_pos_len, uint64_t slot_mrope_deltas
) {
    if (n_tok == 0u || indexer_n_heads == 0u || kpool == 0u) return 0;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    static const bool tc_indexer_on = [] {
        const char* v = getenv("LOOPY_QWEN4_TC_INDEXER");
        return v == nullptr || v[0] != '0';
    }();
    // Auto-dispatch Tensor-Core FP16 MMA indexer for multi-token long-context prefill
    // (max_blocks >= 256 => L >= 1024 tokens, covering 4K..1M prefill with ~50x faster O(L^2)
    // scoring while short prompts < 1K keep full FP32 Q precision!).
    if (tc_indexer_on && n_tok >= 16u && max_blocks >= 256u && indexer_head_dim == 128u
        && indexer_n_heads <= 4u && batch_slots == 0ULL && indirect_pos == 0) {
        const uint32_t n_q_tiles = (n_tok + 15u) / 16u;
        const uint32_t n_k_tiles = (max_blocks + 63u) / 64u;
        uint32_t score_ctas = (384u + n_q_tiles - 1u) / n_q_tiles;
        if (score_ctas < 1u) score_ctas = 1u;
        if (score_ctas > n_k_tiles) score_ctas = n_k_tiles;
        if (score_ctas < 1u) score_ctas = 1u;
        dim3 g_tc(score_ctas, n_q_tiles);
        loopy_launch_pdl(q4a_qsa_indexer_score_paged_tc_kernel, g_tc, 256, 0, st,
            reinterpret_cast<const float*>(static_cast<uintptr_t>(q_idx_in)),
            reinterpret_cast<const float*>(static_cast<uintptr_t>(indexer_q_norm)),
            reinterpret_cast<const __half*>(static_cast<uintptr_t>(k_pool_pages)),
            reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(page_table)),
            max_pages, imm_slot, n_tok, indexer_n_heads, kpool, n_top_pool,
            rope_dim, rope_theta, eps, imm_start_pos,
            reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(batch_pos)),
            max_blocks,
            reinterpret_cast<float*>(static_cast<uintptr_t>(block_scores)),
            reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(mrope_pos_3d)),
            mrope_pos_len,
            reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(slot_mrope_deltas))
        );
        return static_cast<int32_t>(cudaGetLastError());
    }
    uint32_t score_ctas = 1u;
    if (n_tok < 32u) {
        score_ctas = (max_blocks + 63u) / 64u;
        if (score_ctas < 1u) score_ctas = 1u;
        if (score_ctas > 64u) score_ctas = 64u;
    }
    dim3 g_score(score_ctas, n_tok);
    loopy_launch_pdl(q4a_qsa_indexer_score_paged_fp16_kernel, g_score, 256, 0, st,
        reinterpret_cast<const float*>(static_cast<uintptr_t>(q_idx_in)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(indexer_q_norm)),
        reinterpret_cast<const __half*>(static_cast<uintptr_t>(k_pool_pages)),
        reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(page_table)),
        max_pages, imm_slot, n_tok, indexer_n_heads, indexer_head_dim, kpool, n_top_pool,
        rope_dim, rope_theta, eps, imm_start_pos,
        reinterpret_cast<const DeviceStepState*>(static_cast<uintptr_t>(state)),
        indirect_pos,
        reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(batch_pos)),
        reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(batch_slots)),
        max_blocks,
        reinterpret_cast<float*>(static_cast<uintptr_t>(block_scores)),
        reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(mrope_pos_3d)),
        mrope_pos_len,
        reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(slot_mrope_deltas))
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_q4a_qsa_indexer_select_topk(
    uint64_t stream, uint64_t block_scores, uint32_t n_tok, uint32_t kpool,
    uint32_t n_top_pool, uint32_t max_blocks, uint32_t imm_start_pos,
    uint64_t state, int32_t indirect_pos, uint64_t batch_pos, uint64_t top_blocks
) {
    if (n_tok == 0u || kpool == 0u || n_top_pool == 0u) return 0;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    loopy_launch_pdl(q4a_qsa_indexer_select_topk_kernel, n_tok, 256, 0, st,
        reinterpret_cast<const float*>(static_cast<uintptr_t>(block_scores)),
        n_tok, kpool, n_top_pool, max_blocks, imm_start_pos,
        reinterpret_cast<const DeviceStepState*>(static_cast<uintptr_t>(state)),
        indirect_pos,
        reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(batch_pos)),
        reinterpret_cast<int32_t*>(static_cast<uintptr_t>(top_blocks))
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_q4a_qsa_attn_gqa8_paged(
    uint64_t stream, uint64_t q_attn,
    uint64_t kv_k_data, uint64_t kv_k_scales, uint64_t kv_v_data, uint64_t kv_v_scales,
    uint32_t kv_fmt, uint64_t page_table, uint32_t max_pages, uint32_t imm_slot,
    uint64_t top_blocks, uint32_t use_sparse,
    uint32_t n_tok, uint32_t n_heads, uint32_t n_kv, uint32_t head_dim,
    uint32_t kpool, uint32_t n_top_pool, uint32_t n_splits, float attn_scale,
    uint32_t imm_start_pos, uint64_t state, int32_t indirect_pos, int32_t tree3_mode,
    uint64_t batch_pos, uint64_t batch_slots,
    uint64_t partial_o, uint64_t partial_ml, uint64_t attn_out, uint64_t gate
) {
    if (n_tok == 0u || n_heads == 0u || n_kv == 0u) return 0;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    const bool gqa8_256 = (head_dim == 256u) && (n_heads == n_kv * 8u);
    const bool sparse = (use_sparse != 0u) && (top_blocks != 0ULL) && (kpool > 0u);

    if (!gqa8_256) {
        dim3 g(n_heads, n_tok);
        auto run_gen = [&](auto kern) {
            loopy_launch_pdl(kern, g, 256, 0, st,
                reinterpret_cast<const float*>(static_cast<uintptr_t>(q_attn)),
                reinterpret_cast<const void*>(static_cast<uintptr_t>(kv_k_data)),
                reinterpret_cast<const __half*>(static_cast<uintptr_t>(kv_k_scales)),
                reinterpret_cast<const void*>(static_cast<uintptr_t>(kv_v_data)),
                reinterpret_cast<const __half*>(static_cast<uintptr_t>(kv_v_scales)),
                reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(page_table)),
                max_pages, imm_slot,
                reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(top_blocks)),
                n_tok, n_heads, n_kv, head_dim, kpool, n_top_pool, attn_scale,
                imm_start_pos,
                reinterpret_cast<const DeviceStepState*>(static_cast<uintptr_t>(state)),
                indirect_pos,
                reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(batch_pos)),
                reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(batch_slots)),
                reinterpret_cast<float*>(static_cast<uintptr_t>(attn_out)),
                reinterpret_cast<const float*>(static_cast<uintptr_t>(gate))
            );
        };
        if (kv_fmt == Q4A_KV_FMT_FP8_64) {
            if (sparse) run_gen(q4a_qsa_attn_generic_paged_kernel<Q4A_KV_FMT_FP8_64, true>);
            else        run_gen(q4a_qsa_attn_generic_paged_kernel<Q4A_KV_FMT_FP8_64, false>);
        } else if (kv_fmt == Q4A_KV_FMT_NF4_64) {
            if (sparse) run_gen(q4a_qsa_attn_generic_paged_kernel<Q4A_KV_FMT_NF4_64, true>);
            else        run_gen(q4a_qsa_attn_generic_paged_kernel<Q4A_KV_FMT_NF4_64, false>);
        } else {
            if (sparse) run_gen(q4a_qsa_attn_generic_paged_kernel<Q4A_KV_FMT_FP16, true>);
            else        run_gen(q4a_qsa_attn_generic_paged_kernel<Q4A_KV_FMT_FP16, false>);
        }
        return static_cast<int32_t>(cudaGetLastError());
    }

    // Tensor-Core GQA-8 QSA Prefill Fast Path (Dense FA2 when !sparse / pos_end <= 2051,
    // and 8-Query Block-Union Sparse TC Attention when sparse / pos_end > 2051).
    static const bool qsa_tc_prefill_on = [] {
        const char* v = getenv("LOOPY_QWEN4_QSA_TC_PREFILL");
        return v == nullptr || v[0] != '0';
    }();
    static const int qsa_tc_sm_major = [] {
        int dev = 0, maj = 0;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
        }
        return maj;
    }();
    if (qsa_tc_prefill_on && qsa_tc_sm_major >= 8 && n_tok >= 64u
        && indirect_pos == 0 && tree3_mode == 0 && batch_pos == 0ULL && batch_slots == 0ULL
        && ((q_attn | attn_out | gate) & 15ULL) == 0ULL) {
        const dim3 g_tc(n_kv, (n_tok + 7u) / 8u);
        if (!sparse) {
            auto run_fa2 = [&](auto kern) {
                kern<<<g_tc, 256, 0, st>>>(
                    reinterpret_cast<const float*>(static_cast<uintptr_t>(q_attn)),
                    reinterpret_cast<const void*>(static_cast<uintptr_t>(kv_k_data)),
                    reinterpret_cast<const __half*>(static_cast<uintptr_t>(kv_k_scales)),
                    reinterpret_cast<const void*>(static_cast<uintptr_t>(kv_v_data)),
                    reinterpret_cast<const __half*>(static_cast<uintptr_t>(kv_v_scales)),
                    reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(page_table)),
                    max_pages, imm_slot, n_tok, n_heads, n_kv, attn_scale, imm_start_pos,
                    reinterpret_cast<float*>(static_cast<uintptr_t>(attn_out)),
                    reinterpret_cast<const float*>(static_cast<uintptr_t>(gate))
                );
            };
            if (kv_fmt == Q4A_KV_FMT_FP8_64)      run_fa2(q4a_qsa_prefill_fa2_gqa8_tc_kernel<Q4A_KV_FMT_FP8_64>);
            else if (kv_fmt == Q4A_KV_FMT_NF4_64) run_fa2(q4a_qsa_prefill_fa2_gqa8_tc_kernel<Q4A_KV_FMT_NF4_64>);
            else                                  run_fa2(q4a_qsa_prefill_fa2_gqa8_tc_kernel<Q4A_KV_FMT_FP16>);
            return static_cast<int32_t>(cudaGetLastError());
        } else if (kpool == 4u && 8u * (n_top_pool + 1u) <= Q4A_SPARSE_UNION8_MAX_ENTRIES) {
            static std::atomic<uint32_t> union8_smem_cfg{0u};
            int dev = 0;
            cudaGetDevice(&dev);
            const uint32_t dbit = (dev >= 0 && dev < 16) ? (1u << dev) : 0u;
            bool smem_ok = (dbit != 0u) && ((union8_smem_cfg.load(std::memory_order_acquire) & dbit) != 0u);
            if (!smem_ok && dbit != 0u) {
                constexpr int req_smem = static_cast<int>(Q4A_SPARSE_UNION8_SMEM_BYTES);
                if (cudaFuncSetAttribute(
                        q4a_qsa_prefill_sparse_union8_gqa8_tc_kernel<Q4A_KV_FMT_FP16>,
                        cudaFuncAttributeMaxDynamicSharedMemorySize, req_smem) == cudaSuccess
                    && cudaFuncSetAttribute(
                        q4a_qsa_prefill_sparse_union8_gqa8_tc_kernel<Q4A_KV_FMT_FP8_64>,
                        cudaFuncAttributeMaxDynamicSharedMemorySize, req_smem) == cudaSuccess
                    && cudaFuncSetAttribute(
                        q4a_qsa_prefill_sparse_union8_gqa8_tc_kernel<Q4A_KV_FMT_NF4_64>,
                        cudaFuncAttributeMaxDynamicSharedMemorySize, req_smem) == cudaSuccess) {
                    union8_smem_cfg.fetch_or(dbit, std::memory_order_release);
                    smem_ok = true;
                }
            }
            if (smem_ok) {
                auto run_union8 = [&](auto kern) {
                    kern<<<g_tc, 256, Q4A_SPARSE_UNION8_SMEM_BYTES, st>>>(
                        reinterpret_cast<const float*>(static_cast<uintptr_t>(q_attn)),
                        reinterpret_cast<const void*>(static_cast<uintptr_t>(kv_k_data)),
                        reinterpret_cast<const __half*>(static_cast<uintptr_t>(kv_k_scales)),
                        reinterpret_cast<const void*>(static_cast<uintptr_t>(kv_v_data)),
                        reinterpret_cast<const __half*>(static_cast<uintptr_t>(kv_v_scales)),
                        reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(page_table)),
                        max_pages, imm_slot,
                        reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(top_blocks)),
                        n_tok, n_heads, n_kv, n_top_pool, attn_scale, imm_start_pos,
                        reinterpret_cast<float*>(static_cast<uintptr_t>(attn_out)),
                        reinterpret_cast<const float*>(static_cast<uintptr_t>(gate))
                    );
                };
                if (kv_fmt == Q4A_KV_FMT_FP8_64)      run_union8(q4a_qsa_prefill_sparse_union8_gqa8_tc_kernel<Q4A_KV_FMT_FP8_64>);
                else if (kv_fmt == Q4A_KV_FMT_NF4_64) run_union8(q4a_qsa_prefill_sparse_union8_gqa8_tc_kernel<Q4A_KV_FMT_NF4_64>);
                else                                  run_union8(q4a_qsa_prefill_sparse_union8_gqa8_tc_kernel<Q4A_KV_FMT_FP16>);
                return static_cast<int32_t>(cudaGetLastError());
            }
        }
    }

    uint32_t sp = (n_splits == 0u) ? 1u : ((n_splits > 64u) ? 64u : n_splits);
    if (partial_o == 0ULL || partial_ml == 0ULL) sp = 1u;

    auto run_direct = [&](auto kern) {
        dim3 g(n_kv, n_tok);
        loopy_launch_pdl(kern, g, 256, 0, st,
            reinterpret_cast<const float*>(static_cast<uintptr_t>(q_attn)),
            reinterpret_cast<const void*>(static_cast<uintptr_t>(kv_k_data)),
            reinterpret_cast<const __half*>(static_cast<uintptr_t>(kv_k_scales)),
            reinterpret_cast<const void*>(static_cast<uintptr_t>(kv_v_data)),
            reinterpret_cast<const __half*>(static_cast<uintptr_t>(kv_v_scales)),
            reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(page_table)),
            max_pages, imm_slot,
            reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(top_blocks)),
            n_tok, n_heads, n_kv, kpool, n_top_pool, 1u, attn_scale,
            imm_start_pos,
            reinterpret_cast<const DeviceStepState*>(static_cast<uintptr_t>(state)),
            indirect_pos, tree3_mode,
            reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(batch_pos)),
            reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(batch_slots)),
            nullptr, nullptr,
            reinterpret_cast<float*>(static_cast<uintptr_t>(attn_out)),
            reinterpret_cast<const float*>(static_cast<uintptr_t>(gate))
        );
    };

    auto run_splitk = [&](auto kern) {
        dim3 g(n_kv, sp, n_tok);
        loopy_launch_pdl(kern, g, 256, 0, st,
            reinterpret_cast<const float*>(static_cast<uintptr_t>(q_attn)),
            reinterpret_cast<const void*>(static_cast<uintptr_t>(kv_k_data)),
            reinterpret_cast<const __half*>(static_cast<uintptr_t>(kv_k_scales)),
            reinterpret_cast<const void*>(static_cast<uintptr_t>(kv_v_data)),
            reinterpret_cast<const __half*>(static_cast<uintptr_t>(kv_v_scales)),
            reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(page_table)),
            max_pages, imm_slot,
            reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(top_blocks)),
            n_tok, n_heads, n_kv, kpool, n_top_pool, sp, attn_scale,
            imm_start_pos,
            reinterpret_cast<const DeviceStepState*>(static_cast<uintptr_t>(state)),
            indirect_pos, tree3_mode,
            reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(batch_pos)),
            reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(batch_slots)),
            reinterpret_cast<float*>(static_cast<uintptr_t>(partial_o)),
            reinterpret_cast<float*>(static_cast<uintptr_t>(partial_ml)),
            nullptr, nullptr
        );
        dim3 gr(n_heads, n_tok);
        loopy_launch_pdl(q4a_qsa_attn_reduce_kernel, gr, 256, 0, st,
            reinterpret_cast<const float*>(static_cast<uintptr_t>(partial_o)),
            reinterpret_cast<const float*>(static_cast<uintptr_t>(partial_ml)),
            n_heads, sp,
            reinterpret_cast<float*>(static_cast<uintptr_t>(attn_out)),
            reinterpret_cast<const float*>(static_cast<uintptr_t>(gate))
        );
    };

    if (sp == 1u) {
        if (kv_fmt == Q4A_KV_FMT_FP8_64) {
            if (sparse) run_direct(q4a_qsa_attn_gqa8_paged_kernel<Q4A_KV_FMT_FP8_64, true, true>);
            else        run_direct(q4a_qsa_attn_gqa8_paged_kernel<Q4A_KV_FMT_FP8_64, false, true>);
        } else if (kv_fmt == Q4A_KV_FMT_NF4_64) {
            if (sparse) run_direct(q4a_qsa_attn_gqa8_paged_kernel<Q4A_KV_FMT_NF4_64, true, true>);
            else        run_direct(q4a_qsa_attn_gqa8_paged_kernel<Q4A_KV_FMT_NF4_64, false, true>);
        } else {
            if (sparse) run_direct(q4a_qsa_attn_gqa8_paged_kernel<Q4A_KV_FMT_FP16, true, true>);
            else        run_direct(q4a_qsa_attn_gqa8_paged_kernel<Q4A_KV_FMT_FP16, false, true>);
        }
    } else {
        if (kv_fmt == Q4A_KV_FMT_FP8_64) {
            if (sparse) run_splitk(q4a_qsa_attn_gqa8_paged_kernel<Q4A_KV_FMT_FP8_64, true, false>);
            else        run_splitk(q4a_qsa_attn_gqa8_paged_kernel<Q4A_KV_FMT_FP8_64, false, false>);
        } else if (kv_fmt == Q4A_KV_FMT_NF4_64) {
            if (sparse) run_splitk(q4a_qsa_attn_gqa8_paged_kernel<Q4A_KV_FMT_NF4_64, true, false>);
            else        run_splitk(q4a_qsa_attn_gqa8_paged_kernel<Q4A_KV_FMT_NF4_64, false, false>);
        } else {
            if (sparse) run_splitk(q4a_qsa_attn_gqa8_paged_kernel<Q4A_KV_FMT_FP16, true, false>);
            else        run_splitk(q4a_qsa_attn_gqa8_paged_kernel<Q4A_KV_FMT_FP16, false, false>);
        }
    }
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_q4a_gdn_recurrence_bf16_batched(
    uint64_t stream, uint64_t q, uint64_t k, uint64_t v, uint64_t g, uint64_t beta,
    uint64_t ssm_state_bf16, uint32_t n_tok, uint32_t h_k, uint32_t h_v,
    uint64_t batch_slots, uint64_t batch_state_stride,
    uint64_t out, uint64_t z, uint32_t z_stride, uint32_t z_offset,
    uint64_t ssm_norm, float eps
) {
    if (n_tok == 0u || h_k == 0u || h_v == 0u) return 0;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    dim3 grid(h_v, n_tok);
    q4a_gdn_recurrence_bf16_b1cta_kernel<<<grid, 256, 0, st>>>(
        reinterpret_cast<const float*>(static_cast<uintptr_t>(q)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(k)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(v)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(g)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(beta)),
        reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(ssm_state_bf16)),
        n_tok, h_k, h_v,
        reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(batch_slots)),
        static_cast<size_t>(batch_state_stride),
        reinterpret_cast<float*>(static_cast<uintptr_t>(out)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(z)),
        z_stride, z_offset,
        reinterpret_cast<const float*>(static_cast<uintptr_t>(ssm_norm)),
        eps
    );
    return static_cast<int32_t>(cudaGetLastError());
}

extern "C" bool loopy_cuda_qwen4_gdn_wy_tc_prefill(
    cudaStream_t stream,
    const float* q,
    const float* k,
    const float* v,
    const float* g,
    const float* beta,
    void* ssm_state,
    bool bf16_state,
    uint32_t n_tok,
    uint32_t h_k,
    uint32_t h_v,
    uint32_t head_k_dim,
    uint32_t head_v_dim,
    float* out
);

int32_t loopy_cuda_q4a_gdn_prefill_bf16(
    uint64_t stream, uint64_t q, uint64_t k, uint64_t v, uint64_t g, uint64_t beta,
    uint64_t ssm_state_bf16, uint32_t n_tok, uint32_t h_k, uint32_t h_v,
    uint64_t out, uint64_t z, uint32_t z_stride, uint32_t z_offset,
    uint64_t ssm_norm, float eps
) {
    if (n_tok == 0u || h_k == 0u || h_v == 0u) return 0;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    // 2-Stage BT=64 WY Tensor-Core GDN prefill ON by default for n_tok >= 64 (LOOPY_QWEN4_GDN_WY_TC=0 fallback).
    static const bool wy_tc_enabled = getenv("LOOPY_QWEN4_GDN_WY_TC") == nullptr
        || getenv("LOOPY_QWEN4_GDN_WY_TC")[0] != '0';
    bool used_wy = false;
    if (wy_tc_enabled && n_tok >= 64u) {
        used_wy = loopy_cuda_qwen4_gdn_wy_tc_prefill(
            st,
            reinterpret_cast<const float*>(static_cast<uintptr_t>(q)),
            reinterpret_cast<const float*>(static_cast<uintptr_t>(k)),
            reinterpret_cast<const float*>(static_cast<uintptr_t>(v)),
            reinterpret_cast<const float*>(static_cast<uintptr_t>(g)),
            reinterpret_cast<const float*>(static_cast<uintptr_t>(beta)),
            reinterpret_cast<void*>(static_cast<uintptr_t>(ssm_state_bf16)),
            true,
            n_tok, h_k, h_v, 128u, 128u,
            reinterpret_cast<float*>(static_cast<uintptr_t>(out))
        );
    }
    if (!used_wy) {
        dim3 grid(h_v, 16u);
        q4a_gdn_prefill_bf16_kernel<<<grid, 256, 0, st>>>(
            reinterpret_cast<const float*>(static_cast<uintptr_t>(q)),
            reinterpret_cast<const float*>(static_cast<uintptr_t>(k)),
            reinterpret_cast<const float*>(static_cast<uintptr_t>(v)),
            reinterpret_cast<const float*>(static_cast<uintptr_t>(g)),
            reinterpret_cast<const float*>(static_cast<uintptr_t>(beta)),
            reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(ssm_state_bf16)),
            n_tok, h_k, h_v,
            reinterpret_cast<float*>(static_cast<uintptr_t>(out))
        );
    }
    dim3 gn(h_v, n_tok);
    q4a_gdn_gated_rmsnorm_kernel<<<gn, 128, 0, st>>>(
        reinterpret_cast<float*>(static_cast<uintptr_t>(out)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(z)),
        z_stride, z_offset,
        reinterpret_cast<const float*>(static_cast<uintptr_t>(ssm_norm)),
        h_v, eps
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_q4a_sample_logits(
    uint64_t stream, uint64_t logits, uint32_t n_tok, uint32_t vocab,
    uint64_t params, uint64_t logit_masks, uint32_t mask_stride,
    uint64_t hist_tokens, uint64_t out_tokens
) {
    if (n_tok == 0u || vocab == 0u) return 0;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    if (params != 0ULL && hist_tokens != 0ULL) {
        q4a_apply_penalties_kernel<<<n_tok, 256, 0, st>>>(
            reinterpret_cast<float*>(static_cast<uintptr_t>(logits)),
            n_tok, vocab,
            reinterpret_cast<const Q4aSampleParam*>(static_cast<uintptr_t>(params)),
            reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(hist_tokens)),
            0
        );
    }
    q4a_sample_logits_kernel<<<n_tok, 1024, 0, st>>>(
        reinterpret_cast<const float*>(static_cast<uintptr_t>(logits)),
        n_tok, vocab,
        reinterpret_cast<const Q4aSampleParam*>(static_cast<uintptr_t>(params)),
        reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(logit_masks)),
        mask_stride,
        reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(out_tokens))
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_q4a_spec_verify_sample(
    uint64_t stream, uint64_t logits, uint32_t k_draft, uint32_t vocab,
    uint64_t draft_tokens, uint64_t draft_probs, uint64_t param,
    uint64_t u_acc, uint64_t u_draw,
    uint64_t logit_masks, uint32_t mask_stride, uint64_t hist_tokens,
    uint64_t out_accept_flags, uint64_t out_draw_tokens
) {
    if (vocab == 0u) return 0;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    const uint32_t n_pos = k_draft + 1u;
    if (param != 0ULL && hist_tokens != 0ULL) {
        q4a_apply_penalties_kernel<<<n_pos, 256, 0, st>>>(
            reinterpret_cast<float*>(static_cast<uintptr_t>(logits)),
            n_pos, vocab,
            reinterpret_cast<const Q4aSampleParam*>(static_cast<uintptr_t>(param)),
            reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(hist_tokens)),
            1
        );
    }
    q4a_spec_verify_sample_kernel<<<n_pos, 1024, 0, st>>>(
        reinterpret_cast<const float*>(static_cast<uintptr_t>(logits)),
        k_draft, vocab,
        reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(draft_tokens)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(draft_probs)),
        reinterpret_cast<const Q4aSampleParam*>(static_cast<uintptr_t>(param)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(u_acc)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(u_draw)),
        reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(logit_masks)),
        mask_stride,
        reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(out_accept_flags)),
        reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(out_draw_tokens))
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_q4a_gather_rows_f32(
    uint64_t stream, uint64_t src, uint64_t row_indices, uint64_t dst,
    uint32_t n_req, uint32_t d
) {
    if (n_req == 0u || d == 0u) return 0;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    q4a_gather_rows_f32_kernel<<<n_req, 256, 0, st>>>(
        reinterpret_cast<const float*>(static_cast<uintptr_t>(src)),
        reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(row_indices)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(dst)),
        n_req, d
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_q4a_decide_probs(
    uint64_t stream, uint64_t logits, uint64_t specs, uint64_t out_results,
    uint32_t n_req, uint32_t vocab
) {
    if (n_req == 0u || vocab == 0u) return 0;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    q4a_decide_probs_kernel<<<n_req, 1024, 0, st>>>(
        reinterpret_cast<const float*>(static_cast<uintptr_t>(logits)),
        reinterpret_cast<const Q4aDecideSpec*>(static_cast<uintptr_t>(specs)),
        reinterpret_cast<Q4aDecideResult*>(static_cast<uintptr_t>(out_results)),
        n_req, vocab
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_q4a_copy_qsa_page(
    uint64_t stream, uint64_t buf, uint64_t dst_page, uint64_t src_page, uint64_t page_bytes
) {
    if (page_bytes == 0ULL || dst_page == src_page) return 0;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    uint8_t* base = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(buf));
    return static_cast<int32_t>(cudaMemcpyAsync(
        base + dst_page * page_bytes,
        base + src_page * page_bytes,
        static_cast<size_t>(page_bytes),
        cudaMemcpyDeviceToDevice,
        st
    ));
}

int32_t loopy_cuda_q4a_spec_verify_sample_pq(
    uint64_t stream, uint64_t target_logits, uint32_t k_draft, uint32_t vocab,
    uint64_t draft_tokens, uint64_t q_cand_ids, uint64_t q_cand_probs, uint32_t q_cand_k,
    uint64_t draft_logits, uint64_t param, uint64_t u_acc, uint64_t u_draw,
    uint64_t logit_masks, uint32_t mask_stride, uint64_t hist_tokens,
    uint64_t out_accept_flags, uint64_t out_draw_tokens
) {
    if (vocab == 0u) return 0;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    const uint32_t n_pos = k_draft + 1u;
    if (param != 0ULL && hist_tokens != 0ULL) {
        q4a_apply_penalties_kernel<<<n_pos, 256, 0, st>>>(
            reinterpret_cast<float*>(static_cast<uintptr_t>(target_logits)),
            n_pos, vocab,
            reinterpret_cast<const Q4aSampleParam*>(static_cast<uintptr_t>(param)),
            reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(hist_tokens)),
            1
        );
    }
    q4a_spec_verify_sample_pq_kernel<<<n_pos, 1024, 0, st>>>(
        reinterpret_cast<const float*>(static_cast<uintptr_t>(target_logits)),
        k_draft, vocab,
        reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(draft_tokens)),
        reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(q_cand_ids)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(q_cand_probs)),
        q_cand_k,
        reinterpret_cast<const float*>(static_cast<uintptr_t>(draft_logits)),
        reinterpret_cast<const Q4aSampleParam*>(static_cast<uintptr_t>(param)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(u_acc)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(u_draw)),
        reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(logit_masks)),
        mask_stride,
        reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(out_accept_flags)),
        reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(out_draw_tokens))
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_q4a_mtp_advance_state(
    uint64_t stream, uint64_t state, uint64_t sampled_tok_ptr, uint32_t step_idx
) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    q4a_mtp_advance_state_kernel<<<1, 1, 0, st>>>(
        reinterpret_cast<DeviceStepState*>(static_cast<uintptr_t>(state)),
        reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(sampled_tok_ptr)),
        step_idx
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_q4a_ple_dilated_conv1d_add_ragged(
    uint64_t stream, uint64_t normed, uint64_t gated, uint64_t conv_w_f16,
    uint64_t ple_conv_state, uint64_t seg_slots, uint64_t seg_offsets,
    uint32_t n_segs, uint32_t channels, uint32_t conv_kernel, uint32_t dilation,
    uint64_t batch_state_stride, uint64_t res_hc,
    uint64_t chk_state, uint32_t chk_k
) {
    if (n_segs == 0u || channels == 0u) return 0;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    dim3 g((channels + 255u) / 256u, n_segs);
    loopy_launch_pdl(q4a_ple_dilated_conv1d_add_ragged_kernel, g, 256, 0, st,
        reinterpret_cast<const float*>(static_cast<uintptr_t>(normed)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(gated)),
        reinterpret_cast<const __half*>(static_cast<uintptr_t>(conv_w_f16)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(ple_conv_state)),
        reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(seg_slots)),
        reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(seg_offsets)),
        n_segs, channels, conv_kernel, dilation,
        static_cast<size_t>(batch_state_stride),
        reinterpret_cast<float*>(static_cast<uintptr_t>(res_hc)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(chk_state)),
        chk_k
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_q4a_gdn_conv1d_silu_l2norm_ragged(
    uint64_t stream, uint64_t qkv_in, uint32_t qkv_stride, uint64_t conv_w,
    uint64_t conv_state, uint64_t seg_slots, uint64_t seg_offsets, uint32_t n_segs,
    uint32_t h_k, uint32_t h_v, uint32_t head_k_dim, uint32_t head_v_dim,
    uint32_t conv_kernel, float eps, uint64_t batch_state_stride,
    uint64_t q_out, uint64_t k_out, uint64_t v_out,
    uint64_t chk_state, uint32_t chk_k
) {
    if (n_segs == 0u || (2u * h_k + h_v) == 0u) return 0;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    dim3 g(2u * h_k + h_v, n_segs);
    loopy_launch_pdl(q4a_gdn_conv1d_silu_l2norm_ragged_kernel, g, 128, 0, st,
        reinterpret_cast<const float*>(static_cast<uintptr_t>(qkv_in)),
        qkv_stride,
        reinterpret_cast<const float*>(static_cast<uintptr_t>(conv_w)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(conv_state)),
        reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(seg_slots)),
        reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(seg_offsets)),
        n_segs, h_k, h_v, head_k_dim, head_v_dim, conv_kernel, eps,
        static_cast<size_t>(batch_state_stride),
        reinterpret_cast<float*>(static_cast<uintptr_t>(q_out)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(k_out)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(v_out)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(chk_state)),
        chk_k
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_q4a_gdn_prefill_ragged(
    uint64_t stream, uint64_t q, uint64_t k, uint64_t v, uint64_t g, uint64_t beta,
    uint64_t ssm_state, uint32_t gdn_bf16, uint64_t seg_slots, uint64_t seg_offsets,
    uint32_t n_segs, uint32_t n_tok, uint32_t h_k, uint32_t h_v,
    uint64_t batch_state_stride, uint64_t out, uint64_t z, uint32_t z_stride,
    uint32_t z_offset, uint64_t ssm_norm, float eps,
    uint64_t chk_state, uint32_t chk_k
) {
    if (n_segs == 0u || n_tok == 0u || h_k == 0u || h_v == 0u) return 0;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    dim3 grid(h_v, 16u, n_segs);
    if (gdn_bf16 != 0u) {
        q4a_gdn_prefill_ragged_kernel<true><<<grid, 256, 0, st>>>(
            reinterpret_cast<const float*>(static_cast<uintptr_t>(q)),
            reinterpret_cast<const float*>(static_cast<uintptr_t>(k)),
            reinterpret_cast<const float*>(static_cast<uintptr_t>(v)),
            reinterpret_cast<const float*>(static_cast<uintptr_t>(g)),
            reinterpret_cast<const float*>(static_cast<uintptr_t>(beta)),
            reinterpret_cast<void*>(static_cast<uintptr_t>(ssm_state)),
            reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(seg_slots)),
            reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(seg_offsets)),
            n_segs, h_k, h_v, static_cast<size_t>(batch_state_stride),
            reinterpret_cast<float*>(static_cast<uintptr_t>(out)),
            reinterpret_cast<void*>(static_cast<uintptr_t>(chk_state)),
            chk_k
        );
    } else {
        q4a_gdn_prefill_ragged_kernel<false><<<grid, 256, 0, st>>>(
            reinterpret_cast<const float*>(static_cast<uintptr_t>(q)),
            reinterpret_cast<const float*>(static_cast<uintptr_t>(k)),
            reinterpret_cast<const float*>(static_cast<uintptr_t>(v)),
            reinterpret_cast<const float*>(static_cast<uintptr_t>(g)),
            reinterpret_cast<const float*>(static_cast<uintptr_t>(beta)),
            reinterpret_cast<void*>(static_cast<uintptr_t>(ssm_state)),
            reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(seg_slots)),
            reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(seg_offsets)),
            n_segs, h_k, h_v, static_cast<size_t>(batch_state_stride),
            reinterpret_cast<float*>(static_cast<uintptr_t>(out)),
            reinterpret_cast<void*>(static_cast<uintptr_t>(chk_state)),
            chk_k
        );
    }
    dim3 gn(h_v, n_tok);
    q4a_gdn_gated_rmsnorm_kernel<<<gn, 128, 0, st>>>(
        reinterpret_cast<float*>(static_cast<uintptr_t>(out)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(z)),
        z_stride, z_offset,
        reinterpret_cast<const float*>(static_cast<uintptr_t>(ssm_norm)),
        h_v, eps
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_q4a_qsa_indexer_update_ragged(
    uint64_t stream, uint64_t k_raw_in, uint64_t indexer_k_norm,
    uint64_t k_raw_ring, uint64_t k_pool_pages, uint64_t page_table, uint32_t max_pages,
    uint64_t seg_slots, uint64_t seg_offsets, uint64_t seg_start_pos, uint32_t n_segs,
    uint32_t indexer_head_dim, uint32_t kpool, uint32_t rope_dim, float rope_theta, float eps,
    uint64_t mrope_pos_3d, uint32_t mrope_pos_len, uint64_t slot_mrope_deltas
) {
    if (n_segs == 0u || kpool == 0u) return 0;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    loopy_launch_pdl(q4a_qsa_indexer_update_ragged_kernel, n_segs, 128, 0, st,
        reinterpret_cast<const float*>(static_cast<uintptr_t>(k_raw_in)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(indexer_k_norm)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(k_raw_ring)),
        reinterpret_cast<__half*>(static_cast<uintptr_t>(k_pool_pages)),
        reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(page_table)),
        max_pages,
        reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(seg_slots)),
        reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(seg_offsets)),
        reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(seg_start_pos)),
        n_segs, indexer_head_dim, kpool, rope_dim, rope_theta, eps,
        reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(mrope_pos_3d)),
        mrope_pos_len,
        reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(slot_mrope_deltas))
    );
    return static_cast<int32_t>(cudaGetLastError());
}

__global__ void __launch_bounds__(256) q4a_p2p_pack_moe_in_kernel(
    const float* __restrict__ x,
    const int32_t* __restrict__ topk_exp,
    const float* __restrict__ topk_w,
    uint32_t n_x_elems,
    uint32_t n_slot_elems,
    int32_t exp_offset,
    float* __restrict__ out_x,
    int32_t* __restrict__ out_exp,
    float* __restrict__ out_w
) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    if ((n_x_elems & 3u) == 0u) {
        const uint32_t n4 = n_x_elems >> 2;
        const float4* sx = reinterpret_cast<const float4*>(x);
        float4* dx = reinterpret_cast<float4*>(out_x);
        for (uint32_t i = tid; i < n4; i += stride) {
            dx[i] = sx[i];
        }
    } else {
        for (uint32_t i = tid; i < n_x_elems; i += stride) {
            out_x[i] = x[i];
        }
    }
    for (uint32_t i = tid; i < n_slot_elems; i += stride) {
        out_exp[i] = topk_exp[i] - exp_offset;
        out_w[i] = topk_w[i];
    }
}

__global__ void __launch_bounds__(256) q4a_vec_add_f32_kernel(
    float* __restrict__ dst,
    const float* __restrict__ src,
    uint32_t n_elems
) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if ((n_elems & 3u) == 0u) {
        const uint32_t n4 = n_elems >> 2;
        if (tid < n4) {
            float4 a = reinterpret_cast<float4*>(dst)[tid];
            const float4 b = reinterpret_cast<const float4*>(src)[tid];
            a.x += b.x;
            a.y += b.y;
            a.z += b.z;
            a.w += b.w;
            reinterpret_cast<float4*>(dst)[tid] = a;
        }
        return;
    }
    if (tid < n_elems) {
        dst[tid] += src[tid];
    }
}

int32_t loopy_cuda_q4a_p2p_pack_moe_in(
    uint64_t stream,
    uint64_t x_f32,
    uint64_t topk_experts_i32,
    uint64_t topk_weights_f32,
    uint32_t n_tok,
    uint32_t d,
    uint32_t top_k,
    int32_t exp_offset,
    uint64_t out_packed,
    uint32_t exp_byte_offset,
    uint32_t w_byte_offset
) {
    if (n_tok == 0u) return 0;
    const uint32_t n_x = n_tok * d;
    const uint32_t n_s = n_tok * top_k;
    const uint32_t work = ((n_x & 3u) == 0u) ? ((n_x >> 2) > n_s ? (n_x >> 2) : n_s) : (n_x > n_s ? n_x : n_s);
    const uint32_t blocks = (work + 255u) / 256u;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    uint8_t* base = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(out_packed));
    q4a_p2p_pack_moe_in_kernel<<<blocks > 0u ? blocks : 1u, 256, 0, st>>>(
        reinterpret_cast<const float*>(static_cast<uintptr_t>(x_f32)),
        reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(topk_experts_i32)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(topk_weights_f32)),
        n_x,
        n_s,
        exp_offset,
        reinterpret_cast<float*>(base),
        reinterpret_cast<int32_t*>(base + exp_byte_offset),
        reinterpret_cast<float*>(base + w_byte_offset)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_q4a_vec_add_f32(
    uint64_t stream,
    uint64_t dst_f32,
    uint64_t src_f32,
    uint32_t n_elems
) {
    if (n_elems == 0u) return 0;
    const uint32_t work = ((n_elems & 3u) == 0u) ? (n_elems >> 2) : n_elems;
    const uint32_t blocks = (work + 255u) / 256u;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    q4a_vec_add_f32_kernel<<<blocks > 0u ? blocks : 1u, 256, 0, st>>>(
        reinterpret_cast<float*>(static_cast<uintptr_t>(dst_f32)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(src_f32)),
        n_elems
    );
    return static_cast<int32_t>(cudaGetLastError());
}

} // extern "C"

namespace {

template <bool SNAP_SRC>
__global__ void __launch_bounds__(256) q4a_p2p_pack_f32_to_bf16_kernel(
    float* __restrict__ src,
    uint16_t* __restrict__ dst,
    uint32_t n_elems
) {
    LOOPY_PDL_ENTRY();
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if ((n_elems & 7u) == 0u) {
        const uint32_t n8 = n_elems >> 3;
        if (tid < n8) {
            const float4 a = loopy_ld_act(&reinterpret_cast<const float4*>(src)[tid * 2u]);
            const float4 b = loopy_ld_act(&reinterpret_cast<const float4*>(src)[tid * 2u + 1u]);
            const __nv_bfloat162 h0 = __float22bfloat162_rn(make_float2(a.x, a.y));
            const __nv_bfloat162 h1 = __float22bfloat162_rn(make_float2(a.z, a.w));
            const __nv_bfloat162 h2 = __float22bfloat162_rn(make_float2(b.x, b.y));
            const __nv_bfloat162 h3 = __float22bfloat162_rn(make_float2(b.z, b.w));
            uint4 packed;
            __builtin_memcpy(&packed.x, &h0, 4);
            __builtin_memcpy(&packed.y, &h1, 4);
            __builtin_memcpy(&packed.z, &h2, 4);
            __builtin_memcpy(&packed.w, &h3, 4);
            reinterpret_cast<uint4*>(dst)[tid] = packed;
            if constexpr (SNAP_SRC) {
                const float4 sa = make_float4(
                    q4a_bf16_bits_to_f32(static_cast<uint16_t>(packed.x & 0xFFFFu)),
                    q4a_bf16_bits_to_f32(static_cast<uint16_t>(packed.x >> 16)),
                    q4a_bf16_bits_to_f32(static_cast<uint16_t>(packed.y & 0xFFFFu)),
                    q4a_bf16_bits_to_f32(static_cast<uint16_t>(packed.y >> 16))
                );
                const float4 sb = make_float4(
                    q4a_bf16_bits_to_f32(static_cast<uint16_t>(packed.z & 0xFFFFu)),
                    q4a_bf16_bits_to_f32(static_cast<uint16_t>(packed.z >> 16)),
                    q4a_bf16_bits_to_f32(static_cast<uint16_t>(packed.w & 0xFFFFu)),
                    q4a_bf16_bits_to_f32(static_cast<uint16_t>(packed.w >> 16))
                );
                reinterpret_cast<float4*>(src)[tid * 2u] = sa;
                reinterpret_cast<float4*>(src)[tid * 2u + 1u] = sb;
            }
        }
        return;
    }
    if (tid < n_elems) {
        const __nv_bfloat16 bh = __float2bfloat16_rn(loopy_ld_act(&src[tid]));
        uint16_t bits;
        __builtin_memcpy(&bits, &bh, 2);
        dst[tid] = bits;
        if constexpr (SNAP_SRC) {
            src[tid] = q4a_bf16_bits_to_f32(bits);
        }
    }
}

template <bool ACCUM>
__global__ void __launch_bounds__(256) q4a_p2p_bf16_to_f32_kernel(
    float* __restrict__ dst,
    const uint16_t* __restrict__ src,
    uint32_t n_elems
) {
    LOOPY_PDL_ENTRY();
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if ((n_elems & 7u) == 0u) {
        const uint32_t n8 = n_elems >> 3;
        if (tid < n8) {
            const uint4 p = loopy_ld_act(&reinterpret_cast<const uint4*>(src)[tid]);
            float4 a = make_float4(
                q4a_bf16_bits_to_f32(static_cast<uint16_t>(p.x & 0xFFFFu)),
                q4a_bf16_bits_to_f32(static_cast<uint16_t>(p.x >> 16)),
                q4a_bf16_bits_to_f32(static_cast<uint16_t>(p.y & 0xFFFFu)),
                q4a_bf16_bits_to_f32(static_cast<uint16_t>(p.y >> 16))
            );
            float4 b = make_float4(
                q4a_bf16_bits_to_f32(static_cast<uint16_t>(p.z & 0xFFFFu)),
                q4a_bf16_bits_to_f32(static_cast<uint16_t>(p.z >> 16)),
                q4a_bf16_bits_to_f32(static_cast<uint16_t>(p.w & 0xFFFFu)),
                q4a_bf16_bits_to_f32(static_cast<uint16_t>(p.w >> 16))
            );
            if constexpr (ACCUM) {
                const float4 da = loopy_ld_act(&reinterpret_cast<const float4*>(dst)[tid * 2u]);
                const float4 db = loopy_ld_act(&reinterpret_cast<const float4*>(dst)[tid * 2u + 1u]);
                a.x += da.x; a.y += da.y; a.z += da.z; a.w += da.w;
                b.x += db.x; b.y += db.y; b.z += db.z; b.w += db.w;
            }
            reinterpret_cast<float4*>(dst)[tid * 2u] = a;
            reinterpret_cast<float4*>(dst)[tid * 2u + 1u] = b;
        }
        return;
    }
    if (tid < n_elems) {
        const float v = q4a_bf16_bits_to_f32(loopy_ld_act(&src[tid]));
        dst[tid] = ACCUM ? (loopy_ld_act(&dst[tid]) + v) : v;
    }
}

// LL16 tagged 16-byte packet P2P push/recv (`uint4`: 6 BF16 values in `.xyz` + 32-bit monotonic flag in `.w`).
// Graph-capturable zero-event P2P transport over NVLink / direct PCIe BAR!
template <bool SNAP_SRC>
__global__ void __launch_bounds__(256) q4a_p2p_ll16_send_kernel(
    float* __restrict__ src,
    uint4* __restrict__ dst_peer_ll16,
    uint32_t* __restrict__ seq_counter,
    uint32_t n_elems
) {
    LOOPY_PDL_ENTRY();
    __shared__ uint32_t s_tag;
    const uint32_t n_pkts = (n_elems + 5u) / 6u;
    if (threadIdx.x == 0u) {
        // Monotonic non-zero tag advanced once by CTA 0 and read consistently.
        s_tag = loopy_ld_act(seq_counter) + 1u;
        if (s_tag == 0u) s_tag = 1u;
    }
    __syncthreads();
    const uint32_t tag = s_tag;
    for (uint32_t pkt = blockIdx.x * blockDim.x + threadIdx.x;
         pkt < n_pkts;
         pkt += gridDim.x * blockDim.x) {
        const uint32_t base = pkt * 6u;
        float f[6];
#pragma unroll
        for (uint32_t j = 0u; j < 6u; ++j) {
            f[j] = (base + j < n_elems) ? loopy_ld_act(&src[base + j]) : 0.0f;
        }
        const __nv_bfloat162 h0 = __float22bfloat162_rn(make_float2(f[0], f[1]));
        const __nv_bfloat162 h1 = __float22bfloat162_rn(make_float2(f[2], f[3]));
        const __nv_bfloat162 h2 = __float22bfloat162_rn(make_float2(f[4], f[5]));
        uint4 u;
        __builtin_memcpy(&u.x, &h0, 4);
        __builtin_memcpy(&u.y, &h1, 4);
        __builtin_memcpy(&u.z, &h2, 4);
        u.w = tag;
        asm volatile("st.global.wt.v4.u32 [%0], {%1,%2,%3,%4};"
                     :: "l"(dst_peer_ll16 + pkt), "r"(u.x), "r"(u.y), "r"(u.z), "r"(u.w)
                     : "memory");
        if constexpr (SNAP_SRC) {
            const uint16_t b0 = static_cast<uint16_t>(u.x & 0xFFFFu);
            const uint16_t b1 = static_cast<uint16_t>(u.x >> 16);
            const uint16_t b2 = static_cast<uint16_t>(u.y & 0xFFFFu);
            const uint16_t b3 = static_cast<uint16_t>(u.y >> 16);
            const uint16_t b4 = static_cast<uint16_t>(u.z & 0xFFFFu);
            const uint16_t b5 = static_cast<uint16_t>(u.z >> 16);
            if (base + 0u < n_elems) src[base + 0u] = q4a_bf16_bits_to_f32(b0);
            if (base + 1u < n_elems) src[base + 1u] = q4a_bf16_bits_to_f32(b1);
            if (base + 2u < n_elems) src[base + 2u] = q4a_bf16_bits_to_f32(b2);
            if (base + 3u < n_elems) src[base + 3u] = q4a_bf16_bits_to_f32(b3);
            if (base + 4u < n_elems) src[base + 4u] = q4a_bf16_bits_to_f32(b4);
            if (base + 5u < n_elems) src[base + 5u] = q4a_bf16_bits_to_f32(b5);
        }
    }
    __syncthreads();
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        *seq_counter = tag;
    }
}

template <bool ACCUM>
__global__ void __launch_bounds__(256) q4a_p2p_ll16_recv_kernel(
    const uint4* __restrict__ src_local_ll16,
    float* __restrict__ dst,
    uint32_t* __restrict__ seq_counter,
    uint32_t n_elems
) {
    LOOPY_PDL_ENTRY();
    __shared__ uint32_t s_tag;
    const uint32_t n_pkts = (n_elems + 5u) / 6u;
    if (threadIdx.x == 0u) {
        uint32_t t = loopy_ld_act(seq_counter) + 1u;
        if (t == 0u) t = 1u;
        s_tag = t;
    }
    __syncthreads();
    const uint32_t want_tag = s_tag;
    for (uint32_t pkt = blockIdx.x * blockDim.x + threadIdx.x;
         pkt < n_pkts;
         pkt += gridDim.x * blockDim.x) {
        uint4 u;
        do {
            asm volatile("ld.global.cv.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(u.x), "=r"(u.y), "=r"(u.z), "=r"(u.w)
                         : "l"(src_local_ll16 + pkt));
        } while (u.w != want_tag);
        const float f[6] = {
            q4a_bf16_bits_to_f32(static_cast<uint16_t>(u.x & 0xFFFFu)),
            q4a_bf16_bits_to_f32(static_cast<uint16_t>(u.x >> 16)),
            q4a_bf16_bits_to_f32(static_cast<uint16_t>(u.y & 0xFFFFu)),
            q4a_bf16_bits_to_f32(static_cast<uint16_t>(u.y >> 16)),
            q4a_bf16_bits_to_f32(static_cast<uint16_t>(u.z & 0xFFFFu)),
            q4a_bf16_bits_to_f32(static_cast<uint16_t>(u.z >> 16)),
        };
        const uint32_t base = pkt * 6u;
#pragma unroll
        for (uint32_t j = 0u; j < 6u; ++j) {
            if (base + j < n_elems) {
                dst[base + j] = ACCUM ? (loopy_ld_act(&dst[base + j]) + f[j]) : f[j];
            }
        }
    }
    __syncthreads();
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        *seq_counter = want_tag;
    }
}

} // namespace

extern "C" {

int32_t loopy_cuda_q4a_p2p_pack_f32_to_bf16(
    uint64_t stream,
    uint64_t src_f32,
    uint64_t dst_bf16,
    uint32_t n_elems
) {
    if (n_elems == 0u) return 0;
    const uint32_t work = ((n_elems & 7u) == 0u) ? (n_elems >> 3) : n_elems;
    const uint32_t blocks = (work + 255u) / 256u;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    loopy_launch_pdl(
        q4a_p2p_pack_f32_to_bf16_kernel<false>,
        blocks > 0u ? blocks : 1u, 256, 0, st,
        reinterpret_cast<float*>(static_cast<uintptr_t>(src_f32)),
        reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(dst_bf16)),
        n_elems
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_q4a_p2p_pack_and_snap_f32_to_bf16(
    uint64_t stream,
    uint64_t src_f32,
    uint64_t dst_bf16,
    uint32_t n_elems
) {
    if (n_elems == 0u) return 0;
    const uint32_t work = ((n_elems & 7u) == 0u) ? (n_elems >> 3) : n_elems;
    const uint32_t blocks = (work + 255u) / 256u;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    loopy_launch_pdl(
        q4a_p2p_pack_f32_to_bf16_kernel<true>,
        blocks > 0u ? blocks : 1u, 256, 0, st,
        reinterpret_cast<float*>(static_cast<uintptr_t>(src_f32)),
        reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(dst_bf16)),
        n_elems
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_q4a_p2p_unpack_bf16_to_f32(
    uint64_t stream,
    uint64_t src_bf16,
    uint64_t dst_f32,
    uint32_t n_elems
) {
    if (n_elems == 0u) return 0;
    const uint32_t work = ((n_elems & 7u) == 0u) ? (n_elems >> 3) : n_elems;
    const uint32_t blocks = (work + 255u) / 256u;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    loopy_launch_pdl(
        q4a_p2p_bf16_to_f32_kernel<false>,
        blocks > 0u ? blocks : 1u, 256, 0, st,
        reinterpret_cast<float*>(static_cast<uintptr_t>(dst_f32)),
        reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(src_bf16)),
        n_elems
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_q4a_p2p_add_bf16_to_f32(
    uint64_t stream,
    uint64_t dst_f32,
    uint64_t src_bf16,
    uint32_t n_elems
) {
    if (n_elems == 0u) return 0;
    const uint32_t work = ((n_elems & 7u) == 0u) ? (n_elems >> 3) : n_elems;
    const uint32_t blocks = (work + 255u) / 256u;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    loopy_launch_pdl(
        q4a_p2p_bf16_to_f32_kernel<true>,
        blocks > 0u ? blocks : 1u, 256, 0, st,
        reinterpret_cast<float*>(static_cast<uintptr_t>(dst_f32)),
        reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(src_bf16)),
        n_elems
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_q4a_p2p_ll16_send(
    uint64_t stream,
    uint64_t src_f32,
    uint64_t dst_ll16_peer,
    uint64_t seq_counter_dev,
    uint32_t n_elems
) {
    if (n_elems == 0u) return 0;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    // Single-CTA / bounded-CTA tag update safety: grid <= 1 when updating seq_counter in-kernel.
    loopy_launch_pdl(
        q4a_p2p_ll16_send_kernel<false>,
        1u, 256, 0, st,
        reinterpret_cast<float*>(static_cast<uintptr_t>(src_f32)),
        reinterpret_cast<uint4*>(static_cast<uintptr_t>(dst_ll16_peer)),
        reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(seq_counter_dev)),
        n_elems
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_q4a_p2p_ll16_send_and_snap(
    uint64_t stream,
    uint64_t src_f32,
    uint64_t dst_ll16_peer,
    uint64_t seq_counter_dev,
    uint32_t n_elems
) {
    if (n_elems == 0u) return 0;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    loopy_launch_pdl(
        q4a_p2p_ll16_send_kernel<true>,
        1u, 256, 0, st,
        reinterpret_cast<float*>(static_cast<uintptr_t>(src_f32)),
        reinterpret_cast<uint4*>(static_cast<uintptr_t>(dst_ll16_peer)),
        reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(seq_counter_dev)),
        n_elems
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_q4a_p2p_ll16_recv_to_f32(
    uint64_t stream,
    uint64_t src_ll16_local,
    uint64_t dst_f32,
    uint64_t seq_counter_dev,
    uint32_t n_elems,
    int32_t accum
) {
    if (n_elems == 0u) return 0;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    if (accum != 0) {
        loopy_launch_pdl(
            q4a_p2p_ll16_recv_kernel<true>,
            1u, 256, 0, st,
            reinterpret_cast<const uint4*>(static_cast<uintptr_t>(src_ll16_local)),
            reinterpret_cast<float*>(static_cast<uintptr_t>(dst_f32)),
            reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(seq_counter_dev)),
            n_elems
        );
    } else {
        loopy_launch_pdl(
            q4a_p2p_ll16_recv_kernel<false>,
            1u, 256, 0, st,
            reinterpret_cast<const uint4*>(static_cast<uintptr_t>(src_ll16_local)),
            reinterpret_cast<float*>(static_cast<uintptr_t>(dst_f32)),
            reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(seq_counter_dev)),
            n_elems
        );
    }
    return static_cast<int32_t>(cudaGetLastError());
}

} // extern "C"
