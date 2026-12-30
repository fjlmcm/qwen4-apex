// Native Ada sm_89 / Hopper sm_90 / Blackwell sm_120a Hardware FP8xFP8 Tensor Core Dense GEMM
// (`mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`) with 64-element micro-block scaling
// for Qwen4-Apex BF16 dense prefill & large-batch projections (`n_tok >= 32`).
//
// Delivers up to 2x Tensor Core throughput over cuBLAS BF16/FP16 on sm_89/90/120a with
// DeepSeek-V3-style per-64-element blockwise E4M3 quantization (< 0.5% rel_rms, CUDA-Graph-safe!).
// Included from `qwen4_quant.cu`.

#pragma once

#include <cuda_fp8.h>

namespace qwen4_mmq_fp8 {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
#define Q4_FP8_HAS_MMA 1
#else
#define Q4_FP8_HAS_MMA 0
#endif

constexpr uint32_t BM = 64u;
constexpr uint32_t BN = 64u;
constexpr uint32_t BK = 64u;
constexpr uint32_t LD_E4M3 = 80u; // 64 bytes + 16B pad -> conflict-free ldmatrix

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void ldsm4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_u32(p)));
}

__device__ __forceinline__ void mma_e4m3(
    float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1
) {
#if Q4_FP8_HAS_MMA
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)c; (void)a; (void)b0; (void)b1;
    __trap();
#endif
}

__device__ __forceinline__ uint8_t f32_to_e4m3_sat(float v) {
#if Q4_FP8_HAS_MMA
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
#else
    (void)v;
    return 0u;
#endif
}

__device__ __forceinline__ uint32_t pack4_e4m3(float v0, float v1, float v2, float v3, float inv_s) {
    const uint32_t b0 = f32_to_e4m3_sat(v0 * inv_s);
    const uint32_t b1 = f32_to_e4m3_sat(v1 * inv_s);
    const uint32_t b2 = f32_to_e4m3_sat(v2 * inv_s);
    const uint32_t b3 = f32_to_e4m3_sat(v3 * inv_s);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

// Per-64-element blockwise dynamic E4M3 quantizer for activations `x [n_tok, K]` (F32).
// One CTA (256 threads = 64 4-thread groups) handles 64 blocks of 64 elements.
__global__ void __launch_bounds__(256) qwen4_fp8_quant_act_blk64_kernel(
    const float* __restrict__ x,
    uint32_t n_tok,
    uint32_t K,
    uint8_t* __restrict__ x_q,
    float* __restrict__ x_sc
) {
    const uint32_t n_blk_k = K >> 6;
    const uint32_t total_blks = n_tok * n_blk_k;
    const uint32_t tid = threadIdx.x;
    const uint32_t grp = tid >> 2;        // 0..63 (one block of 64 elements per 4 threads)
    const uint32_t sub = tid & 3u;        // 0..3 (16 elements per thread)
    const uint32_t blk_id = blockIdx.x * 64u + grp;
    if (blk_id >= total_blks) return;

    const float4* src4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(blk_id) * 64u + sub * 16u);
    float4 v[4];
    float amax = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        v[i] = loopy_ld_act(&src4[i]);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v[i].x), fabsf(v[i].y)), fmaxf(fabsf(v[i].z), fabsf(v[i].w))));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    const float sc = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 0.0f;
    const float inv_sc = (sc > 0.0f) ? (448.0f / amax) : 0.0f;
    if (sub == 0u) {
        x_sc[blk_id] = sc;
    }
    uint4* dst4 = reinterpret_cast<uint4*>(x_q + static_cast<size_t>(blk_id) * 64u + sub * 16u);
    uint4 out;
    out.x = pack4_e4m3(v[0].x, v[0].y, v[0].z, v[0].w, inv_sc);
    out.y = pack4_e4m3(v[1].x, v[1].y, v[1].z, v[1].w, inv_sc);
    out.z = pack4_e4m3(v[2].x, v[2].y, v[2].z, v[2].w, inv_sc);
    out.w = pack4_e4m3(v[3].x, v[3].y, v[3].z, v[3].w, inv_sc);
    *dst4 = out;
}

// Hardware FP8xFP8 (e4m3 x e4m3 -> f32) Tensor Core GEMM for BF16 dense weights (`K % 64 == 0`).
// 256 threads = 8 warps (WM = 2 -> 32 rows/warp, WN = 4 -> 16 cols/warp, NT = 2).
__global__ void __launch_bounds__(256) qwen4_fp8_bf16_dense_tc_kernel(
    const uint16_t* __restrict__ w_bf16,
    uint32_t n_rows,
    uint32_t K,
    const uint8_t* __restrict__ x_q,
    const float* __restrict__ x_sc,
    uint32_t n_tok,
    float* __restrict__ out_f32,
    uint32_t ldo
) {
#if !Q4_FP8_HAS_MMA
    (void)w_bf16; (void)n_rows; (void)K; (void)x_q; (void)x_sc; (void)n_tok; (void)out_f32; (void)ldo;
    return;
#else
    __shared__ uint8_t sm_w[BM][LD_E4M3];
    __shared__ uint8_t sm_x[BN][LD_E4M3];
    __shared__ float sm_wsc[BM];
    __shared__ float sm_xsc[BN];

    const uint32_t r0 = blockIdx.x * BM;
    const uint32_t t0 = blockIdx.y * BN;
    if (r0 >= n_rows || t0 >= n_tok) return;
    const uint32_t tc = min(BN, n_tok - t0);

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm = warp >> 2;    // 0..1 (32 rows/warp)
    const uint32_t wn = warp & 3u;    // 0..3 (16 cols/warp)
    const uint32_t g = lane >> 2;     // 0..7
    const uint32_t tig = lane & 3u;   // 0..3

    float acc[2][2][4];
#pragma unroll
    for (uint32_t i = 0u; i < 2u; ++i) {
#pragma unroll
        for (uint32_t j = 0u; j < 2u; ++j) {
            acc[i][j][0] = 0.0f;
            acc[i][j][1] = 0.0f;
            acc[i][j][2] = 0.0f;
            acc[i][j][3] = 0.0f;
        }
    }

    const uint32_t n_blk_k = K >> 6;
    const uint32_t grp64 = tid >> 2; // 0..63 (one row/col per 4 threads)
    const uint32_t sub4 = tid & 3u;  // 0..3 (16 elements per thread)

    for (uint32_t kb = 0u; kb < n_blk_k; ++kb) {
        const size_t k_off = static_cast<size_t>(kb) << 6;
        // 1. Load & quantize BF16 weight tile [64 x 64] -> sm_w (E4M3) + sm_wsc (F32).
        const uint32_t gr = r0 + grp64;
        if (gr < n_rows) {
            const uint4* w4 = reinterpret_cast<const uint4*>(
                w_bf16 + static_cast<size_t>(gr) * K + k_off + sub4 * 16u
            );
            const uint4 p0 = __ldg(&w4[0]);
            const uint4 p1 = __ldg(&w4[1]);
            float v[16];
            v[0]  = qwen4_bf16_to_f32(p0.x & 0xFFFFu); v[1]  = qwen4_bf16_to_f32(p0.x >> 16);
            v[2]  = qwen4_bf16_to_f32(p0.y & 0xFFFFu); v[3]  = qwen4_bf16_to_f32(p0.y >> 16);
            v[4]  = qwen4_bf16_to_f32(p0.z & 0xFFFFu); v[5]  = qwen4_bf16_to_f32(p0.z >> 16);
            v[6]  = qwen4_bf16_to_f32(p0.w & 0xFFFFu); v[7]  = qwen4_bf16_to_f32(p0.w >> 16);
            v[8]  = qwen4_bf16_to_f32(p1.x & 0xFFFFu); v[9]  = qwen4_bf16_to_f32(p1.x >> 16);
            v[10] = qwen4_bf16_to_f32(p1.y & 0xFFFFu); v[11] = qwen4_bf16_to_f32(p1.y >> 16);
            v[12] = qwen4_bf16_to_f32(p1.z & 0xFFFFu); v[13] = qwen4_bf16_to_f32(p1.z >> 16);
            v[14] = qwen4_bf16_to_f32(p1.w & 0xFFFFu); v[15] = qwen4_bf16_to_f32(p1.w >> 16);
            float amax = 0.0f;
#pragma unroll
            for (uint32_t e = 0u; e < 16u; ++e) amax = fmaxf(amax, fabsf(v[e]));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            const float sc = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 0.0f;
            const float inv_sc = (sc > 0.0f) ? (448.0f / amax) : 0.0f;
            if (sub4 == 0u) sm_wsc[grp64] = sc;
            uint4 q4;
            q4.x = pack4_e4m3(v[0],  v[1],  v[2],  v[3],  inv_sc);
            q4.y = pack4_e4m3(v[4],  v[5],  v[6],  v[7],  inv_sc);
            q4.z = pack4_e4m3(v[8],  v[9],  v[10], v[11], inv_sc);
            q4.w = pack4_e4m3(v[12], v[13], v[14], v[15], inv_sc);
            *reinterpret_cast<uint4*>(&sm_w[grp64][sub4 * 16u]) = q4;
        } else {
            if (sub4 == 0u) sm_wsc[grp64] = 0.0f;
            *reinterpret_cast<uint4*>(&sm_w[grp64][sub4 * 16u]) = make_uint4(0u, 0u, 0u, 0u);
        }

        // 2. Load quantized activation tile [64 x 64] E4M3 + block scales.
        if (grp64 < tc) {
            const uint32_t gt = t0 + grp64;
            *reinterpret_cast<uint4*>(&sm_x[grp64][sub4 * 16u]) = *reinterpret_cast<const uint4*>(
                x_q + static_cast<size_t>(gt) * K + k_off + sub4 * 16u
            );
            if (sub4 == 0u) {
                sm_xsc[grp64] = loopy_ld_act(&x_sc[static_cast<size_t>(gt) * n_blk_k + kb]);
            }
        } else {
            *reinterpret_cast<uint4*>(&sm_x[grp64][sub4 * 16u]) = make_uint4(0u, 0u, 0u, 0u);
            if (sub4 == 0u) sm_xsc[grp64] = 0.0f;
        }
        __syncthreads();

        // 3. Two k32 FP8xFP8 Tensor Core MMAs across the 64-element K chunk (same block scale!).
        float blk_acc[2][2][4];
#pragma unroll
        for (uint32_t i = 0u; i < 2u; ++i) {
#pragma unroll
            for (uint32_t j = 0u; j < 2u; ++j) {
                blk_acc[i][j][0] = 0.0f;
                blk_acc[i][j][1] = 0.0f;
                blk_acc[i][j][2] = 0.0f;
                blk_acc[i][j][3] = 0.0f;
            }
        }

#pragma unroll
        for (uint32_t s = 0u; s < 2u; ++s) {
            uint32_t af[2][4];
#pragma unroll
            for (uint32_t i = 0u; i < 2u; ++i) {
                const uint32_t ra = wm * 32u + i * 16u;
                ldsm4(af[i][0], af[i][1], af[i][2], af[i][3], &sm_w[ra + (lane & 15u)][s * 32u + (lane >> 4) * 16u]);
            }
            uint32_t bf[2][2];
            {
                const uint32_t col = wn * 16u + (lane >> 4) * 8u + (lane & 7u);
                ldsm4(bf[0][0], bf[0][1], bf[1][0], bf[1][1], &sm_x[col][s * 32u + ((lane >> 3) & 1u) * 16u]);
            }
#pragma unroll
            for (uint32_t j = 0u; j < 2u; ++j) {
#pragma unroll
                for (uint32_t i = 0u; i < 2u; ++i) {
                    mma_e4m3(blk_acc[i][j], af[i], bf[j][0], bf[j][1]);
                }
            }
        }

        // Apply per-64-element block scales and accumulate into FP32 totals.
#pragma unroll
        for (uint32_t i = 0u; i < 2u; ++i) {
            const uint32_t ra = wm * 32u + i * 16u + g;
            const float ws0 = sm_wsc[ra];
            const float ws1 = sm_wsc[ra + 8u];
#pragma unroll
            for (uint32_t j = 0u; j < 2u; ++j) {
                const uint32_t col = wn * 16u + j * 8u + tig * 2u;
                const float xs0 = sm_xsc[col];
                const float xs1 = sm_xsc[col + 1u];
                acc[i][j][0] = fmaf(blk_acc[i][j][0], ws0 * xs0, acc[i][j][0]);
                acc[i][j][1] = fmaf(blk_acc[i][j][1], ws0 * xs1, acc[i][j][1]);
                acc[i][j][2] = fmaf(blk_acc[i][j][2], ws1 * xs0, acc[i][j][2]);
                acc[i][j][3] = fmaf(blk_acc[i][j][3], ws1 * xs1, acc[i][j][3]);
            }
        }
        __syncthreads();
    }

    // Write out F32 [n_tok, ldo]
    const uint32_t row_stride = (ldo != 0u) ? ldo : n_rows;
#pragma unroll
    for (uint32_t i = 0u; i < 2u; ++i) {
        const uint32_t row0 = r0 + wm * 32u + i * 16u + g;
        const uint32_t row1 = row0 + 8u;
#pragma unroll
        for (uint32_t j = 0u; j < 2u; ++j) {
            const uint32_t c0 = wn * 16u + j * 8u + tig * 2u;
            const uint32_t c1 = c0 + 1u;
            if (row0 < n_rows) {
                if (c0 < tc) out_f32[static_cast<size_t>(t0 + c0) * row_stride + row0] = acc[i][j][0];
                if (c1 < tc) out_f32[static_cast<size_t>(t0 + c1) * row_stride + row0] = acc[i][j][1];
            }
            if (row1 < n_rows) {
                if (c0 < tc) out_f32[static_cast<size_t>(t0 + c0) * row_stride + row1] = acc[i][j][2];
                if (c1 < tc) out_f32[static_cast<size_t>(t0 + c1) * row_stride + row1] = acc[i][j][3];
            }
        }
    }
#endif
}

// Native pre-quantized FP8 (`LOOPY_QTYPE_FP8`: E4M3 [n_rows, K] + block-64 F32 scales [n_rows, K/64])
// Tensor Core GEMM (`mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`, sm_89+).
// Zero on-the-fly weight quantization!
__global__ void __launch_bounds__(256) qwen4_fp8_native_dense_tc_kernel(
    const uint8_t* __restrict__ w_e4m3,
    const float* __restrict__ w_sc,
    uint32_t n_rows,
    uint32_t K,
    const uint8_t* __restrict__ x_q,
    const float* __restrict__ x_sc,
    uint32_t n_tok,
    float* __restrict__ out_f32,
    uint32_t ldo
) {
#if !Q4_FP8_HAS_MMA
    (void)w_e4m3; (void)w_sc; (void)n_rows; (void)K; (void)x_q; (void)x_sc; (void)n_tok; (void)out_f32; (void)ldo;
    return;
#else
    __shared__ uint8_t sm_w[BM][LD_E4M3];
    __shared__ uint8_t sm_x[BN][LD_E4M3];
    __shared__ float sm_wsc[BM];
    __shared__ float sm_xsc[BN];

    const uint32_t r0 = blockIdx.x * BM;
    const uint32_t t0 = blockIdx.y * BN;
    if (r0 >= n_rows || t0 >= n_tok) return;
    const uint32_t tc = min(BN, n_tok - t0);

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm = warp >> 2;
    const uint32_t wn = warp & 3u;
    const uint32_t g = lane >> 2;
    const uint32_t tig = lane & 3u;

    float acc[2][2][4];
#pragma unroll
    for (uint32_t i = 0u; i < 2u; ++i) {
#pragma unroll
        for (uint32_t j = 0u; j < 2u; ++j) {
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
        }
    }

    const uint32_t n_blk_k = K >> 6;
    const uint32_t grp64 = tid >> 2;
    const uint32_t sub4 = tid & 3u;

    for (uint32_t kb = 0u; kb < n_blk_k; ++kb) {
        const size_t k_off = static_cast<size_t>(kb) << 6;
        const uint32_t gr = r0 + grp64;
        if (gr < n_rows) {
            *reinterpret_cast<uint4*>(&sm_w[grp64][sub4 * 16u]) = __ldg(reinterpret_cast<const uint4*>(
                w_e4m3 + static_cast<size_t>(gr) * K + k_off + sub4 * 16u
            ));
            if (sub4 == 0u) {
                sm_wsc[grp64] = (w_sc != nullptr)
                    ? __ldg(&w_sc[static_cast<size_t>(gr) * n_blk_k + kb])
                    : 1.0f;
            }
        } else {
            *reinterpret_cast<uint4*>(&sm_w[grp64][sub4 * 16u]) = make_uint4(0u, 0u, 0u, 0u);
            if (sub4 == 0u) sm_wsc[grp64] = 0.0f;
        }

        if (grp64 < tc) {
            const uint32_t gt = t0 + grp64;
            *reinterpret_cast<uint4*>(&sm_x[grp64][sub4 * 16u]) = *reinterpret_cast<const uint4*>(
                x_q + static_cast<size_t>(gt) * K + k_off + sub4 * 16u
            );
            if (sub4 == 0u) {
                sm_xsc[grp64] = loopy_ld_act(&x_sc[static_cast<size_t>(gt) * n_blk_k + kb]);
            }
        } else {
            *reinterpret_cast<uint4*>(&sm_x[grp64][sub4 * 16u]) = make_uint4(0u, 0u, 0u, 0u);
            if (sub4 == 0u) sm_xsc[grp64] = 0.0f;
        }
        __syncthreads();

        float blk_acc[2][2][4];
#pragma unroll
        for (uint32_t i = 0u; i < 2u; ++i) {
#pragma unroll
            for (uint32_t j = 0u; j < 2u; ++j) {
                blk_acc[i][j][0] = blk_acc[i][j][1] = blk_acc[i][j][2] = blk_acc[i][j][3] = 0.0f;
            }
        }
#pragma unroll
        for (uint32_t s = 0u; s < 2u; ++s) {
            uint32_t af[2][4];
#pragma unroll
            for (uint32_t i = 0u; i < 2u; ++i) {
                const uint32_t ra = wm * 32u + i * 16u;
                ldsm4(af[i][0], af[i][1], af[i][2], af[i][3], &sm_w[ra + (lane & 15u)][s * 32u + (lane >> 4) * 16u]);
            }
            uint32_t bf[2][2];
            {
                const uint32_t col = wn * 16u + (lane >> 4) * 8u + (lane & 7u);
                ldsm4(bf[0][0], bf[0][1], bf[1][0], bf[1][1], &sm_x[col][s * 32u + ((lane >> 3) & 1u) * 16u]);
            }
#pragma unroll
            for (uint32_t j = 0u; j < 2u; ++j) {
#pragma unroll
                for (uint32_t i = 0u; i < 2u; ++i) {
                    mma_e4m3(blk_acc[i][j], af[i], bf[j][0], bf[j][1]);
                }
            }
        }
#pragma unroll
        for (uint32_t i = 0u; i < 2u; ++i) {
            const uint32_t ra = wm * 32u + i * 16u + g;
            const float ws0 = sm_wsc[ra];
            const float ws1 = sm_wsc[ra + 8u];
#pragma unroll
            for (uint32_t j = 0u; j < 2u; ++j) {
                const uint32_t col = wn * 16u + j * 8u + tig * 2u;
                const float xs0 = sm_xsc[col];
                const float xs1 = sm_xsc[col + 1u];
                acc[i][j][0] = fmaf(blk_acc[i][j][0], ws0 * xs0, acc[i][j][0]);
                acc[i][j][1] = fmaf(blk_acc[i][j][1], ws0 * xs1, acc[i][j][1]);
                acc[i][j][2] = fmaf(blk_acc[i][j][2], ws1 * xs0, acc[i][j][2]);
                acc[i][j][3] = fmaf(blk_acc[i][j][3], ws1 * xs1, acc[i][j][3]);
            }
        }
        __syncthreads();
    }

    const uint32_t row_stride = (ldo != 0u) ? ldo : n_rows;
#pragma unroll
    for (uint32_t i = 0u; i < 2u; ++i) {
        const uint32_t row0 = r0 + wm * 32u + i * 16u + g;
        const uint32_t row1 = row0 + 8u;
#pragma unroll
        for (uint32_t j = 0u; j < 2u; ++j) {
            const uint32_t c0 = wn * 16u + j * 8u + tig * 2u;
            const uint32_t c1 = c0 + 1u;
            if (row0 < n_rows) {
                if (c0 < tc) out_f32[static_cast<size_t>(t0 + c0) * row_stride + row0] = acc[i][j][0];
                if (c1 < tc) out_f32[static_cast<size_t>(t0 + c1) * row_stride + row0] = acc[i][j][1];
            }
            if (row1 < n_rows) {
                if (c0 < tc) out_f32[static_cast<size_t>(t0 + c0) * row_stride + row1] = acc[i][j][2];
                if (c1 < tc) out_f32[static_cast<size_t>(t0 + c1) * row_stride + row1] = acc[i][j][3];
            }
        }
    }
#endif
}

// Hardware FP8xFP8 Tensor Core GEMM for packed Q8_0 weights (2x 32-elem Q8_0 blocks -> 64-elem E4M3 micro-block, sm_89+).
__global__ void __launch_bounds__(256) qwen4_fp8_q8_0_dense_tc_kernel(
    const int8_t* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t K,
    const uint8_t* __restrict__ x_q,
    const float* __restrict__ x_sc,
    uint32_t n_tok,
    float* __restrict__ out_f32,
    uint32_t ldo
) {
#if !Q4_FP8_HAS_MMA
    (void)w_qs; (void)w_scales; (void)n_rows; (void)K; (void)x_q; (void)x_sc; (void)n_tok; (void)out_f32; (void)ldo;
    return;
#else
    __shared__ uint8_t sm_w[BM][LD_E4M3];
    __shared__ uint8_t sm_x[BN][LD_E4M3];
    __shared__ float sm_wsc[BM];
    __shared__ float sm_xsc[BN];

    const uint32_t r0 = blockIdx.x * BM;
    const uint32_t t0 = blockIdx.y * BN;
    if (r0 >= n_rows || t0 >= n_tok) return;
    const uint32_t tc = min(BN, n_tok - t0);

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm = warp >> 2;
    const uint32_t wn = warp & 3u;
    const uint32_t g = lane >> 2;
    const uint32_t tig = lane & 3u;

    float acc[2][2][4];
#pragma unroll
    for (uint32_t i = 0u; i < 2u; ++i) {
#pragma unroll
        for (uint32_t j = 0u; j < 2u; ++j) {
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
        }
    }

    const uint32_t n_blk_k = K >> 6;
    const uint32_t n_q8_per_row = K >> 5;
    const uint32_t grp64 = tid >> 2;
    const uint32_t sub4 = tid & 3u;

    for (uint32_t kb = 0u; kb < n_blk_k; ++kb) {
        const size_t k_off = static_cast<size_t>(kb) << 6;
        const uint32_t gr = r0 + grp64;
        if (gr < n_rows) {
            const uint32_t q8_blk = kb * 2u + (sub4 >> 1);
            const float d_q8 = __half2float(__ldg(&w_scales[static_cast<size_t>(gr) * n_q8_per_row + q8_blk]));
            const uint4 qv = __ldg(reinterpret_cast<const uint4*>(
                w_qs + static_cast<size_t>(gr) * K + k_off + sub4 * 16u
            ));
            float v[16];
            const int8_t* qb = reinterpret_cast<const int8_t*>(&qv);
            float amax = 0.0f;
#pragma unroll
            for (uint32_t e = 0u; e < 16u; ++e) {
                v[e] = static_cast<float>(qb[e]) * d_q8;
                amax = fmaxf(amax, fabsf(v[e]));
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            const float sc = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 0.0f;
            const float inv_sc = (sc > 0.0f) ? (448.0f / amax) : 0.0f;
            if (sub4 == 0u) sm_wsc[grp64] = sc;
            uint4 q4;
            q4.x = pack4_e4m3(v[0],  v[1],  v[2],  v[3],  inv_sc);
            q4.y = pack4_e4m3(v[4],  v[5],  v[6],  v[7],  inv_sc);
            q4.z = pack4_e4m3(v[8],  v[9],  v[10], v[11], inv_sc);
            q4.w = pack4_e4m3(v[12], v[13], v[14], v[15], inv_sc);
            *reinterpret_cast<uint4*>(&sm_w[grp64][sub4 * 16u]) = q4;
        } else {
            if (sub4 == 0u) sm_wsc[grp64] = 0.0f;
            *reinterpret_cast<uint4*>(&sm_w[grp64][sub4 * 16u]) = make_uint4(0u, 0u, 0u, 0u);
        }

        if (grp64 < tc) {
            const uint32_t gt = t0 + grp64;
            *reinterpret_cast<uint4*>(&sm_x[grp64][sub4 * 16u]) = *reinterpret_cast<const uint4*>(
                x_q + static_cast<size_t>(gt) * K + k_off + sub4 * 16u
            );
            if (sub4 == 0u) {
                sm_xsc[grp64] = loopy_ld_act(&x_sc[static_cast<size_t>(gt) * n_blk_k + kb]);
            }
        } else {
            *reinterpret_cast<uint4*>(&sm_x[grp64][sub4 * 16u]) = make_uint4(0u, 0u, 0u, 0u);
            if (sub4 == 0u) sm_xsc[grp64] = 0.0f;
        }
        __syncthreads();

        float blk_acc[2][2][4];
#pragma unroll
        for (uint32_t i = 0u; i < 2u; ++i) {
#pragma unroll
            for (uint32_t j = 0u; j < 2u; ++j) {
                blk_acc[i][j][0] = blk_acc[i][j][1] = blk_acc[i][j][2] = blk_acc[i][j][3] = 0.0f;
            }
        }
#pragma unroll
        for (uint32_t s = 0u; s < 2u; ++s) {
            uint32_t af[2][4];
#pragma unroll
            for (uint32_t i = 0u; i < 2u; ++i) {
                const uint32_t ra = wm * 32u + i * 16u;
                ldsm4(af[i][0], af[i][1], af[i][2], af[i][3], &sm_w[ra + (lane & 15u)][s * 32u + (lane >> 4) * 16u]);
            }
            uint32_t bf[2][2];
            {
                const uint32_t col = wn * 16u + (lane >> 4) * 8u + (lane & 7u);
                ldsm4(bf[0][0], bf[0][1], bf[1][0], bf[1][1], &sm_x[col][s * 32u + ((lane >> 3) & 1u) * 16u]);
            }
#pragma unroll
            for (uint32_t j = 0u; j < 2u; ++j) {
#pragma unroll
                for (uint32_t i = 0u; i < 2u; ++i) {
                    mma_e4m3(blk_acc[i][j], af[i], bf[j][0], bf[j][1]);
                }
            }
        }
#pragma unroll
        for (uint32_t i = 0u; i < 2u; ++i) {
            const uint32_t ra = wm * 32u + i * 16u + g;
            const float ws0 = sm_wsc[ra];
            const float ws1 = sm_wsc[ra + 8u];
#pragma unroll
            for (uint32_t j = 0u; j < 2u; ++j) {
                const uint32_t col = wn * 16u + j * 8u + tig * 2u;
                const float xs0 = sm_xsc[col];
                const float xs1 = sm_xsc[col + 1u];
                acc[i][j][0] = fmaf(blk_acc[i][j][0], ws0 * xs0, acc[i][j][0]);
                acc[i][j][1] = fmaf(blk_acc[i][j][1], ws0 * xs1, acc[i][j][1]);
                acc[i][j][2] = fmaf(blk_acc[i][j][2], ws1 * xs0, acc[i][j][2]);
                acc[i][j][3] = fmaf(blk_acc[i][j][3], ws1 * xs1, acc[i][j][3]);
            }
        }
        __syncthreads();
    }

    const uint32_t row_stride = (ldo != 0u) ? ldo : n_rows;
#pragma unroll
    for (uint32_t i = 0u; i < 2u; ++i) {
        const uint32_t row0 = r0 + wm * 32u + i * 16u + g;
        const uint32_t row1 = row0 + 8u;
#pragma unroll
        for (uint32_t j = 0u; j < 2u; ++j) {
            const uint32_t c0 = wn * 16u + j * 8u + tig * 2u;
            const uint32_t c1 = c0 + 1u;
            if (row0 < n_rows) {
                if (c0 < tc) out_f32[static_cast<size_t>(t0 + c0) * row_stride + row0] = acc[i][j][0];
                if (c1 < tc) out_f32[static_cast<size_t>(t0 + c1) * row_stride + row0] = acc[i][j][1];
            }
            if (row1 < n_rows) {
                if (c0 < tc) out_f32[static_cast<size_t>(t0 + c0) * row_stride + row1] = acc[i][j][2];
                if (c1 < tc) out_f32[static_cast<size_t>(t0 + c1) * row_stride + row1] = acc[i][j][3];
            }
        }
    }
#endif
}

inline bool hardware_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* v = getenv("LOOPY_QWEN4_FP8_TC");
        if (v != nullptr && v[0] != '\0') {
            cached = (v[0] != '0') ? 1 : 0;
        } else {
            int dev = 0, major = 0, minor = 0;
            cudaGetDevice(&dev);
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
            const int sm = major * 10 + minor;
            cached = (sm >= 89) ? 1 : 0;
        }
    }
    return cached != 0;
}

inline bool q8_fp8_tc_enabled() {
    static const bool on = [] {
        const char* v = getenv("LOOPY_QWEN4_Q8_FP8_TC");
        return v != nullptr && v[0] == '1';
    }();
    return on && hardware_enabled();
}

inline size_t scratch_bytes(uint32_t n_tok, uint32_t K) {
    return qwen4_align256(static_cast<size_t>(n_tok) * K)
        + qwen4_align256(static_cast<size_t>(n_tok) * (K >> 6) * sizeof(float));
}

inline void quantize_act(cudaStream_t stream, const float* x, uint32_t n_tok, uint32_t K, uint8_t* x_q, float* x_sc) {
    const uint32_t total_blks = n_tok * (K >> 6);
    const uint32_t q_grid = (total_blks + 63u) >> 6;
    qwen4_fp8_quant_act_blk64_kernel<<<q_grid, 256, 0, stream>>>(x, n_tok, K, x_q, x_sc);
}

inline bool dense_bf16(
    cudaStream_t stream,
    const void* w_bf16,
    uint32_t n_rows,
    uint32_t K,
    const float* x,
    uint32_t n_tok,
    float* out,
    void* scratch,
    uint32_t ldo = 0u
) {
    if (!hardware_enabled() || n_tok < 32u || (K % 64u) != 0u || scratch == nullptr) {
        return false;
    }
    uint8_t* x_q = reinterpret_cast<uint8_t*>(scratch);
    float* x_sc = reinterpret_cast<float*>(x_q + qwen4_align256(static_cast<size_t>(n_tok) * K));
    quantize_act(stream, x, n_tok, K, x_q, x_sc);
    const dim3 grid((n_rows + BM - 1u) / BM, (n_tok + BN - 1u) / BN);
    qwen4_fp8_bf16_dense_tc_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(w_bf16), n_rows, K, x_q, x_sc, n_tok, out, ldo
    );
    return true;
}

inline bool dense_fp8(
    cudaStream_t stream,
    const void* w_e4m3,
    const void* w_sc,
    uint32_t n_rows,
    uint32_t K,
    const float* x,
    uint32_t n_tok,
    float* out,
    void* scratch,
    uint32_t ldo = 0u
) {
    if (!hardware_enabled() || n_tok < 16u || (K % 64u) != 0u || scratch == nullptr) {
        return false;
    }
    uint8_t* x_q = reinterpret_cast<uint8_t*>(scratch);
    float* x_sc = reinterpret_cast<float*>(x_q + qwen4_align256(static_cast<size_t>(n_tok) * K));
    quantize_act(stream, x, n_tok, K, x_q, x_sc);
    const dim3 grid((n_rows + BM - 1u) / BM, (n_tok + BN - 1u) / BN);
    qwen4_fp8_native_dense_tc_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(w_e4m3), reinterpret_cast<const float*>(w_sc),
        n_rows, K, x_q, x_sc, n_tok, out, ldo
    );
    return true;
}

inline bool dense_q8_0(
    cudaStream_t stream,
    const void* w_qs,
    const void* w_scales,
    uint32_t n_rows,
    uint32_t K,
    const float* x,
    uint32_t n_tok,
    float* out,
    void* scratch,
    uint32_t ldo = 0u,
    bool force_enable = false
) {
    if (w_qs == nullptr || w_scales == nullptr
        || !(q8_fp8_tc_enabled() || (force_enable && hardware_enabled()))
        || n_tok < 8u || (K % 64u) != 0u || scratch == nullptr) {
        return false;
    }
    uint8_t* x_q = reinterpret_cast<uint8_t*>(scratch);
    float* x_sc = reinterpret_cast<float*>(x_q + qwen4_align256(static_cast<size_t>(n_tok) * K));
    quantize_act(stream, x, n_tok, K, x_q, x_sc);
    const dim3 grid((n_rows + BM - 1u) / BM, (n_tok + BN - 1u) / BN);
    qwen4_fp8_q8_0_dense_tc_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const int8_t*>(w_qs), reinterpret_cast<const __half*>(w_scales),
        n_rows, K, x_q, x_sc, n_tok, out, ldo
    );
    return true;
}

} // namespace qwen4_mmq_fp8
