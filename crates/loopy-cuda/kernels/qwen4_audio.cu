// Qwen4-35B-A3B Native Audio Encoder & Zero-LoRA Projector (Qwen3-Omni AuT 648M + Qwen4-Omni Bridge 17.3M).
// Runs 100% natively on CUDA Tensor Cores (FP8 E4M3 m16n8k32 on sm_89/90/120a -> ~0.68 GiB VRAM,
// BF16 m16n8k16 on sm_80/86 -> ~1.33 GiB VRAM) with ZERO Python runtime dependency.
//
// Exact architecture matching transformers Qwen3OmniMoeAudioEncoder + AuTToQwen4Projector:
//   1. Chunk [128, T_mel] into 100-frame windows (2 * n_window), right-padded to max_chunk_len.
//   2. 3-layer Conv2d (1->480->480->480, 3x3 stride 2 pad 1, exact GELU):
//      conv2d1 direct + conv2d2/conv2d3 via im2col + BF16 Tensor-Core GEMM (padded N=512).
//   3. Permute (b, c, f, t) -> (b, t, c*f=7680) -> conv_out (7680->1280) + per-chunk SinusoidsPositionEmbedding.
//   4. Strip padded frames -> 32-layer Pre-LN Transformer (d=1280, H=20, Dh=64, FFN=5120, exact GELU,
//      windowed bidirectional FA2 with window = max_chunk_out * (n_window_infer / 100)).
//   5. ln_post -> proj1(1280->1280, GELU) -> proj2(1280->2048).
//   6. AuTToQwen4Projector: RMSNorm -> fc1(2048->4096, GELU) -> fc2(4096->2048) + res_alpha * xn
//      -> RMSNorm * exp(clamp(log_scale, -5, 2)) -> [T_12_5Hz, 2048] F32.

#include "qwen4_audio_api.h"

#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <new>
#include <vector>

#define Q4A_TRY(expr)                        \
    do {                                     \
        const cudaError_t _e = (expr);       \
        if (_e != cudaSuccess) {             \
            return _e;                       \
        }                                    \
    } while (0)

namespace {

__device__ __forceinline__ uint16_t q4a_f32_to_bf16(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ float q4a_bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint8_t q4a_f32_to_e4m3(float x) {
#if __CUDA_ARCH__ >= 890
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
#else
    return 0u;
#endif
}

__device__ __forceinline__ float q4a_gelu_exact(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
}

__device__ __forceinline__ float q4a_warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return v;
}

__device__ __forceinline__ float q4a_warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
    return v;
}

__device__ __forceinline__ float q4a_block_sum256(float v, float* red) {
    v = q4a_warp_sum(v);
    if ((threadIdx.x & 31u) == 0u) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = 0.0f;
    for (uint32_t w = 0u; w < 8u; ++w) s += red[w];
    __syncthreads();
    return s;
}

__device__ __forceinline__ float q4a_block_max256(float v, float* red) {
    v = q4a_warp_max(v);
    if ((threadIdx.x & 31u) == 0u) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float m = red[0];
    for (uint32_t w = 1u; w < 8u; ++w) m = fmaxf(m, red[w]);
    __syncthreads();
    return m;
}

__device__ __forceinline__ void q4a_mma_bf16(
    float c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void q4a_mma_fp8_e4m3(
    float c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
#if __CUDA_ARCH__ >= 890
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

struct Q4AudArena {
    std::vector<void*> ptrs;
    uint64_t bytes = 0;

    template <typename T>
    cudaError_t alloc(T** out, uint64_t count) {
        if (count == 0) { *out = nullptr; return cudaSuccess; }
        void* p = nullptr;
        const uint64_t nb = count * sizeof(T);
        const cudaError_t e = cudaMalloc(&p, static_cast<size_t>(nb));
        if (e != cudaSuccess) return e;
        ptrs.push_back(p);
        bytes += nb;
        *out = static_cast<T*>(p);
        return cudaSuccess;
    }

    template <typename T>
    cudaError_t upload(T** out, const T* host, uint64_t count) {
        Q4A_TRY(alloc(out, count));
        if (count == 0) return cudaSuccess;
        return cudaMemcpy(*out, host, static_cast<size_t>(count * sizeof(T)), cudaMemcpyHostToDevice);
    }

    void release() {
        for (void* p : ptrs) cudaFree(p);
        ptrs.clear();
        bytes = 0;
    }
};

// ---------------------------------------------------------------------------
// 1. BF16 & FP8 E4M3 Tensor-Core GEMM (N % 64 == 0, K % 32 == 0 / K % 64 == 0)
//    epilogue: 0 = linear, 1 = exact GELU, 2 = residual add (+ res[m, n])
// ---------------------------------------------------------------------------
struct Q4aGemmBf16Args {
    const uint16_t* A;
    const uint16_t* B;
    const float* bias;
    const float* res;
    float* out_f32;
    uint16_t* out_bf16;
    uint32_t M, N, K, epilogue;
    uint32_t out_n_valid; // if > 0 && < N, only write columns < out_n_valid (used for conv 480 padded to 512)
};

__global__ void __launch_bounds__(256) q4a_gemm_bf16_kernel(Q4aGemmBf16Args a) {
    __shared__ __align__(16) uint16_t As[64][40];
    __shared__ __align__(16) uint16_t Bs[64][40];
    const uint32_t n0 = blockIdx.x * 64u;
    const uint32_t m0 = blockIdx.y * 64u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t grp = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint32_t wm = (warp >> 2) * 32u;
    const uint32_t wn = (warp & 3u) * 16u;
    const uint32_t ld_r = threadIdx.x >> 2;
    const uint32_t ld_c = (threadIdx.x & 3u) * 8u;

    float acc[2][2][4];
    #pragma unroll
    for (int im = 0; im < 2; ++im)
        #pragma unroll
        for (int in = 0; in < 2; ++in)
            acc[im][in][0] = acc[im][in][1] = acc[im][in][2] = acc[im][in][3] = 0.0f;

    for (uint32_t k0 = 0u; k0 < a.K; k0 += 32u) {
        if (m0 + ld_r < a.M) {
            *reinterpret_cast<uint4*>(&As[ld_r][ld_c]) = *reinterpret_cast<const uint4*>(
                a.A + static_cast<uint64_t>(m0 + ld_r) * a.K + k0 + ld_c);
        } else {
            *reinterpret_cast<uint4*>(&As[ld_r][ld_c]) = make_uint4(0u, 0u, 0u, 0u);
        }
        *reinterpret_cast<uint4*>(&Bs[ld_r][ld_c]) = *reinterpret_cast<const uint4*>(
            a.B + static_cast<uint64_t>(n0 + ld_r) * a.K + k0 + ld_c);
        __syncthreads();

        #pragma unroll
        for (uint32_t ks = 0u; ks < 32u; ks += 16u) {
            uint32_t af[2][4], bf[2][2];
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                const uint32_t r = wm + im * 16u;
                af[im][0] = *reinterpret_cast<const uint32_t*>(&As[r + grp][ks + 2u * tig]);
                af[im][1] = *reinterpret_cast<const uint32_t*>(&As[r + grp + 8u][ks + 2u * tig]);
                af[im][2] = *reinterpret_cast<const uint32_t*>(&As[r + grp][ks + 2u * tig + 8u]);
                af[im][3] = *reinterpret_cast<const uint32_t*>(&As[r + grp + 8u][ks + 2u * tig + 8u]);
            }
            #pragma unroll
            for (int in = 0; in < 2; ++in) {
                const uint32_t c = wn + in * 8u;
                bf[in][0] = *reinterpret_cast<const uint32_t*>(&Bs[c + grp][ks + 2u * tig]);
                bf[in][1] = *reinterpret_cast<const uint32_t*>(&Bs[c + grp][ks + 2u * tig + 8u]);
            }
            #pragma unroll
            for (int im = 0; im < 2; ++im)
                #pragma unroll
                for (int in = 0; in < 2; ++in)
                    q4a_mma_bf16(acc[im][in], af[im][0], af[im][1], af[im][2], af[im][3], bf[in][0], bf[in][1]);
        }
        __syncthreads();
    }

    const uint32_t n_lim = (a.out_n_valid > 0u) ? a.out_n_valid : a.N;
    auto emit = [&](uint32_t rm, uint32_t cn, float v) {
        if (rm >= a.M || cn >= n_lim) return;
        if (a.bias != nullptr) v += a.bias[cn];
        if (a.epilogue == 1u) v = q4a_gelu_exact(v);
        else if (a.epilogue == 2u && a.res != nullptr) v += a.res[static_cast<uint64_t>(rm) * n_lim + cn];
        const uint64_t idx = static_cast<uint64_t>(rm) * n_lim + cn;
        if (a.out_f32 != nullptr) a.out_f32[idx] = v;
        if (a.out_bf16 != nullptr) a.out_bf16[idx] = q4a_f32_to_bf16(v);
    };

    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        const uint32_t r0 = m0 + wm + im * 16u + grp;
        const uint32_t r1 = r0 + 8u;
        #pragma unroll
        for (int in = 0; in < 2; ++in) {
            const uint32_t c0 = n0 + wn + in * 8u + 2u * tig;
            const uint32_t c1 = c0 + 1u;
            emit(r0, c0, acc[im][in][0]);
            emit(r0, c1, acc[im][in][1]);
            emit(r1, c0, acc[im][in][2]);
            emit(r1, c1, acc[im][in][3]);
        }
    }
}

struct Q4aGemmFp8Args {
    const uint8_t* A;
    const float* a_scale;
    const uint8_t* B;
    const float* b_scale;
    const float* bias;
    const float* res;
    float* out_f32;
    uint16_t* out_bf16;
    uint32_t M, N, K, epilogue;
};

__global__ void __launch_bounds__(256) q4a_gemm_fp8_kernel(Q4aGemmFp8Args a) {
#if __CUDA_ARCH__ >= 890
    __shared__ __align__(16) uint8_t As[64][80];
    __shared__ __align__(16) uint8_t Bs[64][80];
    const uint32_t n0 = blockIdx.x * 64u;
    const uint32_t m0 = blockIdx.y * 64u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t grp = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint32_t wm = (warp >> 2) * 32u;
    const uint32_t wn = (warp & 3u) * 16u;
    const uint32_t ld_r = threadIdx.x >> 2;
    const uint32_t ld_c = (threadIdx.x & 3u) * 16u;

    float acc[2][2][4];
    #pragma unroll
    for (int im = 0; im < 2; ++im)
        #pragma unroll
        for (int in = 0; in < 2; ++in)
            acc[im][in][0] = acc[im][in][1] = acc[im][in][2] = acc[im][in][3] = 0.0f;

    for (uint32_t k0 = 0u; k0 < a.K; k0 += 64u) {
        if (m0 + ld_r < a.M) {
            *reinterpret_cast<uint4*>(&As[ld_r][ld_c]) = *reinterpret_cast<const uint4*>(
                a.A + static_cast<uint64_t>(m0 + ld_r) * a.K + k0 + ld_c);
        } else {
            *reinterpret_cast<uint4*>(&As[ld_r][ld_c]) = make_uint4(0u, 0u, 0u, 0u);
        }
        *reinterpret_cast<uint4*>(&Bs[ld_r][ld_c]) = *reinterpret_cast<const uint4*>(
            a.B + static_cast<uint64_t>(n0 + ld_r) * a.K + k0 + ld_c);
        __syncthreads();

        #pragma unroll
        for (uint32_t ks = 0u; ks < 64u; ks += 32u) {
            uint32_t af[2][4], bf[2][2];
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                const uint32_t r = wm + im * 16u;
                af[im][0] = *reinterpret_cast<const uint32_t*>(&As[r + grp][ks + 4u * tig]);
                af[im][1] = *reinterpret_cast<const uint32_t*>(&As[r + grp + 8u][ks + 4u * tig]);
                af[im][2] = *reinterpret_cast<const uint32_t*>(&As[r + grp][ks + 4u * tig + 16u]);
                af[im][3] = *reinterpret_cast<const uint32_t*>(&As[r + grp + 8u][ks + 4u * tig + 16u]);
            }
            #pragma unroll
            for (int in = 0; in < 2; ++in) {
                const uint32_t c = wn + in * 8u;
                bf[in][0] = *reinterpret_cast<const uint32_t*>(&Bs[c + grp][ks + 4u * tig]);
                bf[in][1] = *reinterpret_cast<const uint32_t*>(&Bs[c + grp][ks + 4u * tig + 16u]);
            }
            #pragma unroll
            for (int im = 0; im < 2; ++im)
                #pragma unroll
                for (int in = 0; in < 2; ++in)
                    q4a_mma_fp8_e4m3(acc[im][in], af[im][0], af[im][1], af[im][2], af[im][3], bf[in][0], bf[in][1]);
        }
        __syncthreads();
    }

    auto emit = [&](uint32_t rm, uint32_t cn, float raw_v) {
        if (rm >= a.M) return;
        float v = raw_v * a.a_scale[rm] * a.b_scale[cn];
        if (a.bias != nullptr) v += a.bias[cn];
        if (a.epilogue == 1u) v = q4a_gelu_exact(v);
        else if (a.epilogue == 2u && a.res != nullptr) v += a.res[static_cast<uint64_t>(rm) * a.N + cn];
        const uint64_t idx = static_cast<uint64_t>(rm) * a.N + cn;
        if (a.out_f32 != nullptr) a.out_f32[idx] = v;
        if (a.out_bf16 != nullptr) a.out_bf16[idx] = q4a_f32_to_bf16(v);
    };

    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        const uint32_t r0 = m0 + wm + im * 16u + grp;
        const uint32_t r1 = r0 + 8u;
        #pragma unroll
        for (int in = 0; in < 2; ++in) {
            const uint32_t c0 = n0 + wn + in * 8u + 2u * tig;
            const uint32_t c1 = c0 + 1u;
            emit(r0, c0, acc[im][in][0]);
            emit(r0, c1, acc[im][in][1]);
            emit(r1, c0, acc[im][in][2]);
            emit(r1, c1, acc[im][in][3]);
        }
    }
#endif
}

static void launch_q4a_gemm_bf16(
    cudaStream_t s, const uint16_t* A, const uint16_t* B, const float* bias, const float* res,
    float* out_f32, uint16_t* out_bf16, uint32_t M, uint32_t N, uint32_t K, uint32_t epilogue, uint32_t out_n_valid = 0u
) {
    Q4aGemmBf16Args a{A, B, bias, res, out_f32, out_bf16, M, N, K, epilogue, out_n_valid};
    q4a_gemm_bf16_kernel<<<dim3(N / 64u, (M + 63u) / 64u), 256, 0, s>>>(a);
}

static void launch_q4a_gemm_fp8(
    cudaStream_t s, const uint8_t* A, const float* asc, const uint8_t* B, const float* bsc,
    const float* bias, const float* res, float* out_f32, uint16_t* out_bf16,
    uint32_t M, uint32_t N, uint32_t K, uint32_t epilogue
) {
    Q4aGemmFp8Args a{A, asc, B, bsc, bias, res, out_f32, out_bf16, M, N, K, epilogue};
    q4a_gemm_fp8_kernel<<<dim3(N / 64u, (M + 63u) / 64u), 256, 0, s>>>(a);
}

// ---------------------------------------------------------------------------
// 2. Helper Kernels: Quant, LayerNorm, RMSNorm, Conv2D1, im2col, Permute+Pos, FA2 (Dh=64)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) q4a_quant_bf16_to_fp8_rows_kernel(
    const uint16_t* __restrict__ src_bf16, uint8_t* __restrict__ dst_fp8, float* __restrict__ dst_scale,
    uint32_t n_rows, uint32_t k
) {
    __shared__ float red[8];
    const uint32_t row = blockIdx.x;
    if (row >= n_rows) return;
    const uint16_t* src = src_bf16 + static_cast<uint64_t>(row) * k;
    uint8_t* dst = dst_fp8 + static_cast<uint64_t>(row) * k;
    float amax = 0.0f;
    for (uint32_t i = threadIdx.x; i < k; i += blockDim.x) amax = fmaxf(amax, fabsf(q4a_bf16_to_f32(src[i])));
    amax = q4a_block_max256(amax, red);
    const float sc = (amax > 0.0f) ? (amax / 448.0f) : 0.0f;
    const float inv = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
    if (threadIdx.x == 0u) dst_scale[row] = sc;
    for (uint32_t i = threadIdx.x; i < k; i += blockDim.x) dst[i] = q4a_f32_to_e4m3(q4a_bf16_to_f32(src[i]) * inv);
}

__global__ void __launch_bounds__(256) q4a_layernorm_bf16_kernel(
    const float* __restrict__ inp, const float* __restrict__ w, const float* __restrict__ b,
    uint16_t* __restrict__ out_bf16, uint32_t n_rows, uint32_t d, float eps
) {
    __shared__ float red[8];
    const uint32_t row = blockIdx.x;
    if (row >= n_rows) return;
    const float* src = inp + static_cast<uint64_t>(row) * d;
    uint16_t* dst = out_bf16 + static_cast<uint64_t>(row) * d;
    float s = 0.0f;
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) s += src[i];
    const float mean = q4a_block_sum256(s, red) / static_cast<float>(d);
    float sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) { const float v = src[i] - mean; sq = fmaf(v, v, sq); }
    const float inv = rsqrtf(q4a_block_sum256(sq, red) / static_cast<float>(d) + eps);
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) dst[i] = q4a_f32_to_bf16((src[i] - mean) * inv * w[i] + b[i]);
}

__global__ void __launch_bounds__(256) q4a_layernorm_fp8_kernel(
    const float* __restrict__ inp, const float* __restrict__ w, const float* __restrict__ b,
    uint8_t* __restrict__ out_fp8, float* __restrict__ out_sc, uint32_t n_rows, uint32_t d, float eps
) {
    __shared__ float red[8];
    const uint32_t row = blockIdx.x;
    if (row >= n_rows) return;
    const float* src = inp + static_cast<uint64_t>(row) * d;
    uint8_t* dst = out_fp8 + static_cast<uint64_t>(row) * d;
    float s = 0.0f;
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) s += src[i];
    const float mean = q4a_block_sum256(s, red) / static_cast<float>(d);
    float sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) { const float v = src[i] - mean; sq = fmaf(v, v, sq); }
    const float inv = rsqrtf(q4a_block_sum256(sq, red) / static_cast<float>(d) + eps);
    float amax = 0.0f;
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) amax = fmaxf(amax, fabsf((src[i] - mean) * inv * w[i] + b[i]));
    amax = q4a_block_max256(amax, red);
    const float sc = (amax > 0.0f) ? (amax / 448.0f) : 0.0f;
    const float inv_s = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
    if (threadIdx.x == 0u) out_sc[row] = sc;
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) dst[i] = q4a_f32_to_e4m3(((src[i] - mean) * inv * w[i] + b[i]) * inv_s);
}

__global__ void __launch_bounds__(256) q4a_rmsnorm_f32_bf16_kernel(
    const float* __restrict__ inp, const float* __restrict__ w,
    float* __restrict__ out_f32, uint16_t* __restrict__ out_bf16,
    uint32_t n_rows, uint32_t d, float eps, float scale
) {
    __shared__ float red[8];
    const uint32_t row = blockIdx.x;
    if (row >= n_rows) return;
    const float* src = inp + static_cast<uint64_t>(row) * d;
    float sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) { const float v = src[i]; sq = fmaf(v, v, sq); }
    const float inv = rsqrtf(q4a_block_sum256(sq, red) / static_cast<float>(d) + eps) * scale;
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
        const float y = src[i] * inv * w[i];
        if (out_f32 != nullptr) out_f32[static_cast<uint64_t>(row) * d + i] = y;
        if (out_bf16 != nullptr) out_bf16[static_cast<uint64_t>(row) * d + i] = q4a_f32_to_bf16(y);
    }
}

__global__ void __launch_bounds__(256) q4a_proj_res_add_rmsnorm_kernel(
    const float* __restrict__ delta, const float* __restrict__ xn, const float* __restrict__ out_norm_w,
    float* __restrict__ out_f32, uint32_t n_rows, uint32_t d, float res_alpha, float rms_scale, float eps
) {
    __shared__ float red[8];
    const uint32_t row = blockIdx.x;
    if (row >= n_rows) return;
    const size_t base = static_cast<size_t>(row) * d;
    float sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
        const float h = fmaf(res_alpha, xn[base + i], delta[base + i]);
        sq = fmaf(h, h, sq);
    }
    const float inv = rsqrtf(q4a_block_sum256(sq, red) / static_cast<float>(d) + eps) * rms_scale;
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
        const float h = fmaf(res_alpha, xn[base + i], delta[base + i]);
        out_f32[base + i] = h * inv * out_norm_w[i];
    }
}

// Conv2D1: input [n_chunks, H_in=128, W_in] -> output [n_chunks, H_out=64, W_out, C_out=480] (NHWC F32, GELU)
__global__ void __launch_bounds__(256) q4a_conv2d1_nhwc_kernel(
    const float* __restrict__ x_in,   // [n_chunks, H_in, W_in]
    const float* __restrict__ w,      // [C_out, 1, 3, 3]
    const float* __restrict__ bias,   // [C_out]
    float* __restrict__ out_nhwc,     // [n_chunks, H_out, W_out, C_out]
    uint32_t n_chunks, uint32_t H_in, uint32_t W_in, uint32_t H_out, uint32_t W_out, uint32_t C_out
) {
    const uint32_t hw = blockIdx.x;
    const uint32_t b = blockIdx.y;
    if (b >= n_chunks || hw >= H_out * W_out) return;
    const int oh = static_cast<int>(hw / W_out);
    const int ow = static_cast<int>(hw % W_out);
    const float* xb = x_in + static_cast<size_t>(b) * H_in * W_in;
    float patch[9];
    #pragma unroll
    for (int kh = 0; kh < 3; ++kh) {
        const int ih = oh * 2 + kh - 1;
        #pragma unroll
        for (int kw = 0; kw < 3; ++kw) {
            const int iw = ow * 2 + kw - 1;
            patch[kh * 3 + kw] = (ih >= 0 && ih < static_cast<int>(H_in) && iw >= 0 && iw < static_cast<int>(W_in))
                ? xb[static_cast<size_t>(ih) * W_in + iw] : 0.0f;
        }
    }
    float* dst = out_nhwc + (static_cast<size_t>(b) * H_out * W_out + hw) * C_out;
    for (uint32_t oc = threadIdx.x; oc < C_out; oc += blockDim.x) {
        const float* wo = w + static_cast<size_t>(oc) * 9u;
        float s = bias[oc];
        #pragma unroll
        for (int k = 0; k < 9; ++k) s = fmaf(patch[k], wo[k], s);
        dst[oc] = q4a_gelu_exact(s);
    }
}

// im2col for 3x3 stride 2 pad 1 on NHWC F32 -> [M = n_chunks*H_out*W_out, K = 9*C_in] BF16
// Weight layout matched: B[oc, (kh*3+kw)*C_in + ic] -> wait: PyTorch Conv2d weight is [oc, ic, kh, kw]!
// So we lay out im2col column as (ic * 9 + kh * 3 + kw) to match PyTorch weight [oc, ic * 9] directly with ZERO weight transpose!
__global__ void __launch_bounds__(256) q4a_im2col_nhwc_to_bf16_kernel(
    const float* __restrict__ x_nhwc,  // [n_chunks, H_in, W_in, C_in]
    uint16_t* __restrict__ col_bf16,   // [n_chunks * H_out * W_out, C_in * 9]
    uint32_t n_chunks, uint32_t H_in, uint32_t W_in, uint32_t H_out, uint32_t W_out, uint32_t C_in
) {
    const uint32_t hw = blockIdx.x;
    const uint32_t b = blockIdx.y;
    if (b >= n_chunks || hw >= H_out * W_out) return;
    const int oh = static_cast<int>(hw / W_out);
    const int ow = static_cast<int>(hw % W_out);
    const size_t m_idx = static_cast<size_t>(b) * H_out * W_out + hw;
    uint16_t* dst = col_bf16 + m_idx * (static_cast<size_t>(C_in) * 9u);
    const float* xb = x_nhwc + static_cast<size_t>(b) * H_in * W_in * C_in;
    for (uint32_t ic = threadIdx.x; ic < C_in; ic += blockDim.x) {
        #pragma unroll
        for (int kh = 0; kh < 3; ++kh) {
            const int ih = oh * 2 + kh - 1;
            #pragma unroll
            for (int kw = 0; kw < 3; ++kw) {
                const int iw = ow * 2 + kw - 1;
                float v = 0.0f;
                if (ih >= 0 && ih < static_cast<int>(H_in) && iw >= 0 && iw < static_cast<int>(W_in)) {
                    v = xb[(static_cast<size_t>(ih) * W_in + iw) * C_in + ic];
                }
                dst[ic * 9u + kh * 3u + kw] = q4a_f32_to_bf16(v);
            }
        }
    }
}

// Permute Conv3 NHWC [n_chunks, F=16, T_c, C=480] -> valid tokens [T_total, C*F=7680] BF16
// matching PyTorch: (b, c, f, t).permute(0, 3, 1, 2).reshape(b, t, c*f) -> col = c * F + f!
__global__ void __launch_bounds__(256) q4a_conv3_pack_valid_bf16_kernel(
    const float* __restrict__ conv3_nhwc,  // [n_chunks, F, W3, C]
    const uint32_t* __restrict__ valid_chunk_idx, // [T_total]
    const uint32_t* __restrict__ valid_local_t,   // [T_total]
    uint16_t* __restrict__ out_bf16,       // [T_total, C * F]
    uint32_t T_total, uint32_t F, uint32_t W3, uint32_t C
) {
    const uint32_t tok = blockIdx.x;
    if (tok >= T_total) return;
    const uint32_t b = valid_chunk_idx[tok];
    const uint32_t t = valid_local_t[tok];
    const uint32_t CF = C * F;
    const float* xb = conv3_nhwc + static_cast<size_t>(b) * F * W3 * C;
    uint16_t* dst = out_bf16 + static_cast<size_t>(tok) * CF;
    for (uint32_t idx = threadIdx.x; idx < CF; idx += blockDim.x) {
        const uint32_t c = idx / F;
        const uint32_t f = idx - c * F;
        dst[idx] = q4a_f32_to_bf16(xb[(static_cast<size_t>(f) * W3 + t) * C + c]);
    }
}

// Add per-chunk SinusoidsPositionEmbedding[local_t, :] to h[tok, :]
__global__ void __launch_bounds__(256) q4a_add_sinusoid_pos_kernel(
    float* __restrict__ h,                 // [T_total, d_model]
    const uint32_t* __restrict__ valid_local_t, // [T_total]
    uint32_t T_total, uint32_t d_model
) {
    const uint32_t tok = blockIdx.x;
    if (tok >= T_total) return;
    const float pos = static_cast<float>(valid_local_t[tok]);
    const uint32_t half = d_model >> 1;
    const float log_inc = logf(10000.0f) / static_cast<float>(half - 1u);
    float* row = h + static_cast<size_t>(tok) * d_model;
    for (uint32_t i = threadIdx.x; i < half; i += blockDim.x) {
        const float ang = pos * expf(-log_inc * static_cast<float>(i));
        float sv, cv;
        sincosf(ang, &sv, &cv);
        row[i] += sv;
        row[half + i] += cv;
    }
}

// Split merged QKV [T, 3*d_model] F32 -> Q, K, V [n_heads, T, 64] BF16 (NO RoPE!)
__global__ void __launch_bounds__(64) q4a_split_qkv64_kernel(
    const float* __restrict__ qkv, uint16_t* __restrict__ Q, uint16_t* __restrict__ K, uint16_t* __restrict__ V,
    uint32_t T, uint32_t n_heads
) {
    const uint32_t tok = blockIdx.x;
    const uint32_t h = blockIdx.y;
    const uint32_t i = threadIdx.x;
    if (tok >= T || h >= n_heads || i >= 64u) return;
    const uint32_t d = n_heads * 64u;
    const float* row = qkv + static_cast<size_t>(tok) * (3u * d);
    const size_t dst = (static_cast<size_t>(h) * T + tok) * 64u + i;
    Q[dst] = q4a_f32_to_bf16(row[h * 64u + i]);
    K[dst] = q4a_f32_to_bf16(row[d + h * 64u + i]);
    V[dst] = q4a_f32_to_bf16(row[2u * d + h * 64u + i]);
}

// Bidirectional Windowed FlashAttention (head_dim = 64 exact, 1 warp per query row, 4 warps = 128 threads/CTA)
struct Q4aWinTile { uint32_t w0, w1, q0; };

__global__ void __launch_bounds__(128) q4a_attn64_window_bf16_kernel(
    const uint16_t* __restrict__ Q, const uint16_t* __restrict__ K, const uint16_t* __restrict__ V,
    const Q4aWinTile* __restrict__ tiles, uint16_t* __restrict__ out_bf16,
    uint32_t T, uint32_t n_heads, float scale
) {
    const Q4aWinTile tile = tiles[blockIdx.x];
    const uint32_t h = blockIdx.y;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t q_tok = tile.q0 + warp;
    if (q_tok >= tile.w1 || h >= n_heads) return;

    const uint16_t* q_row = Q + (static_cast<size_t>(h) * T + q_tok) * 64u;
    const float q0 = q4a_bf16_to_f32(q_row[lane]);
    const float q1 = q4a_bf16_to_f32(q_row[lane + 32u]);

    float m_run = -1e30f;
    float l_run = 0.0f;
    float o0 = 0.0f, o1 = 0.0f;

    const uint16_t* kh = K + static_cast<size_t>(h) * T * 64u;
    const uint16_t* vh = V + static_cast<size_t>(h) * T * 64u;
    for (uint32_t kt = tile.w0; kt < tile.w1; ++kt) {
        const uint16_t* kr = kh + static_cast<size_t>(kt) * 64u;
        const uint16_t* vr = vh + static_cast<size_t>(kt) * 64u;
        float dot = q0 * q4a_bf16_to_f32(kr[lane]) + q1 * q4a_bf16_to_f32(kr[lane + 32u]);
        dot = q4a_warp_sum(dot) * scale;
        const float m_new = fmaxf(m_run, dot);
        const float alpha = expf(m_run - m_new);
        const float p = expf(dot - m_new);
        l_run = l_run * alpha + p;
        o0 = o0 * alpha + p * q4a_bf16_to_f32(vr[lane]);
        o1 = o1 * alpha + p * q4a_bf16_to_f32(vr[lane + 32u]);
        m_run = m_new;
    }
    const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    uint16_t* dst = out_bf16 + static_cast<size_t>(q_tok) * (n_heads * 64u) + h * 64u;
    dst[lane] = q4a_f32_to_bf16(o0 * inv_l);
    dst[lane + 32u] = q4a_f32_to_bf16(o1 * inv_l);
}

// ---------------------------------------------------------------------------
// 3. Context Struct & C ABI
// ---------------------------------------------------------------------------
struct Q4AudLayer {
    float* ln1_w = nullptr;
    float* ln1_b = nullptr;
    uint16_t* qkv_w = nullptr;
    uint8_t* qkv_w_fp8 = nullptr;
    float* qkv_w_sc = nullptr;
    float* qkv_b = nullptr;
    uint16_t* out_w = nullptr;
    uint8_t* out_w_fp8 = nullptr;
    float* out_w_sc = nullptr;
    float* out_b = nullptr;
    float* ln2_w = nullptr;
    float* ln2_b = nullptr;
    uint16_t* fc1_w = nullptr;
    uint8_t* fc1_w_fp8 = nullptr;
    float* fc1_w_sc = nullptr;
    float* fc1_b = nullptr;
    uint16_t* fc2_w = nullptr;
    uint8_t* fc2_w_fp8 = nullptr;
    float* fc2_w_sc = nullptr;
    float* fc2_b = nullptr;
};

} // namespace

struct Q4AudContext {
    Q4AudDesc d{};
    cudaStream_t stream = nullptr;
    bool use_fp8 = false;
    Q4AudArena w_arena;
    Q4AudArena ws_arena;

    // Frontend convs (conv2/3 weights padded to N=512 BF16 for TC GEMM!)
    float* conv1_w = nullptr;
    float* conv1_b = nullptr;
    uint16_t* conv2_w_pad = nullptr; // [512, 4320] bf16
    float* conv2_b = nullptr;
    uint16_t* conv3_w_pad = nullptr; // [512, 4320] bf16
    float* conv3_b = nullptr;
    uint16_t* conv_out_w = nullptr;  // [1280, 7680] bf16

    std::vector<Q4AudLayer> layers;

    // AuT head
    float* ln_post_w = nullptr;
    float* ln_post_b = nullptr;
    uint16_t* proj1_w = nullptr;
    float* proj1_b = nullptr;
    uint16_t* proj2_w = nullptr;
    float* proj2_b = nullptr;

    // Zero-LoRA AuTToQwen4Projector
    float* p_in_norm = nullptr;
    uint16_t* p_fc1_w = nullptr;
    float* p_fc1_b = nullptr;
    uint16_t* p_fc2_w = nullptr;
    float* p_fc2_b = nullptr;
    float* p_out_norm = nullptr;

    // Reusable dynamic workspaces
    float* d_mel_chunks = nullptr;
    size_t mel_cap = 0;
    float* d_c1 = nullptr;
    float* d_c2 = nullptr;
    float* d_c3 = nullptr;
    uint16_t* d_im2col = nullptr;
    size_t conv_chunk_cap = 0;

    uint32_t* d_valid_b = nullptr;
    uint32_t* d_valid_t = nullptr;
    Q4aWinTile* d_tiles = nullptr;
    uint16_t* d_conv3_pack = nullptr;
    float* d_h = nullptr;
    uint16_t* d_norm_bf16 = nullptr;
    uint8_t* d_act_fp8 = nullptr;
    float* d_act_sc = nullptr;
    float* d_qkv = nullptr;
    uint16_t* d_Q = nullptr;
    uint16_t* d_K = nullptr;
    uint16_t* d_V = nullptr;
    uint16_t* d_attn_bf16 = nullptr;
    uint16_t* d_ff_bf16 = nullptr;
    float* d_aut_out = nullptr;
    float* d_p_xn = nullptr;
    uint16_t* d_p_xn_bf16 = nullptr;
    uint16_t* d_p_mid_bf16 = nullptr;
    float* d_p_delta = nullptr;
    float* d_final = nullptr;
    uint32_t max_tok_cap = 0;

    cudaError_t ensure_conv_ws(uint32_t n_chunks, uint32_t chunk_len) {
        const size_t need_mel = static_cast<size_t>(n_chunks) * 128u * chunk_len;
        if (need_mel > mel_cap) {
            if (d_mel_chunks) cudaFree(d_mel_chunks);
            Q4A_TRY(cudaMalloc(&d_mel_chunks, need_mel * sizeof(float)));
            mel_cap = need_mel;
        }
        if (n_chunks > conv_chunk_cap) {
            if (d_c1) cudaFree(d_c1);
            if (d_c2) cudaFree(d_c2);
            if (d_c3) cudaFree(d_c3);
            if (d_im2col) cudaFree(d_im2col);
            const size_t nc = n_chunks;
            const size_t H = d.ds_hidden; // 480
            // Max per chunk (chunk_len <= 100): c1=[64*50*480], c2=[32*25*480], c3=[16*13*480], im2col=[32*25*4320]
            Q4A_TRY(cudaMalloc(&d_c1, nc * 64u * 50u * H * sizeof(float)));
            Q4A_TRY(cudaMalloc(&d_c2, nc * 32u * 25u * H * sizeof(float)));
            Q4A_TRY(cudaMalloc(&d_c3, nc * 16u * 13u * H * sizeof(float)));
            Q4A_TRY(cudaMalloc(&d_im2col, nc * 32u * 25u * (H * 9u) * sizeof(uint16_t)));
            conv_chunk_cap = nc;
        }
        return cudaSuccess;
    }

    ~Q4AudContext() {
        if (stream) cudaStreamDestroy(stream);
        if (d_mel_chunks) cudaFree(d_mel_chunks);
        if (d_c1) cudaFree(d_c1);
        if (d_c2) cudaFree(d_c2);
        if (d_c3) cudaFree(d_c3);
        if (d_im2col) cudaFree(d_im2col);
        ws_arena.release();
        w_arena.release();
    }
};

static inline uint32_t aut_conv3_len(uint32_t x) {
    if (x == 0u) return 0u;
    x = (x - 1u) / 2u + 1u;
    x = (x - 1u) / 2u + 1u;
    x = (x - 1u) / 2u + 1u;
    return x;
}

extern "C" {

int32_t loopy_q4a_audio_create(Q4AudContext** out, const Q4AudDesc* desc) {
    if (!out || !desc) return cudaErrorInvalidValue;
    if (desc->head_dim != 64u || (desc->d_model % 64u) != 0u || (desc->ffn_dim % 64u) != 0u
        || (desc->output_dim % 64u) != 0u || (desc->proj_hidden % 64u) != 0u || (desc->llm_dim % 64u) != 0u) {
        return cudaErrorInvalidValue;
    }
    Q4AudContext* ctx = new (std::nothrow) Q4AudContext();
    if (!ctx) return cudaErrorMemoryAllocation;
    ctx->d = *desc;
    ctx->layers.resize(desc->n_layers);

    int dev_id = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&dev_id) == cudaSuccess && cudaGetDeviceProperties(&prop, dev_id) == cudaSuccess) {
        const int sm = prop.major * 10 + prop.minor;
        const char* env_fp8 = getenv("LOOPY_QWEN4_AUDIO_FP8");
        if (sm >= 89 && (env_fp8 == nullptr || strcmp(env_fp8, "0") != 0)) {
            ctx->use_fp8 = true;
        }
    }
    cudaError_t e = cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking);
    if (e != cudaSuccess) { delete ctx; return e; }

    const uint32_t max_tok = ((desc->max_mel_frames + 99u) / 100u) * 13u + 16u;
    ctx->max_tok_cap = max_tok;
    const uint64_t mt = max_tok;
    const uint64_t D = desc->d_model;
    const uint64_t FFN = desc->ffn_dim;
    const uint64_t OD = desc->output_dim;
    const uint64_t PH = desc->proj_hidden;
    const uint64_t LD = desc->llm_dim;
    const uint64_t fp8_cols = (FFN > D) ? FFN : D;

    auto alloc_ws = [&]() -> cudaError_t {
        Q4A_TRY(ctx->ws_arena.alloc(&ctx->d_valid_b, mt));
        Q4A_TRY(ctx->ws_arena.alloc(&ctx->d_valid_t, mt));
        Q4A_TRY(ctx->ws_arena.alloc(&ctx->d_tiles, mt));
        Q4A_TRY(ctx->ws_arena.alloc(&ctx->d_conv3_pack, mt * (static_cast<uint64_t>(desc->ds_hidden) * 16u)));
        Q4A_TRY(ctx->ws_arena.alloc(&ctx->d_h, mt * D));
        Q4A_TRY(ctx->ws_arena.alloc(&ctx->d_norm_bf16, mt * D));
        if (ctx->use_fp8) {
            Q4A_TRY(ctx->ws_arena.alloc(&ctx->d_act_fp8, mt * fp8_cols));
            Q4A_TRY(ctx->ws_arena.alloc(&ctx->d_act_sc, mt));
        }
        Q4A_TRY(ctx->ws_arena.alloc(&ctx->d_qkv, mt * 3u * D));
        Q4A_TRY(ctx->ws_arena.alloc(&ctx->d_Q, static_cast<uint64_t>(desc->n_heads) * mt * 64u));
        Q4A_TRY(ctx->ws_arena.alloc(&ctx->d_K, static_cast<uint64_t>(desc->n_heads) * mt * 64u));
        Q4A_TRY(ctx->ws_arena.alloc(&ctx->d_V, static_cast<uint64_t>(desc->n_heads) * mt * 64u));
        Q4A_TRY(ctx->ws_arena.alloc(&ctx->d_attn_bf16, mt * D));
        Q4A_TRY(ctx->ws_arena.alloc(&ctx->d_ff_bf16, mt * FFN));
        Q4A_TRY(ctx->ws_arena.alloc(&ctx->d_aut_out, mt * OD));
        Q4A_TRY(ctx->ws_arena.alloc(&ctx->d_p_xn, mt * OD));
        Q4A_TRY(ctx->ws_arena.alloc(&ctx->d_p_xn_bf16, mt * OD));
        Q4A_TRY(ctx->ws_arena.alloc(&ctx->d_p_mid_bf16, mt * PH));
        Q4A_TRY(ctx->ws_arena.alloc(&ctx->d_p_delta, mt * LD));
        Q4A_TRY(ctx->ws_arena.alloc(&ctx->d_final, mt * LD));
        return cudaSuccess;
    };
    e = alloc_ws();
    if (e != cudaSuccess) { delete ctx; return e; }
    *out = ctx;
    return cudaSuccess;
}

void loopy_q4a_audio_destroy(Q4AudContext* ctx) { delete ctx; }

uint64_t loopy_q4a_audio_vram_bytes(const Q4AudContext* ctx) {
    if (!ctx) return 0;
    return ctx->w_arena.bytes + ctx->ws_arena.bytes + ctx->mel_cap * sizeof(float);
}

int32_t loopy_q4a_audio_upload_bf16(
    Q4AudContext* ctx, uint32_t kind, uint32_t layer, const uint16_t* data, uint64_t count
) {
    if (!ctx || !data) return cudaErrorInvalidValue;
    auto upload_fp8 = [&](uint8_t** dst_fp8, float** dst_sc, uint32_t rows, uint32_t cols) -> cudaError_t {
        if (static_cast<uint64_t>(rows) * cols != count) return cudaErrorInvalidValue;
        uint16_t* tmp = nullptr;
        Q4A_TRY(cudaMalloc(&tmp, static_cast<size_t>(count * sizeof(uint16_t))));
        cudaError_t e = cudaMemcpy(tmp, data, static_cast<size_t>(count * sizeof(uint16_t)), cudaMemcpyHostToDevice);
        if (e == cudaSuccess) e = ctx->w_arena.alloc(dst_fp8, count);
        if (e == cudaSuccess) e = ctx->w_arena.alloc(dst_sc, rows);
        if (e == cudaSuccess) {
            q4a_quant_bf16_to_fp8_rows_kernel<<<rows, 256, 0, ctx->stream>>>(tmp, *dst_fp8, *dst_sc, rows, cols);
            e = cudaStreamSynchronize(ctx->stream);
        }
        cudaFree(tmp);
        return e;
    };
    switch (kind) {
        case Q4A_MAT_CONV_OUT: return ctx->w_arena.upload(&ctx->conv_out_w, data, count);
        case Q4A_MAT_PROJ1:    return ctx->w_arena.upload(&ctx->proj1_w, data, count);
        case Q4A_MAT_PROJ2:    return ctx->w_arena.upload(&ctx->proj2_w, data, count);
        case Q4A_MAT_P_FC1:    return ctx->w_arena.upload(&ctx->p_fc1_w, data, count);
        case Q4A_MAT_P_FC2:    return ctx->w_arena.upload(&ctx->p_fc2_w, data, count);
        default:
            if (layer >= ctx->d.n_layers) return cudaErrorInvalidValue;
            if (ctx->use_fp8) {
                switch (kind) {
                    case Q4A_MAT_QKV: return upload_fp8(&ctx->layers[layer].qkv_w_fp8, &ctx->layers[layer].qkv_w_sc, 3u * ctx->d.d_model, ctx->d.d_model);
                    case Q4A_MAT_OUT: return upload_fp8(&ctx->layers[layer].out_w_fp8, &ctx->layers[layer].out_w_sc, ctx->d.d_model, ctx->d.d_model);
                    case Q4A_MAT_FC1: return upload_fp8(&ctx->layers[layer].fc1_w_fp8, &ctx->layers[layer].fc1_w_sc, ctx->d.ffn_dim, ctx->d.d_model);
                    case Q4A_MAT_FC2: return upload_fp8(&ctx->layers[layer].fc2_w_fp8, &ctx->layers[layer].fc2_w_sc, ctx->d.d_model, ctx->d.ffn_dim);
                    default: return cudaErrorInvalidValue;
                }
            }
            switch (kind) {
                case Q4A_MAT_QKV: return ctx->w_arena.upload(&ctx->layers[layer].qkv_w, data, count);
                case Q4A_MAT_OUT: return ctx->w_arena.upload(&ctx->layers[layer].out_w, data, count);
                case Q4A_MAT_FC1: return ctx->w_arena.upload(&ctx->layers[layer].fc1_w, data, count);
                case Q4A_MAT_FC2: return ctx->w_arena.upload(&ctx->layers[layer].fc2_w, data, count);
                default: return cudaErrorInvalidValue;
            }
    }
}

int32_t loopy_q4a_audio_upload_f32(
    Q4AudContext* ctx, uint32_t kind, uint32_t layer, const float* data, uint64_t count
) {
    if (!ctx || !data) return cudaErrorInvalidValue;
    auto upload_conv_pad_bf16 = [&](uint16_t** dst, uint32_t n_real, uint32_t k) -> cudaError_t {
        if (static_cast<uint64_t>(n_real) * k != count) return cudaErrorInvalidValue;
        const uint32_t n_pad = (n_real + 63u) & ~63u;
        std::vector<uint16_t> buf(static_cast<size_t>(n_pad) * k, 0u);
        for (uint64_t i = 0; i < count; ++i) {
            uint32_t u;
            memcpy(&u, &data[i], 4u);
            if ((u & 0x7FFFFFFFu) > 0x7F800000u) buf[i] = 0x7FC0u;
            else { u += 0x7FFFu + ((u >> 16) & 1u); buf[i] = static_cast<uint16_t>(u >> 16); }
        }
        return ctx->w_arena.upload(dst, buf.data(), buf.size());
    };
    switch (kind) {
        case Q4A_F32_CONV1_W:    return ctx->w_arena.upload(&ctx->conv1_w, data, count);
        case Q4A_F32_CONV1_B:    return ctx->w_arena.upload(&ctx->conv1_b, data, count);
        case Q4A_F32_CONV2_W:    return upload_conv_pad_bf16(&ctx->conv2_w_pad, ctx->d.ds_hidden, ctx->d.ds_hidden * 9u);
        case Q4A_F32_CONV2_B:    return ctx->w_arena.upload(&ctx->conv2_b, data, count);
        case Q4A_F32_CONV3_W:    return upload_conv_pad_bf16(&ctx->conv3_w_pad, ctx->d.ds_hidden, ctx->d.ds_hidden * 9u);
        case Q4A_F32_CONV3_B:    return ctx->w_arena.upload(&ctx->conv3_b, data, count);
        case Q4A_F32_LN_POST_W:  return ctx->w_arena.upload(&ctx->ln_post_w, data, count);
        case Q4A_F32_LN_POST_B:  return ctx->w_arena.upload(&ctx->ln_post_b, data, count);
        case Q4A_F32_PROJ1_B:    return ctx->w_arena.upload(&ctx->proj1_b, data, count);
        case Q4A_F32_PROJ2_B:    return ctx->w_arena.upload(&ctx->proj2_b, data, count);
        case Q4A_F32_P_IN_NORM:  return ctx->w_arena.upload(&ctx->p_in_norm, data, count);
        case Q4A_F32_P_FC1_B:    return ctx->w_arena.upload(&ctx->p_fc1_b, data, count);
        case Q4A_F32_P_FC2_B:    return ctx->w_arena.upload(&ctx->p_fc2_b, data, count);
        case Q4A_F32_P_OUT_NORM: return ctx->w_arena.upload(&ctx->p_out_norm, data, count);
        default:
            if (layer >= ctx->d.n_layers) return cudaErrorInvalidValue;
            switch (kind) {
                case Q4A_F32_LN1_W: return ctx->w_arena.upload(&ctx->layers[layer].ln1_w, data, count);
                case Q4A_F32_LN1_B: return ctx->w_arena.upload(&ctx->layers[layer].ln1_b, data, count);
                case Q4A_F32_QKV_B: return ctx->w_arena.upload(&ctx->layers[layer].qkv_b, data, count);
                case Q4A_F32_OUT_B: return ctx->w_arena.upload(&ctx->layers[layer].out_b, data, count);
                case Q4A_F32_LN2_W: return ctx->w_arena.upload(&ctx->layers[layer].ln2_w, data, count);
                case Q4A_F32_LN2_B: return ctx->w_arena.upload(&ctx->layers[layer].ln2_b, data, count);
                case Q4A_F32_FC1_B: return ctx->w_arena.upload(&ctx->layers[layer].fc1_b, data, count);
                case Q4A_F32_FC2_B: return ctx->w_arena.upload(&ctx->layers[layer].fc2_b, data, count);
                default: return cudaErrorInvalidValue;
            }
    }
}

int32_t loopy_q4a_audio_encode(
    Q4AudContext* ctx, const float* mel_128_by_t, uint32_t n_mel_frames,
    float* out_embeds_f32, uint32_t* out_n_tokens
) {
    if (!ctx || !mel_128_by_t || n_mel_frames == 0u || !out_embeds_f32 || !out_n_tokens) {
        return cudaErrorInvalidValue;
    }
    const uint32_t chunk_cap = 2u * ctx->d.n_window; // 100
    const uint32_t n_chunks = (n_mel_frames + chunk_cap - 1u) / chunk_cap;
    const uint32_t max_chunk_len = (n_mel_frames >= chunk_cap) ? chunk_cap : n_mel_frames;

    // 1. Chunk & right-pad [128, n_mel_frames] -> [n_chunks, 128, max_chunk_len]
    std::vector<float> h_chunks(static_cast<size_t>(n_chunks) * 128u * max_chunk_len, 0.0f);
    std::vector<uint32_t> valid_b, valid_t;
    uint32_t max_len_after_cnn = 0u;
    for (uint32_t b = 0u; b < n_chunks; ++b) {
        const uint32_t t0 = b * chunk_cap;
        const uint32_t clen = (t0 + chunk_cap <= n_mel_frames) ? chunk_cap : (n_mel_frames - t0);
        for (uint32_t m = 0u; m < 128u; ++m) {
            memcpy(
                &h_chunks[(static_cast<size_t>(b) * 128u + m) * max_chunk_len],
                &mel_128_by_t[static_cast<size_t>(m) * n_mel_frames + t0],
                clen * sizeof(float)
            );
        }
        const uint32_t out_c = aut_conv3_len(clen);
        if (out_c > max_len_after_cnn) max_len_after_cnn = out_c;
        for (uint32_t lt = 0u; lt < out_c; ++lt) {
            valid_b.push_back(b);
            valid_t.push_back(lt);
        }
    }
    const uint32_t T_total = static_cast<uint32_t>(valid_b.size());
    if (T_total == 0u || T_total > ctx->max_tok_cap) return cudaErrorInvalidValue;

    Q4A_TRY(ctx->ensure_conv_ws(n_chunks, max_chunk_len));
    const cudaStream_t s = ctx->stream;
    Q4A_TRY(cudaMemcpyAsync(ctx->d_mel_chunks, h_chunks.data(), h_chunks.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    Q4A_TRY(cudaMemcpyAsync(ctx->d_valid_b, valid_b.data(), T_total * sizeof(uint32_t), cudaMemcpyHostToDevice, s));
    Q4A_TRY(cudaMemcpyAsync(ctx->d_valid_t, valid_t.data(), T_total * sizeof(uint32_t), cudaMemcpyHostToDevice, s));

    // 2. 3-layer Conv2D (1 -> 480 -> 480 -> 480, 3x3 stride 2 pad 1, exact GELU)
    const uint32_t H_ds = ctx->d.ds_hidden; // 480
    const uint32_t N_pad = (H_ds + 63u) & ~63u; // 512
    const uint32_t W1 = (max_chunk_len - 1u) / 2u + 1u;
    const uint32_t W2 = (W1 - 1u) / 2u + 1u;
    const uint32_t W3 = (W2 - 1u) / 2u + 1u;

    q4a_conv2d1_nhwc_kernel<<<dim3(64u * W1, n_chunks), 256, 0, s>>>(
        ctx->d_mel_chunks, ctx->conv1_w, ctx->conv1_b, ctx->d_c1, n_chunks, 128u, max_chunk_len, 64u, W1, H_ds
    );
    q4a_im2col_nhwc_to_bf16_kernel<<<dim3(32u * W2, n_chunks), 256, 0, s>>>(
        ctx->d_c1, ctx->d_im2col, n_chunks, 64u, W1, 32u, W2, H_ds
    );
    launch_q4a_gemm_bf16(
        s, ctx->d_im2col, ctx->conv2_w_pad, ctx->conv2_b, nullptr, ctx->d_c2, nullptr,
        n_chunks * 32u * W2, N_pad, H_ds * 9u, 1u, H_ds
    );
    q4a_im2col_nhwc_to_bf16_kernel<<<dim3(16u * W3, n_chunks), 256, 0, s>>>(
        ctx->d_c2, ctx->d_im2col, n_chunks, 32u, W2, 16u, W3, H_ds
    );
    launch_q4a_gemm_bf16(
        s, ctx->d_im2col, ctx->conv3_w_pad, ctx->conv3_b, nullptr, ctx->d_c3, nullptr,
        n_chunks * 16u * W3, N_pad, H_ds * 9u, 1u, H_ds
    );

    // 3. Pack valid tokens [T_total, 7680] -> conv_out [T_total, 1280] + per-chunk SinusoidsPositionEmbedding
    q4a_conv3_pack_valid_bf16_kernel<<<T_total, 256, 0, s>>>(
        ctx->d_c3, ctx->d_valid_b, ctx->d_valid_t, ctx->d_conv3_pack, T_total, 16u, W3, H_ds
    );
    launch_q4a_gemm_bf16(
        s, ctx->d_conv3_pack, ctx->conv_out_w, nullptr, nullptr, ctx->d_h, nullptr,
        T_total, ctx->d.d_model, H_ds * 16u, 0u
    );
    q4a_add_sinusoid_pos_kernel<<<T_total, 256, 0, s>>>(ctx->d_h, ctx->d_valid_t, T_total, ctx->d.d_model);

    // 4. Build exact bidirectional attention windows (n_window_infer / (2*n_window) * max_len_after_cnn)
    const uint32_t win_ratio = ctx->d.n_window_infer / chunk_cap; // 800 / 100 = 8
    const uint32_t win_len = max_len_after_cnn * (win_ratio > 0u ? win_ratio : 1u);
    std::vector<Q4aWinTile> tiles;
    for (uint32_t w0 = 0u; w0 < T_total; w0 += win_len) {
        const uint32_t w1 = (w0 + win_len < T_total) ? (w0 + win_len) : T_total;
        for (uint32_t q0 = w0; q0 < w1; q0 += 4u) {
            tiles.push_back(Q4aWinTile{w0, w1, q0});
        }
    }
    Q4A_TRY(cudaMemcpyAsync(ctx->d_tiles, tiles.data(), tiles.size() * sizeof(Q4aWinTile), cudaMemcpyHostToDevice, s));

    // 5. 32-layer Transformer Encoder (FP8 E4M3 TC on sm_89+, BF16 TC on sm_80/86)
    const uint32_t D = ctx->d.d_model;
    const uint32_t FFN = ctx->d.ffn_dim;
    const float attn_scale = 1.0f / sqrtf(static_cast<float>(ctx->d.head_dim));
    const dim3 qkv_grid(T_total, ctx->d.n_heads);
    const dim3 fa_grid(static_cast<uint32_t>(tiles.size()), ctx->d.n_heads);

    for (uint32_t il = 0u; il < ctx->d.n_layers; ++il) {
        const auto& lw = ctx->layers[il];
        if (ctx->use_fp8) {
            q4a_layernorm_fp8_kernel<<<T_total, 256, 0, s>>>(ctx->d_h, lw.ln1_w, lw.ln1_b, ctx->d_act_fp8, ctx->d_act_sc, T_total, D, 1e-5f);
            launch_q4a_gemm_fp8(s, ctx->d_act_fp8, ctx->d_act_sc, lw.qkv_w_fp8, lw.qkv_w_sc, lw.qkv_b, nullptr, ctx->d_qkv, nullptr, T_total, 3u * D, D, 0u);
            q4a_split_qkv64_kernel<<<qkv_grid, 64, 0, s>>>(ctx->d_qkv, ctx->d_Q, ctx->d_K, ctx->d_V, T_total, ctx->d.n_heads);
            q4a_attn64_window_bf16_kernel<<<fa_grid, 128, 0, s>>>(ctx->d_Q, ctx->d_K, ctx->d_V, ctx->d_tiles, ctx->d_attn_bf16, T_total, ctx->d.n_heads, attn_scale);
            q4a_quant_bf16_to_fp8_rows_kernel<<<T_total, 256, 0, s>>>(ctx->d_attn_bf16, ctx->d_act_fp8, ctx->d_act_sc, T_total, D);
            launch_q4a_gemm_fp8(s, ctx->d_act_fp8, ctx->d_act_sc, lw.out_w_fp8, lw.out_w_sc, lw.out_b, ctx->d_h, ctx->d_h, nullptr, T_total, D, D, 2u);

            q4a_layernorm_fp8_kernel<<<T_total, 256, 0, s>>>(ctx->d_h, lw.ln2_w, lw.ln2_b, ctx->d_act_fp8, ctx->d_act_sc, T_total, D, 1e-5f);
            launch_q4a_gemm_fp8(s, ctx->d_act_fp8, ctx->d_act_sc, lw.fc1_w_fp8, lw.fc1_w_sc, lw.fc1_b, nullptr, nullptr, ctx->d_ff_bf16, T_total, FFN, D, 1u);
            q4a_quant_bf16_to_fp8_rows_kernel<<<T_total, 256, 0, s>>>(ctx->d_ff_bf16, ctx->d_act_fp8, ctx->d_act_sc, T_total, FFN);
            launch_q4a_gemm_fp8(s, ctx->d_act_fp8, ctx->d_act_sc, lw.fc2_w_fp8, lw.fc2_w_sc, lw.fc2_b, ctx->d_h, ctx->d_h, nullptr, T_total, D, FFN, 2u);
        } else {
            q4a_layernorm_bf16_kernel<<<T_total, 256, 0, s>>>(ctx->d_h, lw.ln1_w, lw.ln1_b, ctx->d_norm_bf16, T_total, D, 1e-5f);
            launch_q4a_gemm_bf16(s, ctx->d_norm_bf16, lw.qkv_w, lw.qkv_b, nullptr, ctx->d_qkv, nullptr, T_total, 3u * D, D, 0u);
            q4a_split_qkv64_kernel<<<qkv_grid, 64, 0, s>>>(ctx->d_qkv, ctx->d_Q, ctx->d_K, ctx->d_V, T_total, ctx->d.n_heads);
            q4a_attn64_window_bf16_kernel<<<fa_grid, 128, 0, s>>>(ctx->d_Q, ctx->d_K, ctx->d_V, ctx->d_tiles, ctx->d_attn_bf16, T_total, ctx->d.n_heads, attn_scale);
            launch_q4a_gemm_bf16(s, ctx->d_attn_bf16, lw.out_w, lw.out_b, ctx->d_h, ctx->d_h, nullptr, T_total, D, D, 2u);

            q4a_layernorm_bf16_kernel<<<T_total, 256, 0, s>>>(ctx->d_h, lw.ln2_w, lw.ln2_b, ctx->d_norm_bf16, T_total, D, 1e-5f);
            launch_q4a_gemm_bf16(s, ctx->d_norm_bf16, lw.fc1_w, lw.fc1_b, nullptr, nullptr, ctx->d_ff_bf16, T_total, FFN, D, 1u);
            launch_q4a_gemm_bf16(s, ctx->d_ff_bf16, lw.fc2_w, lw.fc2_b, ctx->d_h, ctx->d_h, nullptr, T_total, D, FFN, 2u);
        }
    }

    // 6. AuT Post-Head: ln_post -> proj1(GELU) -> proj2 -> d_aut_out [T_total, 2048]
    q4a_layernorm_bf16_kernel<<<T_total, 256, 0, s>>>(ctx->d_h, ctx->ln_post_w, ctx->ln_post_b, ctx->d_norm_bf16, T_total, D, 1e-5f);
    launch_q4a_gemm_bf16(s, ctx->d_norm_bf16, ctx->proj1_w, ctx->proj1_b, nullptr, nullptr, ctx->d_attn_bf16, T_total, D, D, 1u);
    launch_q4a_gemm_bf16(s, ctx->d_attn_bf16, ctx->proj2_w, ctx->proj2_b, nullptr, ctx->d_aut_out, nullptr, T_total, ctx->d.output_dim, D, 0u);

    // 7. Zero-LoRA AuTToQwen4Projector: RMSNorm -> fc1(GELU) -> fc2 -> res_alpha*xn + delta -> RMSNorm * rms_scale
    q4a_rmsnorm_f32_bf16_kernel<<<T_total, 256, 0, s>>>(
        ctx->d_aut_out, ctx->p_in_norm, ctx->d_p_xn, ctx->d_p_xn_bf16, T_total, ctx->d.output_dim, 1e-6f, 1.0f
    );
    launch_q4a_gemm_bf16(
        s, ctx->d_p_xn_bf16, ctx->p_fc1_w, ctx->p_fc1_b, nullptr, nullptr, ctx->d_p_mid_bf16,
        T_total, ctx->d.proj_hidden, ctx->d.output_dim, 1u
    );
    launch_q4a_gemm_bf16(
        s, ctx->d_p_mid_bf16, ctx->p_fc2_w, ctx->p_fc2_b, nullptr, ctx->d_p_delta, nullptr,
        T_total, ctx->d.llm_dim, ctx->d.proj_hidden, 0u
    );
    q4a_proj_res_add_rmsnorm_kernel<<<T_total, 256, 0, s>>>(
        ctx->d_p_delta, ctx->d_p_xn, ctx->p_out_norm, ctx->d_final,
        T_total, ctx->d.llm_dim, ctx->d.proj_res_alpha, ctx->d.proj_rms_scale, 1e-6f
    );

    const size_t out_bytes = static_cast<size_t>(T_total) * ctx->d.llm_dim * sizeof(float);
    Q4A_TRY(cudaMemcpyAsync(out_embeds_f32, ctx->d_final, out_bytes, cudaMemcpyDeviceToHost, s));
    Q4A_TRY(cudaStreamSynchronize(s));
    *out_n_tokens = T_total;
    return cudaSuccess;
}

} // extern "C"
