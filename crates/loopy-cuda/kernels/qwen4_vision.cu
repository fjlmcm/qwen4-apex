// Qwen4-35B-A3B Native Multimodal Vision Encoder & Projector (mmproj-BF16.gguf).
// Targets sm_80+ using native BF16 Tensor Core MMA (m16n8k16.row.col.f32.bf16.bf16.f32).
// Implements:
//   - GPU Catmull-Rom bicubic RGB8 resize + direct 2x2 spatial-merge-ordered BF16 patchify
//   - Static image (W_p0 + W_p1) and 2-frame video temporal tubelet (W_p0 * t0 + W_p1 * t1) Conv3d
//   - Exact align_corners=True bilinear 2D learned position embedding interpolation (48x48 -> grid_h x grid_w)
//   - 27-layer full-attention ViT with exact Qwen3-VL/Qwen4 Vision 2D RoPE (head_dim=72, theta=10000)
//   - Online-softmax BF16 Tensor-Core FlashAttention-2 (head_dim=72 padded to 80 in registers/SMEM)
//   - gelu_pytorch_tanh FFN + v.post_ln + zero-copy 2x2 merge + mm.0/mm.2 MLP -> [n_merged, 2048] F32.

#include "qwen4_vision_api.h"

#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <new>
#include <vector>

#define Q4V_TRY(expr)                        \
    do {                                     \
        const cudaError_t _e = (expr);       \
        if (_e != cudaSuccess) {             \
            return _e;                       \
        }                                    \
    } while (0)

namespace {

__device__ __forceinline__ uint16_t q4v_f32_to_bf16(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return 0x7FC0u;
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ float q4v_gelu_tanh(float x) {
    // PyTorch approximate='tanh' GELU (Qwen4 vision_config.hidden_act = "gelu_pytorch_tanh").
    const float k = 0.7978845608028654f; // sqrt(2/pi)
    const float inner = k * fmaf(0.044715f * x * x, x, x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

__device__ __forceinline__ float q4v_warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    }
    return v;
}

__device__ __forceinline__ float q4v_block_sum256(float v, float* red) {
    v = q4v_warp_sum(v);
    if ((threadIdx.x & 31u) == 0u) {
        red[threadIdx.x >> 5] = v;
    }
    __syncthreads();
    float s = 0.0f;
    for (uint32_t w = 0u; w < 8u; ++w) {
        s += red[w];
    }
    __syncthreads();
    return s;
}

__device__ __forceinline__ void q4v_mma_bf16(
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

__device__ __forceinline__ void q4v_mma_fp8_e4m3(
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

__device__ __forceinline__ float q4v_bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint8_t q4v_f32_to_e4m3(float x) {
#if __CUDA_ARCH__ >= 890
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
#else
    return 0u;
#endif
}

__device__ __forceinline__ float q4v_warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
    }
    return v;
}

__device__ __forceinline__ float q4v_block_max256(float v, float* red) {
    v = q4v_warp_max(v);
    if ((threadIdx.x & 31u) == 0u) {
        red[threadIdx.x >> 5] = v;
    }
    __syncthreads();
    float m = red[0];
    for (uint32_t w = 1u; w < 8u; ++w) {
        m = fmaxf(m, red[w]);
    }
    __syncthreads();
    return m;
}

struct Q4vArena {
    std::vector<void*> ptrs;
    uint64_t bytes = 0;

    template <typename T>
    cudaError_t alloc(T** out, uint64_t count) {
        if (count == 0) {
            *out = nullptr;
            return cudaSuccess;
        }
        void* p = nullptr;
        const uint64_t nb = count * sizeof(T);
        const cudaError_t e = cudaMalloc(&p, static_cast<size_t>(nb));
        if (e != cudaSuccess) {
            return e;
        }
        ptrs.push_back(p);
        bytes += nb;
        *out = static_cast<T*>(p);
        return cudaSuccess;
    }

    template <typename T>
    cudaError_t upload(T** out, const T* host, uint64_t count) {
        Q4V_TRY(alloc(out, count));
        if (count == 0) {
            return cudaSuccess;
        }
        return cudaMemcpy(*out, host, static_cast<size_t>(count * sizeof(T)), cudaMemcpyHostToDevice);
    }

    void release() {
        for (void* p : ptrs) {
            cudaFree(p);
        }
        ptrs.clear();
        bytes = 0;
    }
};

// ---------------------------------------------------------------------------
// 1. BF16 Tensor-Core GEMM: C[M, N] = epilogue(A[M, K] * B[N, K]^T + bias[N], res[M, N])
//    Requires N % 64 == 0 and K % 32 == 0; M may be any positive integer.
//    epilogue: 0 = linear, 1 = gelu_pytorch_tanh, 2 = residual add (+ res[m, n]).
// ---------------------------------------------------------------------------
struct Q4vGemmArgs {
    const uint16_t* A;
    const uint16_t* B;
    const float* bias;
    const float* res;
    float* out_f32;
    uint16_t* out_bf16;
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t epilogue;
};

__global__ void __launch_bounds__(256) q4v_gemm_bf16_kernel(Q4vGemmArgs a) {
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
    for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (int in = 0; in < 2; ++in) {
            acc[im][in][0] = 0.0f;
            acc[im][in][1] = 0.0f;
            acc[im][in][2] = 0.0f;
            acc[im][in][3] = 0.0f;
        }
    }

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
            uint32_t af[2][4];
            uint32_t bf[2][2];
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
            for (int im = 0; im < 2; ++im) {
                #pragma unroll
                for (int in = 0; in < 2; ++in) {
                    q4v_mma_bf16(acc[im][in], af[im][0], af[im][1], af[im][2], af[im][3], bf[in][0], bf[in][1]);
                }
            }
        }
        __syncthreads();
    }

    auto emit = [&](uint32_t rm, uint32_t cn, float v) {
        if (rm >= a.M) return;
        if (a.bias != nullptr) v += a.bias[cn];
        if (a.epilogue == 1u) {
            v = q4v_gelu_tanh(v);
        } else if (a.epilogue == 2u && a.res != nullptr) {
            v += a.res[static_cast<uint64_t>(rm) * a.N + cn];
        }
        const uint64_t idx = static_cast<uint64_t>(rm) * a.N + cn;
        if (a.out_f32 != nullptr) a.out_f32[idx] = v;
        if (a.out_bf16 != nullptr) a.out_bf16[idx] = q4v_f32_to_bf16(v);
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

static void launch_q4v_gemm(
    cudaStream_t stream,
    const uint16_t* A,
    const uint16_t* B,
    const float* bias,
    const float* res,
    float* out_f32,
    uint16_t* out_bf16,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t epilogue
) {
    Q4vGemmArgs a{A, B, bias, res, out_f32, out_bf16, M, N, K, epilogue};
    dim3 grid(N / 64u, (M + 63u) / 64u);
    q4v_gemm_bf16_kernel<<<grid, 256, 0, stream>>>(a);
}

// ---------------------------------------------------------------------------
// 1b. FP8 E4M3 Tensor-Core GEMM (sm_89 / sm_90 / sm_120a, m16n8k32 = 2x BF16 MMA!)
//     Requires N % 64 == 0 and K % 64 == 0; per-row weight & per-token activation scales.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) q4v_quant_bf16_to_fp8_rows_kernel(
    const uint16_t* __restrict__ src_bf16,
    uint8_t* __restrict__ dst_fp8,
    float* __restrict__ dst_scale,
    uint32_t n_rows,
    uint32_t k
) {
    __shared__ float red[8];
    const uint32_t row = blockIdx.x;
    if (row >= n_rows) return;
    const uint16_t* src = src_bf16 + static_cast<uint64_t>(row) * k;
    uint8_t* dst = dst_fp8 + static_cast<uint64_t>(row) * k;
    float amax = 0.0f;
    for (uint32_t i = threadIdx.x; i < k; i += blockDim.x) {
        amax = fmaxf(amax, fabsf(q4v_bf16_to_f32(src[i])));
    }
    amax = q4v_block_max256(amax, red);
    const float sc = (amax > 0.0f) ? (amax / 448.0f) : 0.0f;
    const float inv = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
    if (threadIdx.x == 0u) dst_scale[row] = sc;
    for (uint32_t i = threadIdx.x; i < k; i += blockDim.x) {
        dst[i] = q4v_f32_to_e4m3(q4v_bf16_to_f32(src[i]) * inv);
    }
}

__global__ void __launch_bounds__(256) q4v_layernorm_fp8_kernel(
    const float* __restrict__ inp,
    const float* __restrict__ w,
    const float* __restrict__ b,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_scale,
    uint32_t n_rows,
    uint32_t d,
    float eps
) {
    __shared__ float red[8];
    const uint32_t row = blockIdx.x;
    if (row >= n_rows) return;
    const float* src = inp + static_cast<uint64_t>(row) * d;
    uint8_t* dst = out_fp8 + static_cast<uint64_t>(row) * d;

    float s = 0.0f;
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) s += src[i];
    const float mean = q4v_block_sum256(s, red) / static_cast<float>(d);

    float sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
        const float v = src[i] - mean;
        sq = fmaf(v, v, sq);
    }
    const float inv_std = rsqrtf(q4v_block_sum256(sq, red) / static_cast<float>(d) + eps);

    float amax = 0.0f;
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
        const float y = (src[i] - mean) * inv_std * w[i] + b[i];
        amax = fmaxf(amax, fabsf(y));
    }
    amax = q4v_block_max256(amax, red);
    const float sc = (amax > 0.0f) ? (amax / 448.0f) : 0.0f;
    const float inv_s = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
    if (threadIdx.x == 0u) out_scale[row] = sc;
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
        const float y = (src[i] - mean) * inv_std * w[i] + b[i];
        dst[i] = q4v_f32_to_e4m3(y * inv_s);
    }
}

struct Q4vGemmFp8Args {
    const uint8_t* A;
    const float* a_scale;
    const uint8_t* B;
    const float* b_scale;
    const float* bias;
    const float* res;
    float* out_f32;
    uint16_t* out_bf16;
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t epilogue;
};

__global__ void __launch_bounds__(256) q4v_gemm_fp8_kernel(Q4vGemmFp8Args a) {
#if __CUDA_ARCH__ >= 890
    // Stride 80 bytes: 16-byte aligned for uint4 stores on every row (80 % 16 == 0) + bank-conflict free!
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
    for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (int in = 0; in < 2; ++in) {
            acc[im][in][0] = 0.0f;
            acc[im][in][1] = 0.0f;
            acc[im][in][2] = 0.0f;
            acc[im][in][3] = 0.0f;
        }
    }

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
            uint32_t af[2][4];
            uint32_t bf[2][2];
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
            for (int im = 0; im < 2; ++im) {
                #pragma unroll
                for (int in = 0; in < 2; ++in) {
                    q4v_mma_fp8_e4m3(acc[im][in], af[im][0], af[im][1], af[im][2], af[im][3], bf[in][0], bf[in][1]);
                }
            }
        }
        __syncthreads();
    }

    auto emit = [&](uint32_t rm, uint32_t cn, float raw_v) {
        if (rm >= a.M) return;
        float v = raw_v * a.a_scale[rm] * a.b_scale[cn];
        if (a.bias != nullptr) v += a.bias[cn];
        if (a.epilogue == 1u) {
            v = q4v_gelu_tanh(v);
        } else if (a.epilogue == 2u && a.res != nullptr) {
            v += a.res[static_cast<uint64_t>(rm) * a.N + cn];
        }
        const uint64_t idx = static_cast<uint64_t>(rm) * a.N + cn;
        if (a.out_f32 != nullptr) a.out_f32[idx] = v;
        if (a.out_bf16 != nullptr) a.out_bf16[idx] = q4v_f32_to_bf16(v);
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

static void launch_q4v_gemm_fp8(
    cudaStream_t stream,
    const uint8_t* A,
    const float* a_scale,
    const uint8_t* B,
    const float* b_scale,
    const float* bias,
    const float* res,
    float* out_f32,
    uint16_t* out_bf16,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t epilogue
) {
    Q4vGemmFp8Args a{A, a_scale, B, b_scale, bias, res, out_f32, out_bf16, M, N, K, epilogue};
    dim3 grid(N / 64u, (M + 63u) / 64u);
    q4v_gemm_fp8_kernel<<<grid, 256, 0, stream>>>(a);
}

// ---------------------------------------------------------------------------
// 2. GPU Catmull-Rom Bicubic Resize + Direct 2x2 Merge-Ordered BF16 Patchify
//    Each CTA processes 1 patch (16x16 pixels x 3 channels = 768 BF16 values).
// ---------------------------------------------------------------------------
__device__ __forceinline__ float q4v_cubic_weight(float x) {
    x = fabsf(x);
    if (x < 1.0f) {
        return ((1.5f * x - 2.5f) * x) * x + 1.0f;
    } else if (x < 2.0f) {
        return (((-0.5f * x + 2.5f) * x) - 4.0f) * x + 2.0f;
    }
    return 0.0f;
}

__global__ void q4v_bicubic_patchify_kernel(
    const uint8_t* __restrict__ rgb,
    uint32_t orig_h,
    uint32_t orig_w,
    uint32_t grid_h,
    uint32_t grid_w,
    uint16_t* __restrict__ out_patches_bf16, // [n_patches, 768]
    int32_t* __restrict__ out_pos_yx         // [n_patches * 2] or nullptr
) {
    const uint32_t ptr = blockIdx.x;
    const uint32_t pw = grid_w >> 1;
    const uint32_t m = ptr >> 2;
    const uint32_t sub = ptr & 3u;
    const uint32_t ty = m / pw;
    const uint32_t tx = m % pw;
    const uint32_t py_grid = (ty << 1) + (sub >> 1);
    const uint32_t px_grid = (tx << 1) + (sub & 1u);

    if (threadIdx.x == 0u && out_pos_yx != nullptr) {
        out_pos_yx[ptr * 2u + 0u] = static_cast<int32_t>(py_grid);
        out_pos_yx[ptr * 2u + 1u] = static_cast<int32_t>(px_grid);
    }

    const uint32_t target_h = grid_h * 16u;
    const uint32_t target_w = grid_w * 16u;
    const float scale_y = static_cast<float>(orig_h) / static_cast<float>(target_h);
    const float scale_x = static_cast<float>(orig_w) / static_cast<float>(target_w);

    // 256 threads = 16x16 pixels in this patch!
    const uint32_t ky = threadIdx.x >> 4;
    const uint32_t kx = threadIdx.x & 15u;
    const uint32_t oy = py_grid * 16u + ky;
    const uint32_t ox = px_grid * 16u + kx;

    const float cy_center = (static_cast<float>(oy) + 0.5f) * scale_y;
    const float cx_center = (static_cast<float>(ox) + 0.5f) * scale_x;
    const int max_y = static_cast<int>(orig_h) - 1;
    const int max_x = static_cast<int>(orig_w) - 1;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
    float w_total = 0.0f;

    if (scale_y <= 1.0001f && scale_x <= 1.0001f) {
        // Fast unrolled 4x4 Catmull-Rom bicubic (exact 1:1 or upscale; all downscales use antialiased path below)
        const float sy = cy_center - 0.5f;
        const float sx = cx_center - 0.5f;
        const int iy0 = static_cast<int>(floorf(sy));
        const int ix0 = static_cast<int>(floorf(sx));
        const float dy = sy - static_cast<float>(iy0);
        const float dx = sx - static_cast<float>(ix0);

        float wy[4], wx[4];
        float sum_wy = 0.0f, sum_wx = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            wy[k] = q4v_cubic_weight(dy - static_cast<float>(k - 1));
            wx[k] = q4v_cubic_weight(dx - static_cast<float>(k - 1));
            sum_wy += wy[k];
            sum_wx += wx[k];
        }
        w_total = sum_wy * sum_wx;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int cy = max(0, min(max_y, iy0 + j - 1));
            const float wj = wy[j];
            const uint8_t* row = rgb + static_cast<uint64_t>(cy) * orig_w * 3ull;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int cx = max(0, min(max_x, ix0 + i - 1));
                const float w = wj * wx[i];
                const uint8_t* p = row + static_cast<uint64_t>(cx) * 3ull;
                acc0 = fmaf(w, static_cast<float>(p[0]), acc0);
                acc1 = fmaf(w, static_cast<float>(p[1]), acc1);
                acc2 = fmaf(w, static_cast<float>(p[2]), acc2);
            }
        }
    } else {
        // Antialiased support-scaled Catmull-Rom bicubic (matches PIL / torchvision antialias=True)
        const float fy = fminf(fmaxf(1.0f, scale_y), 8.0f);
        const float fx = fminf(fmaxf(1.0f, scale_x), 8.0f);
        const float inv_fy = 1.0f / fy;
        const float inv_fx = 1.0f / fx;
        const float sup_y = 2.0f * fy;
        const float sup_x = 2.0f * fx;
        const int y_lo = max(0, static_cast<int>(floorf(cy_center - sup_y)));
        const int y_hi = min(max_y, static_cast<int>(ceilf(cy_center + sup_y)));
        const int x_lo = max(0, static_cast<int>(floorf(cx_center - sup_x)));
        const int x_hi = min(max_x, static_cast<int>(ceilf(cx_center + sup_x)));

        for (int cy = y_lo; cy <= y_hi; ++cy) {
            const float wj = q4v_cubic_weight(((static_cast<float>(cy) + 0.5f) - cy_center) * inv_fy);
            if (wj == 0.0f) continue;
            const uint8_t* row = rgb + static_cast<uint64_t>(cy) * orig_w * 3ull;
            float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, swx = 0.0f;
            for (int cx = x_lo; cx <= x_hi; ++cx) {
                const float wi = q4v_cubic_weight(((static_cast<float>(cx) + 0.5f) - cx_center) * inv_fx);
                if (wi == 0.0f) continue;
                const uint8_t* p = row + static_cast<uint64_t>(cx) * 3ull;
                r0 = fmaf(wi, static_cast<float>(p[0]), r0);
                r1 = fmaf(wi, static_cast<float>(p[1]), r1);
                r2 = fmaf(wi, static_cast<float>(p[2]), r2);
                swx += wi;
            }
            acc0 = fmaf(wj, r0, acc0);
            acc1 = fmaf(wj, r1, acc1);
            acc2 = fmaf(wj, r2, acc2);
            w_total = fmaf(wj, swx, w_total);
        }
    }
    const float inv_w = 1.0f / fmaxf(w_total, 1e-12f);
    const float r = fminf(fmaxf(acc0 * inv_w, 0.0f), 255.0f) * (1.0f / 127.5f) - 1.0f;
    const float g = fminf(fmaxf(acc1 * inv_w, 0.0f), 255.0f) * (1.0f / 127.5f) - 1.0f;
    const float b = fminf(fmaxf(acc2 * inv_w, 0.0f), 255.0f) * (1.0f / 127.5f) - 1.0f;

    uint16_t* dst = out_patches_bf16 + static_cast<uint64_t>(ptr) * 768ull;
    const uint32_t pix = (ky << 4) + kx;
    dst[0u * 256u + pix] = q4v_f32_to_bf16(r);
    dst[1u * 256u + pix] = q4v_f32_to_bf16(g);
    dst[2u * 256u + pix] = q4v_f32_to_bf16(b);
}

// ---------------------------------------------------------------------------
// 3. Learned 2D Position Embedding Bilinear Interpolation (align_corners=True)
//    Adds interpolated v.position_embd[48, 48, hidden] directly into h[n_patches, hidden].
// ---------------------------------------------------------------------------
__global__ void q4v_add_pos_emb_bilinear_kernel(
    float* __restrict__ h,
    const float* __restrict__ pos_table, // [pos_grid * pos_grid, hidden]
    const int32_t* __restrict__ pos_yx,  // [n_patches * 2]
    uint32_t n_patches,
    uint32_t grid_h,
    uint32_t grid_w,
    uint32_t pos_grid,
    uint32_t hidden
) {
    const uint32_t ptr = blockIdx.x;
    if (ptr >= n_patches) return;
    const int32_t py = pos_yx[ptr * 2u + 0u];
    const int32_t px = pos_yx[ptr * 2u + 1u];

    const float fy = (grid_h > 1u)
        ? (static_cast<float>(py) * static_cast<float>(pos_grid - 1u) / static_cast<float>(grid_h - 1u))
        : 0.0f;
    const float fx = (grid_w > 1u)
        ? (static_cast<float>(px) * static_cast<float>(pos_grid - 1u) / static_cast<float>(grid_w - 1u))
        : 0.0f;
    const uint32_t y0 = min(pos_grid - 1u, static_cast<uint32_t>(floorf(fy)));
    const uint32_t y1 = min(pos_grid - 1u, y0 + 1u);
    const uint32_t x0 = min(pos_grid - 1u, static_cast<uint32_t>(floorf(fx)));
    const uint32_t x1 = min(pos_grid - 1u, x0 + 1u);
    const float wy = fy - static_cast<float>(y0);
    const float wx = fx - static_cast<float>(x0);

    const float w00 = (1.0f - wy) * (1.0f - wx);
    const float w01 = (1.0f - wy) * wx;
    const float w10 = wy * (1.0f - wx);
    const float w11 = wy * wx;

    const float* t00 = pos_table + static_cast<uint64_t>(y0 * pos_grid + x0) * hidden;
    const float* t01 = pos_table + static_cast<uint64_t>(y0 * pos_grid + x1) * hidden;
    const float* t10 = pos_table + static_cast<uint64_t>(y1 * pos_grid + x0) * hidden;
    const float* t11 = pos_table + static_cast<uint64_t>(y1 * pos_grid + x1) * hidden;
    float* dst = h + static_cast<uint64_t>(ptr) * hidden;

    for (uint32_t d = threadIdx.x; d < hidden; d += blockDim.x) {
        dst[d] += w00 * t00[d] + w01 * t01[d] + w10 * t10[d] + w11 * t11[d];
    }
}

// ---------------------------------------------------------------------------
// 4. LayerNorm (F32 -> BF16), eps = 1e-6
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) q4v_layernorm_bf16_kernel(
    const float* __restrict__ inp,
    const float* __restrict__ w,
    const float* __restrict__ b,
    uint16_t* __restrict__ out_bf16,
    uint32_t n_rows,
    uint32_t d,
    float eps
) {
    __shared__ float red[8];
    const uint32_t row = blockIdx.x;
    if (row >= n_rows) return;
    const float* src = inp + static_cast<uint64_t>(row) * d;
    uint16_t* dst = out_bf16 + static_cast<uint64_t>(row) * d;

    float s = 0.0f;
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
        s += src[i];
    }
    const float mean = q4v_block_sum256(s, red) / static_cast<float>(d);

    float sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
        const float v = src[i] - mean;
        sq = fmaf(v, v, sq);
    }
    const float inv = rsqrtf(q4v_block_sum256(sq, red) / static_cast<float>(d) + eps);
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
        const float y = (src[i] - mean) * inv * w[i] + b[i];
        dst[i] = q4v_f32_to_bf16(y);
    }
}

// ---------------------------------------------------------------------------
// 5. Split QKV + Exact Qwen3-VL / Qwen4 Vision 2D RoPE (head_dim=72 -> padded 80)
//    Output layout: Q, K, V each [n_heads, n_patches, 80] BF16 (cols 72..79 = 0).
//    Exact GGML_ROPE_TYPE_VISION (n_dims = 36, sections = [18, 18]):
//      k in 0..18  -> theta = y * 10000^(-k/18),        rotates (k, k+36)
//      k in 18..36 -> theta = x * 10000^(-(k-18)/18),   rotates (k, k+36)
// ---------------------------------------------------------------------------
__global__ void q4v_split_qkv_rope72_kernel(
    const float* __restrict__ qkv,       // [n_patches, 3 * hidden]
    const int32_t* __restrict__ pos_yx,  // [n_patches * 2]
    uint16_t* __restrict__ Q,            // [n_heads, n_patches, 80]
    uint16_t* __restrict__ K,            // [n_heads, n_patches, 80]
    uint16_t* __restrict__ V,            // [n_heads, n_patches, 80]
    uint32_t n_patches,
    uint32_t n_heads,
    float rope_theta
) {
    const uint32_t tok = blockIdx.x;
    const uint32_t h = blockIdx.y;
    if (tok >= n_patches || h >= n_heads) return;

    const uint32_t hidden = n_heads * 72u;
    const float* row = qkv + static_cast<uint64_t>(tok) * (3u * hidden);
    const float* q_src = row + h * 72u;
    const float* k_src = row + hidden + h * 72u;
    const float* v_src = row + 2u * hidden + h * 72u;

    const uint64_t dst_off = (static_cast<uint64_t>(h) * n_patches + tok) * 80ull;
    uint16_t* q_dst = Q + dst_off;
    uint16_t* k_dst = K + dst_off;
    uint16_t* v_dst = V + dst_off;

    const float py = static_cast<float>(pos_yx[tok * 2u + 0u]);
    const float px = static_cast<float>(pos_yx[tok * 2u + 1u]);

    // 40 threads per CTA: threads 0..35 handle the 36 RoPE pairs (72 dims), threads 36..39 zero-pad cols 72..79.
    const uint32_t t = threadIdx.x;
    if (t < 36u) {
        const float pos_val = (t < 18u) ? py : px;
        const uint32_t p = (t < 18u) ? t : (t - 18u);
        const float inv_freq = powf(rope_theta, -static_cast<float>(p) / 18.0f);
        float s, c;
        sincosf(pos_val * inv_freq, &s, &c);

        const float q0 = q_src[t];
        const float q1 = q_src[t + 36u];
        q_dst[t]       = q4v_f32_to_bf16(q0 * c - q1 * s);
        q_dst[t + 36u] = q4v_f32_to_bf16(q0 * s + q1 * c);

        const float k0 = k_src[t];
        const float k1 = k_src[t + 36u];
        k_dst[t]       = q4v_f32_to_bf16(k0 * c - k1 * s);
        k_dst[t + 36u] = q4v_f32_to_bf16(k0 * s + k1 * c);

        v_dst[t]       = q4v_f32_to_bf16(v_src[t]);
        v_dst[t + 36u] = q4v_f32_to_bf16(v_src[t + 36u]);
    } else if (t < 40u) {
        const uint32_t pad_col = 72u + (t - 36u) * 2u;
        q_dst[pad_col] = 0u; q_dst[pad_col + 1u] = 0u;
        k_dst[pad_col] = 0u; k_dst[pad_col + 1u] = 0u;
        v_dst[pad_col] = 0u; v_dst[pad_col + 1u] = 0u;
    }
}

// 5b. Split QKV + Exact Qwen3.5 / SenseNova-4B Vision 2D RoPE (head_dim=64, no padding needed!)
//     Output layout: Q, K, V each [n_heads, n_patches, 64] BF16.
//     Exact GGML_ROPE_TYPE_VISION (n_dims = 32, sections = [16, 16]):
//       k in 0..16  -> theta = y * 10000^(-k/16),        rotates (k, k+32)
//       k in 16..32 -> theta = x * 10000^(-(k-16)/16),   rotates (k, k+32)
__global__ void q4v_split_qkv_rope64_kernel(
    const float* __restrict__ qkv,       // [n_patches, 3 * hidden]
    const int32_t* __restrict__ pos_yx,  // [n_patches * 2]
    uint16_t* __restrict__ Q,            // [n_heads, n_patches, 64]
    uint16_t* __restrict__ K,            // [n_heads, n_patches, 64]
    uint16_t* __restrict__ V,            // [n_heads, n_patches, 64]
    uint32_t n_patches,
    uint32_t n_heads,
    float rope_theta
) {
    const uint32_t tok = blockIdx.x;
    const uint32_t h = blockIdx.y;
    if (tok >= n_patches || h >= n_heads) return;

    const uint32_t hidden = n_heads * 64u;
    const float* row = qkv + static_cast<uint64_t>(tok) * (3u * hidden);
    const float* q_src = row + h * 64u;
    const float* k_src = row + hidden + h * 64u;
    const float* v_src = row + 2u * hidden + h * 64u;

    const uint64_t dst_off = (static_cast<uint64_t>(h) * n_patches + tok) * 64ull;
    uint16_t* q_dst = Q + dst_off;
    uint16_t* k_dst = K + dst_off;
    uint16_t* v_dst = V + dst_off;

    const float py = static_cast<float>(pos_yx[tok * 2u + 0u]);
    const float px = static_cast<float>(pos_yx[tok * 2u + 1u]);

    const uint32_t t = threadIdx.x;
    if (t < 32u) {
        const float pos_val = (t < 16u) ? py : px;
        const uint32_t p = (t < 16u) ? t : (t - 16u);
        const float inv_freq = powf(rope_theta, -static_cast<float>(p) / 16.0f);
        float s, c;
        sincosf(pos_val * inv_freq, &s, &c);

        const float q0 = q_src[t];
        const float q1 = q_src[t + 32u];
        q_dst[t]       = q4v_f32_to_bf16(q0 * c - q1 * s);
        q_dst[t + 32u] = q4v_f32_to_bf16(q0 * s + q1 * c);

        const float k0 = k_src[t];
        const float k1 = k_src[t + 32u];
        k_dst[t]       = q4v_f32_to_bf16(k0 * c - k1 * s);
        k_dst[t + 32u] = q4v_f32_to_bf16(k0 * s + k1 * c);

        v_dst[t]       = q4v_f32_to_bf16(v_src[t]);
        v_dst[t + 32u] = q4v_f32_to_bf16(v_src[t + 32u]);
    }
}

// ---------------------------------------------------------------------------
// 6. BF16 Tensor-Core Online-Softmax FlashAttention-2 (head_dim=72, padded 80)
//    128 threads (4 warps) compute 64 queries x 32 keys per iteration in registers.
//    Full bidirectional attention per image segment [w0, w1).
// ---------------------------------------------------------------------------
struct Q4vAttnTile {
    uint32_t w0;
    uint32_t w1;
    uint32_t q0;
};

__global__ void __launch_bounds__(128) q4v_attn_flash72_bf16_kernel(
    const uint16_t* __restrict__ Q,
    const uint16_t* __restrict__ K,
    const uint16_t* __restrict__ V,
    const Q4vAttnTile* __restrict__ tiles,
    uint16_t* __restrict__ out_bf16, // [n_patches, n_heads * 72]
    uint32_t n_patches,
    uint32_t n_heads,
    float scale
) {
    __shared__ __align__(16) uint16_t sm_qk[64][88];
    __shared__ __align__(16) uint16_t Vt[80][36];

    const Q4vAttnTile tile = tiles[blockIdx.x];
    const uint32_t h = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t grp = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint32_t mr = warp * 16u;

    const uint64_t h_off = static_cast<uint64_t>(h) * n_patches * 80ull;
    const uint16_t* Qh = Q + h_off;
    const uint16_t* Kh = K + h_off;
    const uint16_t* Vh = V + h_off;

    const uint32_t nq = (tile.w1 - tile.q0) < 64u ? (tile.w1 - tile.q0) : 64u;
    // Load Q[64, 80] = 640 uint4s (5 iterations of 128 threads).
    for (uint32_t u = tid; u < 640u; u += 128u) {
        const uint32_t qr = u / 10u;
        const uint32_t c8 = (u - qr * 10u) * 8u;
        *reinterpret_cast<uint4*>(&sm_qk[qr][c8]) = (qr < nq)
            ? *reinterpret_cast<const uint4*>(Qh + static_cast<uint64_t>(tile.q0 + qr) * 80ull + c8)
            : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    uint32_t q_frag[5][4];
    #pragma unroll
    for (uint32_t kd = 0u; kd < 5u; ++kd) {
        const uint32_t ks = kd * 16u;
        q_frag[kd][0] = *reinterpret_cast<const uint32_t*>(&sm_qk[mr + grp][ks + 2u * tig]);
        q_frag[kd][1] = *reinterpret_cast<const uint32_t*>(&sm_qk[mr + grp + 8u][ks + 2u * tig]);
        q_frag[kd][2] = *reinterpret_cast<const uint32_t*>(&sm_qk[mr + grp][ks + 2u * tig + 8u]);
        q_frag[kd][3] = *reinterpret_cast<const uint32_t*>(&sm_qk[mr + grp + 8u][ks + 2u * tig + 8u]);
    }
    __syncthreads();

    float o_acc[9][4]; // 9 * 8 = 72 exact output dims!
    #pragma unroll
    for (int dt = 0; dt < 9; ++dt) {
        o_acc[dt][0] = 0.0f;
        o_acc[dt][1] = 0.0f;
        o_acc[dt][2] = 0.0f;
        o_acc[dt][3] = 0.0f;
    }
    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;

    for (uint32_t k0 = tile.w0; k0 < tile.w1; k0 += 32u) {
        const uint32_t nk = (tile.w1 - k0) < 32u ? (tile.w1 - k0) : 32u;
        // Load K[32, 80] and transpose V[32, 80] -> Vt[80, 32] (320 uint4s).
        for (uint32_t u = tid; u < 320u; u += 128u) {
            const uint32_t kj = u / 10u;
            const uint32_t c8 = (u - kj * 10u) * 8u;
            const uint4 kv = (kj < nk)
                ? *reinterpret_cast<const uint4*>(Kh + static_cast<uint64_t>(k0 + kj) * 80ull + c8)
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sm_qk[kj][c8]) = kv;

            const uint4 vv = (kj < nk)
                ? *reinterpret_cast<const uint4*>(Vh + static_cast<uint64_t>(k0 + kj) * 80ull + c8)
                : make_uint4(0u, 0u, 0u, 0u);
            const uint16_t* vb = reinterpret_cast<const uint16_t*>(&vv);
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                Vt[c8 + j][kj] = vb[j];
            }
        }
        __syncthreads();

        float s_acc[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s_acc[nt][0] = 0.0f;
            s_acc[nt][1] = 0.0f;
            s_acc[nt][2] = 0.0f;
            s_acc[nt][3] = 0.0f;
        }
        #pragma unroll
        for (uint32_t kd = 0u; kd < 5u; ++kd) {
            const uint32_t ks = kd * 16u;
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                const uint32_t kn = nt * 8u;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_qk[kn + grp][ks + 2u * tig]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_qk[kn + grp][ks + 2u * tig + 8u]);
                q4v_mma_bf16(s_acc[nt], q_frag[kd][0], q_frag[kd][1], q_frag[kd][2], q_frag[kd][3], b0, b1);
            }
        }

        float rmax0 = -INFINITY;
        float rmax1 = -INFINITY;
        #pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            const uint32_t kc0 = nt * 8u + 2u * tig;
            const uint32_t kc1 = kc0 + 1u;
            s_acc[nt][0] = (kc0 < nk) ? (s_acc[nt][0] * scale) : -INFINITY;
            s_acc[nt][1] = (kc1 < nk) ? (s_acc[nt][1] * scale) : -INFINITY;
            s_acc[nt][2] = (kc0 < nk) ? (s_acc[nt][2] * scale) : -INFINITY;
            s_acc[nt][3] = (kc1 < nk) ? (s_acc[nt][3] * scale) : -INFINITY;
            rmax0 = fmaxf(rmax0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
            rmax1 = fmaxf(rmax1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));

        const float m_new0 = fmaxf(m0, rmax0);
        const float m_new1 = fmaxf(m1, rmax1);
        const float alpha0 = (m0 == -INFINITY) ? 0.0f : __expf(m0 - m_new0);
        const float alpha1 = (m1 == -INFINITY) ? 0.0f : __expf(m1 - m_new1);
        m0 = m_new0;
        m1 = m_new1;
        l0 *= alpha0;
        l1 *= alpha1;

        #pragma unroll
        for (int dt = 0; dt < 9; ++dt) {
            o_acc[dt][0] *= alpha0;
            o_acc[dt][1] *= alpha0;
            o_acc[dt][2] *= alpha1;
            o_acc[dt][3] *= alpha1;
        }

        uint32_t p_frag[4][2];
        float rsum0 = 0.0f, rsum1 = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const float p00 = (s_acc[nt][0] == -INFINITY) ? 0.0f : __expf(s_acc[nt][0] - m_new0);
            const float p01 = (s_acc[nt][1] == -INFINITY) ? 0.0f : __expf(s_acc[nt][1] - m_new0);
            const float p10 = (s_acc[nt][2] == -INFINITY) ? 0.0f : __expf(s_acc[nt][2] - m_new1);
            const float p11 = (s_acc[nt][3] == -INFINITY) ? 0.0f : __expf(s_acc[nt][3] - m_new1);
            rsum0 += p00 + p01;
            rsum1 += p10 + p11;
            p_frag[nt][0] = static_cast<uint32_t>(q4v_f32_to_bf16(p00))
                | (static_cast<uint32_t>(q4v_f32_to_bf16(p01)) << 16);
            p_frag[nt][1] = static_cast<uint32_t>(q4v_f32_to_bf16(p10))
                | (static_cast<uint32_t>(q4v_f32_to_bf16(p11)) << 16);
        }
        rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 1);
        rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 2);
        rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 1);
        rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 2);
        l0 += rsum0;
        l1 += rsum1;

        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            const uint32_t pa0 = p_frag[kt * 2 + 0][0];
            const uint32_t pa1 = p_frag[kt * 2 + 0][1];
            const uint32_t pa2 = p_frag[kt * 2 + 1][0];
            const uint32_t pa3 = p_frag[kt * 2 + 1][1];
            const uint32_t ks = kt * 16u;
            #pragma unroll
            for (int dt = 0; dt < 9; ++dt) {
                const uint32_t dr = dt * 8u + grp;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&Vt[dr][ks + 2u * tig]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&Vt[dr][ks + 2u * tig + 8u]);
                q4v_mma_bf16(o_acc[dt], pa0, pa1, pa2, pa3, b0, b1);
            }
        }
        __syncthreads();
    }

    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const uint32_t qr0 = mr + grp;
    const uint32_t qr1 = qr0 + 8u;
    const uint32_t hidden = n_heads * 72u;

    #pragma unroll
    for (int dt = 0; dt < 9; ++dt) {
        const uint32_t dc0 = h * 72u + dt * 8u + 2u * tig;
        const uint32_t dc1 = dc0 + 1u;
        if (qr0 < nq) {
            const uint64_t row_off = static_cast<uint64_t>(tile.q0 + qr0) * hidden;
            out_bf16[row_off + dc0] = q4v_f32_to_bf16(o_acc[dt][0] * inv_l0);
            out_bf16[row_off + dc1] = q4v_f32_to_bf16(o_acc[dt][1] * inv_l0);
        }
        if (qr1 < nq) {
            const uint64_t row_off = static_cast<uint64_t>(tile.q0 + qr1) * hidden;
            out_bf16[row_off + dc0] = q4v_f32_to_bf16(o_acc[dt][2] * inv_l1);
            out_bf16[row_off + dc1] = q4v_f32_to_bf16(o_acc[dt][3] * inv_l1);
        }
    }
}

// 6b. BF16 Tensor-Core Online-Softmax FlashAttention-2 (head_dim=64 exact, Qwen3.5 / SenseNova-4B ViT)
__global__ void __launch_bounds__(128) q4v_attn_flash64_bf16_kernel(
    const uint16_t* __restrict__ Q,
    const uint16_t* __restrict__ K,
    const uint16_t* __restrict__ V,
    const Q4vAttnTile* __restrict__ tiles,
    uint16_t* __restrict__ out_bf16, // [n_patches, n_heads * 64]
    uint32_t n_patches,
    uint32_t n_heads,
    float scale
) {
    __shared__ __align__(16) uint16_t sm_qk[64][72];
    __shared__ __align__(16) uint16_t Vt[64][36];

    const Q4vAttnTile tile = tiles[blockIdx.x];
    const uint32_t h = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t grp = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint32_t mr = warp * 16u;

    const uint64_t h_off = static_cast<uint64_t>(h) * n_patches * 64ull;
    const uint16_t* Qh = Q + h_off;
    const uint16_t* Kh = K + h_off;
    const uint16_t* Vh = V + h_off;

    const uint32_t nq = (tile.w1 - tile.q0) < 64u ? (tile.w1 - tile.q0) : 64u;
    // Load Q[64, 64] = 512 uint4s (4 iterations of 128 threads).
    for (uint32_t u = tid; u < 512u; u += 128u) {
        const uint32_t qr = u >> 3;
        const uint32_t c8 = (u & 7u) * 8u;
        *reinterpret_cast<uint4*>(&sm_qk[qr][c8]) = (qr < nq)
            ? *reinterpret_cast<const uint4*>(Qh + static_cast<uint64_t>(tile.q0 + qr) * 64ull + c8)
            : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    uint32_t q_frag[4][4];
    #pragma unroll
    for (uint32_t kd = 0u; kd < 4u; ++kd) {
        const uint32_t ks = kd * 16u;
        q_frag[kd][0] = *reinterpret_cast<const uint32_t*>(&sm_qk[mr + grp][ks + 2u * tig]);
        q_frag[kd][1] = *reinterpret_cast<const uint32_t*>(&sm_qk[mr + grp + 8u][ks + 2u * tig]);
        q_frag[kd][2] = *reinterpret_cast<const uint32_t*>(&sm_qk[mr + grp][ks + 2u * tig + 8u]);
        q_frag[kd][3] = *reinterpret_cast<const uint32_t*>(&sm_qk[mr + grp + 8u][ks + 2u * tig + 8u]);
    }
    __syncthreads();

    float o_acc[8][4]; // 8 * 8 = 64 exact output dims!
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        o_acc[dt][0] = 0.0f;
        o_acc[dt][1] = 0.0f;
        o_acc[dt][2] = 0.0f;
        o_acc[dt][3] = 0.0f;
    }
    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;

    for (uint32_t k0 = tile.w0; k0 < tile.w1; k0 += 32u) {
        const uint32_t nk = (tile.w1 - k0) < 32u ? (tile.w1 - k0) : 32u;
        // Load K[32, 64] and transpose V[32, 64] -> Vt[64, 32] (256 uint4s).
        for (uint32_t u = tid; u < 256u; u += 128u) {
            const uint32_t kj = u >> 3;
            const uint32_t c8 = (u & 7u) * 8u;
            const uint4 kv = (kj < nk)
                ? *reinterpret_cast<const uint4*>(Kh + static_cast<uint64_t>(k0 + kj) * 64ull + c8)
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sm_qk[kj][c8]) = kv;

            const uint4 vv = (kj < nk)
                ? *reinterpret_cast<const uint4*>(Vh + static_cast<uint64_t>(k0 + kj) * 64ull + c8)
                : make_uint4(0u, 0u, 0u, 0u);
            const uint16_t* vb = reinterpret_cast<const uint16_t*>(&vv);
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                Vt[c8 + j][kj] = vb[j];
            }
        }
        __syncthreads();

        float s_acc[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s_acc[nt][0] = 0.0f;
            s_acc[nt][1] = 0.0f;
            s_acc[nt][2] = 0.0f;
            s_acc[nt][3] = 0.0f;
        }
        #pragma unroll
        for (uint32_t kd = 0u; kd < 4u; ++kd) {
            const uint32_t ks = kd * 16u;
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                const uint32_t kn = nt * 8u;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_qk[kn + grp][ks + 2u * tig]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_qk[kn + grp][ks + 2u * tig + 8u]);
                q4v_mma_bf16(s_acc[nt], q_frag[kd][0], q_frag[kd][1], q_frag[kd][2], q_frag[kd][3], b0, b1);
            }
        }

        float rmax0 = -INFINITY;
        float rmax1 = -INFINITY;
        #pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            const uint32_t kc0 = nt * 8u + 2u * tig;
            const uint32_t kc1 = kc0 + 1u;
            s_acc[nt][0] = (kc0 < nk) ? (s_acc[nt][0] * scale) : -INFINITY;
            s_acc[nt][1] = (kc1 < nk) ? (s_acc[nt][1] * scale) : -INFINITY;
            s_acc[nt][2] = (kc0 < nk) ? (s_acc[nt][2] * scale) : -INFINITY;
            s_acc[nt][3] = (kc1 < nk) ? (s_acc[nt][3] * scale) : -INFINITY;
            rmax0 = fmaxf(rmax0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
            rmax1 = fmaxf(rmax1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));

        const float m_new0 = fmaxf(m0, rmax0);
        const float m_new1 = fmaxf(m1, rmax1);
        const float alpha0 = (m0 == -INFINITY) ? 0.0f : __expf(m0 - m_new0);
        const float alpha1 = (m1 == -INFINITY) ? 0.0f : __expf(m1 - m_new1);
        m0 = m_new0;
        m1 = m_new1;
        l0 *= alpha0;
        l1 *= alpha1;

        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            o_acc[dt][0] *= alpha0;
            o_acc[dt][1] *= alpha0;
            o_acc[dt][2] *= alpha1;
            o_acc[dt][3] *= alpha1;
        }

        uint32_t p_frag[4][2];
        float rsum0 = 0.0f, rsum1 = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const float p00 = (s_acc[nt][0] == -INFINITY) ? 0.0f : __expf(s_acc[nt][0] - m_new0);
            const float p01 = (s_acc[nt][1] == -INFINITY) ? 0.0f : __expf(s_acc[nt][1] - m_new0);
            const float p10 = (s_acc[nt][2] == -INFINITY) ? 0.0f : __expf(s_acc[nt][2] - m_new1);
            const float p11 = (s_acc[nt][3] == -INFINITY) ? 0.0f : __expf(s_acc[nt][3] - m_new1);
            rsum0 += p00 + p01;
            rsum1 += p10 + p11;
            p_frag[nt][0] = static_cast<uint32_t>(q4v_f32_to_bf16(p00))
                | (static_cast<uint32_t>(q4v_f32_to_bf16(p01)) << 16);
            p_frag[nt][1] = static_cast<uint32_t>(q4v_f32_to_bf16(p10))
                | (static_cast<uint32_t>(q4v_f32_to_bf16(p11)) << 16);
        }
        rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 1);
        rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 2);
        rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 1);
        rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 2);
        l0 += rsum0;
        l1 += rsum1;

        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            const uint32_t pa0 = p_frag[kt * 2 + 0][0];
            const uint32_t pa1 = p_frag[kt * 2 + 0][1];
            const uint32_t pa2 = p_frag[kt * 2 + 1][0];
            const uint32_t pa3 = p_frag[kt * 2 + 1][1];
            const uint32_t ks = kt * 16u;
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const uint32_t dr = dt * 8u + grp;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&Vt[dr][ks + 2u * tig]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&Vt[dr][ks + 2u * tig + 8u]);
                q4v_mma_bf16(o_acc[dt], pa0, pa1, pa2, pa3, b0, b1);
            }
        }
        __syncthreads();
    }

    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const uint32_t qr0 = mr + grp;
    const uint32_t qr1 = qr0 + 8u;
    const uint32_t hidden = n_heads * 64u;

    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        const uint32_t dc0 = h * 64u + dt * 8u + 2u * tig;
        const uint32_t dc1 = dc0 + 1u;
        if (qr0 < nq) {
            const uint64_t row_off = static_cast<uint64_t>(tile.q0 + qr0) * hidden;
            out_bf16[row_off + dc0] = q4v_f32_to_bf16(o_acc[dt][0] * inv_l0);
            out_bf16[row_off + dc1] = q4v_f32_to_bf16(o_acc[dt][1] * inv_l0);
        }
        if (qr1 < nq) {
            const uint64_t row_off = static_cast<uint64_t>(tile.q0 + qr1) * hidden;
            out_bf16[row_off + dc0] = q4v_f32_to_bf16(o_acc[dt][2] * inv_l1);
            out_bf16[row_off + dc1] = q4v_f32_to_bf16(o_acc[dt][3] * inv_l1);
        }
    }
}

struct Q4VisLayerWeights {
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
    uint16_t* ffn_up_w = nullptr;
    uint8_t* ffn_up_w_fp8 = nullptr;
    float* ffn_up_w_sc = nullptr;
    float* ffn_up_b = nullptr;
    uint16_t* ffn_dn_w = nullptr;
    uint8_t* ffn_dn_w_fp8 = nullptr;
    float* ffn_dn_w_sc = nullptr;
    float* ffn_dn_b = nullptr;
};

} // namespace

struct Q4VisContext {
    Q4VisDesc d;
    bool use_fp8 = false;
    cudaStream_t stream = nullptr;
    cudaEvent_t done_ev = nullptr;
    Q4vArena w_arena;
    Q4vArena ws_arena;

    uint16_t* patch_static_w = nullptr;
    uint16_t* patch_t0_w = nullptr;
    uint16_t* patch_t1_w = nullptr;
    float* patch_b = nullptr;
    float* pos_table = nullptr;
    std::vector<Q4VisLayerWeights> layers;
    float* post_ln_w = nullptr;
    float* post_ln_b = nullptr;
    uint16_t* mm0_w = nullptr;
    float* mm0_b = nullptr;
    uint16_t* mm2_w = nullptr;
    float* mm2_b = nullptr;

    // Reusable device workspace
    uint8_t* rgb_buf = nullptr;
    size_t rgb_cap = 0;
    uint16_t* patch_bf16 = nullptr;      // [max_patches, 768]
    uint16_t* patch_t1_bf16 = nullptr;   // [max_patches, 768]
    int32_t* pos_yx = nullptr;           // [max_patches * 2]
    float* h = nullptr;                  // [max_patches, hidden]
    uint16_t* norm_bf16 = nullptr;       // [max_patches, hidden]
    uint8_t* act_fp8 = nullptr;          // [max_patches, max(hidden, ff_pad)]
    float* act_scale = nullptr;          // [max_patches]
    float* qkv_f32 = nullptr;            // [max_patches, 3 * hidden]
    uint16_t* Q = nullptr;               // [n_heads, max_patches, 80]
    uint16_t* K = nullptr;               // [n_heads, max_patches, 80]
    uint16_t* V = nullptr;               // [n_heads, max_patches, 80]
    uint16_t* attn_out_bf16 = nullptr;   // [max_patches, hidden]
    uint16_t* ff_mid_bf16 = nullptr;     // [max_patches, ff_pad]
    uint16_t* mm0_bf16 = nullptr;        // [max_merged, proj_dim]
    float* out_f32 = nullptr;            // [max_merged, llm_dim]
    Q4vAttnTile* tiles_dev = nullptr;
    size_t tiles_cap = 0;

    cudaError_t ensure_rgb(size_t bytes) {
        if (bytes <= rgb_cap) return cudaSuccess;
        if (rgb_buf) cudaFree(rgb_buf);
        rgb_buf = nullptr;
        rgb_cap = 0;
        Q4V_TRY(cudaMalloc(&rgb_buf, bytes));
        rgb_cap = bytes;
        return cudaSuccess;
    }

    cudaError_t ensure_tiles(size_t count) {
        if (count <= tiles_cap) return cudaSuccess;
        if (tiles_dev) cudaFree(tiles_dev);
        tiles_dev = nullptr;
        tiles_cap = 0;
        Q4V_TRY(cudaMalloc(&tiles_dev, count * sizeof(Q4vAttnTile)));
        tiles_cap = count;
        return cudaSuccess;
    }

    ~Q4VisContext() {
        if (rgb_buf) cudaFree(rgb_buf);
        if (tiles_dev) cudaFree(tiles_dev);
        ws_arena.release();
        w_arena.release();
        if (done_ev) cudaEventDestroy(done_ev);
        if (stream) cudaStreamDestroy(stream);
    }
};

extern "C" {

int32_t loopy_q4v_create(Q4VisContext** out, const Q4VisDesc* desc) {
    if (!out || !desc) return cudaErrorInvalidValue;
    if ((desc->head_dim != 72u && desc->head_dim != 64u) || (desc->hidden % 64u) != 0u || (desc->ff_pad % 64u) != 0u
        || (desc->proj_dim % 64u) != 0u || (desc->llm_dim % 64u) != 0u) {
        return cudaErrorInvalidValue;
    }
    Q4VisContext* ctx = new (std::nothrow) Q4VisContext();
    if (!ctx) return cudaErrorMemoryAllocation;
    ctx->d = *desc;
    ctx->layers.resize(desc->n_layers);

    int dev_id = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&dev_id) == cudaSuccess && cudaGetDeviceProperties(&prop, dev_id) == cudaSuccess) {
        const int sm = prop.major * 10 + prop.minor;
        const char* env_fp8 = getenv("LOOPY_QWEN4_VIT_FP8");
        if (sm >= 89 && (env_fp8 == nullptr || strcmp(env_fp8, "0") != 0)) {
            ctx->use_fp8 = true;
        }
    }

    cudaError_t e = cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking);
    if (e != cudaSuccess) { delete ctx; return e; }
    e = cudaEventCreateWithFlags(&ctx->done_ev, cudaEventDisableTiming);
    if (e != cudaSuccess) { delete ctx; return e; }

    const uint64_t mp = desc->max_patches;
    const uint64_t mm = mp / (desc->merge_size * desc->merge_size);
    const uint64_t fp8_cols = (desc->ff_pad > desc->hidden) ? desc->ff_pad : desc->hidden;
    auto alloc_ws = [&]() -> cudaError_t {
        Q4V_TRY(ctx->ws_arena.alloc(&ctx->patch_bf16, mp * 768ull));
        Q4V_TRY(ctx->ws_arena.alloc(&ctx->patch_t1_bf16, mp * 768ull));
        Q4V_TRY(ctx->ws_arena.alloc(&ctx->pos_yx, mp * 2ull));
        Q4V_TRY(ctx->ws_arena.alloc(&ctx->h, mp * desc->hidden));
        Q4V_TRY(ctx->ws_arena.alloc(&ctx->norm_bf16, mp * desc->hidden));
        if (ctx->use_fp8) {
            Q4V_TRY(ctx->ws_arena.alloc(&ctx->act_fp8, mp * fp8_cols));
            Q4V_TRY(ctx->ws_arena.alloc(&ctx->act_scale, mp));
        }
        Q4V_TRY(ctx->ws_arena.alloc(&ctx->qkv_f32, mp * 3ull * desc->hidden));
        const uint64_t hd_pad = (desc->head_dim == 64u) ? 64ull : 80ull;
        Q4V_TRY(ctx->ws_arena.alloc(&ctx->Q, static_cast<uint64_t>(desc->n_heads) * mp * hd_pad));
        Q4V_TRY(ctx->ws_arena.alloc(&ctx->K, static_cast<uint64_t>(desc->n_heads) * mp * hd_pad));
        Q4V_TRY(ctx->ws_arena.alloc(&ctx->V, static_cast<uint64_t>(desc->n_heads) * mp * hd_pad));
        Q4V_TRY(ctx->ws_arena.alloc(&ctx->attn_out_bf16, mp * desc->hidden));
        Q4V_TRY(ctx->ws_arena.alloc(&ctx->ff_mid_bf16, mp * desc->ff_pad));
        Q4V_TRY(ctx->ws_arena.alloc(&ctx->mm0_bf16, mm * desc->proj_dim));
        Q4V_TRY(ctx->ws_arena.alloc(&ctx->out_f32, mm * desc->llm_dim));
        return cudaSuccess;
    };
    e = alloc_ws();
    if (e != cudaSuccess) { delete ctx; return e; }

    *out = ctx;
    return cudaSuccess;
}

void loopy_q4v_destroy(Q4VisContext* ctx) {
    delete ctx;
}

uint64_t loopy_q4v_vram_bytes(const Q4VisContext* ctx) {
    if (!ctx) return 0;
    return ctx->w_arena.bytes + ctx->ws_arena.bytes + ctx->rgb_cap + ctx->tiles_cap * sizeof(Q4vAttnTile);
}

int32_t loopy_q4v_upload_bf16(
    Q4VisContext* ctx, uint32_t kind, uint32_t layer, const uint16_t* data, uint64_t count
) {
    if (!ctx || !data) return cudaErrorInvalidValue;
    auto upload_fp8_quantized = [&](uint8_t** dst_fp8, float** dst_sc, uint32_t rows, uint32_t cols) -> cudaError_t {
        if (static_cast<uint64_t>(rows) * cols != count) return cudaErrorInvalidValue;
        uint16_t* tmp_bf16 = nullptr;
        Q4V_TRY(cudaMalloc(&tmp_bf16, static_cast<size_t>(count * sizeof(uint16_t))));
        cudaError_t e = cudaMemcpy(tmp_bf16, data, static_cast<size_t>(count * sizeof(uint16_t)), cudaMemcpyHostToDevice);
        if (e == cudaSuccess) e = ctx->w_arena.alloc(dst_fp8, count);
        if (e == cudaSuccess) e = ctx->w_arena.alloc(dst_sc, rows);
        if (e == cudaSuccess) {
            q4v_quant_bf16_to_fp8_rows_kernel<<<rows, 256, 0, ctx->stream>>>(
                tmp_bf16, *dst_fp8, *dst_sc, rows, cols
            );
            e = cudaStreamSynchronize(ctx->stream);
        }
        cudaFree(tmp_bf16);
        return e;
    };
    uint16_t** dst = nullptr;
    switch (kind) {
        case Q4V_MAT_PATCH_STATIC: dst = &ctx->patch_static_w; break;
        case Q4V_MAT_PATCH_T0:     dst = &ctx->patch_t0_w; break;
        case Q4V_MAT_PATCH_T1:     dst = &ctx->patch_t1_w; break;
        case Q4V_MAT_MM0:          dst = &ctx->mm0_w; break;
        case Q4V_MAT_MM2:          dst = &ctx->mm2_w; break;
        default:
            if (layer >= ctx->d.n_layers) return cudaErrorInvalidValue;
            if (ctx->use_fp8) {
                switch (kind) {
                    case Q4V_MAT_QKV:
                        return upload_fp8_quantized(&ctx->layers[layer].qkv_w_fp8, &ctx->layers[layer].qkv_w_sc, 3u * ctx->d.hidden, ctx->d.hidden);
                    case Q4V_MAT_OUT:
                        return upload_fp8_quantized(&ctx->layers[layer].out_w_fp8, &ctx->layers[layer].out_w_sc, ctx->d.hidden, ctx->d.hidden);
                    case Q4V_MAT_FFN_UP:
                        return upload_fp8_quantized(&ctx->layers[layer].ffn_up_w_fp8, &ctx->layers[layer].ffn_up_w_sc, ctx->d.ff_pad, ctx->d.hidden);
                    case Q4V_MAT_FFN_DN:
                        return upload_fp8_quantized(&ctx->layers[layer].ffn_dn_w_fp8, &ctx->layers[layer].ffn_dn_w_sc, ctx->d.hidden, ctx->d.ff_pad);
                    default: return cudaErrorInvalidValue;
                }
            }
            switch (kind) {
                case Q4V_MAT_QKV:    dst = &ctx->layers[layer].qkv_w; break;
                case Q4V_MAT_OUT:    dst = &ctx->layers[layer].out_w; break;
                case Q4V_MAT_FFN_UP: dst = &ctx->layers[layer].ffn_up_w; break;
                case Q4V_MAT_FFN_DN: dst = &ctx->layers[layer].ffn_dn_w; break;
                default: return cudaErrorInvalidValue;
            }
            break;
    }
    return ctx->w_arena.upload(dst, data, count);
}

int32_t loopy_q4v_upload_f32(
    Q4VisContext* ctx, uint32_t kind, uint32_t layer, const float* data, uint64_t count
) {
    if (!ctx || !data) return cudaErrorInvalidValue;
    float** dst = nullptr;
    switch (kind) {
        case Q4V_F32_PATCH_B:   dst = &ctx->patch_b; break;
        case Q4V_F32_POS_TABLE: dst = &ctx->pos_table; break;
        case Q4V_F32_POST_LN_W: dst = &ctx->post_ln_w; break;
        case Q4V_F32_POST_LN_B: dst = &ctx->post_ln_b; break;
        case Q4V_F32_MM0_B:     dst = &ctx->mm0_b; break;
        case Q4V_F32_MM2_B:     dst = &ctx->mm2_b; break;
        default:
            if (layer >= ctx->d.n_layers) return cudaErrorInvalidValue;
            switch (kind) {
                case Q4V_F32_LN1_W:    dst = &ctx->layers[layer].ln1_w; break;
                case Q4V_F32_LN1_B:    dst = &ctx->layers[layer].ln1_b; break;
                case Q4V_F32_QKV_B:    dst = &ctx->layers[layer].qkv_b; break;
                case Q4V_F32_OUT_B:    dst = &ctx->layers[layer].out_b; break;
                case Q4V_F32_LN2_W:    dst = &ctx->layers[layer].ln2_w; break;
                case Q4V_F32_LN2_B:    dst = &ctx->layers[layer].ln2_b; break;
                case Q4V_F32_FFN_UP_B: dst = &ctx->layers[layer].ffn_up_b; break;
                case Q4V_F32_FFN_DN_B: dst = &ctx->layers[layer].ffn_dn_b; break;
                default: return cudaErrorInvalidValue;
            }
            break;
    }
    return ctx->w_arena.upload(dst, data, count);
}

static int32_t q4v_encode_batch_device_impl(
    Q4VisContext* ctx,
    const Q4VisBatchItem* items,
    uint32_t n_items,
    float* dst_dev_f32,
    uint32_t* out_total_merged
) {
    if (!ctx || !items || n_items == 0u) return cudaErrorInvalidValue;

    uint32_t total_patches = 0u;
    size_t max_rgb_bytes = 0u;
    for (uint32_t i = 0u; i < n_items; ++i) {
        if (!items[i].rgb_t0 || items[i].grid_h == 0u || items[i].grid_w == 0u
            || (items[i].grid_h & 1u) != 0u || (items[i].grid_w & 1u) != 0u) {
            return cudaErrorInvalidValue;
        }
        total_patches += items[i].grid_h * items[i].grid_w;
        const size_t rb = static_cast<size_t>(items[i].orig_h) * items[i].orig_w * 3u;
        if (rb > max_rgb_bytes) max_rgb_bytes = rb;
    }
    if (total_patches == 0u || total_patches > ctx->d.max_patches) {
        return cudaErrorInvalidValue;
    }
    Q4V_TRY(ctx->ensure_rgb(max_rgb_bytes));

    const cudaStream_t s = ctx->stream;
    const uint32_t H = ctx->d.hidden;

    // 1. Per-item GPU bicubic patchify + Conv3d patch projection + 2D bilinear pos_emb add.
    std::vector<Q4vAttnTile> tiles;
    uint32_t patch_off = 0u;
    for (uint32_t i = 0u; i < n_items; ++i) {
        const auto& it = items[i];
        const uint32_t np = it.grid_h * it.grid_w;
        const size_t rb = static_cast<size_t>(it.orig_h) * it.orig_w * 3u;

        // Frame t0
        Q4V_TRY(cudaMemcpyAsync(ctx->rgb_buf, it.rgb_t0, rb, cudaMemcpyHostToDevice, s));
        q4v_bicubic_patchify_kernel<<<np, 256, 0, s>>>(
            ctx->rgb_buf, it.orig_h, it.orig_w, it.grid_h, it.grid_w,
            ctx->patch_bf16 + static_cast<uint64_t>(patch_off) * 768ull,
            ctx->pos_yx + static_cast<uint64_t>(patch_off) * 2ull
        );

        float* h_seg = ctx->h + static_cast<uint64_t>(patch_off) * H;
        if (it.rgb_t1 == nullptr) {
            // Static image: h = (W_p0 + W_p1) @ patch + patch_b
            launch_q4v_gemm(
                s, ctx->patch_bf16 + static_cast<uint64_t>(patch_off) * 768ull,
                ctx->patch_static_w, ctx->patch_b, nullptr, h_seg, nullptr, np, H, 768u, 0u
            );
        } else {
            // 2-frame video tubelet: h = W_p0 @ patch_t0 + patch_b + W_p1 @ patch_t1
            launch_q4v_gemm(
                s, ctx->patch_bf16 + static_cast<uint64_t>(patch_off) * 768ull,
                ctx->patch_t0_w, ctx->patch_b, nullptr, h_seg, nullptr, np, H, 768u, 0u
            );
            Q4V_TRY(cudaMemcpyAsync(ctx->rgb_buf, it.rgb_t1, rb, cudaMemcpyHostToDevice, s));
            q4v_bicubic_patchify_kernel<<<np, 256, 0, s>>>(
                ctx->rgb_buf, it.orig_h, it.orig_w, it.grid_h, it.grid_w,
                ctx->patch_t1_bf16 + static_cast<uint64_t>(patch_off) * 768ull,
                nullptr
            );
            launch_q4v_gemm(
                s, ctx->patch_t1_bf16 + static_cast<uint64_t>(patch_off) * 768ull,
                ctx->patch_t1_w, nullptr, h_seg, h_seg, nullptr, np, H, 768u, 2u
            );
        }

        // Add bilinear-interpolated 2D position embedding (align_corners=True)
        q4v_add_pos_emb_bilinear_kernel<<<np, 256, 0, s>>>(
            h_seg, ctx->pos_table, ctx->pos_yx + static_cast<uint64_t>(patch_off) * 2ull,
            np, it.grid_h, it.grid_w, ctx->d.pos_grid, H
        );

        // Build full-attention FA2 tiles for this image/frame-pair segment [w0, w1)
        const uint32_t w0 = patch_off;
        const uint32_t w1 = patch_off + np;
        for (uint32_t q0 = w0; q0 < w1; q0 += 64u) {
            tiles.push_back(Q4vAttnTile{w0, w1, q0});
        }
        patch_off += np;
    }

    Q4V_TRY(ctx->ensure_tiles(tiles.size()));
    Q4V_TRY(cudaMemcpyAsync(
        ctx->tiles_dev, tiles.data(), tiles.size() * sizeof(Q4vAttnTile), cudaMemcpyHostToDevice, s
    ));

    // 2. 27-layer full-attention Tensor-Core ViT (FP8 E4M3 on sm_89/90/120a, BF16 on sm_80/86)
    const float attn_scale = 1.0f / sqrtf(static_cast<float>(ctx->d.head_dim));
    const dim3 qkv_grid(total_patches, ctx->d.n_heads);
    const dim3 fa_grid(static_cast<uint32_t>(tiles.size()), ctx->d.n_heads);

    for (uint32_t il = 0u; il < ctx->d.n_layers; ++il) {
        const auto& lw = ctx->layers[il];
        if (ctx->use_fp8) {
            q4v_layernorm_fp8_kernel<<<total_patches, 256, 0, s>>>(
                ctx->h, lw.ln1_w, lw.ln1_b, ctx->act_fp8, ctx->act_scale, total_patches, H, ctx->d.ln_eps
            );
            launch_q4v_gemm_fp8(
                s, ctx->act_fp8, ctx->act_scale, lw.qkv_w_fp8, lw.qkv_w_sc, lw.qkv_b, nullptr,
                ctx->qkv_f32, nullptr, total_patches, 3u * H, H, 0u
            );
            if (ctx->d.head_dim == 64u) {
                q4v_split_qkv_rope64_kernel<<<qkv_grid, 32, 0, s>>>(
                    ctx->qkv_f32, ctx->pos_yx, ctx->Q, ctx->K, ctx->V,
                    total_patches, ctx->d.n_heads, ctx->d.rope_theta
                );
                q4v_attn_flash64_bf16_kernel<<<fa_grid, 128, 0, s>>>(
                    ctx->Q, ctx->K, ctx->V, ctx->tiles_dev, ctx->attn_out_bf16,
                    total_patches, ctx->d.n_heads, attn_scale
                );
            } else {
                q4v_split_qkv_rope72_kernel<<<qkv_grid, 40, 0, s>>>(
                    ctx->qkv_f32, ctx->pos_yx, ctx->Q, ctx->K, ctx->V,
                    total_patches, ctx->d.n_heads, ctx->d.rope_theta
                );
                q4v_attn_flash72_bf16_kernel<<<fa_grid, 128, 0, s>>>(
                    ctx->Q, ctx->K, ctx->V, ctx->tiles_dev, ctx->attn_out_bf16,
                    total_patches, ctx->d.n_heads, attn_scale
                );
            }
            q4v_quant_bf16_to_fp8_rows_kernel<<<total_patches, 256, 0, s>>>(
                ctx->attn_out_bf16, ctx->act_fp8, ctx->act_scale, total_patches, H
            );
            launch_q4v_gemm_fp8(
                s, ctx->act_fp8, ctx->act_scale, lw.out_w_fp8, lw.out_w_sc, lw.out_b, ctx->h,
                ctx->h, nullptr, total_patches, H, H, 2u
            );

            q4v_layernorm_fp8_kernel<<<total_patches, 256, 0, s>>>(
                ctx->h, lw.ln2_w, lw.ln2_b, ctx->act_fp8, ctx->act_scale, total_patches, H, ctx->d.ln_eps
            );
            launch_q4v_gemm_fp8(
                s, ctx->act_fp8, ctx->act_scale, lw.ffn_up_w_fp8, lw.ffn_up_w_sc, lw.ffn_up_b, nullptr,
                nullptr, ctx->ff_mid_bf16, total_patches, ctx->d.ff_pad, H, 1u
            );
            q4v_quant_bf16_to_fp8_rows_kernel<<<total_patches, 256, 0, s>>>(
                ctx->ff_mid_bf16, ctx->act_fp8, ctx->act_scale, total_patches, ctx->d.ff_pad
            );
            launch_q4v_gemm_fp8(
                s, ctx->act_fp8, ctx->act_scale, lw.ffn_dn_w_fp8, lw.ffn_dn_w_sc, lw.ffn_dn_b, ctx->h,
                ctx->h, nullptr, total_patches, H, ctx->d.ff_pad, 2u
            );
        } else {
            q4v_layernorm_bf16_kernel<<<total_patches, 256, 0, s>>>(
                ctx->h, lw.ln1_w, lw.ln1_b, ctx->norm_bf16, total_patches, H, ctx->d.ln_eps
            );
            launch_q4v_gemm(
                s, ctx->norm_bf16, lw.qkv_w, lw.qkv_b, nullptr, ctx->qkv_f32, nullptr,
                total_patches, 3u * H, H, 0u
            );
            if (ctx->d.head_dim == 64u) {
                q4v_split_qkv_rope64_kernel<<<qkv_grid, 32, 0, s>>>(
                    ctx->qkv_f32, ctx->pos_yx, ctx->Q, ctx->K, ctx->V,
                    total_patches, ctx->d.n_heads, ctx->d.rope_theta
                );
                q4v_attn_flash64_bf16_kernel<<<fa_grid, 128, 0, s>>>(
                    ctx->Q, ctx->K, ctx->V, ctx->tiles_dev, ctx->attn_out_bf16,
                    total_patches, ctx->d.n_heads, attn_scale
                );
            } else {
                q4v_split_qkv_rope72_kernel<<<qkv_grid, 40, 0, s>>>(
                    ctx->qkv_f32, ctx->pos_yx, ctx->Q, ctx->K, ctx->V,
                    total_patches, ctx->d.n_heads, ctx->d.rope_theta
                );
                q4v_attn_flash72_bf16_kernel<<<fa_grid, 128, 0, s>>>(
                    ctx->Q, ctx->K, ctx->V, ctx->tiles_dev, ctx->attn_out_bf16,
                    total_patches, ctx->d.n_heads, attn_scale
                );
            }
            launch_q4v_gemm(
                s, ctx->attn_out_bf16, lw.out_w, lw.out_b, ctx->h, ctx->h, nullptr,
                total_patches, H, H, 2u
            );

            q4v_layernorm_bf16_kernel<<<total_patches, 256, 0, s>>>(
                ctx->h, lw.ln2_w, lw.ln2_b, ctx->norm_bf16, total_patches, H, ctx->d.ln_eps
            );
            launch_q4v_gemm(
                s, ctx->norm_bf16, lw.ffn_up_w, lw.ffn_up_b, nullptr, nullptr, ctx->ff_mid_bf16,
                total_patches, ctx->d.ff_pad, H, 1u
            );
            launch_q4v_gemm(
                s, ctx->ff_mid_bf16, lw.ffn_dn_w, lw.ffn_dn_b, ctx->h, ctx->h, nullptr,
                total_patches, H, ctx->d.ff_pad, 2u
            );
        }
    }

    // 3. Post-LayerNorm + zero-copy 2x2 spatial merge ([total_patches, 1152] -> [n_merged, 4608])
    //    + mm.0 (gelu_pytorch_tanh) + mm.2 (-> [n_merged, llm_dim] F32 directly into dst_dev_f32!)
    q4v_layernorm_bf16_kernel<<<total_patches, 256, 0, s>>>(
        ctx->h, ctx->post_ln_w, ctx->post_ln_b, ctx->norm_bf16, total_patches, H, ctx->d.ln_eps
    );
    const uint32_t total_merged = total_patches / 4u;
    launch_q4v_gemm(
        s, ctx->norm_bf16, ctx->mm0_w, ctx->mm0_b, nullptr, nullptr, ctx->mm0_bf16,
        total_merged, ctx->d.proj_dim, ctx->d.proj_dim, 1u
    );
    float* mm2_out = (dst_dev_f32 != nullptr) ? dst_dev_f32 : ctx->out_f32;
    launch_q4v_gemm(
        s, ctx->mm0_bf16, ctx->mm2_w, ctx->mm2_b, nullptr, mm2_out, nullptr,
        total_merged, ctx->d.llm_dim, ctx->d.proj_dim, 0u
    );
    if (out_total_merged != nullptr) {
        *out_total_merged = total_merged;
    }
    return cudaSuccess;
}

int32_t loopy_q4v_encode_batch(
    Q4VisContext* ctx,
    const Q4VisBatchItem* items,
    uint32_t n_items,
    float* out_embeds_f32
) {
    if (!out_embeds_f32) return cudaErrorInvalidValue;
    uint32_t total_merged = 0u;
    int32_t rc = q4v_encode_batch_device_impl(ctx, items, n_items, nullptr, &total_merged);
    if (rc != cudaSuccess) return rc;
    const size_t out_bytes = static_cast<size_t>(total_merged) * ctx->d.llm_dim * sizeof(float);
    Q4V_TRY(cudaMemcpyAsync(out_embeds_f32, ctx->out_f32, out_bytes, cudaMemcpyDeviceToHost, ctx->stream));
    Q4V_TRY(cudaStreamSynchronize(ctx->stream));
    return cudaSuccess;
}

int32_t loopy_q4v_encode_batch_to_device(
    Q4VisContext* ctx,
    const Q4VisBatchItem* items,
    uint32_t n_items,
    uint64_t dst_dev_f32,
    uint64_t dst_stream
) {
    if (!ctx || dst_dev_f32 == 0ULL) return cudaErrorInvalidValue;
    cudaStream_t dst_st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(dst_stream));
    if (dst_st != ctx->stream) {
        Q4V_TRY(cudaEventRecord(ctx->done_ev, dst_st));
        Q4V_TRY(cudaStreamWaitEvent(ctx->stream, ctx->done_ev, 0));
    }
    uint32_t total_merged = 0u;
    int32_t rc = q4v_encode_batch_device_impl(
        ctx,
        items,
        n_items,
        reinterpret_cast<float*>(static_cast<uintptr_t>(dst_dev_f32)),
        &total_merged
    );
    if (rc != cudaSuccess) return rc;
    // Note: RGB frames in `items` live in temporary host Vecs that may drop on return from
    // `encode_batch_to_device`, whereas all 27 ViT layers + mm.0/mm.2 execute asynchronously
    // after the initial H2D RGB uploads. Wait on a lightweight event after the RGB H2D stage
    // OR let `ctx->stream` join `dst_st` via event while keeping RGB alive if needed:
    // synchronizing `ctx->stream` ONLY when `n_items > 1` (`rgb_buf` reused across items) would
    // still drop `items[0]`'s host RGB if `cudaMemcpyAsync` used pageable memory (pageable H2D
    // in CUDA runtime already stages synchronously into driver pinned DMA buffer before returning!).
    if (dst_st != ctx->stream) {
        Q4V_TRY(cudaEventRecord(ctx->done_ev, ctx->stream));
        Q4V_TRY(cudaStreamWaitEvent(dst_st, ctx->done_ev, 0));
    }
    return cudaSuccess;
}

} // extern "C"
