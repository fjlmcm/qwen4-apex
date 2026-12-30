// Qwen3.5 Dense / SenseNova-Decision-4B Packed Ragged Batch CUDA Kernels.
// Zero-KV-cache, zero-GDN-state single-shot decision forward pass supporting
// C = 1..128+ concurrent packed requests, 2-Stage BT=64 BF16 Tensor-Core WY GDN
// (37.5 KiB SMEM = 2 CTAs/SM), GQA-4 KV-Shared BF16 Tensor-Core Bidirectional/Causal
// FlashAttention-2 (head_dim=256), strided packed projections, GPU FP32 readout heads,
// and Discrete-Bucket Ragged CUDA Graphs.

#include "qwen35_decision_api.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

__constant__ float kQ35ImropeInvFreq1e7[32] = {
    1.0000000000000000f, 6.0429639023813275e-01f, 3.6517412725483770e-01f, 2.2067340690845900e-01f,
    1.3335214321633240e-01f, 8.0584218776148190e-02f, 4.8696752516586310e-02f, 2.9427271762092817e-02f,
    1.7782794100389229e-02f, 1.0746078283213176e-02f, 6.4938163157621125e-03f, 3.9241897584845359e-03f,
    2.3713737056616554e-03f, 1.4330125702369628e-03f, 8.6596432336006535e-04f, 5.2329911468149473e-04f,
    3.1622776601683794e-04f, 1.9109529749704405e-04f, 1.1547819846894583e-04f, 6.9783058485986646e-05f,
    4.2169650342858225e-05f, 2.5482967479793464e-05f, 1.5399265260594920e-05f, 9.3057204092969900e-06f,
    5.6234132519034910e-06f, 3.3982083289425590e-06f, 2.0535250264571460e-06f, 1.2409377607517195e-06f,
    7.4989420933245580e-07f, 4.5315836376008180e-07f, 2.7384196342643613e-07f, 1.6548170999431814e-07f,
};

__device__ __forceinline__ float q35_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float q35_silu(float x) {
    return x * q35_sigmoid(x);
}

__device__ __forceinline__ float q35_warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float q35_block_reduce_sum(float v, float* smem_warp) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = blockDim.x >> 5;
    v = q35_warp_reduce_sum(v);
    if (lane == 0u) smem_warp[warp] = v;
    __syncthreads();
    float total = 0.0f;
    if (warp == 0u) {
        total = (lane < n_warps) ? smem_warp[lane] : 0.0f;
        total = q35_warp_reduce_sum(total);
        if (lane == 0u) smem_warp[0] = total;
    }
    __syncthreads();
    return smem_warp[0];
}

__device__ __forceinline__ uint16_t q35_f32_to_bf16(float x) {
    __nv_bfloat16 b = __float2bfloat16_rn(x);
    uint16_t u;
    __builtin_memcpy(&u, &b, sizeof(u));
    return u;
}

__device__ __forceinline__ float q35_bf16_to_f32(uint16_t u) {
    __nv_bfloat16 b;
    __builtin_memcpy(&b, &u, sizeof(b));
    return __bfloat162float(b);
}

__device__ __forceinline__ uint32_t q35_pack2_bf16(uint16_t lo, uint16_t hi) {
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ uint32_t q35_tri_idx(uint32_t r, uint32_t c) {
    return ((r * (r + 1u)) >> 1) + c;
}

__device__ __forceinline__ void q35_mma_bf16(
    float c[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#else
    (void)c; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// ---------------------------------------------------------------------------
// 1. RMSNorm / Residual Add / Dense SwiGLU (Split & Interleaved Packed)
// ---------------------------------------------------------------------------

__global__ void q35_rmsnorm_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    uint32_t n_tok,
    uint32_t d,
    float eps
) {
    __shared__ float smem_warp[8];
    const uint32_t tok = blockIdx.x;
    if (tok >= n_tok) return;

    const float* row = x + static_cast<size_t>(tok) * d;
    float* dst = out + static_cast<size_t>(tok) * d;

    float ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
        const float v = row[i];
        ss = fmaf(v, v, ss);
    }
    ss = q35_block_reduce_sum(ss, smem_warp);
    const float inv = rsqrtf(ss / static_cast<float>(d) + eps);
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
        dst[i] = row[i] * inv * __ldg(&w[i]);
    }
}

__global__ void q35_residual_add_f32_kernel(
    float* __restrict__ dst,
    const float* __restrict__ src,
    uint64_t count
) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t vec_n = count >> 2;
    if (idx < vec_n) {
        float4 a = reinterpret_cast<float4*>(dst)[idx];
        const float4 b = reinterpret_cast<const float4*>(src)[idx];
        a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
        reinterpret_cast<float4*>(dst)[idx] = a;
    } else if (idx == vec_n) {
        for (uint64_t i = vec_n << 2; i < count; ++i) {
            dst[i] += src[i];
        }
    }
}

__global__ void q35_silu_mul_f32_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    uint64_t count
) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < count) {
        out[idx] = q35_silu(gate[idx]) * up[idx];
    }
}

__global__ void q35_swiglu_interleaved_f32_kernel(
    const float* __restrict__ gate_up,
    float* __restrict__ out,
    uint32_t n_tok,
    uint32_t ff
) {
    const uint64_t total = static_cast<uint64_t>(n_tok) * ff;
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if ((ff & 3u) == 0u) {
        const uint64_t vec_ff = ff >> 2;
        const uint64_t vec_total = total >> 2;
        if (idx >= vec_total) return;
        const uint64_t tok = idx / vec_ff;
        const uint64_t col4 = idx - tok * vec_ff;
        const float4* row4 = reinterpret_cast<const float4*>(gate_up + tok * (2ull * ff));
        const float4 g = row4[col4];
        const float4 u = row4[vec_ff + col4];
        reinterpret_cast<float4*>(out)[idx] = make_float4(
            q35_silu(g.x) * u.x,
            q35_silu(g.y) * u.y,
            q35_silu(g.z) * u.z,
            q35_silu(g.w) * u.w
        );
    } else if (idx < total) {
        const uint64_t tok = idx / ff;
        const uint64_t col = idx - tok * ff;
        const float* row = gate_up + tok * (2ull * ff);
        out[idx] = q35_silu(row[col]) * row[ff + col];
    }
}

// ---------------------------------------------------------------------------
// 2. Qwen3.5 Gated DeltaNet: Beta/Decay + Stateless Ragged Conv1D + 2-Stage BT=64 WY TC
// ---------------------------------------------------------------------------

__global__ void q35_gdn_beta_decay_kernel(
    const float* __restrict__ ba,
    const float* __restrict__ ssm_a,
    const float* __restrict__ dt_bias,
    float* __restrict__ beta_out,
    float* __restrict__ g_out,
    uint32_t n_tok,
    uint32_t h_v
) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total = n_tok * h_v;
    if (idx >= total) return;
    const uint32_t t = idx / h_v;
    const uint32_t h = idx - t * h_v;
    const float* row = ba + static_cast<size_t>(t) * (2u * h_v);
    const float b_raw = row[h];
    const float a_raw = row[h_v + h];
    beta_out[idx] = q35_sigmoid(b_raw);
    const float x = a_raw + __ldg(&dt_bias[h]);
    const float sp = (x > 20.0f) ? x : log1pf(expf(x));
    g_out[idx] = fmaxf(__ldg(&ssm_a[h]) * sp, -69.07755f);
}

__global__ void __launch_bounds__(128) q35_gdn_conv1d_silu_l2norm_ragged_kernel(
    const float* __restrict__ qkvz,
    uint32_t qkvz_stride,
    const float* __restrict__ conv_w,
    const uint32_t* __restrict__ seg_offsets,
    uint32_t n_segs,
    uint32_t h_k,
    uint32_t h_v,
    uint32_t head_k_dim,
    uint32_t head_v_dim,
    uint32_t conv_kernel,
    float eps,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out
) {
    __shared__ float smem_warp[8];
    const uint32_t head_global = blockIdx.x;
    const uint32_t seg = blockIdx.y;
    if (seg >= n_segs) return;

    const uint32_t t_beg = seg_offsets[seg];
    const uint32_t t_end = seg_offsets[seg + 1u];
    if (t_beg >= t_end) return;

    const uint32_t key_dim = h_k * head_k_dim;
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
    const bool v0 = (d0 < hdim);

    float w0[8];
    float b0[8];
    if (v0) {
        const size_t wb = static_cast<size_t>(ch_base + d0) * conv_kernel;
        for (uint32_t k = 0u; k < conv_kernel; ++k) w0[k] = __ldg(&conv_w[wb + k]);
        for (uint32_t s = 0u; s < hist; ++s) b0[s] = 0.0f;
    }

    for (uint32_t t = t_beg; t < t_end; ++t) {
        const float* in_row = qkvz + static_cast<size_t>(t) * qkvz_stride + ch_base;
        float y0 = 0.0f;
        if (v0) {
            const float cur = in_row[d0];
            float sum = 0.0f;
            for (uint32_t k = 0u; k + 1u < conv_kernel; ++k) sum = fmaf(w0[k], b0[k], sum);
            sum = fmaf(w0[conv_kernel - 1u], cur, sum);
            y0 = q35_silu(sum);
            for (uint32_t s = 0u; s + 1u < hist; ++s) b0[s] = b0[s + 1u];
            if (hist > 0u) b0[hist - 1u] = cur;
        }
        if (is_q || is_k) {
            float sq = v0 ? (y0 * y0) : 0.0f;
            sq = q35_block_reduce_sum(sq, smem_warp);
            const float inv = rsqrtf(sq + eps);
            float* dst = (is_q ? q_out : k_out) + (static_cast<size_t>(t) * h_k + h_loc) * head_k_dim;
            if (v0) dst[d0] = y0 * inv;
        } else {
            float* dst = v_out + (static_cast<size_t>(t) * h_v + h_loc) * head_v_dim;
            if (v0) dst[d0] = y0;
        }
    }
}

template <bool SHORT_ONLY>
__global__ void __launch_bounds__(256) q35_gdn_prefill_ragged_stateless_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    const uint32_t* __restrict__ seg_offsets,
    uint32_t n_segs,
    uint32_t h_k,
    uint32_t h_v,
    float* __restrict__ out
) {
    const uint32_t hv = blockIdx.x;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t j = blockIdx.y * 8u + warp;
    const uint32_t seg = blockIdx.z;
    if (hv >= h_v || j >= 128u || seg >= n_segs) return;

    const uint32_t t_beg = seg_offsets[seg];
    const uint32_t t_end = seg_offsets[seg + 1u];
    if (t_beg >= t_end) return;
    if constexpr (SHORT_ONLY) {
        if ((t_end - t_beg) >= 64u) return;
    }

    const uint32_t hk = hv % h_k;
    const float scale = rsqrtf(128.0f);

    float sx = 0.0f, sy = 0.0f, sz = 0.0f, sw = 0.0f;
    for (uint32_t t = t_beg; t < t_end; ++t) {
        const float4 kv = reinterpret_cast<const float4*>(k + (static_cast<size_t>(t) * h_k + hk) * 128u)[lane];
        const float4 qv = reinterpret_cast<const float4*>(q + (static_cast<size_t>(t) * h_k + hk) * 128u)[lane];
        const float decay = expf(fmaxf(g[static_cast<size_t>(t) * h_v + hv], -69.07755f));
        const float b_val = beta[static_cast<size_t>(t) * h_v + hv];
        const float vj = v[(static_cast<size_t>(t) * h_v + hv) * 128u + j];

        sx *= decay; sy *= decay; sz *= decay; sw *= decay;
        float kv_dot = fmaf(sx, kv.x, fmaf(sy, kv.y, fmaf(sz, kv.z, sw * kv.w)));
        kv_dot = q35_warp_reduce_sum(kv_dot);
        const float delta = (vj - kv_dot) * b_val;
        sx = fmaf(kv.x, delta, sx);
        sy = fmaf(kv.y, delta, sy);
        sz = fmaf(kv.z, delta, sz);
        sw = fmaf(kv.w, delta, sw);

        float q_dot = fmaf(sx, qv.x, fmaf(sy, qv.y, fmaf(sz, qv.z, sw * qv.w)));
        q_dot = q35_warp_reduce_sum(q_dot);
        if (lane == 0u) {
            out[(static_cast<size_t>(t) * h_v + hv) * 128u + j] = scale * q_dot;
        }
    }
}

struct alignas(16) Q35WyPrepBt64Smem {
    uint16_t s_k[64][136];       // 17,408 B
    float    s_qk_tri[2080];     //  8,320 B
    uint16_t s_kk_tri[2080];     //  4,160 B
    union {
        uint16_t qv[64][136];    // 17,408 B
        float    T_f32[64][65];  // 16,640 B
        struct {
            uint16_t T16[64][68]; // 8,704 B
            uint16_t B16[64][68]; // 8,704 B
        } tb;
    } w;
    float s_G[64];               //    256 B
    float s_beta[64];            //    256 B
};
static_assert(sizeof(Q35WyPrepBt64Smem) <= 49152u, "Q35WyPrepBt64Smem must fit in <= 48 KiB static SMEM");

// Stage 1: Ragged BT=64 BF16 Tensor-Core WY Prep Kernel (47,808 B static SMEM, GQA KkLow/Aqk sharing).
__global__ void __launch_bounds__(256) q35_gdn_wy_prep_ragged_bt64_tc_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    const Q35WyChunkDesc* __restrict__ wy_chunks,
    uint32_t n_wy_chunks,
    uint32_t h_k,
    uint32_t h_v,
    uint16_t* __restrict__ W_out,
    float* __restrict__ U_out,
    uint16_t* __restrict__ Q_sc_out,
    uint16_t* __restrict__ K_sc_out,
    uint16_t* __restrict__ QK_out,
    float* __restrict__ G_end_out
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr uint32_t C = 64u;
    const uint32_t c = blockIdx.x;
    const uint32_t hk = blockIdx.y;
    if (c >= n_wy_chunks || hk >= h_k) return;
    const Q35WyChunkDesc desc = wy_chunks[c];
    if (desc.len == 0u) return;
    const uint32_t t_base = desc.t_base;
    const uint32_t L = (desc.len < C) ? desc.len : C;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t grp = lane >> 2;
    const uint32_t tig = lane & 3u;
    const float scale = rsqrtf(128.0f);

    __shared__ Q35WyPrepBt64Smem sh;

    for (uint32_t idx = tid; idx < C * 32u; idx += 256u) {
        const uint32_t ti = idx >> 5;
        const uint32_t l = idx & 31u;
        const uint32_t col0 = l << 2;
        if (ti < L) {
            const size_t qk_off = (static_cast<size_t>(t_base + ti) * h_k + hk) * 128u;
            const float4 kv = reinterpret_cast<const float4*>(k + qk_off)[l];
            const float4 qv = reinterpret_cast<const float4*>(q + qk_off)[l];
            *reinterpret_cast<uint2*>(&sh.s_k[ti][col0]) = make_uint2(
                q35_pack2_bf16(q35_f32_to_bf16(kv.x), q35_f32_to_bf16(kv.y)),
                q35_pack2_bf16(q35_f32_to_bf16(kv.z), q35_f32_to_bf16(kv.w))
            );
            *reinterpret_cast<uint2*>(&sh.w.qv[ti][col0]) = make_uint2(
                q35_pack2_bf16(q35_f32_to_bf16(qv.x), q35_f32_to_bf16(qv.y)),
                q35_pack2_bf16(q35_f32_to_bf16(qv.z), q35_f32_to_bf16(qv.w))
            );
        } else {
            *reinterpret_cast<uint2*>(&sh.s_k[ti][col0]) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&sh.w.qv[ti][col0]) = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    {
        const uint32_t wm = (warp >> 1) * 16u;
        const uint32_t wn_sub = (warp & 1u) * 8u;
        for (uint32_t nb = 0u; nb < C; nb += 16u) {
            const uint32_t wn = nb + wn_sub;
            if (wm + 15u < wn || wn >= L) continue;
            float kk_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float qk_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (uint32_t kk = 0u; kk < 128u; kk += 16u) {
                const uint32_t k0 = kk + 2u * tig;
                const uint32_t k1 = k0 + 8u;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh.s_k[wn + grp][k0]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh.s_k[wn + grp][k1]);

                const uint32_t ka0 = *reinterpret_cast<const uint32_t*>(&sh.s_k[wm + grp][k0]);
                const uint32_t ka1 = *reinterpret_cast<const uint32_t*>(&sh.s_k[wm + grp + 8u][k0]);
                const uint32_t ka2 = *reinterpret_cast<const uint32_t*>(&sh.s_k[wm + grp][k1]);
                const uint32_t ka3 = *reinterpret_cast<const uint32_t*>(&sh.s_k[wm + grp + 8u][k1]);
                q35_mma_bf16(kk_acc, ka0, ka1, ka2, ka3, b0, b1);

                const uint32_t qa0 = *reinterpret_cast<const uint32_t*>(&sh.w.qv[wm + grp][k0]);
                const uint32_t qa1 = *reinterpret_cast<const uint32_t*>(&sh.w.qv[wm + grp + 8u][k0]);
                const uint32_t qa2 = *reinterpret_cast<const uint32_t*>(&sh.w.qv[wm + grp][k1]);
                const uint32_t qa3 = *reinterpret_cast<const uint32_t*>(&sh.w.qv[wm + grp + 8u][k1]);
                q35_mma_bf16(qk_acc, qa0, qa1, qa2, qa3, b0, b1);
            }
            const uint32_t r0 = wm + grp;
            const uint32_t r1 = r0 + 8u;
            const uint32_t c0 = wn + 2u * tig;
            const uint32_t c1 = c0 + 1u;
            auto store_raw = [&](uint32_t r, uint32_t col, float kd, float qd) {
                if (r < L && col <= r) {
                    const uint32_t ti = q35_tri_idx(r, col);
                    sh.s_qk_tri[ti] = qd;
                    sh.s_kk_tri[ti] = q35_f32_to_bf16(kd);
                }
            };
            store_raw(r0, c0, kk_acc[0], qk_acc[0]);
            store_raw(r0, c1, kk_acc[1], qk_acc[1]);
            store_raw(r1, c0, kk_acc[2], qk_acc[2]);
            store_raw(r1, c1, kk_acc[3], qk_acc[3]);
        }
    }
    __syncthreads();

    for (uint32_t hv = hk; hv < h_v; hv += h_k) {
        const size_t chunk_head = static_cast<size_t>(c) * h_v + hv;

        if (tid < C) {
            if (tid < L) {
                const size_t gb_off = static_cast<size_t>(t_base + tid) * h_v + hv;
                sh.s_G[tid] = fminf(fmaxf(g[gb_off], -69.07755f), 0.0f);
                sh.s_beta[tid] = beta[gb_off];
            } else {
                sh.s_G[tid] = 0.0f;
                sh.s_beta[tid] = 0.0f;
            }
        }
        __syncthreads();

        if (tid == 0u) {
            float run = 0.0f;
            for (uint32_t i = 0u; i < L; ++i) {
                run += sh.s_G[i];
                sh.s_G[i] = run;
            }
            G_end_out[chunk_head] = run;
        }
        __syncthreads();
        const float g_end = sh.s_G[L - 1u];

        uint32_t* qk_dst2 = reinterpret_cast<uint32_t*>(QK_out + chunk_head * (C * C));
        for (uint32_t idx = tid; idx < (C * C) / 2u; idx += 256u) {
            const uint32_t row = idx >> 5;
            const uint32_t col0 = (idx & 31u) << 1;
            const uint32_t col1 = col0 + 1u;
            uint16_t qk0 = 0u, qk1 = 0u;
            float a0 = 0.0f, a1 = 0.0f;
            if (row < L) {
                const float gr = sh.s_G[row];
                const float br = sh.s_beta[row];
                if (col0 <= row) {
                    const uint32_t ti0 = q35_tri_idx(row, col0);
                    const float ge0 = expf(gr - sh.s_G[col0]);
                    qk0 = q35_f32_to_bf16(scale * ge0 * sh.s_qk_tri[ti0]);
                    if (col0 < row) a0 = br * ge0 * q35_bf16_to_f32(sh.s_kk_tri[ti0]);
                }
                if (col1 <= row) {
                    const uint32_t ti1 = q35_tri_idx(row, col1);
                    const float ge1 = expf(gr - sh.s_G[col1]);
                    qk1 = q35_f32_to_bf16(scale * ge1 * sh.s_qk_tri[ti1]);
                    if (col1 < row) a1 = br * ge1 * q35_bf16_to_f32(sh.s_kk_tri[ti1]);
                }
            }
            sh.w.T_f32[row][col0] = a0;
            sh.w.T_f32[row][col1] = a1;
            qk_dst2[idx] = q35_pack2_bf16(qk0, qk1);
        }

        uint2* qsc_u2 = reinterpret_cast<uint2*>(Q_sc_out + chunk_head * (C * 128u));
        uint2* ksc_u2 = reinterpret_cast<uint2*>(K_sc_out + chunk_head * (C * 128u));
        for (uint32_t idx = tid; idx < C * 32u; idx += 256u) {
            const uint32_t ti = idx >> 5;
            const uint32_t l = idx & 31u;
            const uint32_t col0 = l << 2;
            if (ti < L) {
                const float sg = scale * expf(sh.s_G[ti]);
                const float eg = expf(g_end - sh.s_G[ti]);
                const size_t q_off = (static_cast<size_t>(t_base + ti) * h_k + hk) * 128u;
                const float4 qv = reinterpret_cast<const float4*>(q + q_off)[l];
                qsc_u2[idx] = make_uint2(
                    q35_pack2_bf16(q35_f32_to_bf16(qv.x * sg), q35_f32_to_bf16(qv.y * sg)),
                    q35_pack2_bf16(q35_f32_to_bf16(qv.z * sg), q35_f32_to_bf16(qv.w * sg))
                );
                const float k0 = q35_bf16_to_f32(sh.s_k[ti][col0 + 0u]) * eg;
                const float k1 = q35_bf16_to_f32(sh.s_k[ti][col0 + 1u]) * eg;
                const float k2 = q35_bf16_to_f32(sh.s_k[ti][col0 + 2u]) * eg;
                const float k3 = q35_bf16_to_f32(sh.s_k[ti][col0 + 3u]) * eg;
                ksc_u2[idx] = make_uint2(
                    q35_pack2_bf16(q35_f32_to_bf16(k0), q35_f32_to_bf16(k1)),
                    q35_pack2_bf16(q35_f32_to_bf16(k2), q35_f32_to_bf16(k3))
                );
            } else {
                qsc_u2[idx] = make_uint2(0u, 0u);
                ksc_u2[idx] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        if (warp == 0u) {
            const uint32_t L1 = (L < 32u) ? L : 32u;
            if (lane == 0u && L1 > 0u) sh.w.T_f32[0][0] = 1.0f;
            __syncwarp();
            for (uint32_t i = 1u; i < L1; ++i) {
                float t_ir = 0.0f;
                if (lane < i) {
                    float sum = sh.w.T_f32[i][lane];
                    for (uint32_t m = lane + 1u; m < i; ++m) {
                        sum = fmaf(sh.w.T_f32[i][m], sh.w.T_f32[m][lane], sum);
                    }
                    t_ir = -sum;
                }
                __syncwarp();
                if (lane < i) sh.w.T_f32[i][lane] = t_ir;
                else if (lane == i) sh.w.T_f32[i][i] = 1.0f;
                __syncwarp();
            }
        } else if (warp == 1u && L > 32u) {
            const uint32_t L2 = L - 32u;
            if (lane == 0u) sh.w.T_f32[32][32] = 1.0f;
            __syncwarp();
            for (uint32_t i = 1u; i < L2; ++i) {
                float t_ir = 0.0f;
                if (lane < i) {
                    float sum = sh.w.T_f32[32u + i][32u + lane];
                    for (uint32_t m = lane + 1u; m < i; ++m) {
                        sum = fmaf(sh.w.T_f32[32u + i][32u + m], sh.w.T_f32[32u + m][32u + lane], sum);
                    }
                    t_ir = -sum;
                }
                __syncwarp();
                if (lane < i) sh.w.T_f32[32u + i][32u + lane] = t_ir;
                else if (lane == i) sh.w.T_f32[32u + i][32u + i] = 1.0f;
                __syncwarp();
            }
        }
        __syncthreads();

        if (L > 32u) {
            const uint32_t c_col = lane;
            const uint32_t r_grp = warp * 4u;
            float neg_m[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                const uint32_t row = 32u + r_grp + u;
                if (row < L) {
                    float acc = 0.0f;
                    for (uint32_t kk = c_col; kk < 32u; ++kk) {
                        acc = fmaf(sh.w.T_f32[row][kk], sh.w.T_f32[kk][c_col], acc);
                    }
                    neg_m[u] = -acc;
                }
            }
            __syncthreads();
            #pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                sh.w.T_f32[32u + r_grp + u][c_col] = neg_m[u];
            }
            __syncthreads();

            float t21[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                const uint32_t row = 32u + r_grp + u;
                if (row < L) {
                    float acc = 0.0f;
                    for (uint32_t kk = 32u; kk <= row; ++kk) {
                        acc = fmaf(sh.w.T_f32[row][kk], sh.w.T_f32[kk][c_col], acc);
                    }
                    t21[u] = acc;
                }
            }
            __syncthreads();
            #pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                sh.w.T_f32[32u + r_grp + u][c_col] = t21[u];
            }
            __syncthreads();
        }

        uint16_t t_reg[16];
        #pragma unroll
        for (uint32_t u = 0u; u < 16u; ++u) {
            const uint32_t flat = tid + u * 256u;
            const uint32_t r = flat >> 6;
            const uint32_t col = flat & 63u;
            t_reg[u] = (r < L && col <= r) ? q35_f32_to_bf16(sh.w.T_f32[r][col]) : 0u;
        }
        __syncthreads();
        #pragma unroll
        for (uint32_t u = 0u; u < 16u; ++u) {
            const uint32_t flat = tid + u * 256u;
            sh.w.tb.T16[flat >> 6][flat & 63u] = t_reg[u];
        }
        __syncthreads();

        uint16_t* Wc = W_out + chunk_head * (C * 128u);
        float* Uc = U_out + chunk_head * (C * 128u);
        const uint32_t wm = (warp >> 1) * 16u;
        const uint32_t n_sub = (warp & 1u) * 32u;
        const uint32_t r0 = wm + grp;
        const uint32_t r1 = r0 + 8u;
        const uint32_t kk_end = (C < wm + 16u) ? C : (wm + 16u);

        for (uint32_t half_d = 0u; half_d < 2u; ++half_d) {
            const uint32_t d_base = half_d * 64u;

            for (uint32_t idx = tid; idx < C * 16u; idx += 256u) {
                const uint32_t ti = idx >> 4;
                const uint32_t l = (idx & 15u) << 2;
                if (ti < L) {
                    const float be = sh.s_beta[ti] * expf(sh.s_G[ti]);
                    const float k0 = q35_bf16_to_f32(sh.s_k[ti][d_base + l + 0u]) * be;
                    const float k1 = q35_bf16_to_f32(sh.s_k[ti][d_base + l + 1u]) * be;
                    const float k2 = q35_bf16_to_f32(sh.s_k[ti][d_base + l + 2u]) * be;
                    const float k3 = q35_bf16_to_f32(sh.s_k[ti][d_base + l + 3u]) * be;
                    *reinterpret_cast<uint2*>(&sh.w.tb.B16[ti][l]) = make_uint2(
                        q35_pack2_bf16(q35_f32_to_bf16(k0), q35_f32_to_bf16(k1)),
                        q35_pack2_bf16(q35_f32_to_bf16(k2), q35_f32_to_bf16(k3))
                    );
                } else {
                    *reinterpret_cast<uint2*>(&sh.w.tb.B16[ti][l]) = make_uint2(0u, 0u);
                }
            }
            __syncthreads();

            float wa[4][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                wa[nt][0] = wa[nt][1] = wa[nt][2] = wa[nt][3] = 0.0f;
            }
            for (uint32_t kk = 0u; kk < kk_end; kk += 16u) {
                const uint32_t k0 = kk + 2u * tig;
                const uint32_t k1 = k0 + 8u;
                const uint32_t ta0 = *reinterpret_cast<const uint32_t*>(&sh.w.tb.T16[r0][k0]);
                const uint32_t ta1 = *reinterpret_cast<const uint32_t*>(&sh.w.tb.T16[r1][k0]);
                const uint32_t ta2 = *reinterpret_cast<const uint32_t*>(&sh.w.tb.T16[r0][k1]);
                const uint32_t ta3 = *reinterpret_cast<const uint32_t*>(&sh.w.tb.T16[r1][k1]);
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const uint32_t col = n_sub + nt * 8u + grp;
                    const uint32_t kb0 = q35_pack2_bf16(sh.w.tb.B16[k0][col], sh.w.tb.B16[k0 + 1u][col]);
                    const uint32_t kb1 = q35_pack2_bf16(sh.w.tb.B16[k1][col], sh.w.tb.B16[k1 + 1u][col]);
                    q35_mma_bf16(wa[nt], ta0, ta1, ta2, ta3, kb0, kb1);
                }
            }
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const uint32_t c0 = d_base + n_sub + nt * 8u + 2u * tig;
                *reinterpret_cast<uint32_t*>(&Wc[r0 * 128u + c0]) = (r0 < L)
                    ? q35_pack2_bf16(q35_f32_to_bf16(wa[nt][0]), q35_f32_to_bf16(wa[nt][1]))
                    : 0u;
                *reinterpret_cast<uint32_t*>(&Wc[r1 * 128u + c0]) = (r1 < L)
                    ? q35_pack2_bf16(q35_f32_to_bf16(wa[nt][2]), q35_f32_to_bf16(wa[nt][3]))
                    : 0u;
            }
            __syncthreads();

            for (uint32_t idx = tid; idx < C * 16u; idx += 256u) {
                const uint32_t ti = idx >> 4;
                const uint32_t l = (idx & 15u) << 2;
                if (ti < L) {
                    const float b = sh.s_beta[ti];
                    const size_t v_off = (static_cast<size_t>(t_base + ti) * h_v + hv) * 128u + d_base + l;
                    const float4 vv = *reinterpret_cast<const float4*>(v + v_off);
                    *reinterpret_cast<uint2*>(&sh.w.tb.B16[ti][l]) = make_uint2(
                        q35_pack2_bf16(q35_f32_to_bf16(vv.x * b), q35_f32_to_bf16(vv.y * b)),
                        q35_pack2_bf16(q35_f32_to_bf16(vv.z * b), q35_f32_to_bf16(vv.w * b))
                    );
                } else {
                    *reinterpret_cast<uint2*>(&sh.w.tb.B16[ti][l]) = make_uint2(0u, 0u);
                }
            }
            __syncthreads();

            float ua[4][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                ua[nt][0] = ua[nt][1] = ua[nt][2] = ua[nt][3] = 0.0f;
            }
            for (uint32_t kk = 0u; kk < kk_end; kk += 16u) {
                const uint32_t k0 = kk + 2u * tig;
                const uint32_t k1 = k0 + 8u;
                const uint32_t ta0 = *reinterpret_cast<const uint32_t*>(&sh.w.tb.T16[r0][k0]);
                const uint32_t ta1 = *reinterpret_cast<const uint32_t*>(&sh.w.tb.T16[r1][k0]);
                const uint32_t ta2 = *reinterpret_cast<const uint32_t*>(&sh.w.tb.T16[r0][k1]);
                const uint32_t ta3 = *reinterpret_cast<const uint32_t*>(&sh.w.tb.T16[r1][k1]);
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const uint32_t col = n_sub + nt * 8u + grp;
                    const uint32_t vb0 = q35_pack2_bf16(sh.w.tb.B16[k0][col], sh.w.tb.B16[k0 + 1u][col]);
                    const uint32_t vb1 = q35_pack2_bf16(sh.w.tb.B16[k1][col], sh.w.tb.B16[k1 + 1u][col]);
                    q35_mma_bf16(ua[nt], ta0, ta1, ta2, ta3, vb0, vb1);
                }
            }
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const uint32_t c0 = d_base + n_sub + nt * 8u + 2u * tig;
                *reinterpret_cast<float2*>(&Uc[r0 * 128u + c0]) = (r0 < L)
                    ? make_float2(ua[nt][0], ua[nt][1])
                    : make_float2(0.0f, 0.0f);
                *reinterpret_cast<float2*>(&Uc[r1 * 128u + c0]) = (r1 < L)
                    ? make_float2(ua[nt][2], ua[nt][3])
                    : make_float2(0.0f, 0.0f);
            }
            __syncthreads();
        }
    }
#else
    (void)q; (void)k; (void)v; (void)g; (void)beta; (void)wy_chunks; (void)n_wy_chunks;
    (void)h_k; (void)h_v; (void)W_out; (void)U_out; (void)Q_sc_out; (void)K_sc_out; (void)QK_out; (void)G_end_out;
#endif
}

// Stage 2: Ragged BT=64 BF16 Tensor-Core WY Recurrence Kernel (38,400 B = 37.5 KiB SMEM -> 2 CTAs/SM!).
// Stateless per-segment (`S_0 = 0` in registers, zero persistent state global loads/stores).
__global__ void __launch_bounds__(128, 2) q35_gdn_wy_recurrence_ragged_bt64_tc_kernel(
    const uint16_t* __restrict__ W,
    const float* __restrict__ U,
    const uint16_t* __restrict__ Q_sc,
    const uint16_t* __restrict__ K_sc,
    const uint16_t* __restrict__ QK,
    const float* __restrict__ G_end,
    const Q35WyChunkDesc* __restrict__ wy_chunks,
    const Q35SegWyRange* __restrict__ seg_wy_ranges,
    uint32_t n_segs,
    uint32_t h_v,
    float* __restrict__ out
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr uint32_t C = 64u;
    constexpr uint32_t RV = 16u;
    const uint32_t hv = blockIdx.x;
    const uint32_t j_base = blockIdx.y * RV;
    const uint32_t seg = blockIdx.z;
    if (hv >= h_v || j_base >= 128u || seg >= n_segs) return;
    const Q35SegWyRange rng = seg_wy_ranges[seg];
    if (rng.chunk_cnt == 0u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t grp = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint32_t wm_base = (warp >> 1) * 32u;
    const uint32_t wn = (warp & 1u) * 8u;

    alignas(16) __shared__ uint16_t s_S[RV][136];  //  4,352 B
    alignas(16) __shared__ uint16_t s_A[C][136];   // 17,408 B
    alignas(16) __shared__ float    s_U[C][20];    //  5,120 B
    alignas(16) __shared__ uint16_t s_DT[RV][72];  //  2,304 B
    alignas(16) __shared__ uint16_t s_QK[C][72];   //  9,216 B
    // Total static SMEM = 38,400 B (37.5 KiB <= 48 KiB) -> 2 CTAs/SM!

    float s_reg[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        s_reg[nt][0] = 0.0f;
        s_reg[nt][1] = 0.0f;
        s_reg[nt][2] = 0.0f;
        s_reg[nt][3] = 0.0f;
    }
    const uint32_t sr0 = grp;
    const uint32_t sr1 = grp + 8u;

    auto load_mat_bf16 = [&](const uint16_t* src, uint32_t L) {
        for (uint32_t idx = tid; idx < C * 16u; idx += 128u) {
            const uint32_t ti = idx >> 4;
            const uint32_t c8 = (idx & 15u) << 3;
            *reinterpret_cast<uint4*>(&s_A[ti][c8]) = (ti < L)
                ? reinterpret_cast<const uint4*>(src + static_cast<size_t>(ti) * 128u)[idx & 15u]
                : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    for (uint32_t ci = 0u; ci < rng.chunk_cnt; ++ci) {
        const uint32_t c = rng.chunk_beg + ci;
        const Q35WyChunkDesc desc = wy_chunks[c];
        const uint32_t t_base = desc.t_base;
        const uint32_t L = (desc.len < C) ? desc.len : C;
        if (L == 0u) break;

        const size_t chunk_head = static_cast<size_t>(c) * h_v + hv;
        const uint16_t* Wc  = W + chunk_head * (C * 128u);
        const float*    Uc  = U + chunk_head * (C * 128u);
        const uint16_t* Qc  = Q_sc + chunk_head * (C * 128u);
        const uint16_t* Kc  = K_sc + chunk_head * (C * 128u);
        const uint16_t* QKc = QK + chunk_head * (C * C);

        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const uint32_t col0 = warp * 32u + nt * 8u + 2u * tig;
            *reinterpret_cast<uint32_t*>(&s_S[sr0][col0]) =
                q35_pack2_bf16(q35_f32_to_bf16(s_reg[nt][0]), q35_f32_to_bf16(s_reg[nt][1]));
            *reinterpret_cast<uint32_t*>(&s_S[sr1][col0]) =
                q35_pack2_bf16(q35_f32_to_bf16(s_reg[nt][2]), q35_f32_to_bf16(s_reg[nt][3]));
        }
        load_mat_bf16(Wc, L);
        for (uint32_t idx = tid; idx < C * 4u; idx += 128u) {
            const uint32_t uti = idx >> 2;
            const uint32_t uc4 = (idx & 3u) << 2;
            *reinterpret_cast<float4*>(&s_U[uti][uc4]) = (uti < L)
                ? *reinterpret_cast<const float4*>(Uc + static_cast<size_t>(uti) * 128u + j_base + uc4)
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        for (uint32_t idx = tid; idx < C * 8u; idx += 128u) {
            const uint32_t qti = idx >> 3;
            const uint32_t qc8 = (idx & 7u) << 3;
            *reinterpret_cast<uint4*>(&s_QK[qti][qc8]) = (qti < L)
                ? reinterpret_cast<const uint4*>(QKc + static_cast<size_t>(qti) * C)[idx & 7u]
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        float ws_acc[2][4];
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            ws_acc[mt][0] = ws_acc[mt][1] = ws_acc[mt][2] = ws_acc[mt][3] = 0.0f;
        }
        if (ci > 0u) {
            #pragma unroll
            for (uint32_t kk = 0u; kk < 128u; kk += 16u) {
                const uint32_t k0 = kk + 2u * tig;
                const uint32_t k1 = k0 + 8u;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_S[wn + grp][k0]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_S[wn + grp][k1]);
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const uint32_t wm = wm_base + mt * 16u;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A[wm + grp][k0]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A[wm + grp + 8u][k0]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A[wm + grp][k1]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A[wm + grp + 8u][k1]);
                    q35_mma_bf16(ws_acc[mt], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        const uint32_t dc0 = wn + 2u * tig;
        const uint32_t dc1 = dc0 + 1u;
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const uint32_t dr0 = wm_base + mt * 16u + grp;
            const uint32_t dr1 = dr0 + 8u;
            s_DT[dc0][dr0] = (dr0 < L) ? q35_f32_to_bf16(s_U[dr0][dc0] - ws_acc[mt][0]) : 0u;
            s_DT[dc1][dr0] = (dr0 < L) ? q35_f32_to_bf16(s_U[dr0][dc1] - ws_acc[mt][1]) : 0u;
            s_DT[dc0][dr1] = (dr1 < L) ? q35_f32_to_bf16(s_U[dr1][dc0] - ws_acc[mt][2]) : 0u;
            s_DT[dc1][dr1] = (dr1 < L) ? q35_f32_to_bf16(s_U[dr1][dc1] - ws_acc[mt][3]) : 0u;
        }
        __syncthreads();

        load_mat_bf16(Qc, L);
        __syncthreads();

        float o_acc[2][4];
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            o_acc[mt][0] = o_acc[mt][1] = o_acc[mt][2] = o_acc[mt][3] = 0.0f;
        }
        if (ci > 0u) {
            #pragma unroll
            for (uint32_t kk = 0u; kk < 128u; kk += 16u) {
                const uint32_t k0 = kk + 2u * tig;
                const uint32_t k1 = k0 + 8u;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_S[wn + grp][k0]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_S[wn + grp][k1]);
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const uint32_t wm = wm_base + mt * 16u;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A[wm + grp][k0]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A[wm + grp + 8u][k0]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A[wm + grp][k1]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A[wm + grp + 8u][k1]);
                    q35_mma_bf16(o_acc[mt], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const uint32_t wm = wm_base + mt * 16u;
            const uint32_t kk_lim = wm + 16u;
            for (uint32_t kk = 0u; kk < kk_lim; kk += 16u) {
                const uint32_t k0 = kk + 2u * tig;
                const uint32_t k1 = k0 + 8u;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_QK[wm + grp][k0]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_QK[wm + grp + 8u][k0]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_QK[wm + grp][k1]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_QK[wm + grp + 8u][k1]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_DT[wn + grp][k0]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_DT[wn + grp][k1]);
                q35_mma_bf16(o_acc[mt], a0, a1, a2, a3, b0, b1);
            }
            const uint32_t dr0 = wm + grp;
            const uint32_t dr1 = dr0 + 8u;
            if (dr0 < L) {
                float* dst0 = out + (static_cast<size_t>(t_base + dr0) * h_v + hv) * 128u + j_base;
                *reinterpret_cast<float2*>(&dst0[dc0]) = make_float2(o_acc[mt][0], o_acc[mt][1]);
            }
            if (dr1 < L) {
                float* dst1 = out + (static_cast<size_t>(t_base + dr1) * h_v + hv) * 128u + j_base;
                *reinterpret_cast<float2*>(&dst1[dc0]) = make_float2(o_acc[mt][2], o_acc[mt][3]);
            }
        }
        __syncthreads();

        if (ci + 1u < rng.chunk_cnt) {
            load_mat_bf16(Kc, L);
            const float d_end = expf(G_end[chunk_head]);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_reg[nt][0] *= d_end;
                s_reg[nt][1] *= d_end;
                s_reg[nt][2] *= d_end;
                s_reg[nt][3] *= d_end;
            }
            __syncthreads();

            #pragma unroll
            for (uint32_t kk = 0u; kk < C; kk += 16u) {
                const uint32_t k0 = kk + 2u * tig;
                const uint32_t k1 = k0 + 8u;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_DT[sr0][k0]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_DT[sr1][k0]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_DT[sr0][k1]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_DT[sr1][k1]);
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const uint32_t col = warp * 32u + nt * 8u + grp;
                    const uint32_t b0 = q35_pack2_bf16(s_A[k0][col], s_A[k0 + 1u][col]);
                    const uint32_t b1 = q35_pack2_bf16(s_A[k1][col], s_A[k1 + 1u][col]);
                    q35_mma_bf16(s_reg[nt], a0, a1, a2, a3, b0, b1);
                }
            }
            __syncthreads();
        }
    }
#else
    (void)W; (void)U; (void)Q_sc; (void)K_sc; (void)QK; (void)G_end;
    (void)wy_chunks; (void)seg_wy_ranges; (void)n_segs; (void)h_v; (void)out;
#endif
}

// Exact Qwen3.5 GDN gated norm: RMSNorm(core_out, ssm_norm, eps) * silu(z).
__global__ void __launch_bounds__(128) q35_gdn_silu_gated_rmsnorm_kernel(
    float* __restrict__ out,
    const float* __restrict__ z,
    uint32_t z_stride,
    uint32_t z_offset,
    const float* __restrict__ ssm_norm,
    uint32_t n_tok,
    uint32_t h_v,
    float eps
) {
    __shared__ float smem_warp[4];
    const uint32_t tok = blockIdx.x;
    const uint32_t hv = blockIdx.y;
    if (tok >= n_tok || hv >= h_v) return;

    const uint32_t d = threadIdx.x;
    float* o_ptr = out + (static_cast<size_t>(tok) * h_v + hv) * 128u;
    const float* z_ptr = z + static_cast<size_t>(tok) * z_stride + z_offset + hv * 128u;

    const float val = o_ptr[d];
    const float ss = q35_block_reduce_sum(val * val, smem_warp);
    const float inv = rsqrtf(ss / 128.0f + eps);
    o_ptr[d] = (val * inv * __ldg(&ssm_norm[d])) * q35_silu(z_ptr[d]);
}

// ---------------------------------------------------------------------------
// 3. Full Attention Prep (Strided QKV + QK-Norm + Partial 3D IMRoPE + BF16 Pack)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void q35_apply_partial_imrope_3d(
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
            ? kQ35ImropeInvFreq1e7[j]
            : (1.0f / powf(rope_theta, 2.0f * static_cast<float>(j) / rope_dim_f));
        float s, c;
        sincosf(pos_f * inv_freq, &s, &c);
        const float x0 = vec[j];
        const float x1 = vec[j + half];
        vec[j]        = x0 * c - x1 * s;
        vec[j + half] = x0 * s + x1 * c;
    }
}

__global__ void __launch_bounds__(256) q35_full_attn_prep_bf16_kernel(
    const float* __restrict__ q_full,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    uint32_t qkv_stride,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const int32_t* __restrict__ pos_3d,
    uint32_t n_tok,
    uint32_t n_heads,
    uint32_t n_kv,
    uint32_t head_dim,
    uint32_t rope_dim,
    float rope_theta,
    float eps,
    uint16_t* __restrict__ q_bf16_out,
    float* __restrict__ gate_out,
    uint16_t* __restrict__ k_bf16_out,
    uint16_t* __restrict__ v_bf16_out
) {
    __shared__ float smem_head[256];
    __shared__ float smem_warp[8];

    const uint32_t tok = blockIdx.x;
    const uint32_t h_idx = blockIdx.y;
    const uint32_t d = threadIdx.x;
    if (tok >= n_tok || d >= head_dim) return;

    const int32_t pt = (pos_3d != nullptr) ? pos_3d[tok * 3u + 0u] : static_cast<int32_t>(tok);
    const int32_t ph = (pos_3d != nullptr) ? pos_3d[tok * 3u + 1u] : static_cast<int32_t>(tok);
    const int32_t pw = (pos_3d != nullptr) ? pos_3d[tok * 3u + 2u] : static_cast<int32_t>(tok);

    const size_t q_row_stride = (qkv_stride != 0u)
        ? static_cast<size_t>(qkv_stride)
        : static_cast<size_t>(n_heads) * (2u * head_dim);
    const size_t kv_row_stride = (qkv_stride != 0u)
        ? static_cast<size_t>(qkv_stride)
        : static_cast<size_t>(n_kv) * head_dim;

    if (h_idx < n_heads) {
        const size_t qg_base = static_cast<size_t>(tok) * q_row_stride
            + static_cast<size_t>(h_idx) * (2u * head_dim);
        const float qv = q_full[qg_base + d];
        const float gv = q_full[qg_base + head_dim + d];
        const float ss = q35_block_reduce_sum(qv * qv, smem_warp);
        const float inv = rsqrtf(ss / static_cast<float>(head_dim) + eps);
        smem_head[d] = qv * inv * __ldg(&q_norm[d]);
        __syncthreads();
        q35_apply_partial_imrope_3d(smem_head, pt, ph, pw, rope_dim, rope_theta, d, head_dim);
        __syncthreads();

        const size_t dst_off = (static_cast<size_t>(tok) * n_heads + h_idx) * head_dim + d;
        q_bf16_out[dst_off] = q35_f32_to_bf16(smem_head[d]);
        gate_out[dst_off] = gv;
    } else if (h_idx < n_heads + n_kv) {
        const uint32_t hk = h_idx - n_heads;
        const size_t kv_in_off = static_cast<size_t>(tok) * kv_row_stride
            + static_cast<size_t>(hk) * head_dim + d;
        const size_t kv_out_off = (static_cast<size_t>(tok) * n_kv + hk) * head_dim + d;
        const float kv = k_in[kv_in_off];
        const float ss = q35_block_reduce_sum(kv * kv, smem_warp);
        const float inv = rsqrtf(ss / static_cast<float>(head_dim) + eps);
        smem_head[d] = kv * inv * __ldg(&k_norm[d]);
        __syncthreads();
        q35_apply_partial_imrope_3d(smem_head, pt, ph, pw, rope_dim, rope_theta, d, head_dim);
        __syncthreads();

        k_bf16_out[kv_out_off] = q35_f32_to_bf16(smem_head[d]);
        v_bf16_out[kv_out_off] = q35_f32_to_bf16(v_in[kv_in_off]);
    }
}

// ---------------------------------------------------------------------------
// 4. Packed Ragged Bidirectional / Causal GQA-4 KV-Shared BF16 Tensor-Core FA2 (head_dim=256)
//    46,080 B (45.0 KiB <= 48 KiB) static SMEM: 4 GQA heads x 16 queries share 1 KV load!
// ---------------------------------------------------------------------------

struct alignas(16) Q35Fa2TcSmem {
    uint16_t sm_q[4][16][264];    // 33,792 B
    union {
        uint16_t sm_k[16][264];   //  8,448 B
        uint16_t sm_vt[256][24];  // 12,288 B
    } kv;
};
static_assert(sizeof(Q35Fa2TcSmem) <= 49152u, "Q35Fa2TcSmem must fit in <= 48 KiB static SMEM");

__global__ void __launch_bounds__(256) q35_full_attn_ragged_tc_hd256_kernel(
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ k_bf16,
    const uint16_t* __restrict__ v_bf16,
    const float* __restrict__ gate_f32,
    const Q35AttnTile* __restrict__ tiles,
    uint32_t n_tiles,
    uint32_t n_heads,
    uint32_t n_kv,
    uint32_t is_causal,
    float attn_scale,
    float* __restrict__ out_f32
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t tile_idx = blockIdx.x;
    const uint32_t hk = blockIdx.y;
    if (tile_idx >= n_tiles || hk >= n_kv) return;

    const Q35AttnTile tile = tiles[tile_idx];
    if (tile.q_beg >= tile.q_end || tile.seg_beg >= tile.seg_end) return;

    const uint32_t nq = (tile.q_end - tile.q_beg) < 16u ? (tile.q_end - tile.q_beg) : 16u;
    const uint32_t gqa_ratio = n_heads / n_kv;
    const uint32_t g_base = blockIdx.z * 4u;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t grp = lane >> 2;
    const uint32_t tig = lane & 3u;

    const uint32_t g_loc = warp >> 1;      // 0..3 (which GQA head within group of 4)
    const uint32_t w_d = warp & 1u;        // 0..1 (which 128-dim half of V output)
    const uint32_t h = hk * gqa_ratio + g_base + g_loc;
    const bool h_valid = (g_base + g_loc) < gqa_ratio && h < n_heads;

    __shared__ Q35Fa2TcSmem sh;

    // Cooperatively load Q[4, 16, 256] BF16 (2048 uint4s across 256 threads).
    for (uint32_t u = tid; u < 2048u; u += 256u) {
        const uint32_t c8 = (u & 31u) << 3;
        const uint32_t rq = (u >> 5) & 15u;
        const uint32_t gl = u >> 9;
        const uint32_t hg = hk * gqa_ratio + g_base + gl;
        if (rq < nq && (g_base + gl) < gqa_ratio && hg < n_heads) {
            const size_t q_off = (static_cast<size_t>(tile.q_beg + rq) * n_heads + hg) * 256u + c8;
            *reinterpret_cast<uint4*>(&sh.sm_q[gl][rq][c8]) = *reinterpret_cast<const uint4*>(q_bf16 + q_off);
        } else {
            *reinterpret_cast<uint4*>(&sh.sm_q[gl][rq][c8]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = 0.0f;
        o_acc[dt][1] = 0.0f;
        o_acc[dt][2] = 0.0f;
        o_acc[dt][3] = 0.0f;
    }
    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;
    const uint32_t qr0 = grp;
    const uint32_t qr1 = grp + 8u;

    const uint32_t k_limit = is_causal ? tile.q_end : tile.seg_end;
    for (uint32_t k0 = tile.seg_beg; k0 < k_limit; k0 += 16u) {
        const uint32_t nk = (k_limit - k0) < 16u ? (k_limit - k0) : 16u;

        // Step 1: Load shared K[16, 256] once for all 4 GQA heads (512 uint4s = 2 loads/thread).
        for (uint32_t u = tid; u < 512u; u += 256u) {
            const uint32_t kj = u >> 5;
            const uint32_t c8 = (u & 31u) << 3;
            *reinterpret_cast<uint4*>(&sh.kv.sm_k[kj][c8]) = (kj < nk)
                ? *reinterpret_cast<const uint4*>(k_bf16 + (static_cast<size_t>(k0 + kj) * n_kv + hk) * 256u + c8)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        uint32_t p_frag[2][2] = {{0u, 0u}, {0u, 0u}};
        if (h_valid) {
            float s_acc[2][4];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                s_acc[nt][0] = 0.0f;
                s_acc[nt][1] = 0.0f;
                s_acc[nt][2] = 0.0f;
                s_acc[nt][3] = 0.0f;
            }
            #pragma unroll
            for (uint32_t kd = 0u; kd < 16u; ++kd) {
                const uint32_t ks = kd * 16u;
                const uint32_t qa0 = *reinterpret_cast<const uint32_t*>(&sh.sm_q[g_loc][qr0][ks + 2u * tig]);
                const uint32_t qa1 = *reinterpret_cast<const uint32_t*>(&sh.sm_q[g_loc][qr1][ks + 2u * tig]);
                const uint32_t qa2 = *reinterpret_cast<const uint32_t*>(&sh.sm_q[g_loc][qr0][ks + 2u * tig + 8u]);
                const uint32_t qa3 = *reinterpret_cast<const uint32_t*>(&sh.sm_q[g_loc][qr1][ks + 2u * tig + 8u]);
                #pragma unroll
                for (uint32_t nt = 0u; nt < 2u; ++nt) {
                    const uint32_t kn = nt * 8u + grp;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh.kv.sm_k[kn][ks + 2u * tig]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh.kv.sm_k[kn][ks + 2u * tig + 8u]);
                    q35_mma_bf16(s_acc[nt], qa0, qa1, qa2, qa3, b0, b1);
                }
            }

            float rmax0 = -INFINITY;
            float rmax1 = -INFINITY;
            const uint32_t q_abs0 = tile.q_beg + qr0;
            const uint32_t q_abs1 = tile.q_beg + qr1;
            #pragma unroll
            for (uint32_t nt = 0u; nt < 2u; ++nt) {
                const uint32_t kc0 = nt * 8u + 2u * tig;
                const uint32_t kc1 = kc0 + 1u;
                const bool ok00 = (qr0 < nq) && (kc0 < nk) && (!is_causal || (k0 + kc0) <= q_abs0);
                const bool ok01 = (qr0 < nq) && (kc1 < nk) && (!is_causal || (k0 + kc1) <= q_abs0);
                const bool ok10 = (qr1 < nq) && (kc0 < nk) && (!is_causal || (k0 + kc0) <= q_abs1);
                const bool ok11 = (qr1 < nq) && (kc1 < nk) && (!is_causal || (k0 + kc1) <= q_abs1);
                s_acc[nt][0] = ok00 ? (s_acc[nt][0] * attn_scale) : -INFINITY;
                s_acc[nt][1] = ok01 ? (s_acc[nt][1] * attn_scale) : -INFINITY;
                s_acc[nt][2] = ok10 ? (s_acc[nt][2] * attn_scale) : -INFINITY;
                s_acc[nt][3] = ok11 ? (s_acc[nt][3] * attn_scale) : -INFINITY;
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
            for (int dt = 0; dt < 16; ++dt) {
                o_acc[dt][0] *= alpha0;
                o_acc[dt][1] *= alpha0;
                o_acc[dt][2] *= alpha1;
                o_acc[dt][3] *= alpha1;
            }

            float rsum0 = 0.0f, rsum1 = 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const float p00 = (s_acc[nt][0] == -INFINITY) ? 0.0f : __expf(s_acc[nt][0] - m_new0);
                const float p01 = (s_acc[nt][1] == -INFINITY) ? 0.0f : __expf(s_acc[nt][1] - m_new0);
                const float p10 = (s_acc[nt][2] == -INFINITY) ? 0.0f : __expf(s_acc[nt][2] - m_new1);
                const float p11 = (s_acc[nt][3] == -INFINITY) ? 0.0f : __expf(s_acc[nt][3] - m_new1);
                rsum0 += p00 + p01;
                rsum1 += p10 + p11;
                p_frag[nt][0] = q35_pack2_bf16(q35_f32_to_bf16(p00), q35_f32_to_bf16(p01));
                p_frag[nt][1] = q35_pack2_bf16(q35_f32_to_bf16(p10), q35_f32_to_bf16(p11));
            }
            rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 1);
            rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 2);
            rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 1);
            rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 2);
            l0 += rsum0;
            l1 += rsum1;
        }
        __syncthreads();

        // Step 2: Load & transpose shared V[16, 256] -> sm_vt[256, 16] once for all 4 GQA heads!
        for (uint32_t u = tid; u < 512u; u += 256u) {
            const uint32_t kj = u >> 5;
            const uint32_t c8 = (u & 31u) << 3;
            const uint4 vv = (kj < nk)
                ? *reinterpret_cast<const uint4*>(v_bf16 + (static_cast<size_t>(k0 + kj) * n_kv + hk) * 256u + c8)
                : make_uint4(0u, 0u, 0u, 0u);
            const uint16_t* vb = reinterpret_cast<const uint16_t*>(&vv);
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                sh.kv.sm_vt[c8 + j][kj] = vb[j];
            }
        }
        __syncthreads();

        if (h_valid) {
            const uint32_t d_base = w_d * 128u;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                const uint32_t dr = d_base + dt * 8u + grp;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh.kv.sm_vt[dr][2u * tig]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh.kv.sm_vt[dr][2u * tig + 8u]);
                q35_mma_bf16(o_acc[dt], p_frag[0][0], p_frag[0][1], p_frag[1][0], p_frag[1][1], b0, b1);
            }
        }
        __syncthreads();
    }

    if (h_valid) {
        const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        const uint32_t d_base = w_d * 128u;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const uint32_t dc0 = d_base + dt * 8u + 2u * tig;
            const uint32_t dc1 = dc0 + 1u;
            if (qr0 < nq) {
                const size_t off0 = (static_cast<size_t>(tile.q_beg + qr0) * n_heads + h) * 256u;
                const float g0 = q35_sigmoid(gate_f32[off0 + dc0]);
                const float g1 = q35_sigmoid(gate_f32[off0 + dc1]);
                *reinterpret_cast<float2*>(&out_f32[off0 + dc0]) =
                    make_float2((o_acc[dt][0] * inv_l0) * g0, (o_acc[dt][1] * inv_l0) * g1);
            }
            if (qr1 < nq) {
                const size_t off1 = (static_cast<size_t>(tile.q_beg + qr1) * n_heads + h) * 256u;
                const float g0 = q35_sigmoid(gate_f32[off1 + dc0]);
                const float g1 = q35_sigmoid(gate_f32[off1 + dc1]);
                *reinterpret_cast<float2*>(&out_f32[off1 + dc0]) =
                    make_float2((o_acc[dt][2] * inv_l1) * g0, (o_acc[dt][3] * inv_l1) * g1);
            }
        }
    }
#else
    (void)q_bf16; (void)k_bf16; (void)v_bf16; (void)gate_f32; (void)tiles;
    (void)n_tiles; (void)n_heads; (void)n_kv; (void)is_causal; (void)attn_scale; (void)out_f32;
#endif
}

// Scalar SIMT fallback for `< sm_80` (handles up to 16 queries/tile via 2 passes of 8 warps).
__global__ void __launch_bounds__(256) q35_full_attn_ragged_gated_hd256_fallback_kernel(
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ k_bf16,
    const uint16_t* __restrict__ v_bf16,
    const float* __restrict__ gate_f32,
    const Q35AttnTile* __restrict__ tiles,
    uint32_t n_tiles,
    uint32_t n_heads,
    uint32_t n_kv,
    uint32_t is_causal,
    float attn_scale,
    float* __restrict__ out_f32
) {
    constexpr uint32_t TK = 16u;
    __shared__ uint16_t sm_k[TK][256];
    __shared__ uint16_t sm_v[TK][256];

    const uint32_t tile_idx = blockIdx.x;
    const uint32_t h = blockIdx.y;
    if (tile_idx >= n_tiles || h >= n_heads) return;

    const Q35AttnTile tile = tiles[tile_idx];
    if (tile.q_beg >= tile.q_end || tile.seg_beg >= tile.seg_end) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gqa_ratio = n_heads / n_kv;
    const uint32_t hk = h / gqa_ratio;

    for (uint32_t q_sub = 0u; q_sub < 16u; q_sub += 8u) {
        if (tile.q_beg + q_sub >= tile.q_end) break;
        const uint32_t q_tok = tile.q_beg + q_sub + warp;
        const bool q_valid = (q_tok < tile.q_end);

        float q_reg[8];
        float o_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (q_valid) {
            const uint16_t* qp = q_bf16 + (static_cast<size_t>(q_tok) * n_heads + h) * 256u + lane * 8u;
            const uint4 qv = *reinterpret_cast<const uint4*>(qp);
            const uint16_t* q16 = reinterpret_cast<const uint16_t*>(&qv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) q_reg[i] = q35_bf16_to_f32(q16[i]);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) q_reg[i] = 0.0f;
        }

        float m_max = -INFINITY;
        float l_sum = 0.0f;
        const uint32_t k_limit = is_causal ? tile.q_end : tile.seg_end;
        for (uint32_t k0 = tile.seg_beg; k0 < k_limit; k0 += TK) {
            const uint32_t nk = (k_limit - k0 < TK) ? (k_limit - k0) : TK;
            for (uint32_t u = tid; u < TK * 32u; u += 256u) {
                const uint32_t kj = u >> 5;
                const uint32_t c8 = (u & 31u) * 8u;
                if (kj < nk) {
                    const size_t kv_base = (static_cast<size_t>(k0 + kj) * n_kv + hk) * 256u + c8;
                    *reinterpret_cast<uint4*>(&sm_k[kj][c8]) = *reinterpret_cast<const uint4*>(k_bf16 + kv_base);
                    *reinterpret_cast<uint4*>(&sm_v[kj][c8]) = *reinterpret_cast<const uint4*>(v_bf16 + kv_base);
                } else {
                    *reinterpret_cast<uint4*>(&sm_k[kj][c8]) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&sm_v[kj][c8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();

            if (q_valid) {
                float scores[TK];
                float tile_max = -INFINITY;
                for (uint32_t kj = 0u; kj < nk; ++kj) {
                    if (is_causal && (k0 + kj) > q_tok) {
                        scores[kj] = -INFINITY;
                        continue;
                    }
                    const uint4 kv = *reinterpret_cast<const uint4*>(&sm_k[kj][lane * 8u]);
                    const uint16_t* k16 = reinterpret_cast<const uint16_t*>(&kv);
                    float dot = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) dot = fmaf(q_reg[i], q35_bf16_to_f32(k16[i]), dot);
                    dot = q35_warp_reduce_sum(dot) * attn_scale;
                    scores[kj] = dot;
                    tile_max = fmaxf(tile_max, dot);
                }
                if (tile_max > -INFINITY) {
                    const float m_new = fmaxf(m_max, tile_max);
                    const float alpha = (m_max == -INFINITY) ? 0.0f : __expf(m_max - m_new);
                    l_sum *= alpha;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) o_reg[i] *= alpha;
                    for (uint32_t kj = 0u; kj < nk; ++kj) {
                        const float sc = scores[kj];
                        if (sc == -INFINITY) continue;
                        const float p = __expf(sc - m_new);
                        l_sum += p;
                        const uint4 vv = *reinterpret_cast<const uint4*>(&sm_v[kj][lane * 8u]);
                        const uint16_t* v16 = reinterpret_cast<const uint16_t*>(&vv);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) o_reg[i] = fmaf(p, q35_bf16_to_f32(v16[i]), o_reg[i]);
                    }
                    m_max = m_new;
                }
            }
            __syncthreads();
        }

        if (q_valid) {
            const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
            const size_t base = (static_cast<size_t>(q_tok) * n_heads + h) * 256u + lane * 8u;
            const float* gp = gate_f32 + base;
            float* op = out_f32 + base;
            #pragma unroll
            for (int i = 0; i < 8; ++i) op[i] = (o_reg[i] * inv_l) * q35_sigmoid(gp[i]);
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Row Gather / Scatter + Exact FP32 GPU Readout Heads (`cls` + `ScalarHead`)
// ---------------------------------------------------------------------------

__global__ void q35_gather_rows_f32_kernel(
    const float* __restrict__ src,
    const uint32_t* __restrict__ row_indices,
    float* __restrict__ dst,
    uint32_t n_rows,
    uint32_t d
) {
    const uint32_t r = blockIdx.x;
    if (r >= n_rows) return;
    const uint32_t src_row = row_indices[r];
    const float* sp = src + static_cast<size_t>(src_row) * d;
    float* dp = dst + static_cast<size_t>(r) * d;
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
        dp[i] = sp[i];
    }
}

__global__ void q35_scatter_rows_f32_kernel(
    const float* __restrict__ src_vis,
    const uint32_t* __restrict__ dst_indices,
    float* __restrict__ dst,
    uint32_t n_vis_tok,
    uint32_t d
) {
    const uint32_t r = blockIdx.x;
    if (r >= n_vis_tok) return;
    const uint32_t dst_row = dst_indices[r];
    const float* sp = src_vis + static_cast<size_t>(r) * d;
    float* dp = dst + static_cast<size_t>(dst_row) * d;
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
        dp[i] = sp[i];
    }
}

// 8 warps/CTA = 8 classes/CTA per readout row; exact FP32 dot product.
__global__ void __launch_bounds__(256) q35_cls_logits_f32_kernel(
    const float* __restrict__ normed_h,
    const float* __restrict__ cls_w,
    float* __restrict__ logits_out,
    uint32_t n_rows,
    uint32_t num_classes,
    uint32_t d
) {
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t cls = blockIdx.x * 8u + warp;
    const uint32_t row = blockIdx.y;
    if (row >= n_rows || cls >= num_classes) return;

    const float* h_row = normed_h + static_cast<size_t>(row) * d;
    const float* w_row = cls_w + static_cast<size_t>(cls) * d;
    float acc = 0.0f;
    if ((d & 3u) == 0u) {
        const uint32_t d4 = d >> 2;
        const float4* h4 = reinterpret_cast<const float4*>(h_row);
        const float4* w4 = reinterpret_cast<const float4*>(w_row);
        for (uint32_t i = lane; i < d4; i += 32u) {
            const float4 hv = h4[i];
            const float4 wv = w4[i];
            acc = fmaf(hv.x, wv.x, acc);
            acc = fmaf(hv.y, wv.y, acc);
            acc = fmaf(hv.z, wv.z, acc);
            acc = fmaf(hv.w, wv.w, acc);
        }
    } else {
        for (uint32_t i = lane; i < d; i += 32u) {
            acc = fmaf(h_row[i], w_row[i], acc);
        }
    }
    acc = q35_warp_reduce_sum(acc);
    if (lane == 0u) {
        logits_out[static_cast<size_t>(row) * num_classes + cls] = acc;
    }
}

__global__ void __launch_bounds__(256) q35_layernorm_affine_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ out,
    uint32_t n_rows,
    uint32_t d
) {
    __shared__ float smem_warp[8];
    const uint32_t r = blockIdx.x;
    if (r >= n_rows) return;
    const float* row = x + static_cast<size_t>(r) * d;
    float* dst = out + static_cast<size_t>(r) * d;

    float sum = 0.0f;
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
        sum += row[i];
    }
    const float mean = q35_block_reduce_sum(sum, smem_warp) / static_cast<float>(d);

    float var_sum = 0.0f;
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
        const float diff = row[i] - mean;
        var_sum = fmaf(diff, diff, var_sum);
    }
    const float var = q35_block_reduce_sum(var_sum, smem_warp) / static_cast<float>(d);
    const float inv_std = rsqrtf(var + 1e-5f);
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
        dst[i] = (row[i] - mean) * inv_std * __ldg(&w[i]) + __ldg(&b[i]);
    }
}

// 1 CTA (256 threads = 8 warps) per output scalar (`out_idx in 0..out_count`).
__global__ void __launch_bounds__(256) q35_scalar_head_mlp_f32_kernel(
    const float* __restrict__ normed,
    const float* __restrict__ in_w,
    const float* __restrict__ in_b,
    const float* __restrict__ out_w,
    float out_b,
    float* __restrict__ out_f32,
    uint32_t out_count,
    uint32_t in_dim,
    uint32_t width
) {
    __shared__ float smem_warp[8];
    const uint32_t o = blockIdx.x;
    if (o >= out_count) return;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n_warps = blockDim.x >> 5;
    const float* feat = normed + static_cast<size_t>(o) * in_dim;

    float warp_out_sum = 0.0f;
    for (uint32_t j = warp; j < width; j += n_warps) {
        const float* w_row = in_w + static_cast<size_t>(j) * in_dim;
        float dot = 0.0f;
        for (uint32_t i = lane; i < in_dim; i += 32u) {
            dot = fmaf(feat[i], w_row[i], dot);
        }
        dot = q35_warp_reduce_sum(dot);
        if (lane == 0u) {
            const float h = dot + __ldg(&in_b[j]);
            warp_out_sum = fmaf(q35_silu(h), __ldg(&out_w[j]), warp_out_sum);
        }
    }
    if (lane != 0u) warp_out_sum = 0.0f;
    const float total = q35_block_reduce_sum(warp_out_sum, smem_warp);
    if (threadIdx.x == 0u) {
        out_f32[o] = q35_sigmoid(total + out_b);
    }
}

static int q35_device_sm_major() {
    int dev = 0;
    int major = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) {
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    }
    return major;
}

} // namespace

extern "C" {

int32_t loopy_cuda_q35_rmsnorm_f32(
    uint64_t stream, uint64_t x, uint64_t weight, uint64_t out,
    uint32_t n_tok, uint32_t d, float eps
) {
    if (n_tok == 0u || d == 0u) return cudaSuccess;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    q35_rmsnorm_f32_kernel<<<n_tok, 256, 0, st>>>(
        reinterpret_cast<const float*>(static_cast<uintptr_t>(x)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(weight)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(out)),
        n_tok, d, eps
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_q35_residual_add_f32(
    uint64_t stream, uint64_t dst, uint64_t src, uint64_t count
) {
    if (count == 0u) return cudaSuccess;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    const uint64_t vec_n = (count >> 2) + ((count & 3u) ? 1u : 0u);
    const uint32_t blocks = static_cast<uint32_t>((vec_n + 255u) / 256u);
    q35_residual_add_f32_kernel<<<blocks, 256, 0, st>>>(
        reinterpret_cast<float*>(static_cast<uintptr_t>(dst)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(src)),
        count
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_q35_silu_mul_f32(
    uint64_t stream, uint64_t gate, uint64_t up, uint64_t out, uint64_t count
) {
    if (count == 0u) return cudaSuccess;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    const uint32_t blocks = static_cast<uint32_t>((count + 255u) / 256u);
    q35_silu_mul_f32_kernel<<<blocks, 256, 0, st>>>(
        reinterpret_cast<const float*>(static_cast<uintptr_t>(gate)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(up)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(out)),
        count
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_q35_swiglu_interleaved_f32(
    uint64_t stream, uint64_t gate_up, uint64_t out, uint32_t n_tok, uint32_t ff
) {
    if (n_tok == 0u || ff == 0u) return cudaSuccess;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    const uint64_t total = static_cast<uint64_t>(n_tok) * ff;
    const uint64_t items = ((ff & 3u) == 0u) ? (total >> 2) : total;
    const uint32_t blocks = static_cast<uint32_t>((items + 255u) / 256u);
    q35_swiglu_interleaved_f32_kernel<<<blocks, 256, 0, st>>>(
        reinterpret_cast<const float*>(static_cast<uintptr_t>(gate_up)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(out)),
        n_tok, ff
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_q35_gdn_beta_decay_f32(
    uint64_t stream, uint64_t ba, uint64_t ssm_a, uint64_t dt_bias,
    uint64_t beta_out, uint64_t g_out, uint32_t n_tok, uint32_t h_v
) {
    if (n_tok == 0u || h_v == 0u) return cudaSuccess;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    const uint32_t total = n_tok * h_v;
    const uint32_t blocks = (total + 255u) / 256u;
    q35_gdn_beta_decay_kernel<<<blocks, 256, 0, st>>>(
        reinterpret_cast<const float*>(static_cast<uintptr_t>(ba)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(ssm_a)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(dt_bias)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(beta_out)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(g_out)),
        n_tok, h_v
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_q35_gdn_conv1d_silu_l2norm_ragged(
    uint64_t stream, uint64_t qkvz, uint32_t qkvz_stride, uint64_t conv_w,
    uint64_t seg_offsets, uint32_t n_segs, uint32_t h_k, uint32_t h_v,
    uint32_t head_k_dim, uint32_t head_v_dim, uint32_t conv_kernel, float eps,
    uint64_t q_out, uint64_t k_out, uint64_t v_out
) {
    if (n_segs == 0u) return cudaSuccess;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    const dim3 grid(2u * h_k + h_v, n_segs);
    q35_gdn_conv1d_silu_l2norm_ragged_kernel<<<grid, 128, 0, st>>>(
        reinterpret_cast<const float*>(static_cast<uintptr_t>(qkvz)),
        qkvz_stride,
        reinterpret_cast<const float*>(static_cast<uintptr_t>(conv_w)),
        reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(seg_offsets)),
        n_segs, h_k, h_v, head_k_dim, head_v_dim, conv_kernel, eps,
        reinterpret_cast<float*>(static_cast<uintptr_t>(q_out)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(k_out)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(v_out))
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_q35_gdn_prefill_ragged_silu(
    uint64_t stream, uint64_t q, uint64_t k, uint64_t v, uint64_t g, uint64_t beta,
    uint64_t seg_offsets, uint32_t n_segs, uint32_t n_tok, uint32_t h_k, uint32_t h_v,
    uint64_t out, uint64_t z, uint32_t z_stride, uint32_t z_offset,
    uint64_t ssm_norm, float eps
) {
    if (n_segs == 0u || n_tok == 0u) return cudaSuccess;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    const dim3 grid_rec(h_v, 16u, n_segs);
    q35_gdn_prefill_ragged_stateless_kernel<false><<<grid_rec, 256, 0, st>>>(
        reinterpret_cast<const float*>(static_cast<uintptr_t>(q)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(k)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(v)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(g)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(beta)),
        reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(seg_offsets)),
        n_segs, h_k, h_v,
        reinterpret_cast<float*>(static_cast<uintptr_t>(out))
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int32_t>(err);

    const dim3 grid_norm(n_tok, h_v);
    q35_gdn_silu_gated_rmsnorm_kernel<<<grid_norm, 128, 0, st>>>(
        reinterpret_cast<float*>(static_cast<uintptr_t>(out)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(z)),
        z_stride, z_offset,
        reinterpret_cast<const float*>(static_cast<uintptr_t>(ssm_norm)),
        n_tok, h_v, eps
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_q35_gdn_prefill_ragged_wy_tc(
    uint64_t stream,
    uint64_t q, uint64_t k, uint64_t v, uint64_t g, uint64_t beta,
    uint64_t seg_offsets, uint64_t wy_chunks, uint64_t seg_wy_ranges,
    uint32_t n_segs, uint32_t n_wy_chunks, uint32_t n_tok,
    uint32_t h_k, uint32_t h_v,
    uint64_t wy_w, uint64_t wy_u, uint64_t wy_q_sc, uint64_t wy_k_sc, uint64_t wy_qk, uint64_t wy_g_end,
    uint64_t out, uint64_t z, uint32_t z_stride, uint32_t z_offset,
    uint64_t ssm_norm, float eps
) {
    if (n_segs == 0u || n_tok == 0u) return cudaSuccess;
    if (n_wy_chunks == 0u || (h_v % h_k) != 0u || q35_device_sm_major() < 8) {
        return loopy_cuda_q35_gdn_prefill_ragged_silu(
            stream, q, k, v, g, beta, seg_offsets, n_segs, n_tok, h_k, h_v,
            out, z, z_stride, z_offset, ssm_norm, eps
        );
    }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));

    // 1. Short segments (< 64 tokens) run directly in warp registers.
    const dim3 grid_short(h_v, 16u, n_segs);
    q35_gdn_prefill_ragged_stateless_kernel<true><<<grid_short, 256, 0, st>>>(
        reinterpret_cast<const float*>(static_cast<uintptr_t>(q)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(k)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(v)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(g)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(beta)),
        reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(seg_offsets)),
        n_segs, h_k, h_v,
        reinterpret_cast<float*>(static_cast<uintptr_t>(out))
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int32_t>(err);

    // 2. Long segments (len >= 64) run 2-Stage BT=64 BF16 Tensor-Core WY (37.5 KiB SMEM = 2 CTAs/SM).
    const dim3 grid_prep(n_wy_chunks, h_k);
    q35_gdn_wy_prep_ragged_bt64_tc_kernel<<<grid_prep, 256, 0, st>>>(
        reinterpret_cast<const float*>(static_cast<uintptr_t>(q)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(k)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(v)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(g)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(beta)),
        reinterpret_cast<const Q35WyChunkDesc*>(static_cast<uintptr_t>(wy_chunks)),
        n_wy_chunks, h_k, h_v,
        reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(wy_w)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(wy_u)),
        reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(wy_q_sc)),
        reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(wy_k_sc)),
        reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(wy_qk)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(wy_g_end))
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int32_t>(err);

    const dim3 grid_rec(h_v, 8u, n_segs);
    q35_gdn_wy_recurrence_ragged_bt64_tc_kernel<<<grid_rec, 128, 0, st>>>(
        reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(wy_w)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(wy_u)),
        reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(wy_q_sc)),
        reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(wy_k_sc)),
        reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(wy_qk)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(wy_g_end)),
        reinterpret_cast<const Q35WyChunkDesc*>(static_cast<uintptr_t>(wy_chunks)),
        reinterpret_cast<const Q35SegWyRange*>(static_cast<uintptr_t>(seg_wy_ranges)),
        n_segs, h_v,
        reinterpret_cast<float*>(static_cast<uintptr_t>(out))
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int32_t>(err);

    // 3. Exact Qwen3.5 SiLU-gated RMSNorm across all tokens.
    const dim3 grid_norm(n_tok, h_v);
    q35_gdn_silu_gated_rmsnorm_kernel<<<grid_norm, 128, 0, st>>>(
        reinterpret_cast<float*>(static_cast<uintptr_t>(out)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(z)),
        z_stride, z_offset,
        reinterpret_cast<const float*>(static_cast<uintptr_t>(ssm_norm)),
        n_tok, h_v, eps
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_q35_full_attn_prep_bf16(
    uint64_t stream, uint64_t q_full, uint64_t k_in, uint64_t v_in, uint32_t qkv_stride,
    uint64_t q_norm, uint64_t k_norm, uint64_t pos_3d,
    uint32_t n_tok, uint32_t n_heads, uint32_t n_kv, uint32_t head_dim,
    uint32_t rope_dim, float rope_theta, float eps,
    uint64_t q_bf16_out, uint64_t gate_out, uint64_t k_bf16_out, uint64_t v_bf16_out
) {
    if (n_tok == 0u) return cudaSuccess;
    if (head_dim > 256u) return cudaErrorInvalidValue;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    const dim3 grid(n_tok, n_heads + n_kv);
    q35_full_attn_prep_bf16_kernel<<<grid, head_dim, 0, st>>>(
        reinterpret_cast<const float*>(static_cast<uintptr_t>(q_full)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(k_in)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(v_in)),
        qkv_stride,
        reinterpret_cast<const float*>(static_cast<uintptr_t>(q_norm)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(k_norm)),
        reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(pos_3d)),
        n_tok, n_heads, n_kv, head_dim, rope_dim, rope_theta, eps,
        reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(q_bf16_out)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(gate_out)),
        reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(k_bf16_out)),
        reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(v_bf16_out))
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_q35_full_attn_ragged_gated_f32(
    uint64_t stream, uint64_t q_bf16, uint64_t k_bf16, uint64_t v_bf16,
    uint64_t gate_f32, uint64_t tiles, uint32_t n_tiles,
    uint32_t n_heads, uint32_t n_kv, uint32_t is_causal, float attn_scale,
    uint64_t out_f32
) {
    if (n_tiles == 0u || n_heads == 0u || n_kv == 0u) return cudaSuccess;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    if ((n_heads % n_kv) == 0u && q35_device_sm_major() >= 8) {
        const uint32_t gqa_ratio = n_heads / n_kv;
        const dim3 grid(n_tiles, n_kv, (gqa_ratio + 3u) / 4u);
        q35_full_attn_ragged_tc_hd256_kernel<<<grid, 256, 0, st>>>(
            reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(q_bf16)),
            reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(k_bf16)),
            reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(v_bf16)),
            reinterpret_cast<const float*>(static_cast<uintptr_t>(gate_f32)),
            reinterpret_cast<const Q35AttnTile*>(static_cast<uintptr_t>(tiles)),
            n_tiles, n_heads, n_kv, is_causal, attn_scale,
            reinterpret_cast<float*>(static_cast<uintptr_t>(out_f32))
        );
    } else {
        const dim3 grid(n_tiles, n_heads);
        q35_full_attn_ragged_gated_hd256_fallback_kernel<<<grid, 256, 0, st>>>(
            reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(q_bf16)),
            reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(k_bf16)),
            reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(v_bf16)),
            reinterpret_cast<const float*>(static_cast<uintptr_t>(gate_f32)),
            reinterpret_cast<const Q35AttnTile*>(static_cast<uintptr_t>(tiles)),
            n_tiles, n_heads, n_kv, is_causal, attn_scale,
            reinterpret_cast<float*>(static_cast<uintptr_t>(out_f32))
        );
    }
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_q35_gather_rows_f32(
    uint64_t stream, uint64_t src, uint64_t row_indices, uint64_t dst,
    uint32_t n_rows, uint32_t d
) {
    if (n_rows == 0u || d == 0u) return cudaSuccess;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    q35_gather_rows_f32_kernel<<<n_rows, 256, 0, st>>>(
        reinterpret_cast<const float*>(static_cast<uintptr_t>(src)),
        reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(row_indices)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(dst)),
        n_rows, d
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_q35_scatter_rows_f32(
    uint64_t stream, uint64_t src_vis, uint64_t dst_indices, uint64_t dst,
    uint32_t n_vis_tok, uint32_t d
) {
    if (n_vis_tok == 0u || d == 0u) return cudaSuccess;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    q35_scatter_rows_f32_kernel<<<n_vis_tok, 256, 0, st>>>(
        reinterpret_cast<const float*>(static_cast<uintptr_t>(src_vis)),
        reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(dst_indices)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(dst)),
        n_vis_tok, d
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_q35_cls_logits_f32(
    uint64_t stream, uint64_t normed_h, uint64_t cls_w, uint64_t logits_out,
    uint32_t n_rows, uint32_t num_classes, uint32_t d
) {
    if (n_rows == 0u || num_classes == 0u || d == 0u) return cudaSuccess;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    const dim3 grid((num_classes + 7u) / 8u, n_rows);
    q35_cls_logits_f32_kernel<<<grid, 256, 0, st>>>(
        reinterpret_cast<const float*>(static_cast<uintptr_t>(normed_h)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(cls_w)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(logits_out)),
        n_rows, num_classes, d
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_q35_scalar_head_f32(
    uint64_t stream,
    uint64_t states, uint64_t norm_w, uint64_t norm_b,
    uint64_t in_w, uint64_t in_b, uint64_t out_w, float out_b,
    uint64_t normed_tmp, uint64_t out_f32,
    uint32_t n_rows, uint32_t hidden, uint32_t slots, uint32_t width
) {
    if (n_rows == 0u || hidden == 0u || slots == 0u || width == 0u) return cudaSuccess;
    if ((n_rows % slots) != 0u) return cudaErrorInvalidValue;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    q35_layernorm_affine_f32_kernel<<<n_rows, 256, 0, st>>>(
        reinterpret_cast<const float*>(static_cast<uintptr_t>(states)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(norm_w)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(norm_b)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(normed_tmp)),
        n_rows, hidden
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int32_t>(err);

    const uint32_t out_count = n_rows / slots;
    const uint32_t in_dim = hidden * slots;
    q35_scalar_head_mlp_f32_kernel<<<out_count, 256, 0, st>>>(
        reinterpret_cast<const float*>(static_cast<uintptr_t>(normed_tmp)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(in_w)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(in_b)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(out_w)),
        out_b,
        reinterpret_cast<float*>(static_cast<uintptr_t>(out_f32)),
        out_count, in_dim, width
    );
    return static_cast<int32_t>(cudaGetLastError());
}

} // extern "C"
