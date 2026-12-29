// Qwen3.5 Dense / SenseNova-Decision-4B Packed Ragged Batch CUDA Kernels.
// Zero-KV-cache, zero-GDN-state single-shot decision forward pass supporting
// C = 1..128+ concurrent packed requests, exact SiLU-gated GDN RMSNorm,
// Partial 3D IMRoPE, and Bidirectional / Causal GQA-4 FlashAttention (head_dim=256).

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

// ---------------------------------------------------------------------------
// 1. RMSNorm / Residual Add / Dense SwiGLU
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

// ---------------------------------------------------------------------------
// 2. Qwen3.5 Gated DeltaNet: Beta/Decay + Stateless Ragged Conv1D + Recurrence + SiLU Gated Norm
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
    g_out[idx] = __ldg(&ssm_a[h]) * sp;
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

    const uint32_t hk = hv % h_k;
    const float scale = rsqrtf(128.0f);

    float sx = 0.0f, sy = 0.0f, sz = 0.0f, sw = 0.0f;
    for (uint32_t t = t_beg; t < t_end; ++t) {
        const float4 kv = reinterpret_cast<const float4*>(k + (static_cast<size_t>(t) * h_k + hk) * 128u)[lane];
        const float4 qv = reinterpret_cast<const float4*>(q + (static_cast<size_t>(t) * h_k + hk) * 128u)[lane];
        const float decay = expf(g[static_cast<size_t>(t) * h_v + hv]);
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

    const uint32_t d = threadIdx.x; // 0..127
    float* o_ptr = out + (static_cast<size_t>(tok) * h_v + hv) * 128u;
    const float* z_ptr = z + static_cast<size_t>(tok) * z_stride + z_offset + hv * 128u;

    const float val = o_ptr[d];
    const float ss = q35_block_reduce_sum(val * val, smem_warp);
    const float inv = rsqrtf(ss / 128.0f + eps);
    o_ptr[d] = (val * inv * __ldg(&ssm_norm[d])) * q35_silu(z_ptr[d]);
}

// ---------------------------------------------------------------------------
// 3. Full Attention Prep (QK-Norm + Partial 3D IMRoPE + Q/Gate Split + BF16 Pack)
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

    if (h_idx < n_heads) {
        const size_t qg_base = (static_cast<size_t>(tok) * n_heads + h_idx) * (2u * head_dim);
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
        const size_t kv_off = (static_cast<size_t>(tok) * n_kv + hk) * head_dim + d;
        const float kv = k_in[kv_off];
        const float ss = q35_block_reduce_sum(kv * kv, smem_warp);
        const float inv = rsqrtf(ss / static_cast<float>(head_dim) + eps);
        smem_head[d] = kv * inv * __ldg(&k_norm[d]);
        __syncthreads();
        q35_apply_partial_imrope_3d(smem_head, pt, ph, pw, rope_dim, rope_theta, d, head_dim);
        __syncthreads();

        k_bf16_out[kv_off] = q35_f32_to_bf16(smem_head[d]);
        v_bf16_out[kv_off] = q35_f32_to_bf16(v_in[kv_off]);
    }
}

// ---------------------------------------------------------------------------
// 4. Packed Ragged Bidirectional / Causal GQA Attention (head_dim = 256) + Sigmoid Gate
//    8 warps (256 threads) per CTA: each warp owns 1 query token (32 lanes x 8 dims = 256).
//    Cooperative 16-key BF16 SMEM tiles (16 KB total) -> 8x HBM reuse, high occupancy!
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256) q35_full_attn_ragged_gated_hd256_kernel(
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
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gqa_ratio = n_heads / n_kv;
    const uint32_t hk = h / gqa_ratio;

    const uint32_t q_tok = tile.q_beg + warp;
    const bool q_valid = (q_tok < tile.q_end);

    float q_reg[8];
    float o_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (q_valid) {
        const uint16_t* qp = q_bf16 + (static_cast<size_t>(q_tok) * n_heads + h) * 256u + lane * 8u;
        const uint4 qv = *reinterpret_cast<const uint4*>(qp);
        const uint16_t* q16 = reinterpret_cast<const uint16_t*>(&qv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            q_reg[i] = q35_bf16_to_f32(q16[i]);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) q_reg[i] = 0.0f;
    }

    float m_max = -INFINITY;
    float l_sum = 0.0f;

    const uint32_t k_limit = is_causal ? tile.q_end : tile.seg_end;
    for (uint32_t k0 = tile.seg_beg; k0 < k_limit; k0 += TK) {
        const uint32_t nk = (k_limit - k0 < TK) ? (k_limit - k0) : TK;
        // 256 threads collaboratively load 16 x 256 BF16 = 512 uint4s (2 iterations/thread)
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
                for (int i = 0; i < 8; ++i) {
                    dot = fmaf(q_reg[i], q35_bf16_to_f32(k16[i]), dot);
                }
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
                    for (int i = 0; i < 8; ++i) {
                        o_reg[i] = fmaf(p, q35_bf16_to_f32(v16[i]), o_reg[i]);
                    }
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
        for (int i = 0; i < 8; ++i) {
            op[i] = (o_reg[i] * inv_l) * q35_sigmoid(gp[i]);
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Row Gather (Readout Hidden States) & Scatter (Vision Embeddings)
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
    q35_gdn_prefill_ragged_stateless_kernel<<<grid_rec, 256, 0, st>>>(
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

int32_t loopy_cuda_q35_full_attn_prep_bf16(
    uint64_t stream, uint64_t q_full, uint64_t k_in, uint64_t v_in,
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
    if (n_tiles == 0u) return cudaSuccess;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    const dim3 grid(n_tiles, n_heads);
    q35_full_attn_ragged_gated_hd256_kernel<<<grid, 256, 0, st>>>(
        reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(q_bf16)),
        reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(k_bf16)),
        reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(v_bf16)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(gate_f32)),
        reinterpret_cast<const Q35AttnTile*>(static_cast<uintptr_t>(tiles)),
        n_tiles, n_heads, n_kv, is_causal, attn_scale,
        reinterpret_cast<float*>(static_cast<uintptr_t>(out_f32))
    );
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

} // extern "C"
