// Blackwell sm_120a native hardware block-scaled FP4xFP4 Tensor Core grouped MoE
// (`mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3`)
// for Qwen4-Apex NVFP4 routed MoE weights (`GGML_TYPE_NVFP4`: E2M1 nibbles + UE4M3 per-16 scales
// + optional per-expert F32 tensor scale).
//
// Zero host sync, zero FP16 weight dequant buffer, 3-stage cp.async pipeline, CUDA-Graph-capture-safe!
// Included from `qwen4_quant.cu` (same translation unit as `qwen4_mmq.cuh`).

#pragma once

namespace qwen4_mmq_nvfp4 {

#if defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FEAT_SM120_ALL)
#define Q4_NVFP4_HAS_MMA 1
#else
#define Q4_NVFP4_HAS_MMA 0
#endif

constexpr uint32_t BM = 64u;
constexpr uint32_t BK = 64u;
constexpr uint32_t A_ROW_BYTES = 32u;   // 64 E2M1 nibbles
constexpr uint32_t A_LD = 48u;          // padded 16B-aligned stride (conflict-free ldmatrix)
constexpr uint32_t B_ROW_BYTES = 32u;
constexpr uint32_t B_LD = 48u;
constexpr uint32_t STAGES = 3u;

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp16(void* dst, const void* src, bool ok) {
    const uint32_t s = smem_u32(dst);
    const int n = ok ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(src), "r"(n));
}

__device__ __forceinline__ void cp4(void* dst, const void* src, bool ok) {
    const uint32_t s = smem_u32(dst);
    const int n = ok ? 4 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(s), "l"(src), "r"(n));
}

__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void ldsm4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_u32(p)));
}

__device__ __forceinline__ void mma_mxf4nvf4(
    float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb
) {
#if Q4_NVFP4_HAS_MMA
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
#else
    (void)c; (void)a; (void)b0; (void)b1; (void)sfa; (void)sfb;
    __trap();
#endif
}

__device__ __forceinline__ uint32_t e2m1_code_sw(float v) {
    const float a = fabsf(v);
    const uint32_t c = static_cast<uint32_t>(a > 0.25f) + static_cast<uint32_t>(a >= 0.75f)
        + static_cast<uint32_t>(a > 1.25f) + static_cast<uint32_t>(a >= 1.75f)
        + static_cast<uint32_t>(a > 2.5f) + static_cast<uint32_t>(a >= 3.5f)
        + static_cast<uint32_t>(a > 5.0f);
    return (c != 0u && v < 0.0f) ? (c | 8u) : c;
}

__device__ __forceinline__ uint32_t e2m1x2_pack(float v0, float v1) {
#if Q4_NVFP4_HAS_MMA
    unsigned short r;
    asm("{ .reg .b8 p; cvt.rn.satfinite.e2m1x2.f32 p, %2, %1; mov.b16 %0, {p, 0}; }"
        : "=h"(r)
        : "f"(v0), "f"(v1));
    uint32_t out = static_cast<uint32_t>(r) & 0xFFu;
    // Canonicalize -0.0 (0x8) to +0.0 (0x0) cleanly.
    out &= 0x77u | (((out & 0x77u) + 0x77u) & 0x88u);
    return out;
#else
    return e2m1_code_sw(v0) | (e2m1_code_sw(v1) << 4);
#endif
}

__device__ __forceinline__ uint32_t ue4m3_up(float s) {
    if (!(s > 0.0f)) return 0u;
    if (s >= 448.0f) return 0x7Eu;
    if (s < 0.015625f) {
        return static_cast<uint32_t>(ceilf(s * 512.0f));
    }
    const uint32_t b = __float_as_uint(s);
    int e = static_cast<int>((b >> 23) & 0xFFu) - 127;
    uint32_t m = ((b & 0x7FFFFFu) + 0xFFFFFu) >> 20;
    if (m == 8u) {
        m = 0u;
        ++e;
    }
    const uint32_t c = (static_cast<uint32_t>(e + 7) << 3) | m;
    return c > 0x7Eu ? 0x7Eu : c;
}

__device__ __forceinline__ float ue4m3_val(uint32_t c) {
    const uint32_t e = (c >> 3) & 0xFu;
    const uint32_t m = c & 7u;
    if (e == 0u) return static_cast<float>(m) * 0.001953125f;
    return __uint_as_float(((e + 120u) << 23) | (m << 20));
}

// Quantizes `n_rows_act` F32 activation rows of length `K` (`K % 64 == 0`) into standard
// block-scaled NVFP4 (`act_q [n_rows, K/2]`, `act_sf [n_rows, K/16]`, `act_gs [n_rows]`).
// One CTA (256 threads) per row.
__global__ void __launch_bounds__(256) qwen4_nvfp4_quant_rows_kernel(
    const float* __restrict__ x,
    uint32_t n_rows_act,
    uint32_t K,
    uint8_t* __restrict__ act_q,
    uint8_t* __restrict__ act_sf,
    float* __restrict__ act_gs
) {
    __shared__ float s_red[8];
    const uint32_t r = blockIdx.x;
    if (r >= n_rows_act) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const float* xr = x + static_cast<size_t>(r) * K;

    float amax = 0.0f;
    for (uint32_t c = tid; c < K; c += 256u) {
        amax = fmaxf(amax, fabsf(loopy_ld_act(&xr[c])));
    }
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
    }
    if (lane == 0u) s_red[warp] = amax;
    __syncthreads();
    float row_max = s_red[0];
#pragma unroll
    for (uint32_t w = 1u; w < 8u; ++w) {
        row_max = fmaxf(row_max, s_red[w]);
    }
    const float G = (row_max > 0.0f) ? (row_max * (1.0f / (6.0f * 448.0f))) : 0.0f;
    const float g6 = G * 6.0f;
    if (tid == 0u) {
        act_gs[r] = G;
    }

    // One thread per 16-element sub-block!
    const uint32_t n_subs = K >> 4;
    uint2* q_row = reinterpret_cast<uint2*>(act_q + static_cast<size_t>(r) * (K >> 1));
    uint8_t* sf_row = act_sf + static_cast<size_t>(r) * n_subs;
    for (uint32_t sb = tid; sb < n_subs; sb += 256u) {
        const uint32_t c0 = sb << 4;
        float v[16];
        float bmax = 0.0f;
        const float4* x4 = reinterpret_cast<const float4*>(xr + c0);
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const float4 f = loopy_ld_act(&x4[i]);
            v[i * 4u + 0u] = f.x; bmax = fmaxf(bmax, fabsf(f.x));
            v[i * 4u + 1u] = f.y; bmax = fmaxf(bmax, fabsf(f.y));
            v[i * 4u + 2u] = f.z; bmax = fmaxf(bmax, fabsf(f.z));
            v[i * 4u + 3u] = f.w; bmax = fmaxf(bmax, fabsf(f.w));
        }
        const uint32_t sc = (g6 > 0.0f && bmax > 0.0f) ? ue4m3_up(__fdiv_rn(bmax, g6)) : 0u;
        const float S = __fmul_rn(ue4m3_val(sc), G);
        const float inv_S = (S > 0.0f) ? __fdiv_rn(1.0f, S) : 0.0f;
        uint32_t w0 = 0u, w1 = 0u;
#pragma unroll
        for (uint32_t k = 0u; k < 8u; k += 2u) {
            const uint32_t b8 = (S > 0.0f)
                ? e2m1x2_pack(__fmul_rn(v[k], inv_S), __fmul_rn(v[k + 1u], inv_S))
                : 0u;
            w0 |= b8 << (k * 4u);
        }
#pragma unroll
        for (uint32_t k = 0u; k < 8u; k += 2u) {
            const uint32_t b8 = (S > 0.0f)
                ? e2m1x2_pack(__fmul_rn(v[8u + k], inv_S), __fmul_rn(v[8u + k + 1u], inv_S))
                : 0u;
            w1 |= b8 << (k * 4u);
        }
        q_row[sb] = make_uint2(w0, w1);
        sf_row[sb] = static_cast<uint8_t>(sc);
    }
}

template <uint32_t BN>
struct Smem {
    uint8_t a[STAGES][BM][A_LD];
    uint8_t b[STAGES][BN][B_LD];
    uint32_t as[STAGES][BM];
    uint32_t bs[STAGES][BN];
    int32_t tok_or_pair[BN];
    float col_gs[BN];
};

// MODE 1 = Gate+Up fused + SwiGLU -> inter_f32 [pairs, moe_ff]
// MODE 2 = Down -> slot_out [pair_slot_idx[p] * d + r]
// Threads: 128 for BN=16 (4 warps: WM=4, WN=1, 16 rows/warp, NT=2),
//          128 for BN=32 (4 warps: WM=2, WN=2, 32 rows/warp, NT=2),
//          256 for BN=64 (8 warps: WM=2, WN=4, 32 rows/warp, NT=2).
template <int MODE, uint32_t BN>
__global__ void __launch_bounds__((BN == 64u) ? 256 : 128) qwen4_nvfp4_moe_tc_kernel(
    const Qwen4MoePlan* __restrict__ plan,
    const uint2* __restrict__ moe_tiles,
    const uint8_t* __restrict__ w0_q,
    const uint8_t* __restrict__ w0_sf,
    const float* __restrict__ w0_ts,
    const uint8_t* __restrict__ w1_q,
    const uint8_t* __restrict__ w1_sf,
    const float* __restrict__ w1_ts,
    uint32_t n_rows,
    uint32_t K,
    const uint8_t* __restrict__ act_q,
    const uint8_t* __restrict__ act_sf,
    const float* __restrict__ act_gs,
    float* __restrict__ out_f32,
    bool fuse_reduce = false
) {
#if !Q4_NVFP4_HAS_MMA
    (void)plan; (void)moe_tiles; (void)w0_q; (void)w0_sf; (void)w0_ts;
    (void)w1_q; (void)w1_sf; (void)w1_ts; (void)n_rows; (void)K;
    (void)act_q; (void)act_sf; (void)act_gs; (void)out_f32; (void)fuse_reduce;
    return;
#else
    constexpr uint32_t THREADS = (BN == 64u) ? 256u : 128u;
    constexpr uint32_t MT = (BN == 16u) ? 1u : 2u;   // 16-row MMA tiles per warp
    constexpr uint32_t WTM = MT * 16u;               // 16 or 32 rows per warp
    constexpr uint32_t WN_WARPS = (BN == 16u) ? 1u : (BN == 32u ? 2u : 4u);
    constexpr uint32_t WTN = BN / WN_WARPS;          // always 16 cols per warp!
    constexpr uint32_t NT = WTN / 8u;                // always 2 (even -> 1 ldmatrix_x4!)

    const uint32_t tile_idx = blockIdx.y;
    const uint32_t n_tiles = loopy_ld_act(&moe_tiles[0].x);
    if (tile_idx >= n_tiles) return;
    const uint2 td = loopy_ld_act(&moe_tiles[1u + tile_idx]);
    const uint32_t expert_id = td.x;
    const uint32_t p_begin = td.y & 0xFFFFFu;
    const uint32_t tc = td.y >> 20;
    if (tc == 0u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm = warp / WN_WARPS;
    const uint32_t wn = warp % WN_WARPS;
    const uint32_t g = lane >> 2;
    const uint32_t tig = lane & 3u;

    __shared__ Smem<BN> sm;
    if (tid < BN) {
        if (tid < tc) {
            const uint32_t p = p_begin + tid;
            const int32_t src_row = (MODE == 1)
                ? loopy_ld_act(&plan->pair_token_idx[p])
                : static_cast<int32_t>(p);
            sm.tok_or_pair[tid] = src_row;
            sm.col_gs[tid] = loopy_ld_act(&act_gs[src_row]);
        } else {
            sm.tok_or_pair[tid] = -1;
            sm.col_gs[tid] = 0.0f;
        }
    }
    __syncthreads();

    const uint32_t r0 = (MODE == 1) ? (blockIdx.x * (BM / 2u)) : (blockIdx.x * BM);
    const size_t w_q_row_stride = static_cast<size_t>(K >> 1);
    const size_t w_sf_row_stride = static_cast<size_t>(K >> 4);
    const size_t exp_row_base = static_cast<size_t>(expert_id) * n_rows;

    auto load_stage = [&](uint32_t st, uint32_t kt) {
        const size_t q_off = static_cast<size_t>(kt) * 32u;
        const size_t sf_off = static_cast<size_t>(kt) * 4u;
        // Load A: BM rows * 2 chunks of 16 bytes = 128 chunks (exactly 1 per thread for 128T!)
        for (uint32_t c = tid; c < BM * 2u; c += THREADS) {
            const uint32_t r = c >> 1;
            const uint32_t half16 = c & 1u;
            const bool is_up = (MODE == 1) && (r >= (BM / 2u));
            const uint32_t lr = (MODE == 1) ? (r0 + (r & ((BM / 2u) - 1u))) : (r0 + r);
            const bool ok = lr < n_rows;
            const uint8_t* wq_base = is_up ? w1_q : w0_q;
            const uint8_t* src = ok
                ? (wq_base + (exp_row_base + lr) * w_q_row_stride + q_off + half16 * 16u)
                : w0_q;
            cp16(&sm.a[st][r][half16 * 16u], src, ok);
        }
        if (tid < BM) {
            const uint32_t r = tid;
            const bool is_up = (MODE == 1) && (r >= (BM / 2u));
            const uint32_t lr = (MODE == 1) ? (r0 + (r & ((BM / 2u) - 1u))) : (r0 + r);
            const bool ok = lr < n_rows;
            const uint8_t* wsf_base = is_up ? w1_sf : w0_sf;
            const uint8_t* src = ok
                ? (wsf_base + (exp_row_base + lr) * w_sf_row_stride + sf_off)
                : w0_sf;
            cp4(&sm.as[st][r], src, ok);
        }
        // Load B: BN cols * 2 chunks of 16 bytes
        for (uint32_t c = tid; c < BN * 2u; c += THREADS) {
            const uint32_t col = c >> 1;
            const uint32_t half16 = c & 1u;
            const int32_t srow = sm.tok_or_pair[col];
            const bool ok = srow >= 0;
            const uint8_t* src = ok
                ? (act_q + static_cast<size_t>(srow) * w_q_row_stride + q_off + half16 * 16u)
                : act_q;
            cp16(&sm.b[st][col][half16 * 16u], src, ok);
        }
        if (tid < BN) {
            const int32_t srow = sm.tok_or_pair[tid];
            const bool ok = srow >= 0;
            const uint8_t* src = ok
                ? (act_sf + static_cast<size_t>(srow) * w_sf_row_stride + sf_off)
                : act_sf;
            cp4(&sm.bs[st][tid], src, ok);
        }
    };

    float acc[MT][NT][4];
#pragma unroll
    for (uint32_t i = 0u; i < MT; ++i) {
#pragma unroll
        for (uint32_t j = 0u; j < NT; ++j) {
            acc[i][j][0] = 0.0f;
            acc[i][j][1] = 0.0f;
            acc[i][j][2] = 0.0f;
            acc[i][j][3] = 0.0f;
        }
    }

    const uint32_t n_kt = K / BK;
#pragma unroll
    for (uint32_t s = 0u; s < STAGES - 1u; ++s) {
        if (s < n_kt) load_stage(s, s);
        cp_commit();
    }

    for (uint32_t kt = 0u; kt < n_kt; ++kt) {
        cp_wait<STAGES - 2>();
        __syncthreads();
        const uint32_t nx = kt + (STAGES - 1u);
        if (nx < n_kt) load_stage(nx % STAGES, nx);
        cp_commit();

        const uint32_t st = kt % STAGES;
        uint32_t af[MT][4];
        uint32_t sfa[MT];
#pragma unroll
        for (uint32_t i = 0u; i < MT; ++i) {
            const uint32_t ra = wm * WTM + i * 16u;
            ldsm4(af[i][0], af[i][1], af[i][2], af[i][3], &sm.a[st][ra + (lane & 15u)][(lane >> 4) * 16u]);
            sfa[i] = sm.as[st][ra + g + ((lane & 1u) << 3)];
        }
        uint32_t bf[NT][2];
        {
            const uint32_t col = wn * WTN + (lane >> 4) * 8u + (lane & 7u);
            ldsm4(bf[0][0], bf[0][1], bf[1][0], bf[1][1], &sm.b[st][col][((lane >> 3) & 1u) * 16u]);
        }
#pragma unroll
        for (uint32_t j = 0u; j < NT; ++j) {
            const uint32_t sfb = sm.bs[st][wn * WTN + j * 8u + g];
#pragma unroll
            for (uint32_t i = 0u; i < MT; ++i) {
                mma_mxf4nvf4(acc[i][j], af[i], bf[j][0], bf[j][1], sfa[i], sfb);
            }
        }
    }
    cp_wait<0>();
    __syncthreads();

    const float ts0 = (w0_ts != nullptr) ? __ldg(&w0_ts[expert_id]) : 1.0f;
    const float ts1 = (MODE == 1)
        ? ((w1_ts != nullptr) ? __ldg(&w1_ts[expert_id]) : 1.0f)
        : ts0;

    // Stage epilogue in smem (reuses `sm.a` + `sm.b` storage safely — both >= 64 * (BN+1) * 4?
    // Check sizes: BN=16 -> 64*17*4=4352 B vs Smem=12.4 KiB; BN=32 -> 64*33*4=8448 B vs 14.9 KiB;
    // BN=64 -> 64*65*4=16640 B vs 19.9 KiB! Fits inside `sm` with zero extra smem!).
    // Preserve `col_gs` in registers before overwriting `sm`!
    float cgs[NT][2];
#pragma unroll
    for (uint32_t j = 0u; j < NT; ++j) {
        const uint32_t c0 = wn * WTN + j * 8u + tig * 2u;
        cgs[j][0] = sm.col_gs[c0];
        cgs[j][1] = sm.col_gs[c0 + 1u];
    }
    __syncthreads();

    constexpr uint32_t LDC = BN + 1u;
    float* Cs = reinterpret_cast<float*>(&sm);
#pragma unroll
    for (uint32_t i = 0u; i < MT; ++i) {
        const uint32_t row0 = wm * WTM + i * 16u + g;
        const uint32_t row1 = row0 + 8u;
        const float s0 = (MODE == 1 && row0 >= (BM / 2u)) ? ts1 : ts0;
        const float s1 = (MODE == 1 && row1 >= (BM / 2u)) ? ts1 : ts0;
#pragma unroll
        for (uint32_t j = 0u; j < NT; ++j) {
            const uint32_t col = wn * WTN + j * 8u + tig * 2u;
            Cs[row0 * LDC + col]      = acc[i][j][0] * (s0 * cgs[j][0]);
            Cs[row0 * LDC + col + 1u] = acc[i][j][1] * (s0 * cgs[j][1]);
            Cs[row1 * LDC + col]      = acc[i][j][2] * (s1 * cgs[j][0]);
            Cs[row1 * LDC + col + 1u] = acc[i][j][3] * (s1 * cgs[j][1]);
        }
    }
    __syncthreads();

    if constexpr (MODE == 1) {
        constexpr uint32_t HR = BM / 2u;
        for (uint32_t idx = tid; idx < HR * tc; idx += THREADS) {
            const uint32_t r = idx % HR;
            const uint32_t t = idx / HR;
            const uint32_t gr = r0 + r;
            if (gr < n_rows) {
                const float gv = Cs[r * LDC + t];
                const float uv = Cs[(HR + r) * LDC + t];
                out_f32[static_cast<size_t>(p_begin + t) * n_rows + gr] = qwen4_silu_f32(gv) * uv;
            }
        }
    } else {
        for (uint32_t idx = tid; idx < BM * tc; idx += THREADS) {
            const uint32_t r = idx % BM;
            const uint32_t t = idx / BM;
            const uint32_t gr = r0 + r;
            if (gr < n_rows) {
                const uint32_t p_idx = p_begin + t;
                if (fuse_reduce) {
                    const int32_t tok = loopy_ld_act(&plan->pair_token_idx[p_idx]);
                    if (tok >= 0) {
                        const float pw = loopy_ld_act(&plan->pair_weights[p_idx]);
                        atomicAdd(&out_f32[static_cast<size_t>(tok) * n_rows + gr], pw * Cs[r * LDC + t]);
                    }
                } else {
                    const int32_t sl = loopy_ld_act(&plan->pair_slot_idx[p_idx]);
                    out_f32[static_cast<size_t>(sl) * n_rows + gr] = Cs[r * LDC + t];
                }
            }
        }
    }
#endif
}

// ---------------------------------------------------------------------------
// Blackwell sm_120a 2-Term W4A8 (`mxf4nvf4`) Dense & Shared-Expert Tensor-Core GEMM
// Decomposes FP32 activations `x ≈ x_hi + x_lo` into TWO block-scaled NVFP4 planes in one pass
// and computes `W @ x_hi + W @ x_lo` in a single weight stream for 8-bit activation fidelity
// at native FP4 Tensor Core throughput! Guarded by `#if Q4_NVFP4_HAS_MMA` (`__CUDA_ARCH_FEAT_SM120_ALL`).
// ---------------------------------------------------------------------------

__device__ __forceinline__ float e2m1_val_sw(uint32_t code) {
    constexpr float kTab[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float m = kTab[code & 7u];
    return (code & 8u) ? -m : m;
}

__global__ void __launch_bounds__(256) qwen4_nvfp4_quant_w4a8_2term_rows_kernel(
    const float* __restrict__ x,
    uint32_t n_rows_act,
    uint32_t K,
    uint8_t* __restrict__ act_q_hi,
    uint8_t* __restrict__ act_sf_hi,
    float* __restrict__ act_gs_hi,
    uint8_t* __restrict__ act_q_lo,
    uint8_t* __restrict__ act_sf_lo,
    float* __restrict__ act_gs_lo
) {
    __shared__ float s_red[8];
    const uint32_t r = blockIdx.x;
    if (r >= n_rows_act) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const float* xr = x + static_cast<size_t>(r) * K;

    float amax = 0.0f;
    for (uint32_t c = tid; c < K; c += 256u) {
        amax = fmaxf(amax, fabsf(loopy_ld_act(&xr[c])));
    }
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
    }
    if (lane == 0u) s_red[warp] = amax;
    __syncthreads();
    float row_max = s_red[0];
#pragma unroll
    for (uint32_t w = 1u; w < 8u; ++w) row_max = fmaxf(row_max, s_red[w]);

    const float G_hi = (row_max > 0.0f) ? (row_max * (1.0f / (6.0f * 448.0f))) : 0.0f;
    // Residual after E2M1 quantization is bounded by <= 0.5 * step <= (1.0 / 6.0) * subblock_max.
    const float G_lo = G_hi * (1.0f / 6.0f);
    const float g6_hi = G_hi * 6.0f;
    const float g6_lo = G_lo * 6.0f;
    if (tid == 0u) {
        act_gs_hi[r] = G_hi;
        act_gs_lo[r] = G_lo;
    }

    const uint32_t n_subs = K >> 4;
    uint2* q_hi_row = reinterpret_cast<uint2*>(act_q_hi + static_cast<size_t>(r) * (K >> 1));
    uint8_t* sf_hi_row = act_sf_hi + static_cast<size_t>(r) * n_subs;
    uint2* q_lo_row = reinterpret_cast<uint2*>(act_q_lo + static_cast<size_t>(r) * (K >> 1));
    uint8_t* sf_lo_row = act_sf_lo + static_cast<size_t>(r) * n_subs;

    for (uint32_t sb = tid; sb < n_subs; sb += 256u) {
        const uint32_t c0 = sb << 4;
        float v[16];
        float bmax = 0.0f;
        const float4* x4 = reinterpret_cast<const float4*>(xr + c0);
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const float4 f = loopy_ld_act(&x4[i]);
            v[i * 4u + 0u] = f.x; bmax = fmaxf(bmax, fabsf(f.x));
            v[i * 4u + 1u] = f.y; bmax = fmaxf(bmax, fabsf(f.y));
            v[i * 4u + 2u] = f.z; bmax = fmaxf(bmax, fabsf(f.z));
            v[i * 4u + 3u] = f.w; bmax = fmaxf(bmax, fabsf(f.w));
        }
        const uint32_t sc_hi = (g6_hi > 0.0f && bmax > 0.0f) ? ue4m3_up(__fdiv_rn(bmax, g6_hi)) : 0u;
        const float S_hi = __fmul_rn(ue4m3_val(sc_hi), G_hi);
        const float inv_Shi = (S_hi > 0.0f) ? __fdiv_rn(1.0f, S_hi) : 0.0f;

        uint32_t wh0 = 0u, wh1 = 0u;
        float res[16];
        float rmax = 0.0f;
#pragma unroll
        for (uint32_t k = 0u; k < 8u; k += 2u) {
            const uint32_t b8 = (S_hi > 0.0f)
                ? e2m1x2_pack(__fmul_rn(v[k], inv_Shi), __fmul_rn(v[k + 1u], inv_Shi))
                : 0u;
            wh0 |= b8 << (k * 4u);
            res[k]      = v[k]      - e2m1_val_sw(b8 & 0xFu) * S_hi;
            res[k + 1u] = v[k + 1u] - e2m1_val_sw(b8 >> 4)   * S_hi;
            rmax = fmaxf(rmax, fmaxf(fabsf(res[k]), fabsf(res[k + 1u])));
        }
#pragma unroll
        for (uint32_t k = 0u; k < 8u; k += 2u) {
            const uint32_t b8 = (S_hi > 0.0f)
                ? e2m1x2_pack(__fmul_rn(v[8u + k], inv_Shi), __fmul_rn(v[8u + k + 1u], inv_Shi))
                : 0u;
            wh1 |= b8 << (k * 4u);
            res[8u + k]      = v[8u + k]      - e2m1_val_sw(b8 & 0xFu) * S_hi;
            res[8u + k + 1u] = v[8u + k + 1u] - e2m1_val_sw(b8 >> 4)   * S_hi;
            rmax = fmaxf(rmax, fmaxf(fabsf(res[8u + k]), fabsf(res[8u + k + 1u])));
        }
        q_hi_row[sb] = make_uint2(wh0, wh1);
        sf_hi_row[sb] = static_cast<uint8_t>(sc_hi);

        const uint32_t sc_lo = (g6_lo > 0.0f && rmax > 0.0f) ? ue4m3_up(__fdiv_rn(rmax, g6_lo)) : 0u;
        const float S_lo = __fmul_rn(ue4m3_val(sc_lo), G_lo);
        const float inv_Slo = (S_lo > 0.0f) ? __fdiv_rn(1.0f, S_lo) : 0.0f;
        uint32_t wl0 = 0u, wl1 = 0u;
#pragma unroll
        for (uint32_t k = 0u; k < 8u; k += 2u) {
            const uint32_t b8 = (S_lo > 0.0f)
                ? e2m1x2_pack(__fmul_rn(res[k], inv_Slo), __fmul_rn(res[k + 1u], inv_Slo))
                : 0u;
            wl0 |= b8 << (k * 4u);
        }
#pragma unroll
        for (uint32_t k = 0u; k < 8u; k += 2u) {
            const uint32_t b8 = (S_lo > 0.0f)
                ? e2m1x2_pack(__fmul_rn(res[8u + k], inv_Slo), __fmul_rn(res[8u + k + 1u], inv_Slo))
                : 0u;
            wl1 |= b8 << (k * 4u);
        }
        q_lo_row[sb] = make_uint2(wl0, wl1);
        sf_lo_row[sb] = static_cast<uint8_t>(sc_lo);
    }
}

__global__ void __launch_bounds__(256) qwen4_nvfp4_w4a8_dense_tc_kernel(
    const uint8_t* __restrict__ w_q,
    const uint8_t* __restrict__ w_sf,
    const float* __restrict__ w_ts,
    uint32_t n_rows,
    uint32_t K,
    const uint8_t* __restrict__ act_q_hi,
    const uint8_t* __restrict__ act_sf_hi,
    const float* __restrict__ act_gs_hi,
    const uint8_t* __restrict__ act_q_lo,
    const uint8_t* __restrict__ act_sf_lo,
    const float* __restrict__ act_gs_lo,
    uint32_t n_tok,
    float* __restrict__ out_f32,
    uint32_t ldo
) {
#if !Q4_NVFP4_HAS_MMA
    (void)w_q; (void)w_sf; (void)w_ts; (void)n_rows; (void)K;
    (void)act_q_hi; (void)act_sf_hi; (void)act_gs_hi;
    (void)act_q_lo; (void)act_sf_lo; (void)act_gs_lo;
    (void)n_tok; (void)out_f32; (void)ldo;
    return;
#else
    constexpr uint32_t BN = 64u;
    __shared__ uint8_t sm_a[BM][A_LD];
    __shared__ uint8_t sm_b_hi[BN][B_LD];
    __shared__ uint8_t sm_b_lo[BN][B_LD];
    __shared__ uint32_t sm_as[BM];
    __shared__ uint32_t sm_bs_hi[BN];
    __shared__ uint32_t sm_bs_lo[BN];

    const uint32_t r0 = blockIdx.x * BM;
    const uint32_t t0 = blockIdx.y * BN;
    if (r0 >= n_rows || t0 >= n_tok) return;
    const uint32_t tc = min(BN, n_tok - t0);

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm = warp >> 2;  // 0..1 (32 rows/warp)
    const uint32_t wn = warp & 3u;  // 0..3 (16 cols/warp)
    const uint32_t g = lane >> 2;
    const uint32_t tig = lane & 3u;

    float acc_hi[2][2][4];
    float acc_lo[2][2][4];
#pragma unroll
    for (uint32_t i = 0u; i < 2u; ++i) {
#pragma unroll
        for (uint32_t j = 0u; j < 2u; ++j) {
            acc_hi[i][j][0] = acc_hi[i][j][1] = acc_hi[i][j][2] = acc_hi[i][j][3] = 0.0f;
            acc_lo[i][j][0] = acc_lo[i][j][1] = acc_lo[i][j][2] = acc_lo[i][j][3] = 0.0f;
        }
    }

    const size_t w_q_stride = static_cast<size_t>(K >> 1);
    const size_t w_sf_stride = static_cast<size_t>(K >> 4);
    const uint32_t n_kt = K / BK;

    for (uint32_t kt = 0u; kt < n_kt; ++kt) {
        const size_t q_off = static_cast<size_t>(kt) * 32u;
        const size_t sf_off = static_cast<size_t>(kt) * 4u;
        if (tid < BM * 2u) {
            const uint32_t r = tid >> 1;
            const uint32_t h16 = tid & 1u;
            const uint32_t gr = r0 + r;
            *reinterpret_cast<uint4*>(&sm_a[r][h16 * 16u]) = (gr < n_rows)
                ? __ldg(reinterpret_cast<const uint4*>(w_q + static_cast<size_t>(gr) * w_q_stride + q_off + h16 * 16u))
                : make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < BM) {
            const uint32_t gr = r0 + tid;
            sm_as[tid] = (gr < n_rows)
                ? __ldg(reinterpret_cast<const uint32_t*>(w_sf + static_cast<size_t>(gr) * w_sf_stride + sf_off))
                : 0u;
        }
        if (tid < BN * 2u) {
            const uint32_t col = tid >> 1;
            const uint32_t h16 = tid & 1u;
            if (col < tc) {
                const size_t base_q = static_cast<size_t>(t0 + col) * w_q_stride + q_off + h16 * 16u;
                *reinterpret_cast<uint4*>(&sm_b_hi[col][h16 * 16u]) = *reinterpret_cast<const uint4*>(act_q_hi + base_q);
                *reinterpret_cast<uint4*>(&sm_b_lo[col][h16 * 16u]) = *reinterpret_cast<const uint4*>(act_q_lo + base_q);
            } else {
                *reinterpret_cast<uint4*>(&sm_b_hi[col][h16 * 16u]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sm_b_lo[col][h16 * 16u]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < BN) {
            if (tid < tc) {
                const size_t base_sf = static_cast<size_t>(t0 + tid) * w_sf_stride + sf_off;
                sm_bs_hi[tid] = *reinterpret_cast<const uint32_t*>(act_sf_hi + base_sf);
                sm_bs_lo[tid] = *reinterpret_cast<const uint32_t*>(act_sf_lo + base_sf);
            } else {
                sm_bs_hi[tid] = 0u;
                sm_bs_lo[tid] = 0u;
            }
        }
        __syncthreads();

        uint32_t af[2][4];
        uint32_t sfa[2];
#pragma unroll
        for (uint32_t i = 0u; i < 2u; ++i) {
            const uint32_t ra = wm * 32u + i * 16u;
            ldsm4(af[i][0], af[i][1], af[i][2], af[i][3], &sm_a[ra + (lane & 15u)][(lane >> 4) * 16u]);
            sfa[i] = sm_as[ra + g + ((lane & 1u) << 3)];
        }
        uint32_t bf_hi[2][2], bf_lo[2][2];
        {
            const uint32_t col = wn * 16u + (lane >> 4) * 8u + (lane & 7u);
            const uint32_t coff = ((lane >> 3) & 1u) * 16u;
            ldsm4(bf_hi[0][0], bf_hi[0][1], bf_hi[1][0], bf_hi[1][1], &sm_b_hi[col][coff]);
            ldsm4(bf_lo[0][0], bf_lo[0][1], bf_lo[1][0], bf_lo[1][1], &sm_b_lo[col][coff]);
        }
#pragma unroll
        for (uint32_t j = 0u; j < 2u; ++j) {
            const uint32_t sfb_hi = sm_bs_hi[wn * 16u + j * 8u + g];
            const uint32_t sfb_lo = sm_bs_lo[wn * 16u + j * 8u + g];
#pragma unroll
            for (uint32_t i = 0u; i < 2u; ++i) {
                mma_mxf4nvf4(acc_hi[i][j], af[i], bf_hi[j][0], bf_hi[j][1], sfa[i], sfb_hi);
                mma_mxf4nvf4(acc_lo[i][j], af[i], bf_lo[j][0], bf_lo[j][1], sfa[i], sfb_lo);
            }
        }
        __syncthreads();
    }

    const float ts = (w_ts != nullptr) ? __ldg(&w_ts[0]) : 1.0f;
    const uint32_t row_stride = (ldo != 0u) ? ldo : n_rows;
#pragma unroll
    for (uint32_t j = 0u; j < 2u; ++j) {
        const uint32_t c0 = wn * 16u + j * 8u + tig * 2u;
        const uint32_t c1 = c0 + 1u;
        const float gh0 = (c0 < tc) ? (ts * loopy_ld_act(&act_gs_hi[t0 + c0])) : 0.0f;
        const float gl0 = (c0 < tc) ? (ts * loopy_ld_act(&act_gs_lo[t0 + c0])) : 0.0f;
        const float gh1 = (c1 < tc) ? (ts * loopy_ld_act(&act_gs_hi[t0 + c1])) : 0.0f;
        const float gl1 = (c1 < tc) ? (ts * loopy_ld_act(&act_gs_lo[t0 + c1])) : 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < 2u; ++i) {
            const uint32_t row0 = r0 + wm * 32u + i * 16u + g;
            const uint32_t row1 = row0 + 8u;
            if (row0 < n_rows) {
                if (c0 < tc) out_f32[static_cast<size_t>(t0 + c0) * row_stride + row0] = fmaf(acc_hi[i][j][0], gh0, acc_lo[i][j][0] * gl0);
                if (c1 < tc) out_f32[static_cast<size_t>(t0 + c1) * row_stride + row0] = fmaf(acc_hi[i][j][1], gh1, acc_lo[i][j][1] * gl1);
            }
            if (row1 < n_rows) {
                if (c0 < tc) out_f32[static_cast<size_t>(t0 + c0) * row_stride + row1] = fmaf(acc_hi[i][j][2], gh0, acc_lo[i][j][2] * gl0);
                if (c1 < tc) out_f32[static_cast<size_t>(t0 + c1) * row_stride + row1] = fmaf(acc_hi[i][j][3], gh1, acc_lo[i][j][3] * gl1);
            }
        }
    }
#endif
}

__global__ void qwen4_nvfp4_sm120a_probe_kernel(uint32_t* out) {
#if Q4_NVFP4_HAS_MMA
    *out = 1u;
#else
    *out = 0u;
#endif
}

inline bool hardware_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* v = getenv("LOOPY_QWEN4_NVFP4_TC");
        if (v != nullptr && v[0] == '0') {
            cached = 0;
        } else {
            int dev = 0, major = 0;
            cudaGetDevice(&dev);
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
            if (major < 12) {
                cached = 0;
            } else {
                cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
                cudaThreadExchangeStreamCaptureMode(&mode);
                uint32_t* d_flag = nullptr;
                uint32_t h_flag = 0u;
                if (cudaMalloc(&d_flag, sizeof(uint32_t)) == cudaSuccess) {
                    qwen4_nvfp4_sm120a_probe_kernel<<<1, 1, 0, nullptr>>>(d_flag);
                    if (cudaMemcpy(&h_flag, d_flag, sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
                        h_flag = 0u;
                    }
                    cudaFree(d_flag);
                }
                cudaThreadExchangeStreamCaptureMode(&mode);
                cached = (h_flag != 0u) ? 1 : 0;
            }
        }
    }
    return cached != 0;
}

inline uint32_t min_tok_threshold() {
    static uint32_t cached = 0u;
    if (cached == 0u) {
        const char* v = getenv("LOOPY_QWEN4_NVFP4_TC_MIN_TOK");
        const int parsed = (v != nullptr && v[0] != '\0') ? atoi(v) : 64;
        cached = (parsed > 16) ? static_cast<uint32_t>(parsed) : 17u;
    }
    return cached;
}

inline size_t w4a8_dense_scratch_bytes(uint32_t n_tok, uint32_t K) {
    const size_t q = qwen4_align256(static_cast<size_t>(n_tok) * (K >> 1));
    const size_t sf = qwen4_align256(static_cast<size_t>(n_tok) * (K >> 4));
    const size_t gs = qwen4_align256(static_cast<size_t>(n_tok) * sizeof(float));
    return 2u * (q + sf + gs);
}

inline bool dense_w4a8(
    cudaStream_t stream,
    const void* w_q,
    const void* w_sf,
    const void* w_ts,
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
    const size_t q_b = qwen4_align256(static_cast<size_t>(n_tok) * (K >> 1));
    const size_t sf_b = qwen4_align256(static_cast<size_t>(n_tok) * (K >> 4));
    const size_t gs_b = qwen4_align256(static_cast<size_t>(n_tok) * sizeof(float));
    uint8_t* ptr = reinterpret_cast<uint8_t*>(scratch);
    uint8_t* q_hi = ptr; ptr += q_b;
    uint8_t* sf_hi = ptr; ptr += sf_b;
    float* gs_hi = reinterpret_cast<float*>(ptr); ptr += gs_b;
    uint8_t* q_lo = ptr; ptr += q_b;
    uint8_t* sf_lo = ptr; ptr += sf_b;
    float* gs_lo = reinterpret_cast<float*>(ptr);

    qwen4_nvfp4_quant_w4a8_2term_rows_kernel<<<n_tok, 256, 0, stream>>>(
        x, n_tok, K, q_hi, sf_hi, gs_hi, q_lo, sf_lo, gs_lo
    );
    const dim3 grid((n_rows + BM - 1u) / BM, (n_tok + 63u) / 64u);
    qwen4_nvfp4_w4a8_dense_tc_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(w_q),
        reinterpret_cast<const uint8_t*>(w_sf),
        reinterpret_cast<const float*>(w_ts),
        n_rows, K, q_hi, sf_hi, gs_hi, q_lo, sf_lo, gs_lo, n_tok, out, ldo
    );
    return true;
}

inline size_t scratch_bytes(uint32_t n_tok, uint32_t n_pairs, uint32_t n_experts, uint32_t d, uint32_t moe_ff) {
    const size_t x_q = qwen4_align256(static_cast<size_t>(n_tok) * (d >> 1));
    const size_t x_sf = qwen4_align256(static_cast<size_t>(n_tok) * (d >> 4));
    const size_t x_gs = qwen4_align256(static_cast<size_t>(n_tok) * sizeof(float));
    const size_t inter_f32 = qwen4_align256(static_cast<size_t>(n_pairs) * moe_ff * sizeof(float));
    const size_t inter_q = qwen4_align256(static_cast<size_t>(n_pairs) * (moe_ff >> 1));
    const size_t inter_sf = qwen4_align256(static_cast<size_t>(n_pairs) * (moe_ff >> 4));
    const size_t inter_gs = qwen4_align256(static_cast<size_t>(n_pairs) * sizeof(float));
    const size_t tiles = qwen4_mmq::moe_tiles_bytes(n_pairs, n_experts);
    return x_q + x_sf + x_gs + inter_f32 + inter_q + inter_sf + inter_gs + tiles;
}

inline bool moe_graph_safe(
    cudaStream_t stream,
    const int32_t* topk_experts,
    const float* topk_weights,
    uint32_t n_tok,
    uint32_t top_k,
    uint32_t n_experts,
    uint32_t d,
    uint32_t moe_ff,
    const float* x,
    int gate_qtype, const void* gate_p0, const void* gate_p1, const void* gate_p2,
    int up_qtype,   const void* up_p0,   const void* up_p1,   const void* up_p2,
    int down_qtype, const void* down_p0, const void* down_p1, const void* down_p2,
    Qwen4MoePlan* plan,
    float* slot_out,
    float* moe_out,
    void* scratch
) {
    if (!hardware_enabled() || n_tok < min_tok_threshold()) return false;
    if (gate_qtype != LOOPY_QTYPE_NVFP4 || up_qtype != LOOPY_QTYPE_NVFP4 || down_qtype != LOOPY_QTYPE_NVFP4) {
        return false;
    }
    if ((d % 64u) != 0u || (moe_ff % 64u) != 0u || (moe_ff % 32u) != 0u || n_tok * top_k > QWEN4_MOE_MAX_PAIRS) {
        return false;
    }
    if (scratch == nullptr) return false;

    const uint32_t n_pairs = n_tok * top_k;
    uint8_t* ptr = reinterpret_cast<uint8_t*>(scratch);
    auto take = [&](size_t bytes) -> uint8_t* {
        uint8_t* p = ptr;
        ptr += qwen4_align256(bytes);
        return p;
    };

    uint8_t* x_q = take(static_cast<size_t>(n_tok) * (d >> 1));
    uint8_t* x_sf = take(static_cast<size_t>(n_tok) * (d >> 4));
    float* x_gs = reinterpret_cast<float*>(take(static_cast<size_t>(n_tok) * sizeof(float)));
    float* inter_f32 = reinterpret_cast<float*>(take(static_cast<size_t>(n_pairs) * moe_ff * sizeof(float)));
    uint8_t* inter_q = take(static_cast<size_t>(n_pairs) * (moe_ff >> 1));
    uint8_t* inter_sf = take(static_cast<size_t>(n_pairs) * (moe_ff >> 4));
    float* inter_gs = reinterpret_cast<float*>(take(static_cast<size_t>(n_pairs) * sizeof(float)));
    uint2* moe_tiles = reinterpret_cast<uint2*>(take(qwen4_mmq::moe_tiles_bytes(n_pairs, n_experts)));

    // 1. Build expert-sorted plan on GPU (zero host sync!) + quantize x -> NVFP4.
    qwen4_moe_build_plan_kernel<<<1, 256, 0, stream>>>(
        topk_experts, topk_weights, n_tok, top_k, n_experts, plan
    );
    qwen4_nvfp4_quant_rows_kernel<<<n_tok, 256, 0, stream>>>(x, n_tok, d, x_q, x_sf, x_gs);

    const uint32_t max_act = (n_experts < n_pairs) ? n_experts : n_pairs;
    const uint32_t avg = (max_act > 0u) ? (n_pairs / max_act) : 0u;
    const uint32_t gx_gu = moe_ff / (BM / 2u);
    const uint32_t gx_dn = d / BM;

    const auto* gq = reinterpret_cast<const uint8_t*>(gate_p0);
    const auto* gsf = reinterpret_cast<const uint8_t*>(gate_p1);
    const auto* gts = reinterpret_cast<const float*>(gate_p2);
    const auto* uq = reinterpret_cast<const uint8_t*>(up_p0);
    const auto* usf = reinterpret_cast<const uint8_t*>(up_p1);
    const auto* uts = reinterpret_cast<const float*>(up_p2);
    const auto* dq = reinterpret_cast<const uint8_t*>(down_p0);
    const auto* dsf = reinterpret_cast<const uint8_t*>(down_p1);
    const auto* dts = reinterpret_cast<const float*>(down_p2);

    static const bool fused_down_on = [] {
        const char* v = getenv("LOOPY_QWEN4_MOE_FUSED_DOWN");
        return v == nullptr || v[0] != '0';
    }();
    const bool fuse_down = fused_down_on && (n_tok > 16u);
    float* down_dst = fuse_down ? moe_out : slot_out;
    if (fuse_down) {
        cudaMemsetAsync(moe_out, 0, static_cast<size_t>(n_tok) * d * sizeof(float), stream);
    }

    const int bmode = qwen4_mmq::moe_bucket_mode();
    if (bmode != 0 && avg > 24u && n_pairs >= 64u) {
        uint32_t max64 = 0u, max32 = 0u, max16 = 0u;
        qwen4_mmq::moe_bucket_caps(n_pairs, n_experts, bmode, max64, max32, max16);
        qwen4_mmq::qwen4_moe_build_bucket_tiles_kernel<<<1, 256, 0, stream>>>(
            plan, max64, max32, max16, bmode, moe_tiles
        );
        const uint2* t64 = moe_tiles;
        const uint2* t32 = moe_tiles + (1u + max64);
        const uint2* t16 = moe_tiles + (2u + max64 + max32);
        if (max64 > 0u) qwen4_nvfp4_moe_tc_kernel<1, 64><<<dim3(gx_gu, max64), 256, 0, stream>>>(plan, t64, gq, gsf, gts, uq, usf, uts, moe_ff, d, x_q, x_sf, x_gs, inter_f32, false);
        if (max32 > 0u) qwen4_nvfp4_moe_tc_kernel<1, 32><<<dim3(gx_gu, max32), 128, 0, stream>>>(plan, t32, gq, gsf, gts, uq, usf, uts, moe_ff, d, x_q, x_sf, x_gs, inter_f32, false);
        if (max16 > 0u) qwen4_nvfp4_moe_tc_kernel<1, 16><<<dim3(gx_gu, max16), 128, 0, stream>>>(plan, t16, gq, gsf, gts, uq, usf, uts, moe_ff, d, x_q, x_sf, x_gs, inter_f32, false);

        qwen4_nvfp4_quant_rows_kernel<<<n_pairs, 256, 0, stream>>>(inter_f32, n_pairs, moe_ff, inter_q, inter_sf, inter_gs);

        if (max64 > 0u) qwen4_nvfp4_moe_tc_kernel<2, 64><<<dim3(gx_dn, max64), 256, 0, stream>>>(plan, t64, dq, dsf, dts, dq, dsf, dts, d, moe_ff, inter_q, inter_sf, inter_gs, down_dst, fuse_down);
        if (max32 > 0u) qwen4_nvfp4_moe_tc_kernel<2, 32><<<dim3(gx_dn, max32), 128, 0, stream>>>(plan, t32, dq, dsf, dts, dq, dsf, dts, d, moe_ff, inter_q, inter_sf, inter_gs, down_dst, fuse_down);
        if (max16 > 0u) qwen4_nvfp4_moe_tc_kernel<2, 16><<<dim3(gx_dn, max16), 128, 0, stream>>>(plan, t16, dq, dsf, dts, dq, dsf, dts, d, moe_ff, inter_q, inter_sf, inter_gs, down_dst, fuse_down);
    } else {
        uint32_t bn = qwen4_mmq::moe_choose_bn(n_pairs, n_experts);
        if (bn > 64u) bn = 64u;
        qwen4_mmq::qwen4_moe_build_tiles_kernel<<<1, 256, 0, stream>>>(plan, bn, moe_tiles);
        const uint32_t gy = (n_pairs + bn - 1u) / bn + max_act;
        if (bn == 16u) {
            qwen4_nvfp4_moe_tc_kernel<1, 16><<<dim3(gx_gu, gy), 128, 0, stream>>>(plan, moe_tiles, gq, gsf, gts, uq, usf, uts, moe_ff, d, x_q, x_sf, x_gs, inter_f32, false);
            qwen4_nvfp4_quant_rows_kernel<<<n_pairs, 256, 0, stream>>>(inter_f32, n_pairs, moe_ff, inter_q, inter_sf, inter_gs);
            qwen4_nvfp4_moe_tc_kernel<2, 16><<<dim3(gx_dn, gy), 128, 0, stream>>>(plan, moe_tiles, dq, dsf, dts, dq, dsf, dts, d, moe_ff, inter_q, inter_sf, inter_gs, down_dst, fuse_down);
        } else if (bn == 32u) {
            qwen4_nvfp4_moe_tc_kernel<1, 32><<<dim3(gx_gu, gy), 128, 0, stream>>>(plan, moe_tiles, gq, gsf, gts, uq, usf, uts, moe_ff, d, x_q, x_sf, x_gs, inter_f32, false);
            qwen4_nvfp4_quant_rows_kernel<<<n_pairs, 256, 0, stream>>>(inter_f32, n_pairs, moe_ff, inter_q, inter_sf, inter_gs);
            qwen4_nvfp4_moe_tc_kernel<2, 32><<<dim3(gx_dn, gy), 128, 0, stream>>>(plan, moe_tiles, dq, dsf, dts, dq, dsf, dts, d, moe_ff, inter_q, inter_sf, inter_gs, down_dst, fuse_down);
        } else {
            qwen4_nvfp4_moe_tc_kernel<1, 64><<<dim3(gx_gu, gy), 256, 0, stream>>>(plan, moe_tiles, gq, gsf, gts, uq, usf, uts, moe_ff, d, x_q, x_sf, x_gs, inter_f32, false);
            qwen4_nvfp4_quant_rows_kernel<<<n_pairs, 256, 0, stream>>>(inter_f32, n_pairs, moe_ff, inter_q, inter_sf, inter_gs);
            qwen4_nvfp4_moe_tc_kernel<2, 64><<<dim3(gx_dn, gy), 256, 0, stream>>>(plan, moe_tiles, dq, dsf, dts, dq, dsf, dts, d, moe_ff, inter_q, inter_sf, inter_gs, down_dst, fuse_down);
        }
    }

    if (!fuse_down) {
        const uint32_t gx = (d / 4u + 255u) / 256u;
        qwen4_moe_scatter_reduce_kernel<<<dim3(gx, n_tok), 256, 0, stream>>>(
            topk_experts, topk_weights, slot_out, n_tok, top_k, n_experts, d, moe_out
        );
    }
    return true;
}

} // namespace qwen4_mmq_nvfp4
