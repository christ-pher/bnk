// Mistral 5 Nano's (NemoChonk) kernels: vectorized fused wide residual, fused Gated DeltaProduct (conv+l2norm,
// zero-barrier warp recurrence with fused gates & snapshot support, fused gated norm), fused FFN / MQA store,
// R-layout MXFP4 decode MoE (fused up+relu2c+quant, fused sum+rmsnorm+quant) and tensor-core MXFP4 prefill MoE.
#include "chonk/chonk_ops.h"
#include "chonk/chonk_cache.cuh"

#include <algorithm>
#include <cfloat>
#include <cstdio>
#include <stdexcept>

#include "kernels/actq.cuh"
#include "kernels/gemm.h"
#include "kernels/gemv.h"
#include "kernels/mma.cuh"
#include "kernels/quant.cuh"
#include "kernels/rfmt.cuh"

namespace bnk {

namespace {

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float bsum1(float a) {
    __shared__ float ra[32];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    a = wsum(a);
    if (lane == 0) ra[w] = a;
    __syncthreads();
    a = lane < nw ? ra[lane] : 0.f;
    return wsum(a);
}

// block-wide sum of two values (blockDim a multiple of 32, at most 1024)
__device__ __forceinline__ float2 bsum2(float a, float b) {
    __shared__ float ra[32], rb[32];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    a = wsum(a);
    b = wsum(b);
    if (lane == 0) { ra[w] = a; rb[w] = b; }
    __syncthreads();
    a = lane < nw ? ra[lane] : 0.f;
    b = lane < nw ? rb[lane] : 0.f;
    return make_float2(wsum(a), wsum(b));
}

__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ float relu2c(float x, float c) {
    if (!(x > 0.f)) return 0.f;
    const float y = c * tanhf(x / c);
    return y * y;
}

__device__ __forceinline__ uint2 f4_to_h4(float4 v) {
    const half2 a = __floats2half2_rn(sat_h(v.x), sat_h(v.y));
    const half2 b = __floats2half2_rn(sat_h(v.z), sat_h(v.w));
    return make_uint2(h2u(a), h2u(b));
}

// ------------------------------------------------------------------------------------------------ wide residual
// Fast single-barrier 768-thread (24 warps, 1 float4/thread) wide residual for E = 3072 decode/verify windows:
// 3x more in-flight HBM requests on the SM and 1 __syncthreads() instead of 2!
__global__ void __launch_bounds__(768) k_wide_v2_768(float * __restrict__ S, int E, WideWr ww, bool write,
                                                     const float * __restrict__ u, const float * __restrict__ u2,
                                                     WideRd r1, bool do_norm1, bool raw1, const float * __restrict__ n1, float * __restrict__ o1,
                                                     ActQ8 q1, half * __restrict__ h1,
                                                     WideRd r2, bool two, const float * __restrict__ n2, float * __restrict__ o2,
                                                     ActQ8 q2, half * __restrict__ h2, float eps) {
    __shared__ float ra[24], rb[24];
    const int t = blockIdx.x, i = threadIdx.x;
    const int lane = i & 31, wp = i >> 5;
    const int n4 = E >> 2;
    float4 * row0 = (float4 *) (S + (size_t) t * kChonkStreams * E);
    float4 * row1 = row0 + n4;
    float4 * row2 = row0 + 2 * n4;
    float4 s0 = row0[i], s1 = row1[i], s2 = row2[i];
    if (write) {
        float4 uu = ((const float4 *) (u + (size_t) t * E))[i];
        if (u2) {
            const float4 v2 = ((const float4 *) (u2 + (size_t) t * E))[i];
            uu.x += v2.x; uu.y += v2.y; uu.z += v2.z; uu.w += v2.w;
        }
        s0 = make_float4(s0.x * ww.r[0] + ww.w[0] * uu.x, s0.y * ww.r[0] + ww.w[0] * uu.y,
                         s0.z * ww.r[0] + ww.w[0] * uu.z, s0.w * ww.r[0] + ww.w[0] * uu.w);
        s1 = make_float4(s1.x * ww.r[1] + ww.w[1] * uu.x, s1.y * ww.r[1] + ww.w[1] * uu.y,
                         s1.z * ww.r[1] + ww.w[1] * uu.z, s1.w * ww.r[1] + ww.w[1] * uu.w);
        s2 = make_float4(s2.x * ww.r[2] + ww.w[2] * uu.x, s2.y * ww.r[2] + ww.w[2] * uu.y,
                         s2.z * ww.r[2] + ww.w[2] * uu.z, s2.w * ww.r[2] + ww.w[2] * uu.w);
        row0[i] = s0;
        row1[i] = s1;
        row2[i] = s2;
    }
    if (!do_norm1 && !raw1) return;
    const float4 m1 = make_float4(r1.f[0] * s0.x + r1.f[1] * s1.x + r1.f[2] * s2.x,
                                  r1.f[0] * s0.y + r1.f[1] * s1.y + r1.f[2] * s2.y,
                                  r1.f[0] * s0.z + r1.f[1] * s1.z + r1.f[2] * s2.z,
                                  r1.f[0] * s0.w + r1.f[1] * s1.w + r1.f[2] * s2.w);
    if (raw1) ((float4 *) (o2 + (size_t) t * E))[i] = m1;
    if (!do_norm1) return;
    float ss1 = wsum(m1.x * m1.x + m1.y * m1.y + m1.z * m1.z + m1.w * m1.w);
    float4 m2 = make_float4(0.f, 0.f, 0.f, 0.f);
    float ss2 = 0.f;
    if (two) {
        m2 = make_float4(r2.f[0] * s0.x + r2.f[1] * s1.x + r2.f[2] * s2.x,
                         r2.f[0] * s0.y + r2.f[1] * s1.y + r2.f[2] * s2.y,
                         r2.f[0] * s0.z + r2.f[1] * s1.z + r2.f[2] * s2.z,
                         r2.f[0] * s0.w + r2.f[1] * s1.w + r2.f[2] * s2.w);
        ss2 = wsum(m2.x * m2.x + m2.y * m2.y + m2.z * m2.z + m2.w * m2.w);
    }
    if (lane == 0) {
        ra[wp] = ss1;
        if (two) rb[wp] = ss2;
    }
    __syncthreads();
    const float tot1 = wsum(lane < 24 ? ra[lane] : 0.f);
    const float sc1 = rsqrtf(tot1 / (float) E + eps);
    const float4 g1 = __ldg(((const float4 *) n1) + i);
    const float4 v1 = make_float4(m1.x * sc1 * g1.x, m1.y * sc1 * g1.y, m1.z * sc1 * g1.z, m1.w * sc1 * g1.w);
    if (o1) ((float4 *) (o1 + (size_t) t * E))[i] = v1;
    if (q1.q) quant4_store(v1, (int64_t) t * E + 4 * i, q1);
    if (h1) ((uint2 *) (h1 + (size_t) t * E))[i] = f4_to_h4(v1);
    if (two) {
        const float tot2 = wsum(lane < 24 ? rb[lane] : 0.f);
        const float sc2 = rsqrtf(tot2 / (float) E + eps);
        const float4 g2 = __ldg(((const float4 *) n2) + i);
        const float4 v2 = make_float4(m2.x * sc2 * g2.x, m2.y * sc2 * g2.y, m2.z * sc2 * g2.z, m2.w * sc2 * g2.w);
        if (o2) ((float4 *) (o2 + (size_t) t * E))[i] = v2;
        if (q2.q) quant4_store(v2, (int64_t) t * E + 4 * i, q2);
        if (h2) ((uint2 *) (h2 + (size_t) t * E))[i] = f4_to_h4(v2);
    }
}

// Vectorized float4 wide residual for E = 3072 (256 threads x P=3 float4s): keeps m1 / m2 in registers (no global
// memory round-trip) and optionally writes ActQ8 (quant4_store) and/or fp16 straight from registers.
template <int P>
__global__ void __launch_bounds__(256) k_wide_v2(float * __restrict__ S, int E, WideWr ww, bool write,
                                                 const float * __restrict__ u, const float * __restrict__ u2,
                                                 WideRd r1, bool do_norm1, bool raw1, const float * __restrict__ n1, float * __restrict__ o1,
                                                 ActQ8 q1, half * __restrict__ h1,
                                                 WideRd r2, bool two, const float * __restrict__ n2, float * __restrict__ o2,
                                                 ActQ8 q2, half * __restrict__ h2, float eps) {
    const int t = blockIdx.x;
    const int n4 = E >> 2;
    float4 * row0 = (float4 *) (S + (size_t) t * kChonkStreams * E);
    float4 * row1 = row0 + n4;
    float4 * row2 = row0 + 2 * n4;
    const float4 * u4 = u ? (const float4 *) (u + (size_t) t * E) : nullptr;
    const float4 * u24 = u2 ? (const float4 *) (u2 + (size_t) t * E) : nullptr;
    float4 * raw4 = raw1 ? (float4 *) (o2 + (size_t) t * E) : nullptr;
    float4 m1[P], m2[P];
    float ss1 = 0.f, ss2 = 0.f;
#pragma unroll
    for (int p = 0; p < P; ++p) {
        const int i = threadIdx.x + p * 256;
        float4 s0 = row0[i], s1 = row1[i], s2 = row2[i];
        if (write) {
            float4 uu = u4[i];
            if (u24) {
                const float4 v2 = u24[i];
                uu.x += v2.x; uu.y += v2.y; uu.z += v2.z; uu.w += v2.w;
            }
            s0 = make_float4(s0.x * ww.r[0] + ww.w[0] * uu.x, s0.y * ww.r[0] + ww.w[0] * uu.y,
                             s0.z * ww.r[0] + ww.w[0] * uu.z, s0.w * ww.r[0] + ww.w[0] * uu.w);
            s1 = make_float4(s1.x * ww.r[1] + ww.w[1] * uu.x, s1.y * ww.r[1] + ww.w[1] * uu.y,
                             s1.z * ww.r[1] + ww.w[1] * uu.z, s1.w * ww.r[1] + ww.w[1] * uu.w);
            s2 = make_float4(s2.x * ww.r[2] + ww.w[2] * uu.x, s2.y * ww.r[2] + ww.w[2] * uu.y,
                             s2.z * ww.r[2] + ww.w[2] * uu.z, s2.w * ww.r[2] + ww.w[2] * uu.w);
            row0[i] = s0;
            row1[i] = s1;
            row2[i] = s2;
        }
        if (!do_norm1 && !raw1) continue;
        m1[p] = make_float4(r1.f[0] * s0.x + r1.f[1] * s1.x + r1.f[2] * s2.x,
                            r1.f[0] * s0.y + r1.f[1] * s1.y + r1.f[2] * s2.y,
                            r1.f[0] * s0.z + r1.f[1] * s1.z + r1.f[2] * s2.z,
                            r1.f[0] * s0.w + r1.f[1] * s1.w + r1.f[2] * s2.w);
        if (raw4) raw4[i] = m1[p];
        if (!do_norm1) continue;
        ss1 += m1[p].x * m1[p].x + m1[p].y * m1[p].y + m1[p].z * m1[p].z + m1[p].w * m1[p].w;
        if (two) {
            m2[p] = make_float4(r2.f[0] * s0.x + r2.f[1] * s1.x + r2.f[2] * s2.x,
                                r2.f[0] * s0.y + r2.f[1] * s1.y + r2.f[2] * s2.y,
                                r2.f[0] * s0.z + r2.f[1] * s1.z + r2.f[2] * s2.z,
                                r2.f[0] * s0.w + r2.f[1] * s1.w + r2.f[2] * s2.w);
            ss2 += m2[p].x * m2[p].x + m2[p].y * m2[p].y + m2[p].z * m2[p].z + m2[p].w * m2[p].w;
        }
    }
    if (!do_norm1) return;
    const float2 ss = two ? bsum2(ss1, ss2) : make_float2(bsum1(ss1), 0.f);
    const float sc1 = rsqrtf(ss.x / E + eps), sc2 = two ? rsqrtf(ss.y / E + eps) : 0.f;
    const float4 * n14 = (const float4 *) n1;
    const float4 * n24 = two ? (const float4 *) n2 : nullptr;
    float4 * o14 = o1 ? (float4 *) (o1 + (size_t) t * E) : nullptr;
    float4 * o24 = (two && o2) ? (float4 *) (o2 + (size_t) t * E) : nullptr;
    uint2 * h14 = h1 ? (uint2 *) (h1 + (size_t) t * E) : nullptr;
    uint2 * h24 = (two && h2) ? (uint2 *) (h2 + (size_t) t * E) : nullptr;
#pragma unroll
    for (int p = 0; p < P; ++p) {
        const int i = threadIdx.x + p * 256;
        const float4 g1 = n14[i];
        const float4 v1 = make_float4(m1[p].x * sc1 * g1.x, m1[p].y * sc1 * g1.y,
                                      m1[p].z * sc1 * g1.z, m1[p].w * sc1 * g1.w);
        if (o14) o14[i] = v1;
        if (q1.q) quant4_store(v1, (int64_t) t * E + 4 * i, q1);
        if (h14) h14[i] = f4_to_h4(v1);
        if (two) {
            const float4 g2 = n24[i];
            const float4 v2 = make_float4(m2[p].x * sc2 * g2.x, m2[p].y * sc2 * g2.y,
                                          m2[p].z * sc2 * g2.z, m2[p].w * sc2 * g2.w);
            if (o24) o24[i] = v2;
            if (q2.q) quant4_store(v2, (int64_t) t * E + 4 * i, q2);
            if (h24) h24[i] = f4_to_h4(v2);
        }
    }
}

__global__ void k_wide_scalar(float * S, int E, WideWr ww, bool write, const float * u, const float * u2, WideRd r1,
                              const float * n1, float * o1, WideRd r2, bool two, const float * n2, float * o2, float eps) {
    const int t = blockIdx.x;
    float * row = S + (size_t) t * kChonkStreams * E;
    float ss1 = 0.f, ss2 = 0.f;
    for (int c = threadIdx.x; c < E; c += blockDim.x) {
        float s0 = row[c], s1 = row[E + c], s2 = row[2 * E + c];
        if (write) {
            float uu = u[(size_t) t * E + c];
            if (u2) uu += u2[(size_t) t * E + c];
            s0 = s0 * ww.r[0] + ww.w[0] * uu;
            s1 = s1 * ww.r[1] + ww.w[1] * uu;
            s2 = s2 * ww.r[2] + ww.w[2] * uu;
            row[c] = s0;
            row[E + c] = s1;
            row[2 * E + c] = s2;
        }
        if (!o1) continue;
        const float m1 = r1.f[0] * s0 + r1.f[1] * s1 + r1.f[2] * s2;
        o1[(size_t) t * E + c] = m1;
        ss1 += m1 * m1;
        if (two) {
            const float m2 = r2.f[0] * s0 + r2.f[1] * s1 + r2.f[2] * s2;
            o2[(size_t) t * E + c] = m2;
            ss2 += m2 * m2;
        }
    }
    if (!o1) return;
    const float2 ss = bsum2(ss1, ss2);
    const float sc1 = rsqrtf(ss.x / E + eps), sc2 = rsqrtf(ss.y / E + eps);
    for (int c = threadIdx.x; c < E; c += blockDim.x) {
        o1[(size_t) t * E + c] *= sc1 * n1[c];
        if (two) o2[(size_t) t * E + c] *= sc2 * n2[c];
    }
}

__global__ void k_wide_init(const float * __restrict__ x, float * __restrict__ S, int E) {
    const int t = blockIdx.x;
    if ((E & 3) == 0) {
        const int n4 = E >> 2;
        const float4 * x4 = (const float4 *) (x + (size_t) t * E);
        float4 * s4 = (float4 *) (S + (size_t) t * kChonkStreams * E);
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            const float4 v = x4[i];
            s4[i] = v;
            s4[n4 + i] = v;
            s4[2 * n4 + i] = v;
        }
    } else {
        for (int c = threadIdx.x; c < E; c += blockDim.x) {
            const float v = x[(size_t) t * E + c];
#pragma unroll
            for (int s = 0; s < kChonkStreams; ++s) S[((size_t) t * kChonkStreams + s) * E + c] = v;
        }
    }
}

// ------------------------------------------------------------------------------------------------ GDP
__global__ void k_conv_silu(const float * x, int64_t ldx, const float * state, const float * w, float * y, int T, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (c >= C) return;
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int tt = t - 3 + i;
        const float xv = tt >= 0 ? x[(int64_t) tt * ldx + c] : state[(size_t) (tt + 3) * C + c];
        acc += w[(size_t) c * 4 + i] * xv;
    }
    y[(size_t) t * C + c] = acc / (1.f + __expf(-acc));
}

__global__ void k_conv_advance(const float * x, int64_t ldx, float * state, int T, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float h[3] = {state[c], state[C + c], state[2 * C + c]};
    float n[3];
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int src = T + i;
        n[i] = src < 3 ? h[src] : x[(int64_t) (src - 3) * ldx + c];
    }
#pragma unroll
    for (int i = 0; i < 3; ++i) state[(size_t) i * C + c] = n[i];
}

// T-tiled fused conv + silu + L2-norm for prefill (T >= 64): grid (C / 128, ceil(T / 32)) -> 8,448 blocks at T=2048,
// saturating all 72 SMs instead of serializing 2048 tokens across only 132 blocks!
__global__ void __launch_bounds__(128) k_conv_silu_l2norm_tiled(const float * __restrict__ x, int64_t ldx,
                                                                float * __restrict__ state, const float * __restrict__ w,
                                                                float * __restrict__ y, int T, int C, int n_norm_vecs,
                                                                float eps) {
    __shared__ float rs[2][4];
    constexpr int kTB = 32;
    const int b = blockIdx.x;
    const int t0 = blockIdx.y * kTB;
    const int t1 = min(T, t0 + kTB);
    const int c = b * 128 + threadIdx.x;
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const bool do_norm = b < n_norm_vecs;
    const float4 wt = ((const float4 *) w)[c];
    auto prev = [&](int tt) -> float {
        return tt >= 0 ? x[(int64_t) tt * ldx + c] : state[(size_t) (tt + 3) * C + c];
    };
    float h0 = prev(t0 - 3), h1 = prev(t0 - 2), h2 = prev(t0 - 1);
    for (int t = t0; t < t1; ++t) {
        const float x3 = x[(int64_t) t * ldx + c];
        const float acc = wt.x * h0 + wt.y * h1 + wt.z * h2 + wt.w * x3;
        float yv = acc / (1.f + __expf(-acc));
        h0 = h1;
        h1 = h2;
        h2 = x3;
        if (do_norm) {
            const float ss = wsum(yv * yv);
            if (lane == 0) rs[t & 1][wp] = ss;
            __syncthreads();
            const float tot = rs[t & 1][0] + rs[t & 1][1] + rs[t & 1][2] + rs[t & 1][3];
            yv *= rsqrtf(tot + eps);
        }
        y[(size_t) t * C + c] = yv;
    }
    if (t1 == T) {
        state[c] = h0;
        state[(size_t) C + c] = h1;
        state[(size_t) 2 * C + c] = h2;
    }
}

// Fused conv + silu + optional win_in save + optional state advance + L2-norm of the first n_norm_vecs 128-wide
// blocks. Grid: C / 128 blocks, Block: 128 threads (4 warps). Double-buffered rs[2][4] gives 1 barrier per token.
__global__ void __launch_bounds__(128) k_conv_silu_l2norm(const float * __restrict__ x, int64_t ldx,
                                                          float * __restrict__ state, float * __restrict__ win_in,
                                                          bool advance, const float * __restrict__ w,
                                                          float * __restrict__ y, int T, int C, int n_norm_vecs,
                                                          float eps) {
    __shared__ float rs[2][4];
    const int b = blockIdx.x;
    const int c = b * 128 + threadIdx.x;
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const bool do_norm = b < n_norm_vecs;
    const float4 wt = ((const float4 *) w)[c];
    float h0 = state[c], h1 = state[(size_t) C + c], h2 = state[(size_t) 2 * C + c];
    for (int t = 0; t < T; ++t) {
        const float x3 = x[(int64_t) t * ldx + c];
        if (win_in) win_in[(size_t) t * C + c] = x3;
        const float acc = wt.x * h0 + wt.y * h1 + wt.z * h2 + wt.w * x3;
        float yv = acc / (1.f + __expf(-acc));
        h0 = h1;
        h1 = h2;
        h2 = x3;
        if (do_norm) {
            const float ss = wsum(yv * yv);
            if (lane == 0) rs[t & 1][wp] = ss;
            __syncthreads();
            const float tot = rs[t & 1][0] + rs[t & 1][1] + rs[t & 1][2] + rs[t & 1][3];
            yv *= rsqrtf(tot + eps);
        }
        y[(size_t) t * C + c] = yv;
    }
    if (advance) {
        state[c] = h0;
        state[(size_t) C + c] = h1;
        state[(size_t) 2 * C + c] = h2;
    }
}

__global__ void k_conv_advance_multi(const float * const * win_in, float * const * state, int cnt, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float * x = win_in[blockIdx.y];
    float * st = state[blockIdx.y];
    float h[3] = {st[c], st[(size_t) C + c], st[(size_t) 2 * C + c]};
    float n[3];
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int src = cnt + i;
        n[i] = src < 3 ? h[src] : x[(size_t) (src - 3) * C + c];
    }
#pragma unroll
    for (int i = 0; i < 3; ++i) st[(size_t) i * C + c] = n[i];
}

__global__ void k_ssm_restore_multi(const float * const * state_hist, float * const * state, int snap_idx, size_t n4) {
    const float4 * src = (const float4 *) (state_hist[blockIdx.y] + (size_t) snap_idx * n4 * 4);
    float4 * dst = (float4 *) state[blockIdx.y];
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t) gridDim.x * blockDim.x)
        dst[i] = src[i];
}

__global__ void k_l2norm(float * x, int64_t ld, int n_vec, int D, float eps) {
    const int t = blockIdx.x, lane = threadIdx.x & 31;
    for (int v = threadIdx.x >> 5; v < n_vec; v += blockDim.x >> 5) {
        float * p = x + (int64_t) t * ld + (int64_t) v * D;
        float ss = 0.f;
        for (int i = lane; i < D; i += 32) ss += p[i] * p[i];
        ss = wsum(ss);
        const float inv = rsqrtf(ss + eps);
        for (int i = lane; i < D; i += 32) p[i] *= inv;
    }
}

__global__ void k_gdp_gates(const float * db, int64_t ld, const float * a_log, const float * dt_bias, float * g,
                            float * beta, int H, int NB) {
    const int t = blockIdx.x;
    for (int i = threadIdx.x; i < H + NB; i += blockDim.x) {
        const float v = db[(int64_t) t * ld + i];
        if (i < H) {
            const float z = v + dt_bias[i];
            const float sp = z > 20.f ? z : log1pf(__expf(z));
            g[(size_t) t * H + i] = -__expf(a_log[i]) * sp;
        } else {
            beta[(size_t) t * NB + (i - H)] = sigm(v);
        }
    }
}

// Zero-barrier warp-per-VB-col GDP recurrence (1 warp/block, grid (H, V / VB)):
//   VB = 8 (192 blocks, 32 K-rows/lane): 32-byte sector-coalesced state loads for decode (T <= 16)
//   VB = 4 (384 blocks, 16 K-rows/lane): 2x warps/SM (5.3 warps/SM -> all 4 V100 SM sub-cores busy) for prefill!
template <int K, int NH, int VB>
__global__ void __launch_bounds__(32) k_gdp_rec_warp(const float * __restrict__ qkv, int64_t ld,
                                                     const float * __restrict__ db, int64_t ld_db,
                                                     const float * __restrict__ a_log, const float * __restrict__ dt_bias,
                                                     const float * __restrict__ g_in, const float * __restrict__ beta_in,
                                                     float * __restrict__ state, float * __restrict__ state_hist,
                                                     float * __restrict__ out, int T, int H, int V) {
    constexpr int KS = 32 / VB;    // 4 (VB=8) or 8 (VB=4)
    constexpr int R = K / KS;      // 32 (VB=8) or 16 (VB=4)
    constexpr int RQ = R / 4;      // 8 (VB=8) or 4 (VB=4) float4 chunks per lane
    const int h = blockIdx.x;
    const int lane = threadIdx.x;
    const int k_part = lane / VB, vc = lane & (VB - 1);
    const int j = blockIdx.y * VB + vc;
    __shared__ __align__(16) float qs[K], ks[NH][K];
    float col[R];
    float * st = state + (int64_t) h * K * V + j;
#pragma unroll
    for (int q = 0; q < RQ; ++q) {
        const int ki0 = (q * KS + k_part) * 4;
#pragma unroll
        for (int r = 0; r < 4; ++r) col[4 * q + r] = st[(int64_t) (ki0 + r) * V];
    }
    const float scale = rsqrtf((float) K);
    const float neg_exp_a = db ? -__expf(a_log[h]) : 0.f;
    const float dtb = db ? dt_bias[h] : 0.f;
    const int64_t qoff = (int64_t) h * K;
    const int64_t koff = (int64_t) H * K + (int64_t) h * NH * K;
    const int64_t voff = (int64_t) H * K + (int64_t) H * NH * K + (int64_t) h * NH * V;
    for (int t = 0; t < T; ++t) {
        const float * row = qkv + (int64_t) t * ld;
        ((float4 *) qs)[lane] = ((const float4 *) (row + qoff))[lane];
#pragma unroll
        for (int jj = 0; jj < NH; ++jj)
            ((float4 *) ks[jj])[lane] = ((const float4 *) (row + koff + jj * K))[lane];
        __syncwarp();
        float decay;
        float vj[NH], bj[NH];
        if (db) {
            const float * dbr = db + (int64_t) t * ld_db;
            const float z = __ldg(dbr + h) + dtb;
            const float sp = z > 20.f ? z : log1pf(__expf(z));
            decay = __expf(neg_exp_a * sp);
#pragma unroll
            for (int jj = 0; jj < NH; ++jj) {
                vj[jj] = __ldg(row + voff + jj * V + j);
                bj[jj] = sigm(__ldg(dbr + H + h * NH + jj));
            }
        } else {
            decay = __expf(__ldg(g_in + (int64_t) t * H + h));
#pragma unroll
            for (int jj = 0; jj < NH; ++jj) {
                vj[jj] = __ldg(row + voff + jj * V + j);
                bj[jj] = __ldg(beta_in + ((int64_t) t * H + h) * NH + jj);
            }
        }
#pragma unroll
        for (int i = 0; i < R; ++i) col[i] *= decay;
#pragma unroll
        for (int jj = 0; jj < NH; ++jj) {
            float kv = 0.f;
            float4 k4[RQ];
#pragma unroll
            for (int q = 0; q < RQ; ++q) {
                k4[q] = ((const float4 *) ks[jj])[q * KS + k_part];
                kv += col[4 * q + 0] * k4[q].x + col[4 * q + 1] * k4[q].y +
                      col[4 * q + 2] * k4[q].z + col[4 * q + 3] * k4[q].w;
            }
#pragma unroll
            for (int off = VB; off < 32; off <<= 1) kv += __shfl_xor_sync(0xffffffffu, kv, off);
            const float delta = (vj[jj] - kv) * bj[jj];
#pragma unroll
            for (int q = 0; q < RQ; ++q) {
                col[4 * q + 0] += k4[q].x * delta;
                col[4 * q + 1] += k4[q].y * delta;
                col[4 * q + 2] += k4[q].z * delta;
                col[4 * q + 3] += k4[q].w * delta;
            }
        }
        float o = 0.f;
#pragma unroll
        for (int q = 0; q < RQ; ++q) {
            const float4 q4 = ((const float4 *) qs)[q * KS + k_part];
            o += col[4 * q + 0] * q4.x + col[4 * q + 1] * q4.y +
                 col[4 * q + 2] * q4.z + col[4 * q + 3] * q4.w;
        }
#pragma unroll
        for (int off = VB; off < 32; off <<= 1) o += __shfl_xor_sync(0xffffffffu, o, off);
        if (k_part == 0) out[((int64_t) t * H + h) * V + j] = o * scale;
        if (state_hist && t + 1 < T) {
            float * sh = state_hist + ((int64_t) t * H + h) * K * V + j;
#pragma unroll
            for (int q = 0; q < RQ; ++q) {
                const int ki0 = (q * KS + k_part) * 4;
#pragma unroll
                for (int r = 0; r < 4; ++r) sh[(int64_t) (ki0 + r) * V] = col[4 * q + r];
            }
        }
    }
#pragma unroll
    for (int q = 0; q < RQ; ++q) {
        const int ki0 = (q * KS + k_part) * 4;
#pragma unroll
        for (int r = 0; r < 4; ++r) st[(int64_t) (ki0 + r) * V] = col[4 * q + r];
    }
}

// Prefill GDP recurrence: grid (H, V / 8) = 192 blocks of 128 threads (4 warps, 768 warps total = 10.7 warps/SM!).
// Each warp owns VB = 2 V-columns (R = 8 K-rows/lane -> ~48 regs); all 4 warps share ONE coalesced float4 load of
// qs[128] and ks[3][128] into double-buffered SMEM (4x fewer qkv reads than VB=2 warp-per-block!).
template <int K, int NH>
__global__ void __launch_bounds__(128) k_gdp_rec_block(const float * __restrict__ qkv, int64_t ld,
                                                       const float * __restrict__ db, int64_t ld_db,
                                                       const float * __restrict__ a_log, const float * __restrict__ dt_bias,
                                                       const float * __restrict__ g_in, const float * __restrict__ beta_in,
                                                       float * __restrict__ state, float * __restrict__ state_hist,
                                                       float * __restrict__ out, int T, int H, int V) {
    constexpr int VB = 2, KS = 16, R = K / KS;   // 8 K-rows per lane
    const int h = blockIdx.x;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int k_part = lane >> 1, vc = lane & 1;
    const int j = blockIdx.y * 8 + warp * 2 + vc;
    const int kbase = k_part * R;
    __shared__ float qks[2][(1 + NH) * K];   // 2 * 512 * 4 = 4096 B
    float col[R];
    float * st = state + ((int64_t) h * K + kbase) * V + j;
#pragma unroll
    for (int i = 0; i < R; ++i) col[i] = st[(int64_t) i * V];
    const float scale = rsqrtf((float) K);
    const float neg_exp_a = db ? -__expf(a_log[h]) : 0.f;
    const float dtb = db ? dt_bias[h] : 0.f;
    const int64_t qoff = (int64_t) h * K;
    const int64_t koff = (int64_t) H * K + (int64_t) h * NH * K;
    const int64_t voff = (int64_t) H * K + (int64_t) H * NH * K + (int64_t) h * NH * V;
    auto load_qk = [&](int t, int buf) {
        const float * row = qkv + (int64_t) t * ld;
        const int64_t off = tid < 32 ? qoff + tid * 4 : koff + (tid - 32) * 4;
        ((float4 *) qks[buf])[tid] = __ldg((const float4 *) (row + off));
    };
    load_qk(0, 0);
    __syncthreads();
    for (int t = 0; t < T; ++t) {
        const int cur = t & 1, nxt = cur ^ 1;
        if (t + 1 < T) load_qk(t + 1, nxt);
        const float * row = qkv + (int64_t) t * ld;
        const float * qs = qks[cur];
        const float * ks0 = qs + K;
        float decay;
        float vj[NH], bj[NH];
        if (db) {
            const float * dbr = db + (int64_t) t * ld_db;
            const float z = __ldg(dbr + h) + dtb;
            const float sp = z > 20.f ? z : log1pf(__expf(z));
            decay = __expf(neg_exp_a * sp);
#pragma unroll
            for (int jj = 0; jj < NH; ++jj) {
                vj[jj] = __ldg(row + voff + jj * V + j);
                bj[jj] = sigm(__ldg(dbr + H + h * NH + jj));
            }
        } else {
            decay = __expf(__ldg(g_in + (int64_t) t * H + h));
#pragma unroll
            for (int jj = 0; jj < NH; ++jj) {
                vj[jj] = __ldg(row + voff + jj * V + j);
                bj[jj] = __ldg(beta_in + ((int64_t) t * H + h) * NH + jj);
            }
        }
#pragma unroll
        for (int i = 0; i < R; ++i) col[i] *= decay;
#pragma unroll
        for (int jj = 0; jj < NH; ++jj) {
            const float * kj = ks0 + jj * K + kbase;
            float kv = 0.f;
#pragma unroll
            for (int i = 0; i < R; ++i) kv += col[i] * kj[i];
#pragma unroll
            for (int off = VB; off < 32; off <<= 1) kv += __shfl_xor_sync(0xffffffffu, kv, off);
            const float delta = (vj[jj] - kv) * bj[jj];
#pragma unroll
            for (int i = 0; i < R; ++i) col[i] += kj[i] * delta;
        }
        float o = 0.f;
#pragma unroll
        for (int i = 0; i < R; ++i) o += col[i] * qs[kbase + i];
#pragma unroll
        for (int off = VB; off < 32; off <<= 1) o += __shfl_xor_sync(0xffffffffu, o, off);
        if (k_part == 0) out[((int64_t) t * H + h) * V + j] = o * scale;
        if (state_hist && t + 1 < T) {
            float * sh = state_hist + (((int64_t) t * H + h) * K + kbase) * V + j;
#pragma unroll
            for (int i = 0; i < R; ++i) sh[(int64_t) i * V] = col[i];
        }
        if (t + 1 < T) __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < R; ++i) st[(int64_t) i * V] = col[i];
}

// ------------------------------------------------------------------------------------------------ Chunked WY Tensor-Core GDP
// Chunked WY representation for Gated DeltaProduct (B = 8 tokens/chunk, NH = 3 -> M = 24 Householder steps) powered
// by Volta mma.m8n8k4 Tensor Cores, keeping the recurrent state S 100% FP32 in registers!
// Kernel 1 (grid (H, Nc), 128 threads = 4 warps = 16 quad-pairs): computes K*K^T and Q*K^T via mma884, inverts the
//   24x24 unit lower-triangular L in FP32 in warp 0, computes W_c [24][128] (half) and U_c [24][64] (half) via mma884.
// Kernel 2 (grid (H, V/16 = 4), 128 threads = 4 warps = 16 quad-pairs): keeps S^T [16][128] permanently in 16 FP32
//   registers per thread (2 tiles of 8x8 per quad-pair); per chunk runs [W_c; Q_dec]*S via mma884 (16 MMAs/warp),
//   writes FP32 outputs, and updates S_fp32 = gc*S_fp32 + U_eff^T*K_dec via mma884 directly into S_reg (12 MMAs/warp,
//   zero shuffles!).
constexpr int kWyB = 8, kWyM = 24;

__global__ void __launch_bounds__(128) k_gdp_wy_prep_tc(
    const float * __restrict__ qkv, int64_t ld, const float * __restrict__ db, int64_t ld_db,
    const float * __restrict__ a_log, const float * __restrict__ dt_bias,
    int H, int Nc, half * __restrict__ W_out, half * __restrict__ U_out,
    half * __restrict__ Q_out, half * __restrict__ K_out,
    float * __restrict__ M_out, float * __restrict__ G_chk) {
    constexpr int K = 128, V = 64, NH = 3, kKLd = K + 8, kMLd = 28;
    __shared__ __align__(16) half sqk[kWyM + kWyB][kKLd];   // 32 * 136 * 2 = 8704 B (0..23 = K, 24..31 = Q)
    __shared__ __align__(16) half sKt[K][kMLd];             // 128 * 28 * 2 = 7168 B (K^T, 0 bank conflicts on 8 rows)
    __shared__ __align__(16) half sVt[V][kMLd];             // 64 * 28 * 2 = 3584 B (V^T)
    __shared__ __align__(16) half sAh[kWyM][kMLd];          // 24 * 28 * 2 = 1344 B
    __shared__ float sA[kWyM][kWyM];                        // 2304 B (L -> L^{-1} in FP32)
    __shared__ float sG[kWyB], sB[kWyM];
    const int h = blockIdx.x, c = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int qp = (lane >> 2) & 3, j = (lane & 3) | ((lane >> 4) << 2);
    const int qid = warp * 4 + qp;   // 0..15
    const int t0 = c * kWyB;
    const int64_t qoff = (int64_t) h * K;
    const int64_t koff = (int64_t) H * K + (int64_t) h * NH * K;
    const int64_t voff = (int64_t) H * K + (int64_t) H * NH * K + (int64_t) h * NH * V;
    for (int t = 0; t < kWyB; ++t) {
        const float * row = qkv + (int64_t) (t0 + t) * ld;
        sqk[kWyM + t][tid] = __float2half_rn(sat_h(__ldg(row + qoff + tid)));
#pragma unroll
        for (int jj = 0; jj < NH; ++jj) {
            const half kv = __float2half_rn(sat_h(__ldg(row + koff + jj * K + tid)));
            sqk[t * NH + jj][tid] = kv;
            sKt[tid][t * NH + jj] = kv;
            if (tid < V) sVt[tid][t * NH + jj] = __float2half_rn(sat_h(__ldg(row + voff + jj * V + tid)));
        }
    }
    if (warp == 0) {
        float g_val = 0.f;
        if (lane < kWyB) {
            const float neg_exp_a = -__expf(a_log[h]);
            const float dtb = dt_bias[h];
            const float z = __ldg(db + (int64_t) (t0 + lane) * ld_db + h) + dtb;
            const float sp = z > 20.f ? z : log1pf(__expf(z));
            g_val = neg_exp_a * sp;
        }
#pragma unroll
        for (int off = 1; off < kWyB; off <<= 1) {
            const float up = __shfl_up_sync(0xffffffffu, g_val, off);
            if (lane >= off && lane < kWyB) g_val += up;
        }
        if (lane < kWyB) sG[lane] = g_val;
    }
    if (tid < kWyM) {
        const int t = tid / NH, jj = tid % NH;
        sB[tid] = sigm(__ldg(db + (int64_t) (t0 + t) * ld_db + H + h * NH + jj));
    }
    __syncthreads();
    const size_t hc = (size_t) h * Nc + c;
    if (tid == 0) G_chk[hc] = __expf(sG[kWyB - 1]);

    // 1. Compute [K; Q] * K^T (32 x 24 = 4 x 3 = 12 tiles of 8x8) via mma884: warp = row tile (0..3), ct = 0..2!
    //    4-way K-split across qp (8 steps of 16 = 128).
    float * Mo = M_out + ((size_t) h * Nc + c) * (kWyB * kWyM);
    const half * ra = sqk[warp * 8 + j] + qp * 32;
    uint32_t af[16];
#pragma unroll
    for (int i = 0; i < 4; ++i) ((uint4 *) af)[i] = ((const uint4 *) ra)[i];
#pragma unroll
    for (int ct = 0; ct < 3; ++ct) {
        if (warp < 3 && ct > warp) continue;   // upper triangle of K*K^T not needed!
        const half * rb = sqk[ct * 8 + j] + qp * 32;
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint4 bv = ((const uint4 *) rb)[i];
            mma884(acc, af[4 * i + 0], af[4 * i + 1], bv.x, bv.y);
            mma884(acc, af[4 * i + 2], af[4 * i + 3], bv.z, bv.w);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 4);
            acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 8);
        }
        if (qp == 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int rr = (lane & 1) + (i & 2) + ((lane >> 4) << 2);
                const int cc = (i & 4) + (lane & 2) + (i & 1);
                const int r = ct * 8 + cc;
                if (warp < 3) {
                    const int s = warp * 8 + rr;
                    if (s > r) sA[s][r] = sB[s] * __expf(sG[s / NH] - sG[r / NH]) * acc[i];
                } else {
                    const int t = rr;
                    Mo[t * kWyM + r] = (r <= t * NH + (NH - 1)) ? __expf(sG[t] - sG[r / NH]) * acc[i] : 0.f;
                }
            }
        }
    }
    __syncthreads();

    // 2. Invert unit lower-triangular 24x24 L in-place in FP32 (warp 0), overlapped with warps 1-3 writing
    //    pre-scaled Q_dec [8][128] and K_dec [24][128] from immutable sqk + sG!
    if (warp == 0) {
        const int r = lane;
        if (r < kWyM) sA[r][r] = 1.f;
        __syncwarp();
        for (int s = 1; s < kWyM; ++s) {
            float val = 0.f;
            if (r < s) {
                val = -sA[s][r];
                for (int p = r + 1; p < s; ++p) val -= sA[s][p] * sA[p][r];
            }
            __syncwarp();
            if (r < s) sA[s][r] = val;
            __syncwarp();
        }
    } else {
        half * Qo = Q_out + hc * (kWyB * K);
        half * Ko = K_out + hc * (kWyM * K);
        const float g_end = sG[kWyB - 1];
        for (int idx = tid - 32; idx < kWyB * K; idx += 96) {
            const int t = idx >> 7, col = idx & 127;
            const float gt = __expf(sG[t]);
            const float gd = __expf(g_end - sG[t]);
            Qo[(size_t) t * K + col] = __float2half_rn(sat_h(__half2float(sqk[kWyM + t][col]) * gt));
#pragma unroll
            for (int jj = 0; jj < NH; ++jj)
                Ko[(size_t) (t * NH + jj) * K + col] = __float2half_rn(sat_h(__half2float(sqk[t * NH + jj][col]) * gd));
        }
    }
    __syncthreads();

    // 3. Build sAh = A * diag(beta * exp(G)) [24][24] -> W_out = sAh * sKt^T [24][128] (half) via mma884!
    //    Each of 16 quad-pairs owns column tile qid (cols qid*8 .. qid*8+7) and loops rt = 0..2!
    for (int idx = tid; idx < kWyM * kWyM; idx += 128) {
        const int s = idx / kWyM, r = idx % kWyM;
        const float v = r <= s ? sA[s][r] * sB[r] * __expf(sG[r / NH]) : 0.f;
        sAh[s][r] = __float2half_rn(sat_h(v));
    }
    __syncthreads();
    half * Wo = W_out + ((size_t) h * Nc + c) * (kWyM * K);
    {
        uint32_t bf[12];
        const uint2 * bp = (const uint2 *) sKt[qid * 8 + j];
#pragma unroll
        for (int k4 = 0; k4 < 6; ++k4) {
            const uint2 v = bp[k4];
            bf[2 * k4] = v.x;
            bf[2 * k4 + 1] = v.y;
        }
#pragma unroll
        for (int rt = 0; rt < 3; ++rt) {
            const uint2 * ap = (const uint2 *) sAh[rt * 8 + j];
            float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int k4 = 0; k4 < 6; ++k4) {
                const uint2 av = ap[k4];
                mma884(acc, av.x, av.y, bf[2 * k4], bf[2 * k4 + 1]);
            }
            const int r0 = rt * 8 + (lane & 1) + ((lane >> 4) << 2);
            const int c0 = qid * 8 + (lane & 2);
            *(uint32_t *) (Wo + (size_t) r0 * K + c0)          = h2u(__floats2half2_rn(sat_h(acc[0]), sat_h(acc[1])));
            *(uint32_t *) (Wo + (size_t) (r0 + 2) * K + c0)    = h2u(__floats2half2_rn(sat_h(acc[2]), sat_h(acc[3])));
            *(uint32_t *) (Wo + (size_t) r0 * K + c0 + 4)      = h2u(__floats2half2_rn(sat_h(acc[4]), sat_h(acc[5])));
            *(uint32_t *) (Wo + (size_t) (r0 + 2) * K + c0 + 4)= h2u(__floats2half2_rn(sat_h(acc[6]), sat_h(acc[7])));
        }
    }
    __syncthreads();

    // 4. Build sAh = A * diag(beta) [24][24] -> U_out = sAh * sVt^T [24][64] (half) via mma884!
    //    8 column tiles x 3 row tiles = 24 tiles distributed across all 16 quad-pairs (qid<8: rt=0,1; qid>=8: rt=2).
    for (int idx = tid; idx < kWyM * kWyM; idx += 128) {
        const int s = idx / kWyM, r = idx % kWyM;
        const float v = r <= s ? sA[s][r] * sB[r] : 0.f;
        sAh[s][r] = __float2half_rn(sat_h(v));
    }
    __syncthreads();
    {
        half * Uo = U_out + ((size_t) h * Nc + c) * (kWyM * V);
        const int ct = qid & 7;
        const int rt0 = (qid < 8) ? 0 : 2;
        const int rt1 = (qid < 8) ? 2 : 3;
        uint32_t bf[12];
        const uint2 * bp = (const uint2 *) sVt[ct * 8 + j];
#pragma unroll
        for (int k4 = 0; k4 < 6; ++k4) {
            const uint2 v = bp[k4];
            bf[2 * k4] = v.x;
            bf[2 * k4 + 1] = v.y;
        }
        for (int rt = rt0; rt < rt1; ++rt) {
            const uint2 * ap = (const uint2 *) sAh[rt * 8 + j];
            float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int k4 = 0; k4 < 6; ++k4) {
                const uint2 av = ap[k4];
                mma884(acc, av.x, av.y, bf[2 * k4], bf[2 * k4 + 1]);
            }
            const int r0 = rt * 8 + (lane & 1) + ((lane >> 4) << 2);
            const int c0 = ct * 8 + (lane & 2);
            *(uint32_t *) (Uo + (size_t) r0 * V + c0)          = h2u(__floats2half2_rn(sat_h(acc[0]), sat_h(acc[1])));
            *(uint32_t *) (Uo + (size_t) (r0 + 2) * V + c0)    = h2u(__floats2half2_rn(sat_h(acc[2]), sat_h(acc[3])));
            *(uint32_t *) (Uo + (size_t) r0 * V + c0 + 4)      = h2u(__floats2half2_rn(sat_h(acc[4]), sat_h(acc[5])));
            *(uint32_t *) (Uo + (size_t) (r0 + 2) * V + c0 + 4)= h2u(__floats2half2_rn(sat_h(acc[6]), sat_h(acc[7])));
        }
    }
}

__global__ void __launch_bounds__(128) k_gdp_wy_state_tc(
    const half * __restrict__ W_in, const half * __restrict__ U_in,
    const half * __restrict__ Q_in, const half * __restrict__ K_in,
    const float * __restrict__ M_in, const float * __restrict__ G_chk,
    float * __restrict__ state, float * __restrict__ out, int H, int Nc) {
    constexpr int K = 128, V = 64, NH = 3, kKLd = K + 8, kMLd = 28;
    __shared__ __align__(16) half sw[kWyM + kWyB][kKLd];    // 32 * 136 * 2 = 8704 B (W_c + Q_dec)
    __shared__ __align__(16) half sk[kWyM][kKLd];           // 24 * 136 * 2 = 6528 B (K_dec preloaded in step 1 -> -1 barrier!)
    __shared__ __align__(16) half sSt[16][kKLd];            // 4352 B (S^T half)
    __shared__ __align__(16) half sUt[16][kMLd];            // 896 B (U_eff^T half, 0 bank conflicts)
    __shared__ float sUf[kWyM][16];                         // 1536 B (U_eff fp32)
    __shared__ float sO[kWyB][16];                          // 512 B (o_inter)
    __shared__ float sM[kWyB][kWyM];                        // 768 B (M_qk)
    const int h = blockIdx.x, vblk = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int qp = (lane >> 2) & 3, j = (lane & 3) | ((lane >> 4) << 2);
    const int qid = warp * 4 + qp;                  // 0..15 (K-tile of S_reg!)
    const int v_r0 = (lane & 1) + ((lane >> 4) << 2);
    const int k_c0 = qid * 8 + (lane & 2);
    const int b_row = lane & 3, b_col4 = (lane >> 4) * 4;
    // Load initial FP32 state S[K][V] into S_reg[2][8] (transposed layout: vt=0..1 -> V rows 0..15, qid -> K cols)
    float S_reg[2][8];
    const float * st_base = state + (int64_t) h * K * V + vblk * 16;
#pragma unroll
    for (int vt = 0; vt < 2; ++vt) {
        const int vr0 = vt * 8 + v_r0, vr1 = vr0 + 2;
        S_reg[vt][0] = st_base[(int64_t) (k_c0 + 0) * V + vr0];
        S_reg[vt][1] = st_base[(int64_t) (k_c0 + 1) * V + vr0];
        S_reg[vt][2] = st_base[(int64_t) (k_c0 + 0) * V + vr1];
        S_reg[vt][3] = st_base[(int64_t) (k_c0 + 1) * V + vr1];
        S_reg[vt][4] = st_base[(int64_t) (k_c0 + 4) * V + vr0];
        S_reg[vt][5] = st_base[(int64_t) (k_c0 + 5) * V + vr0];
        S_reg[vt][6] = st_base[(int64_t) (k_c0 + 4) * V + vr1];
        S_reg[vt][7] = st_base[(int64_t) (k_c0 + 5) * V + vr1];
    }
    const float scale = rsqrtf((float) K);
    for (int c = 0; c < Nc; ++c) {
        const size_t hc = (size_t) h * Nc + c;
        const int t0 = c * kWyB;
        const half * Wc = W_in + hc * (kWyM * K);
        const half * Qc = Q_in + hc * (kWyB * K);
        const half * Kc = K_in + hc * (kWyM * K);
        const half * Uc = U_in + hc * (kWyM * V) + vblk * 16;
        const float * Mc = M_in + hc * (kWyB * kWyM);
        // 1. Write FP32 S_reg -> half sSt + 128-bit coalesced burst loads of W_c, Q_dec, K_dec, U_c, M_qk!
#pragma unroll
        for (int vt = 0; vt < 2; ++vt) {
            const int vr0 = vt * 8 + v_r0;
            *(uint32_t *) (sSt[vr0] + k_c0)          = h2u(__floats2half2_rn(sat_h(S_reg[vt][0]), sat_h(S_reg[vt][1])));
            *(uint32_t *) (sSt[vr0 + 2] + k_c0)      = h2u(__floats2half2_rn(sat_h(S_reg[vt][2]), sat_h(S_reg[vt][3])));
            *(uint32_t *) (sSt[vr0] + k_c0 + 4)      = h2u(__floats2half2_rn(sat_h(S_reg[vt][4]), sat_h(S_reg[vt][5])));
            *(uint32_t *) (sSt[vr0 + 2] + k_c0 + 4)  = h2u(__floats2half2_rn(sat_h(S_reg[vt][6]), sat_h(S_reg[vt][7])));
        }
        for (int idx = tid; idx < kWyM * 16; idx += 128) {
            const int s = idx >> 4, c8 = (idx & 15) * 8;
            *(uint4 *) (sw[s] + c8) = __ldg((const uint4 *) (Wc + (size_t) s * K + c8));
            *(uint4 *) (sk[s] + c8) = __ldg((const uint4 *) (Kc + (size_t) s * K + c8));
        }
        {
            const int t = tid >> 4, c8 = (tid & 15) * 8;
            *(uint4 *) (sw[kWyM + t] + c8) = __ldg((const uint4 *) (Qc + (size_t) t * K + c8));
        }
        if (tid < kWyM * 2) {
            const int s = tid >> 1, vv8 = (tid & 1) * 8;
            const uint4 u4 = __ldg((const uint4 *) (Uc + (size_t) s * V + vv8));
            const half2 * h2 = (const half2 *) &u4;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 f2 = __half22float2(h2[k]);
                sUf[s][vv8 + 2 * k + 0] = f2.x;
                sUf[s][vv8 + 2 * k + 1] = f2.y;
            }
        }
        for (int idx = tid; idx < kWyB * kWyM; idx += 128) sM[0][idx] = __ldg(Mc + idx);
        __syncthreads();

        // 2. [W_c; Q_dec] (32x128) * sSt^T (128x16) via mma884
        uint32_t af[16];
        const half * ra = sw[warp * 8 + j] + qp * 32;
#pragma unroll
        for (int i = 0; i < 4; ++i) ((uint4 *) af)[i] = ((const uint4 *) ra)[i];
#pragma unroll
        for (int vt = 0; vt < 2; ++vt) {
            const half * rb = sSt[vt * 8 + j] + qp * 32;
            float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint4 bv = ((const uint4 *) rb)[i];
                mma884(acc, af[4 * i + 0], af[4 * i + 1], bv.x, bv.y);
                mma884(acc, af[4 * i + 2], af[4 * i + 3], bv.z, bv.w);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 4);
                acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 8);
            }
            if (qp == 0) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int rr = (lane & 1) + (i & 2) + ((lane >> 4) << 2);
                    const int cc = vt * 8 + (i & 4) + (lane & 2) + (i & 1);
                    if (warp < 3) {
                        const int s = warp * 8 + rr;
                        const float uv = sUf[s][cc] - acc[i];
                        sUf[s][cc] = uv;
                        sUt[cc][s] = __float2half_rn(sat_h(uv));
                    } else {
                        sO[rr][cc] = acc[i];
                    }
                }
            }
        }
        __syncthreads();

        // 3. Finish outputs AND immediately update FP32 S_reg = gc * S_reg + sUt * sk via mma884_rr (3 barriers/chunk!)
        {
            const int ot = tid >> 4, ov = tid & 15;
            float oa = sO[ot][ov];
            const int rmax = ot * NH + (NH - 1);
            for (int r = 0; r <= rmax; ++r) oa += sM[ot][r] * sUf[r][ov];
            out[((int64_t) (t0 + ot) * H + h) * V + vblk * 16 + ov] = oa * scale;
        }
        const float gc = __ldg(G_chk + hc);
#pragma unroll
        for (int vt = 0; vt < 2; ++vt)
#pragma unroll
            for (int i = 0; i < 8; ++i) S_reg[vt][i] *= gc;
        const int kc0 = qid * 8 + b_col4;
        const uint2 * ap0 = (const uint2 *) sUt[j];
        const uint2 * ap1 = (const uint2 *) sUt[8 + j];
#pragma unroll
        for (int k4 = 0; k4 < 6; ++k4) {
            const uint2 bv = *(const uint2 *) (sk[k4 * 4 + b_row] + kc0);
            const uint2 a0 = ap0[k4], a1 = ap1[k4];
            mma884_rr(S_reg[0], a0.x, a0.y, bv.x, bv.y);
            mma884_rr(S_reg[1], a1.x, a1.y, bv.x, bv.y);
        }
        if (c + 1 < Nc) __syncthreads();
    }
    // Store final FP32 state back to state[h][K][V]
    float * st_out = state + (int64_t) h * K * V + vblk * 16;
#pragma unroll
    for (int vt = 0; vt < 2; ++vt) {
        const int vr0 = vt * 8 + v_r0, vr1 = vr0 + 2;
        st_out[(int64_t) (k_c0 + 0) * V + vr0] = S_reg[vt][0];
        st_out[(int64_t) (k_c0 + 1) * V + vr0] = S_reg[vt][1];
        st_out[(int64_t) (k_c0 + 0) * V + vr1] = S_reg[vt][2];
        st_out[(int64_t) (k_c0 + 1) * V + vr1] = S_reg[vt][3];
        st_out[(int64_t) (k_c0 + 4) * V + vr0] = S_reg[vt][4];
        st_out[(int64_t) (k_c0 + 5) * V + vr0] = S_reg[vt][5];
        st_out[(int64_t) (k_c0 + 4) * V + vr1] = S_reg[vt][6];
        st_out[(int64_t) (k_c0 + 5) * V + vr1] = S_reg[vt][7];
    }
}

// block (t, h), V = 64 threads (2 warps = 2 quant blocks of 32): optional fused ActQ8 / half output
__global__ void __launch_bounds__(64) k_gated_norm_out(const float * __restrict__ o, const float * __restrict__ z,
                                                       int64_t ldz, const float * __restrict__ w,
                                                       float * __restrict__ y, ActQ8 aq, half * __restrict__ yh,
                                                       int H, int V, float eps) {
    __shared__ float ws[2];
    const int t = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    const int lane = i & 31, wp = i >> 5;
    const float zz = z[(int64_t) t * ldz + h * V + i];
    const float x = o[((int64_t) t * H + h) * V + i] * (zz / (1.f + __expf(-zz)));
    const float ss = wsum(x * x);
    if (lane == 0) ws[wp] = ss;
    __syncthreads();
    const float inv = rsqrtf((ws[0] + ws[1]) / (float) V + eps);
    const float v = x * inv * w[h * V + i];
    const int64_t col = (int64_t) h * V + i;
    if (y) y[(int64_t) t * H * V + col] = v;
    if (yh) yh[(int64_t) t * H * V + col] = __float2half_rn(sat_h(v));
    if (aq.q) {
        float amax = fabsf(v);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        const float dd = amax / 127.f;
        const float id = dd > 0.f ? 1.f / dd : 0.f;
        const int qi = __float2int_rn(v * id);
        aq.q[(int64_t) t * aq.cols_pad + col] = (int8_t) qi;
        if (aq.h) aq.h[(int64_t) t * aq.cols_pad + col] = __float2half_rn(sat_h(v));
        if (lane == 0) aq.d[(int64_t) t * (aq.cols_pad / 32) + (col >> 5)] = dd;
    }
}

__global__ void k_gated_norm_generic(const float * o, const float * z, int64_t ldz, const float * w, float * y,
                                     int H, int V, float eps) {
    const int t = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    const float zz = z[(int64_t) t * ldz + h * V + i];
    const float x = o[((int64_t) t * H + h) * V + i] * (zz / (1.f + __expf(-zz)));
    const float ss = bsum1(x * x);
    y[((int64_t) t * H + h) * V + i] = x * rsqrtf(ss / V + eps) * w[h * V + i];
}

// ------------------------------------------------------------------------------------------------ FFNs & MQA store
__global__ void k_relu2c(float * x, int64_t ld, int n, float c) {
    const int t = blockIdx.y;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float * p = x + (int64_t) t * ld + i;
        *p = relu2c(*p, c);
    }
}

// 1 warp per 32-element block: fused relu2c + quantize_act (decode)
__global__ void __launch_bounds__(256) k_relu2c_quant(const float * __restrict__ x, int64_t ld, int n, float c,
                                                      ActQ8 aq, int nblk_total) {
    const int gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (gw >= nblk_total) return;
    const int64_t nb = aq.cols_pad >> 5;
    const int t = gw / nb;
    const int64_t b = gw % nb;
    const int64_t col = b * 32 + lane;
    const float v = col < n ? relu2c(x[(int64_t) t * ld + col], c) : 0.f;
    float amax = v;   // relu2c >= 0
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float dd = amax / 127.f;
    const float id = dd > 0.f ? 1.f / dd : 0.f;
    aq.q[(int64_t) t * aq.cols_pad + col] = (int8_t) __float2int_rn(v * id);
    if (aq.h) aq.h[(int64_t) t * aq.cols_pad + col] = __float2half_rn(v);
    if (lane == 0) aq.d[(int64_t) t * nb + b] = dd;
}

// Prefill: fused relu2c -> half (vectorized float4 -> uint2)
__global__ void __launch_bounds__(256) k_relu2c_f16(const float * __restrict__ x, int64_t ld, int n, float c,
                                                    half * __restrict__ yh) {
    const int t = blockIdx.y;
    const int n4 = n >> 2;
    const float4 * xr = (const float4 *) (x + (int64_t) t * ld);
    uint2 * yr = (uint2 *) (yh + (int64_t) t * n);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {
        const float4 a = xr[i];
        const float4 r = make_float4(relu2c(a.x, c), relu2c(a.y, c), relu2c(a.z, c), relu2c(a.w, c));
        yr[i] = f4_to_h4(r);
    }
}

__global__ void k_kv_store(const float * k, const float * v, int64_t ld, half * K, half * V, const int * pos0_dev, int pos0,
                           int D) {
    const int t = blockIdx.x;
    const int p = (pos0_dev ? *pos0_dev : pos0) + t;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        K[(int64_t) p * D + d] = __float2half_rn(sat_h(k[(int64_t) t * ld + d]));
        V[(int64_t) p * D + d] = __float2half_rn(sat_h(v[(int64_t) t * ld + d]));
    }
}

// Fused K/V fp16 cache store + optional indexer key LayerNorm & fp16 store (D = 256, ID = 128).
// kv_ik rows (stride ld) hold [k (256) | v (256) | ik (128)].
__global__ void __launch_bounds__(256) k_mqa_kv_ik_store(const float * __restrict__ kv_ik, int64_t ld,
                                                         half * __restrict__ K, half * __restrict__ V,
                                                         half * __restrict__ IK, const float * __restrict__ ik_w,
                                                         const float * __restrict__ ik_b, float idx_eps,
                                                         const int * pos0_dev, int pos0, int D, int ID, bool q8) {
    __shared__ float sh[2][4];
    const int t = blockIdx.x, d = threadIdx.x;
    const int p = (pos0_dev ? *pos0_dev : pos0) + t;
    const float * row = kv_ik + (int64_t) t * ld;
    if (d < D && K && V) {
        cache_put<256>(K, p, d, sat_h(row[d]), q8);
        cache_put<256>(V, p, d, sat_h(row[D + d]), q8);
    }
    if (!IK) return;
    const int lane = d & 31, wp = d >> 5;
    float v = 0.f;
    if (d < ID) {
        v = row[2 * D + d];
        const float s = wsum(v);
        const float ss = wsum(v * v);
        if (lane == 0) { sh[0][wp] = s; sh[1][wp] = ss; }
    }
    __syncthreads();
    if (d < ID) {
        const float s = sh[0][0] + sh[0][1] + sh[0][2] + sh[0][3];
        const float ss = sh[1][0] + sh[1][1] + sh[1][2] + sh[1][3];
        const float mean = s / (float) ID;
        const float var = fmaxf(ss / (float) ID - mean * mean, 0.f);
        const float inv = rsqrtf(var + idx_eps);
        cache_put<128>(IK, p, d, sat_h((v - mean) * inv * ik_w[d] + ik_b[d]), q8);
    }
}

// ------------------------------------------------------------------------------------------------ MoE routing & plan
// plan layout (ints): n_u, expert[n_exp], start[n_exp + 1], fill[n_exp], tok[P], pair_slot[P], wt[P] (float bits)
struct Plan {
    int * n_u, * expert, * start, * fill, * tok, * pair_slot;
    float * wt;
};
__host__ __device__ inline Plan plan_of(int32_t * p, int P, int n_exp) {
    Plan r;
    r.n_u = p;
    r.expert = p + 1;
    r.start = r.expert + n_exp;
    r.fill = r.start + n_exp + 1;
    r.tok = r.fill + n_exp;
    r.pair_slot = r.tok + P;
    r.wt = (float *) (r.pair_slot + P);
    return r;
}

// Compile-time literal MXFP4 int8 LUT (2 * e2m1 = {0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12}): zero global/const reads.
__device__ __forceinline__ int2 lut16_fp4(uint32_t q4) {
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    const uint32_t lo0 = __byte_perm(0x03020100u, 0x0C080604u, q4);
    const uint32_t hi0 = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, q4);
    const uint32_t tmp0 = __byte_perm(lo0, hi0, sel);
    const uint32_t qh = q4 >> 16;
    const uint32_t lo1 = __byte_perm(0x03020100u, 0x0C080604u, qh);
    const uint32_t hi1 = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, qh);
    const uint32_t tmp1 = __byte_perm(lo1, hi1, sel >> 16);
    return make_int2((int) __byte_perm(tmp0, tmp1, 0x6420u), (int) __byte_perm(tmp0, tmp1, 0x7531u));
}

template <int PER>
__device__ __forceinline__ void route_warp(const float * logits, const float * bias, int t, int n_exp, int k,
                                           float w_scale, int32_t * ids_out, float * w_out) {
    const int lane = threadIdx.x & 31;
    float p[PER], sel[PER];
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        const int e = lane + 32 * i;
        if (e < n_exp) {
            p[i] = sigm(logits[(int64_t) t * n_exp + e]);
            sel[i] = p[i] + bias[e];
        } else {
            p[i] = 0.f;
            sel[i] = -FLT_MAX;
        }
    }
    float sum = 0.f, mine = 0.f;
    int my_e = -1;
    for (int jj = 0; jj < k; ++jj) {
        float bv = -FLT_MAX;
        int be = 0x7fffffff;
#pragma unroll
        for (int i = 0; i < PER; ++i) {
            const int e = lane + 32 * i;
            if (sel[i] > bv || (sel[i] == bv && e < be)) { bv = sel[i]; be = e; }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oe = __shfl_xor_sync(0xffffffffu, be, o);
            if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
        }
        float pv = 0.f;
#pragma unroll
        for (int i = 0; i < PER; ++i) {
            if (lane + 32 * i == be) { pv = p[i]; sel[i] = -FLT_MAX; }
        }
        pv = __shfl_sync(0xffffffffu, pv, be & 31);
        if ((unsigned) be >= (unsigned) n_exp) { be = jj; pv = 0.f; }
        if (lane == jj) { mine = pv; my_e = be; }
        sum += pv;
    }
    if (lane < k) {
        ids_out[(int64_t) t * k + lane] = my_e;
        w_out[(int64_t) t * k + lane] = sum > 0.f ? (mine / sum * w_scale) : 0.f;
    }
}

// T=1 fused route + quantize_act(lat): 256 threads (8 warps), ONE __syncthreads()!
// All 8 warps quantize lat[768] (3 blocks/warp) AND each warp finds top-k of its 64 experts (2 regs/lane, 0 stack!)
// in parallel -> 1 barrier -> warp 0 merges the 8*k = 80 candidates (3 regs/lane, 0 stack!) -> ~3.5 us!
__global__ void __launch_bounds__(256) k_route_quant_t1_fast(const float * __restrict__ logits, const float * __restrict__ bias,
                                                             int n_exp, int k, float w_scale, int32_t * __restrict__ ids,
                                                             float * __restrict__ w, const float * __restrict__ x, int L,
                                                             int8_t * __restrict__ aq, float * __restrict__ ad) {
    __shared__ float cs[8 * 16], cp[8 * 16];
    __shared__ int ce[8 * 16];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    // 1. Quantize lat[768] (24 blocks of 32 across 8 warps = 3 blocks/warp)
    const int nblk = L >> 5;
    for (int b = warp; b < nblk; b += 8) {
        const float v = __ldg(x + b * 32 + lane);
        float amax = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float dd = amax / 127.f;
        const float id = dd > 0.f ? 1.f / dd : 0.f;
        aq[b * 32 + lane] = (int8_t) __float2int_rn(v * id);
        if (lane == 0) ad[b] = dd;
    }
    // 2. Each of 8 warps finds its own top-k out of 64 experts (2 experts/lane in scalar registers, 0 stack!)
    const int e0 = warp * 64 + lane, e1 = e0 + 32;
    float p0 = 0.f, p1 = 0.f, s0 = -FLT_MAX, s1 = -FLT_MAX;
    if (e0 < n_exp) { p0 = sigm(__ldg(logits + e0)); s0 = p0 + __ldg(bias + e0); }
    if (e1 < n_exp) { p1 = sigm(__ldg(logits + e1)); s1 = p1 + __ldg(bias + e1); }
    for (int jj = 0; jj < k; ++jj) {
        float bv = s0, bp = p0; int be = e0;
        if (s1 > bv || (s1 == bv && e1 < be)) { bv = s1; bp = p1; be = e1; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oe = __shfl_xor_sync(0xffffffffu, be, o);
            const float op = __shfl_xor_sync(0xffffffffu, bp, o);
            if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; bp = op; }
        }
        if (be == e0) s0 = -FLT_MAX;
        else if (be == e1) s1 = -FLT_MAX;
        if (lane == 0) {
            if ((unsigned) be >= (unsigned) n_exp) { be = warp * 64 + jj; bp = 0.f; bv = -FLT_MAX; }
            cs[warp * k + jj] = bv;
            cp[warp * k + jj] = bp;
            ce[warp * k + jj] = be;
        }
    }
    __syncthreads();
    // 3. Warp 0 finds global top-k among the 8*k <= 96 candidates (3 regs/lane, 0 stack!)
    if (warp == 0) {
        const int nc = 8 * k;
        float ms0 = lane < nc ? cs[lane] : -FLT_MAX, mp0 = lane < nc ? cp[lane] : 0.f;
        int me0 = lane < nc ? ce[lane] : 0x7fffffff;
        float ms1 = lane + 32 < nc ? cs[lane + 32] : -FLT_MAX, mp1 = lane + 32 < nc ? cp[lane + 32] : 0.f;
        int me1 = lane + 32 < nc ? ce[lane + 32] : 0x7fffffff;
        float ms2 = lane + 64 < nc ? cs[lane + 64] : -FLT_MAX, mp2 = lane + 64 < nc ? cp[lane + 64] : 0.f;
        int me2 = lane + 64 < nc ? ce[lane + 64] : 0x7fffffff;
        float sum = 0.f, mine = 0.f;
        int my_e = -1;
        for (int jj = 0; jj < k; ++jj) {
            float bv = ms0, bp = mp0; int be = me0;
            if (ms1 > bv || (ms1 == bv && me1 < be)) { bv = ms1; bp = mp1; be = me1; }
            if (ms2 > bv || (ms2 == bv && me2 < be)) { bv = ms2; bp = mp2; be = me2; }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oe = __shfl_xor_sync(0xffffffffu, be, o);
                const float op = __shfl_xor_sync(0xffffffffu, bp, o);
                if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; bp = op; }
            }
            if (be == me0) ms0 = -FLT_MAX;
            else if (be == me1) ms1 = -FLT_MAX;
            else if (be == me2) ms2 = -FLT_MAX;
            if ((unsigned) be >= (unsigned) n_exp) { be = jj; bp = 0.f; }
            if (lane == jj) { mine = bp; my_e = be; }
            sum += bp;
        }
        if (lane < k) {
            ids[lane] = my_e;
            w[lane] = sum > 0.f ? (mine / sum * w_scale) : 0.f;
        }
    }
}

template <int PER>
__global__ void k_route(const float * logits, const float * bias, int T, int n_exp, int k, float w_scale, int32_t * ids,
                        float * w) {
    const int t = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (t >= T) return;
    route_warp<PER>(logits, bias, t, n_exp, k, w_scale, ids, w);
}

// Fused route + plan in 1 block of 256 threads for decode windows (T = 2..16, n_exp <= 512, P <= 256).
// Parallel warp-scan + fused activation quantization for T = 2..16 decode/verify MoE routing.
// Eliminates both the serial 512-expert CPU-like loop in k_route_plan and the separate quantize_act launch.
template <int PER>
__global__ void __launch_bounds__(256) k_route_plan_quant(const float * __restrict__ logits,
                                                          const float * __restrict__ bias, int T, int n_exp, int k,
                                                          float w_scale, int32_t * __restrict__ ids,
                                                          float * __restrict__ w, int32_t * __restrict__ pbuf,
                                                          const float * __restrict__ x, int L,
                                                          int8_t * __restrict__ xq, float * __restrict__ xd) {
    __shared__ int cnt[512];
    __shared__ int wu[8], wc[8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = 8;
    // 1. Route all T tokens (1 warp per token; for T <= 8 all tokens route in parallel!)
    for (int t = warp; t < T; t += nw) route_warp<PER>(logits, bias, t, n_exp, k, w_scale, ids, w);
    // 2. Zero expert counts and quantize x[0..T-1][0..L-1] (8 warps across T*(L/32) sub-blocks)
    if (tid < 256) {
        cnt[tid] = 0;
        cnt[tid + 256] = 0;
    }
    const int nsb = L >> 5;
    const int tot_sb = T * nsb;
    for (int b = warp; b < tot_sb; b += nw) {
        const float v = x[(size_t) b * 32 + lane];
        float amax = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float dd = amax / 127.f;
        const float id = dd > 0.f ? 1.f / dd : 0.f;
        xq[(size_t) b * 32 + lane] = (int8_t) __float2int_rn(v * id);
        if (lane == 0) xd[b] = dd;
    }
    __syncthreads();
    // 3. Histogram active experts
    const int P = T * k;
    for (int p = tid; p < P; p += 256) {
        const int e = (unsigned) ids[p] < (unsigned) n_exp ? ids[p] : 0;
        atomicAdd(&cnt[e], 1);
    }
    __syncthreads();
    // 4. Parallel 512-expert prefix scan (2 experts/thread, warp shuffle + 8-warp register sum)
    Plan pl = plan_of(pbuf, P, n_exp);
    const int e0 = 2 * tid, e1 = 2 * tid + 1;
    const int c0 = e0 < n_exp ? cnt[e0] : 0;
    const int c1 = e1 < n_exp ? cnt[e1] : 0;
    const int u0 = c0 > 0 ? 1 : 0;
    const int u1 = c1 > 0 ? 1 : 0;
    int su = u0 + u1, sc = c0 + c1;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int pu = __shfl_up_sync(0xffffffffu, su, o);
        const int pc = __shfl_up_sync(0xffffffffu, sc, o);
        if (lane >= o) { su += pu; sc += pc; }
    }
    if (lane == 31) { wu[warp] = su; wc[warp] = sc; }
    __syncthreads();
    int base_u = 0, base_c = 0;
#pragma unroll
    for (int w0 = 0; w0 < 8; ++w0) {
        if (w0 < warp) { base_u += wu[w0]; base_c += wc[w0]; }
    }
    const int ex_u0 = base_u + su - (u0 + u1);
    const int ex_c0 = base_c + sc - (c0 + c1);
    if (e0 < n_exp) {
        cnt[e0] = ex_c0;
        if (c0) { pl.expert[ex_u0] = e0; pl.start[ex_u0] = ex_c0; }
    }
    if (e1 < n_exp) {
        const int ex_u1 = ex_u0 + u0;
        const int ex_c1 = ex_c0 + c0;
        cnt[e1] = ex_c1;
        if (c1) { pl.expert[ex_u1] = e1; pl.start[ex_u1] = ex_c1; }
    }
    if (tid == 255) {
        const int tot_u = base_u + su;
        pl.start[tot_u] = P;
        *pl.n_u = tot_u;
    }
    __syncthreads();
    // 5. Scatter token-expert pairs into grouped slots
    for (int p = tid; p < P; p += 256) {
        const int e = (unsigned) ids[p] < (unsigned) n_exp ? ids[p] : 0;
        const int slot = atomicAdd(&cnt[e], 1);
        pl.tok[slot] = p / k;
        pl.wt[slot] = w[p];
        pl.pair_slot[p] = slot;
    }
}

template <int PER>
__global__ void __launch_bounds__(256) k_route_plan(const float * logits, const float * bias, int T, int n_exp, int k,
                                                    float w_scale, int32_t * ids, float * w, int32_t * pbuf) {
    __shared__ int cnt[512];
    const int warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    for (int t = warp; t < T; t += nw) route_warp<PER>(logits, bias, t, n_exp, k, w_scale, ids, w);
    for (int e = threadIdx.x; e < n_exp; e += blockDim.x) cnt[e] = 0;
    __syncthreads();
    const int P = T * k;
    for (int p = threadIdx.x; p < P; p += blockDim.x) {
        const int e = (unsigned) ids[p] < (unsigned) n_exp ? ids[p] : 0;
        atomicAdd(&cnt[e], 1);
    }
    __syncthreads();
    Plan pl = plan_of(pbuf, P, n_exp);
    if (threadIdx.x == 0) {
        int nu = 0, off = 0;
        for (int e = 0; e < n_exp; ++e) {
            const int c = cnt[e];
            cnt[e] = off;
            if (c) {
                pl.expert[nu] = e;
                pl.start[nu] = off;
                ++nu;
                off += c;
            }
        }
        pl.start[nu] = P;
        *pl.n_u = nu;
    }
    __syncthreads();
    for (int p = threadIdx.x; p < P; p += blockDim.x) {
        const int e = (unsigned) ids[p] < (unsigned) n_exp ? ids[p] : 0;
        const int slot = atomicAdd(&cnt[e], 1);
        pl.tok[slot] = p / k;
        pl.wt[slot] = w[p];
        pl.pair_slot[p] = slot;
    }
}

__global__ void k_plan(const int32_t * ids, const float * w, int P, int k, int n_exp, int32_t * pbuf) {
    Plan pl = plan_of(pbuf, P, n_exp);
    for (int e = threadIdx.x; e < n_exp; e += blockDim.x) pl.fill[e] = 0;
    __syncthreads();
    for (int p = threadIdx.x; p < P; p += blockDim.x) {
        const int e = (unsigned) ids[p] < (unsigned) n_exp ? ids[p] : 0;
        atomicAdd(&pl.fill[e], 1);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int nu = 0, off = 0;
        for (int e = 0; e < n_exp; ++e) {
            const int c = pl.fill[e];
            pl.fill[e] = off;
            if (c) {
                pl.expert[nu] = e;
                pl.start[nu] = off;
                ++nu;
                off += c;
            }
        }
        pl.start[nu] = P;
        *pl.n_u = nu;
    }
    __syncthreads();
    for (int p = threadIdx.x; p < P; p += blockDim.x) {
        const int e = (unsigned) ids[p] < (unsigned) n_exp ? ids[p] : 0;
        const int slot = atomicAdd(&pl.fill[e], 1);
        pl.tok[slot] = p / k;
        pl.wt[slot] = w[p];
        pl.pair_slot[p] = slot;
    }
}

// Zero-SMEM, zero-barrier T=1 up GEMV (64 threads = 2 warps = 64 rows/block -> 640 blocks = 8.9 waves on V100!).
// xq[768] + xd[24] stays 100% in L1 cache via __ldg; fused relu2c + int8 quantization straight to (out_q, out_d).
__global__ void __launch_bounds__(64) k_egemv_up_r_t1(const int32_t * __restrict__ ids,
                                                      const int8_t * __restrict__ xq, const float * __restrict__ xd,
                                                      const uint8_t * __restrict__ W, size_t row_bytes, ROff ro,
                                                      int rows_e, float clamp, int8_t * __restrict__ out_q,
                                                      float * __restrict__ out_d) {
    __shared__ float sout[2][32];
    const int u = blockIdx.y;
    const int e = ids[u];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int sub = lane & 7, row_in_w = lane >> 3;
    const int r0_warp = (blockIdx.x * 2 + warp) * 32;
    if (r0_warp >= rows_e) return;
    const int out_nb = rows_e >> 5;
    // Preload all 3 sub-blocks of activations into registers (only 27 regs! zero SMEM/L1 reads inside row loop!)
    int4 xa0[3], xa1[3];
    float xds[3];
#pragma unroll
    for (int t = 0; t < 3; ++t) {
        const int sb = sub + 8 * t;
        const int4 * xp = (const int4 *) (xq + sb * 32);
        xa0[t] = __ldg(xp);
        xa1[t] = __ldg(xp + 1);
        xds[t] = __ldg(xd + sb);
    }
    uint4 q3[3];
    uint8_t s3[3];
    {
        const uint8_t * row0 = W + ((size_t) e * rows_e + r0_warp + row_in_w) * row_bytes;
#pragma unroll
        for (int t = 0; t < 3; ++t) {
            const int sb = sub + 8 * t;
            q3[t] = __ldg((const uint4 *) (row0 + ro.a + 16 * sb));
            s3[t] = __ldg(row0 + ro.b + sb);
        }
    }
    for (int rr = 0; rr < 8; ++rr) {
        uint4 nq[3];
        uint8_t ns[3];
        if (rr + 1 < 8) {
            const uint8_t * nrow = W + ((size_t) e * rows_e + r0_warp + (rr + 1) * 4 + row_in_w) * row_bytes;
#pragma unroll
            for (int t = 0; t < 3; ++t) {
                const int sb = sub + 8 * t;
                nq[t] = __ldg((const uint4 *) (nrow + ro.a + 16 * sb));
                ns[t] = __ldg(nrow + ro.b + sb);
            }
        }
        float acc = 0.f;
#pragma unroll
        for (int t = 0; t < 3; ++t) {
            const float d0 = e8m0h(s3[t]);
            const uint32_t xw[4] = {q3[t].x, q3[t].y, q3[t].z, q3[t].w};
            int uw[8];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int2 v = lut16_fp4(xw[k]);
                uw[k] = v.x;
                uw[4 + k] = v.y;
            }
            const int4 a = xa0[t], b = xa1[t];
            int s = __dp4a(uw[0], a.x, 0);
            s = __dp4a(uw[1], a.y, s);
            s = __dp4a(uw[2], a.z, s);
            s = __dp4a(uw[3], a.w, s);
            s = __dp4a(uw[4], b.x, s);
            s = __dp4a(uw[5], b.y, s);
            s = __dp4a(uw[6], b.z, s);
            s = __dp4a(uw[7], b.w, s);
            acc += d0 * (float) s * xds[t];
        }
        if (rr + 1 < 8) {
#pragma unroll
            for (int t = 0; t < 3; ++t) { q3[t] = nq[t]; s3[t] = ns[t]; }
        }
        acc += __shfl_xor_sync(0xffffffffu, acc, 4);
        acc += __shfl_xor_sync(0xffffffffu, acc, 2);
        acc += __shfl_xor_sync(0xffffffffu, acc, 1);
        if (sub == 0) sout[warp][rr * 4 + row_in_w] = acc;
    }
    __syncwarp();
    const float v = relu2c(sout[warp][lane], clamp);
    float amax = v;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float dd = amax / 127.f;
    const float id = dd > 0.f ? 1.f / dd : 0.f;
    out_q[(size_t) u * rows_e + r0_warp + lane] = (int8_t) __float2int_rn(v * id);
    if (lane == 0) out_d[(size_t) u * out_nb + (r0_warp >> 5)] = dd;
}

// Zero-SMEM, zero-barrier T=1 down GEMV (F = 4096 -> L = 768): 128 threads = 4 warps, 2 rows/warp = 8 rows/block
// (grid (96, 10) = 960 blocks -> 13.3 waves!). Preloads each lane's 4 activation sub-blocks into registers once!
__global__ void __launch_bounds__(128) k_egemv_down_r_t1(const int32_t * __restrict__ ids,
                                                         const int8_t * __restrict__ xq, const float * __restrict__ xd,
                                                         const uint8_t * __restrict__ W, size_t row_bytes, ROff ro,
                                                         int rows_e, float * __restrict__ y) {
    const int u = blockIdx.y;
    const int e = ids[u];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int r0 = (blockIdx.x * 4 + warp) * 2;
    if (r0 >= rows_e) return;
    const int8_t * xr = xq + (size_t) u * 4096;
    const float * xdr = xd + (size_t) u * 128;
    // Preload all 4 activation sub-blocks for this lane into registers (zero SMEM, zero __syncthreads()!)
    int4 xa0[4], xa1[4];
    float xds[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int sb = lane + 32 * t;
        const int4 * xp = (const int4 *) (xr + sb * 32);
        xa0[t] = __ldg(xp);
        xa1[t] = __ldg(xp + 1);
        xds[t] = __ldg(xdr + sb);
    }
    for (int rr = 0; rr < 2; ++rr) {
        const int r = r0 + rr;
        const uint8_t * row = W + ((size_t) e * rows_e + r) * row_bytes;
        uint4 q4[4];
        uint8_t s4[4];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int sb = lane + 32 * t;
            q4[t] = __ldg((const uint4 *) (row + ro.a + 16 * sb));
            s4[t] = __ldg(row + ro.b + sb);
        }
        if (rr == 0) {
            const uint8_t * nrow = W + ((size_t) e * rows_e + r + 1) * row_bytes;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int sb = lane + 32 * t;
                const uint8_t * pa = nrow + ro.a + 16 * sb;
                const uint8_t * pb = nrow + ro.b + sb;
                asm volatile("prefetch.global.L1 [%0];" ::"l"(pa));
                asm volatile("prefetch.global.L1 [%0];" ::"l"(pb));
            }
        }
        float acc = 0.f;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const float d0 = e8m0h(s4[t]);
            const uint32_t xw[4] = {q4[t].x, q4[t].y, q4[t].z, q4[t].w};
            int uw[8];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int2 v = lut16_fp4(xw[k]);
                uw[k] = v.x;
                uw[4 + k] = v.y;
            }
            const int4 a = xa0[t], b = xa1[t];
            int s = __dp4a(uw[0], a.x, 0);
            s = __dp4a(uw[1], a.y, s);
            s = __dp4a(uw[2], a.z, s);
            s = __dp4a(uw[3], a.w, s);
            s = __dp4a(uw[4], b.x, s);
            s = __dp4a(uw[5], b.y, s);
            s = __dp4a(uw[6], b.z, s);
            s = __dp4a(uw[7], b.w, s);
            acc += d0 * (float) s * xds[t];
        }
        const float v = wsum(acc);
        if (lane == 0) y[(size_t) u * rows_e + r] = v;
    }
}

// ------------------------------------------------------------------------------------------------ MoE decode (R-layout MXFP4)
// Fused up GEMV (L = 768 -> F = 4096) + relu2c + int8 activation quantization into (out_q, out_d).
// 4 warps = 128 threads/block (128 output rows/block -> 320 blocks for T=1, zero tail-wave penalty on 72 SMs),
// LPR = 8 (4 rows/warp, 3 exact sub-blocks per lane preloaded simultaneously for 3x MLP), RW = 8 = 32 rows/warp.
template <int NT, bool DIRECT>
__global__ void __launch_bounds__(128) k_egemv_up_r_fused(const int32_t * __restrict__ ids, const int32_t * __restrict__ pbuf,
                                                          int P, int n_exp, const int8_t * __restrict__ xq,
                                                          const float * __restrict__ xd, int64_t cols_pad, int cols,
                                                          const uint8_t * __restrict__ W, size_t row_bytes, ROff ro,
                                                          int rows_e, float clamp, int8_t * __restrict__ out_q,
                                                          float * __restrict__ out_d) {
    extern __shared__ int32_t sm[];   // sq [NT][cols/4], sd [NT][cols/32], sout [4][NT][32]
    const int nsb = cols >> 5;
    int32_t * sq = sm;
    float * sd = (float *) (sq + NT * (cols >> 2));
    float * sout = sd + NT * nsb;
    const int u = blockIdx.y;
    int e, s0, n;
    Plan pl{};
    if constexpr (DIRECT) {
        e = ids[u];
        s0 = u;
        n = 1;
    } else {
        pl = plan_of((int32_t *) pbuf, P, n_exp);
        if (u >= *pl.n_u) return;
        e = pl.expert[u];
        s0 = pl.start[u];
        n = pl.start[u + 1] - s0;
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int sub = lane & 7, row_in_w = lane >> 3;   // LPR = 8, RPW = 4
    const int r0_warp = (blockIdx.x * 4 + warp) * 32;
    if (r0_warp >= rows_e) return;
    const int out_nb = rows_e >> 5;
    for (int g = 0; g < n; g += NT) {
        const int m = min(NT, n - g);
        if (m == 1 && cols == 768) {
            // Fast path for 85-90% of experts at T=4: preload lane's 3 activation sub-blocks into registers
            // (zero SMEM activation copy, zero __syncthreads()!)
            const int src = DIRECT ? 0 : pl.tok[s0 + g];
            const int8_t * xr = xq + (size_t) src * cols_pad;
            const float * xdr = xd + (size_t) src * (cols_pad >> 5);
            int4 xa0[3], xa1[3];
            float xds[3];
#pragma unroll
            for (int t = 0; t < 3; ++t) {
                const int sb = sub + 8 * t;
                const int4 * xp = (const int4 *) (xr + sb * 32);
                xa0[t] = __ldg(xp);
                xa1[t] = __ldg(xp + 1);
                xds[t] = __ldg(xdr + sb);
            }
            uint4 q3[3];
            uint8_t s3[3];
            {
                const uint8_t * row0 = W + ((size_t) e * rows_e + r0_warp + row_in_w) * row_bytes;
#pragma unroll
                for (int t = 0; t < 3; ++t) {
                    const int sb = sub + 8 * t;
                    q3[t] = __ldg((const uint4 *) (row0 + ro.a + 16 * sb));
                    s3[t] = __ldg(row0 + ro.b + sb);
                }
            }
            for (int rr = 0; rr < 8; ++rr) {
                uint4 nq[3];
                uint8_t ns[3];
                if (rr + 1 < 8) {
                    const uint8_t * nrow = W + ((size_t) e * rows_e + r0_warp + (rr + 1) * 4 + row_in_w) * row_bytes;
#pragma unroll
                    for (int t = 0; t < 3; ++t) {
                        const int sb = sub + 8 * t;
                        nq[t] = __ldg((const uint4 *) (nrow + ro.a + 16 * sb));
                        ns[t] = __ldg(nrow + ro.b + sb);
                    }
                }
                float acc = 0.f;
#pragma unroll
                for (int t = 0; t < 3; ++t) {
                    const float d0 = e8m0h(s3[t]);
                    const uint32_t xw[4] = {q3[t].x, q3[t].y, q3[t].z, q3[t].w};
                    int uw[8];
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const int2 v = lut16_fp4(xw[k]);
                        uw[k] = v.x;
                        uw[4 + k] = v.y;
                    }
                    const int4 a = xa0[t], b = xa1[t];
                    int s = __dp4a(uw[0], a.x, 0);
                    s = __dp4a(uw[1], a.y, s);
                    s = __dp4a(uw[2], a.z, s);
                    s = __dp4a(uw[3], a.w, s);
                    s = __dp4a(uw[4], b.x, s);
                    s = __dp4a(uw[5], b.y, s);
                    s = __dp4a(uw[6], b.z, s);
                    s = __dp4a(uw[7], b.w, s);
                    acc += d0 * (float) s * xds[t];
                }
                if (rr + 1 < 8) {
#pragma unroll
                    for (int t = 0; t < 3; ++t) { q3[t] = nq[t]; s3[t] = ns[t]; }
                }
                acc += __shfl_xor_sync(0xffffffffu, acc, 4);
                acc += __shfl_xor_sync(0xffffffffu, acc, 2);
                acc += __shfl_xor_sync(0xffffffffu, acc, 1);
                if (sub == 0) sout[(warp * NT) * 32 + rr * 4 + row_in_w] = acc;
            }
            __syncwarp();
            const float v = relu2c(sout[(warp * NT) * 32 + lane], clamp);
            float amax = v;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const float dd = amax / 127.f;
            const float id = dd > 0.f ? 1.f / dd : 0.f;
            const int slot = s0 + g;
            out_q[(size_t) slot * rows_e + r0_warp + lane] = (int8_t) __float2int_rn(v * id);
            if (lane == 0) out_d[(size_t) slot * out_nb + (r0_warp >> 5)] = dd;
            continue;
        }
        if (g > 0) __syncthreads();
        for (int i = 0; i < m; ++i) {
            const int src = DIRECT ? 0 : pl.tok[s0 + g + i];
            const int32_t * qr = (const int32_t *) (xq + (size_t) src * cols_pad);
            for (int c = threadIdx.x; c < (cols >> 2); c += 128) sq[i * (cols >> 2) + c] = qr[c];
            for (int c = threadIdx.x; c < nsb; c += 128) sd[i * nsb + c] = xd[(size_t) src * (cols_pad >> 5) + c];
        }
        __syncthreads();
        uint4 q3[3];
        uint8_t s3[3];
        {
            const uint8_t * row0 = W + ((size_t) e * rows_e + r0_warp + row_in_w) * row_bytes;
#pragma unroll
            for (int t = 0; t < 3; ++t) {
                const int sb = sub + 8 * t;
                q3[t] = __ldg((const uint4 *) (row0 + ro.a + 16 * sb));
                s3[t] = __ldg(row0 + ro.b + sb);
            }
        }
        for (int rr = 0; rr < 8; ++rr) {
            uint4 nq[3];
            uint8_t ns[3];
            if (rr + 1 < 8) {
                const uint8_t * nrow = W + ((size_t) e * rows_e + r0_warp + (rr + 1) * 4 + row_in_w) * row_bytes;
#pragma unroll
                for (int t = 0; t < 3; ++t) {
                    const int sb = sub + 8 * t;
                    nq[t] = __ldg((const uint4 *) (nrow + ro.a + 16 * sb));
                    ns[t] = __ldg(nrow + ro.b + sb);
                }
            }
            float acc[NT];
#pragma unroll
            for (int i = 0; i < NT; ++i) acc[i] = 0.f;
#pragma unroll
            for (int t = 0; t < 3; ++t) {
                const int sb = sub + 8 * t;
                const float d0 = e8m0h(s3[t]);
                const uint32_t xw[4] = {q3[t].x, q3[t].y, q3[t].z, q3[t].w};
                int uw[8];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int2 v = lut16_fp4(xw[k]);
                    uw[k] = v.x;
                    uw[4 + k] = v.y;
                }
#pragma unroll
                for (int i = 0; i < NT; ++i) {
                    if (i >= m) break;
                    const int4 * xa = (const int4 *) (sq + i * (cols >> 2) + sb * 8);
                    const int4 a = xa[0], b = xa[1];
                    int s = __dp4a(uw[0], a.x, 0);
                    s = __dp4a(uw[1], a.y, s);
                    s = __dp4a(uw[2], a.z, s);
                    s = __dp4a(uw[3], a.w, s);
                    s = __dp4a(uw[4], b.x, s);
                    s = __dp4a(uw[5], b.y, s);
                    s = __dp4a(uw[6], b.z, s);
                    s = __dp4a(uw[7], b.w, s);
                    acc[i] += d0 * (float) s * sd[i * nsb + sb];
                }
            }
            if (rr + 1 < 8) {
#pragma unroll
                for (int t = 0; t < 3; ++t) { q3[t] = nq[t]; s3[t] = ns[t]; }
            }
#pragma unroll
            for (int i = 0; i < NT; ++i) {
                if (i >= m) break;
                float v = acc[i];
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                if (sub == 0) sout[(warp * NT + i) * 32 + rr * 4 + row_in_w] = v;
            }
        }
        __syncwarp();
        // Quantize the warp's 32 consecutive rows straight into (out_q, out_d)
        for (int i = 0; i < m; ++i) {
            const float v = relu2c(sout[(warp * NT + i) * 32 + lane], clamp);
            float amax = v;   // relu2c >= 0
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const float dd = amax / 127.f;
            const float id = dd > 0.f ? 1.f / dd : 0.f;
            const int slot = s0 + g + i;
            out_q[(size_t) slot * rows_e + r0_warp + lane] = (int8_t) __float2int_rn(v * id);
            if (lane == 0) out_d[(size_t) slot * out_nb + (r0_warp >> 5)] = dd;
        }
    }
}

// Zero-SMEM Down GEMV (F = 4096 -> L = 768) on R-layout MXFP4: 4 warps = 128 threads/block (16 rows/block),
// LPR = 32, 0 B SMEM, 0 __syncthreads(), full 128 KB L1 cache! For m == 1 (85-90% of experts at T=4), preloads
// lane's 4 activation sub-blocks into registers; for m >= 2, streams via __ldg directly from the 128 KB L1 cache.
template <int NT, bool DIRECT>
__global__ void __launch_bounds__(128) k_egemv_down_r(const int32_t * __restrict__ ids, const int32_t * __restrict__ pbuf,
                                                      int P, int n_exp, const int8_t * __restrict__ xq,
                                                      const float * __restrict__ xd, int64_t cols_pad, int cols,
                                                      const uint8_t * __restrict__ W, size_t row_bytes, ROff ro,
                                                      int rows_e, float * __restrict__ y) {
    const int nsb = cols >> 5;
    const int xds_stride = (int) (cols_pad >> 5);
    const int u = blockIdx.y;
    int e, s0, n;
    Plan pl{};
    if constexpr (DIRECT) {
        e = ids[u];
        s0 = u;
        n = 1;
    } else {
        pl = plan_of((int32_t *) pbuf, P, n_exp);
        if (u >= *pl.n_u) return;
        e = pl.expert[u];
        s0 = pl.start[u];
        n = pl.start[u + 1] - s0;
    }
    const int lane = threadIdx.x & 31;
    const int r0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 4;
    if (r0 >= rows_e) return;
    for (int g = 0; g < n; g += NT) {
        const int m = min(NT, n - g);
        if (nsb == 128 && r0 + 3 < rows_e) {
            if (m == 1) {
                const int src = s0 + g;
                const int8_t * xr = xq + (size_t) src * cols_pad;
                const float * xdr = xd + (size_t) src * xds_stride;
                int4 xa0[4], xa1[4];
                float xds[4];
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const int sb = lane + 32 * t;
                    const int4 * xp = (const int4 *) (xr + sb * 32);
                    xa0[t] = __ldg(xp);
                    xa1[t] = __ldg(xp + 1);
                    xds[t] = __ldg(xdr + sb);
                }
                uint4 q4[4];
                uint8_t s4[4];
                {
                    const uint8_t * row0 = W + ((size_t) e * rows_e + r0) * row_bytes;
#pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        const int sb = lane + 32 * t;
                        q4[t] = __ldg((const uint4 *) (row0 + ro.a + 16 * sb));
                        s4[t] = __ldg(row0 + ro.b + sb);
                    }
                }
                for (int rr = 0; rr < 4; ++rr) {
                    uint4 nq[4];
                    uint8_t ns[4];
                    if (rr + 1 < 4) {
                        const uint8_t * nrow = W + ((size_t) e * rows_e + r0 + rr + 1) * row_bytes;
#pragma unroll
                        for (int t = 0; t < 4; ++t) {
                            const int sb = lane + 32 * t;
                            nq[t] = __ldg((const uint4 *) (nrow + ro.a + 16 * sb));
                            ns[t] = __ldg(nrow + ro.b + sb);
                        }
                    }
                    float acc = 0.f;
#pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        const float d0 = e8m0h(s4[t]);
                        const uint32_t xw[4] = {q4[t].x, q4[t].y, q4[t].z, q4[t].w};
                        int uw[8];
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const int2 v = lut16_fp4(xw[k]);
                            uw[k] = v.x;
                            uw[4 + k] = v.y;
                        }
                        const int4 a = xa0[t], b = xa1[t];
                        int s = __dp4a(uw[0], a.x, 0);
                        s = __dp4a(uw[1], a.y, s);
                        s = __dp4a(uw[2], a.z, s);
                        s = __dp4a(uw[3], a.w, s);
                        s = __dp4a(uw[4], b.x, s);
                        s = __dp4a(uw[5], b.y, s);
                        s = __dp4a(uw[6], b.z, s);
                        s = __dp4a(uw[7], b.w, s);
                        acc += d0 * (float) s * xds[t];
                    }
                    if (rr + 1 < 4) {
#pragma unroll
                        for (int t = 0; t < 4; ++t) { q4[t] = nq[t]; s4[t] = ns[t]; }
                    }
                    const float v = wsum(acc);
                    if (lane == 0) y[(size_t) src * rows_e + r0 + rr] = v;
                }
                continue;
            }
            uint4 q4[4];
            uint8_t s4[4];
            {
                const uint8_t * row0 = W + ((size_t) e * rows_e + r0) * row_bytes;
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const int sb = lane + 32 * t;
                    q4[t] = __ldg((const uint4 *) (row0 + ro.a + 16 * sb));
                    s4[t] = __ldg(row0 + ro.b + sb);
                }
            }
            for (int rr = 0; rr < 4; ++rr) {
                uint4 nq[4];
                uint8_t ns[4];
                if (rr + 1 < 4) {
                    const uint8_t * nrow = W + ((size_t) e * rows_e + r0 + rr + 1) * row_bytes;
#pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        const int sb = lane + 32 * t;
                        nq[t] = __ldg((const uint4 *) (nrow + ro.a + 16 * sb));
                        ns[t] = __ldg(nrow + ro.b + sb);
                    }
                }
                float acc[NT];
#pragma unroll
                for (int i = 0; i < NT; ++i) acc[i] = 0.f;
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const int sb = lane + 32 * t;
                    const float d0 = e8m0h(s4[t]);
                    const uint32_t xw[4] = {q4[t].x, q4[t].y, q4[t].z, q4[t].w};
                    int uw[8];
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const int2 v = lut16_fp4(xw[k]);
                        uw[k] = v.x;
                        uw[4 + k] = v.y;
                    }
#pragma unroll
                    for (int i = 0; i < NT; ++i) {
                        if (i >= m) break;
                        const int src = s0 + g + i;
                        const int4 * xp = (const int4 *) (xq + (size_t) src * cols_pad + sb * 32);
                        const int4 a = __ldg(xp), b = __ldg(xp + 1);
                        int s = __dp4a(uw[0], a.x, 0);
                        s = __dp4a(uw[1], a.y, s);
                        s = __dp4a(uw[2], a.z, s);
                        s = __dp4a(uw[3], a.w, s);
                        s = __dp4a(uw[4], b.x, s);
                        s = __dp4a(uw[5], b.y, s);
                        s = __dp4a(uw[6], b.z, s);
                        s = __dp4a(uw[7], b.w, s);
                        acc[i] += d0 * (float) s * __ldg(xd + (size_t) src * xds_stride + sb);
                    }
                }
                if (rr + 1 < 4) {
#pragma unroll
                    for (int t = 0; t < 4; ++t) { q4[t] = nq[t]; s4[t] = ns[t]; }
                }
#pragma unroll
                for (int i = 0; i < NT; ++i) {
                    if (i >= m) break;
                    const float v = wsum(acc[i]);
                    if (lane == 0) y[(size_t) (s0 + g + i) * rows_e + r0 + rr] = v;
                }
            }
        } else {
            for (int rr = 0; rr < 4; ++rr) {
                const int r = r0 + rr;
                if (r >= rows_e) break;
                const uint8_t * row = W + ((size_t) e * rows_e + r) * row_bytes;
                float acc[NT];
#pragma unroll
                for (int i = 0; i < NT; ++i) acc[i] = 0.f;
                for (int sb = lane; sb < nsb; sb += 32) {
                    Unpacked uw;
                    RT<QT_MXFP4>::unpack(row, ro, sb, uw);
#pragma unroll
                    for (int i = 0; i < NT; ++i) {
                        if (i >= m) break;
                        const int src = s0 + g + i;
                        const int4 * xp = (const int4 *) (xq + (size_t) src * cols_pad + sb * 32);
                        const int4 a = __ldg(xp), b = __ldg(xp + 1);
                        int s = __dp4a(uw.w[0], a.x, 0);
                        s = __dp4a(uw.w[1], a.y, s);
                        s = __dp4a(uw.w[2], a.z, s);
                        s = __dp4a(uw.w[3], a.w, s);
                        s = __dp4a(uw.w[4], b.x, s);
                        s = __dp4a(uw.w[5], b.y, s);
                        s = __dp4a(uw.w[6], b.z, s);
                        s = __dp4a(uw.w[7], b.w, s);
                        acc[i] += uw.d0 * (float) s * __ldg(xd + (size_t) src * xds_stride + sb);
                    }
                }
#pragma unroll
                for (int i = 0; i < NT; ++i) {
                    if (i >= m) break;
                    const float v = wsum(acc[i]);
                    if (lane == 0) y[(size_t) (s0 + g + i) * rows_e + r] = v;
                }
            }
        }
    }
}

// Fused weighted sum of k experts + RMSNorm(L = 768) + optional ActQ8 quantization (192 threads = 6 warps, 1 float4/thread).
template <bool DIRECT>
__global__ void __launch_bounds__(192) k_moe_sum_rmsnorm_quant(const int32_t * __restrict__ pbuf, int P, int n_exp,
                                                               const float * __restrict__ w, const float * __restrict__ y,
                                                               int k, int L, const float * __restrict__ lat_norm, float eps,
                                                               float * __restrict__ out_f32, ActQ8 aq) {
    __shared__ float sh[8];
    const int t = blockIdx.x, tid = threadIdx.x;
    const int lane = tid & 31, wp = tid >> 5;
    Plan pl{};
    if constexpr (!DIRECT) pl = plan_of((int32_t *) pbuf, P, n_exp);
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int j = 0; j < k; ++j) {
        const int slot = DIRECT ? j : pl.pair_slot[t * k + j];
        const float wt = w[t * k + j];
        const float4 v = ((const float4 *) (y + (size_t) slot * L))[tid];
        acc.x += wt * v.x;
        acc.y += wt * v.y;
        acc.z += wt * v.z;
        acc.w += wt * v.w;
    }
    if (lat_norm) {
        float ss = acc.x * acc.x + acc.y * acc.y + acc.z * acc.z + acc.w * acc.w;
        ss = wsum(ss);
        if (lane == 0) sh[wp] = ss;
        __syncthreads();
        const float tot = sh[0] + sh[1] + sh[2] + sh[3] + sh[4] + sh[5];
        const float inv = rsqrtf(tot / (float) L + eps);
        const float4 g = ((const float4 *) lat_norm)[tid];
        acc = make_float4(acc.x * inv * g.x, acc.y * inv * g.y, acc.z * inv * g.z, acc.w * inv * g.w);
    }
    if (out_f32) ((float4 *) (out_f32 + (size_t) t * L))[tid] = acc;
    if (aq.q) quant4_store(acc, (int64_t) t * L + tid * 4, aq);
    else if (aq.h) ((uint2 *) (aq.h + (int64_t) t * L))[tid] = f4_to_h4(acc);
}

// ------------------------------------------------------------------------------------------------ MoE prefill (Tensor Core R-layout MXFP4)
template <int Tile>
__global__ void __launch_bounds__(1024) k_chonk_tc_plan(const int32_t * __restrict__ ids, int P, int k, int n_exp,
                                                        const uint8_t * up_base, size_t up_stride,
                                                        const uint8_t * dn_base, size_t dn_stride,
                                                        int32_t * __restrict__ perm, int32_t * __restrict__ inv,
                                                        TcItem * __restrict__ items_up, TcItem * __restrict__ items_dn,
                                                        TcBlock * __restrict__ blocks, int max_blocks) {
    __shared__ int cnt[512], start[512], fill[512], item[512], bstart[512];
    __shared__ int w_p[16], w_it[16], w_b[16];
    __shared__ int total_blocks;
    for (int e = threadIdx.x; e < n_exp; e += blockDim.x) { cnt[e] = 0; fill[e] = 0; }
    __syncthreads();
    for (int i = threadIdx.x; i < P; i += blockDim.x) {
        const int e = (unsigned) ids[i] < (unsigned) n_exp ? ids[i] : 0;
        atomicAdd(&cnt[e], 1);
    }
    __syncthreads();
    // Parallel 16-warp prefix scan over <=512 experts (replaces 512-iter serial thread-0 loop)
    if (threadIdx.x < 512) {
        const int e = threadIdx.x, lane = e & 31, wp = e >> 5;
        const int c_e = e < n_exp ? cnt[e] : 0;
        int sp = c_e, si = c_e ? 1 : 0, sb = c_e ? (c_e + Tile - 1) / Tile : 0;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int up_p = __shfl_up_sync(0xffffffffu, sp, off);
            const int up_i = __shfl_up_sync(0xffffffffu, si, off);
            const int up_b = __shfl_up_sync(0xffffffffu, sb, off);
            if (lane >= off) { sp += up_p; si += up_i; sb += up_b; }
        }
        if (lane == 31) { w_p[wp] = sp; w_it[wp] = si; w_b[wp] = sb; }
        __syncthreads();
        if (wp == 0) {
            int bp = lane < 16 ? w_p[lane] : 0;
            int bi = lane < 16 ? w_it[lane] : 0;
            int bb = lane < 16 ? w_b[lane] : 0;
#pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                const int up_p = __shfl_up_sync(0xffffffffu, bp, off);
                const int up_i = __shfl_up_sync(0xffffffffu, bi, off);
                const int up_b = __shfl_up_sync(0xffffffffu, bb, off);
                if (lane >= off && lane < 16) { bp += up_p; bi += up_i; bb += up_b; }
            }
            if (lane < 16) { w_p[lane] = bp; w_it[lane] = bi; w_b[lane] = bb; }
        }
        __syncthreads();
        const int off_p = wp > 0 ? w_p[wp - 1] : 0;
        const int off_i = wp > 0 ? w_it[wp - 1] : 0;
        const int off_b = wp > 0 ? w_b[wp - 1] : 0;
        if (e < n_exp) {
            start[e] = off_p + sp - c_e;
            item[e] = c_e ? (off_i + si - 1) : -1;
            bstart[e] = off_b + sb - (c_e ? (c_e + Tile - 1) / Tile : 0);
            if (e == n_exp - 1) total_blocks = off_b + sb;
        }
    } else {
        __syncthreads();
        __syncthreads();
    }
    __syncthreads();
    for (int e = threadIdx.x; e < n_exp; e += blockDim.x) {
        const int m = cnt[e];
        if (!m) continue;
        const int it = item[e];
        items_up[it] = TcItem{up_base + (size_t) e * up_stride, start[e], m, e};
        items_dn[it] = TcItem{dn_base + (size_t) e * dn_stride, start[e], m, e};
        for (int t0 = 0, b = bstart[e]; t0 < m; t0 += Tile, ++b) blocks[b] = TcBlock{it, t0};
    }
    for (int b = total_blocks + threadIdx.x; b < max_blocks; b += blockDim.x) blocks[b] = TcBlock{-1, 0};
    for (int i = threadIdx.x; i < P; i += blockDim.x) {
        const int e = (unsigned) ids[i] < (unsigned) n_exp ? ids[i] : 0;
        const int p = start[e] + atomicAdd(&fill[e], 1);
        perm[p] = i / k;
        inv[i] = p;
    }
}

__device__ __forceinline__ half2 u2h(uint32_t u) { half2 h; memcpy(&h, &u, 4); return h; }

// Direct FP4 (e2m1) -> FP16 via PTX PRMT from already-loaded (uint4 q, uint8_t sc): zero memory LUT, zero i8x4_to_h2!
__device__ __forceinline__ void mxfp4_tc_unpack(uint4 q, uint32_t sc, uint32_t (&w)[16]) {
    const float d_f = __uint_as_float(sc == 0u ? 0x00400000u : sc << 23);
    const half2 d = __float2half2_rn(d_f);
    const uint32_t x[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t q4 = x[i];
        const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
        const uint32_t lo0 = __byte_perm(0x3E3C3800u, 0x46444240u, q4);
        const uint32_t hi0 = __byte_perm(0xBEBCB880u, 0xC6C4C2C0u, q4);
        const uint32_t tmp0 = __byte_perm(lo0, hi0, sel);
        const uint32_t qh = q4 >> 16;
        const uint32_t lo1 = __byte_perm(0x3E3C3800u, 0x46444240u, qh);
        const uint32_t hi1 = __byte_perm(0xBEBCB880u, 0xC6C4C2C0u, qh);
        const uint32_t tmp1 = __byte_perm(lo1, hi1, sel >> 16);
        w[2 * i + 0]     = h2u(__hmul2(u2h(__byte_perm(tmp0, 0u, 0x2404u)), d));
        w[2 * i + 1]     = h2u(__hmul2(u2h(__byte_perm(tmp1, 0u, 0x2404u)), d));
        w[8 + 2 * i + 0] = h2u(__hmul2(u2h(__byte_perm(tmp0, 0u, 0x3414u)), d));
        w[8 + 2 * i + 1] = h2u(__hmul2(u2h(__byte_perm(tmp1, 0u, 0x3414u)), d));
    }
}

__device__ __forceinline__ void mxfp4_tc_load(const uint8_t * row, const ROff & o, int sb, uint4 & q, uint32_t & sc) {
    q = __ldg((const uint4 *) (row + o.a + 16 * sb));
    sc = __ldg(row + o.b + sb);
}

__device__ __forceinline__ void mxfp4_tc_prefetch(const uint8_t * row, const ROff & o, int sb) {
    const uint8_t * a = row + o.a + (size_t) 16 * sb;
    const uint8_t * b = row + o.b + (size_t) sb;
    asm volatile("prefetch.global.L1 [%0];" ::"l"(a));
    asm volatile("prefetch.global.L1 [%0];" ::"l"(b));
}

// Non-gated MXFP4 tensor-core MoE GEMM (mma.m8n8k4, R-layout): 8 warps = 256 threads, RG row groups (64*RG output
// rows/block). RG=1 at Tile=64 or Tile=32 fits <=128 regs -> 2 blocks/SM (16 warps/SM) on V100!
// Grid: (nrows / (64*RG), nb_max) so all row tiles of the same expert run concurrently and share xh/hh in L2!
// Epilogue stages raw float c into xs SMEM and runs relu2c + coalesced 128-bit uint4 stores across ALL 256 threads!
template <int Tile, int RG, bool UP_ACT>
__global__ void __launch_bounds__(256, RG == 1 ? 2 : 1) k_chonk_moe_tc(
    const TcItem * __restrict__ items, const TcBlock * __restrict__ blocks,
    size_t rowb, int nrows, int ncols, const half * __restrict__ x, int64_t ldx,
    const int32_t * __restrict__ perm, half * __restrict__ out, int64_t ldo, ROff ro, float clamp) {
    constexpr int kTcK = 128, kTcLd = kTcK + 8, kTcRows = 64, kOutRows = RG * kTcRows;
    constexpr int kTcFill = Tile * 16 / 256;
    constexpr int kGroups = Tile / 8;
    constexpr bool kLightRegs = false;
    __shared__ __align__(16) half xs[2][Tile * kTcLd];
    __shared__ int s_row[Tile];
    const int row_blk = blockIdx.x;
    const TcBlock bk = blocks[blockIdx.y];
    if (bk.item < 0) return;
    const TcItem it = items[bk.item];
    const int p0 = it.p0 + bk.t0;
    const int n = min(Tile, it.n - bk.t0);
    const int ngrp = (n + 7) >> 3;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int qp = (lane >> 2) & 3, j = (lane & 3) | ((lane >> 4) << 2);
    const uint8_t * rowp[RG];
#pragma unroll
    for (int g = 0; g < RG; ++g)
        rowp[g] = it.blob + (size_t) min(row_blk * kOutRows + g * kTcRows + warp * 8 + j, nrows - 1) * rowb;
    const int nsb = ncols >> 5, nsteps = (nsb + 3) >> 2;
    auto w_load = [&](int s, uint4 (&wq)[RG], uint32_t (&ws)[RG]) {
        const int sb = s * 4 + qp;
        if (sb < nsb) {
#pragma unroll
            for (int g = 0; g < RG; ++g) mxfp4_tc_load(rowp[g], ro, sb, wq[g], ws[g]);
        } else {
#pragma unroll
            for (int g = 0; g < RG; ++g) { wq[g] = make_uint4(0u, 0u, 0u, 0u); ws[g] = 0u; }
        }
    };
    auto w_unpack = [&](int s, const uint4 (&wq)[RG], const uint32_t (&ws)[RG], uint32_t (&w)[RG][16]) {
        const int sb = s * 4 + qp;
        if (sb < nsb) {
#pragma unroll
            for (int g = 0; g < RG; ++g) mxfp4_tc_unpack(wq[g], ws[g], w[g]);
        } else {
#pragma unroll
            for (int g = 0; g < RG; ++g)
#pragma unroll
                for (int i = 0; i < 16; ++i) w[g][i] = 0u;
        }
    };
    if (perm) {
        if (threadIdx.x < n) s_row[threadIdx.x] = perm[p0 + threadIdx.x];
        __syncthreads();
    }
    auto fill_load = [&](int s, uint4 (&fill)[kTcFill]) {
#pragma unroll
        for (int f = 0; f < kTcFill; ++f) {
            if (f * 16 >= ngrp * 8) break;
            const int i = threadIdx.x + f * 256, t = i >> 4, c16 = i & 15, k0 = s * 128 + c16 * 8;
            fill[f] = make_uint4(0u, 0u, 0u, 0u);
            if (t < n && k0 < ncols) {
                const int64_t r = perm ? (int64_t) s_row[t] : (int64_t) (p0 + t);
                fill[f] = __ldg((const uint4 *) (x + r * ldx + k0));
            }
        }
    };
    auto fill_store = [&](int s, const uint4 (&fill)[kTcFill]) {
#pragma unroll
        for (int f = 0; f < kTcFill; ++f) {
            if (f * 16 >= ngrp * 8) break;
            const int i = threadIdx.x + f * 256;
            *(uint4 *) (xs[s & 1] + (i >> 4) * kTcLd + (i & 15) * 8) = fill[f];
        }
    };
    float c[RG][kGroups][8];
#pragma unroll
    for (int g = 0; g < RG; ++g)
#pragma unroll
        for (int t = 0; t < kGroups; ++t)
#pragma unroll
            for (int i = 0; i < 8; ++i) c[g][t][i] = 0.f;
    uint32_t w[RG][16];
    {
        uint4 fill[kTcFill];
        uint4 wq0[RG];
        uint32_t ws0[RG];
        fill_load(0, fill);
        w_load(0, wq0, ws0);
        fill_store(0, fill);
        w_unpack(0, wq0, ws0, w);
        __syncthreads();
    }
    for (int s = 0; s < nsteps; ++s) {
        const bool more = s + 1 < nsteps;
        uint4 fill[kTcFill];
        uint4 wq_next[RG];
        uint32_t ws_next[RG];
        if (more) {
            fill_load(s + 1, fill);
            if constexpr (kLightRegs) {
                const int sb_n = (s + 1) * 4 + qp;
                if (sb_n < nsb) {
#pragma unroll
                    for (int g = 0; g < RG; ++g) mxfp4_tc_prefetch(rowp[g], ro, sb_n);
                }
            } else {
                w_load(s + 1, wq_next, ws_next);
            }
        }
        const half * xt = xs[s & 1];
#pragma unroll
        for (int g8 = 0; g8 < kGroups; g8 += 2) {
            if (g8 < ngrp) {
                const bool has_b = g8 + 1 < ngrp;
                const uint4 * pa = (const uint4 *) (xt + (g8 * 8 + j) * kTcLd + qp * 32);
                const uint4 * pb = (const uint4 *) (xt + (g8 * 8 + 8 + j) * kTcLd + qp * 32);
                if constexpr (kLightRegs) {
#pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        const uint4 xa = pa[h];
                        const int k2 = 4 * h;
                        if (has_b) {
                            const uint4 xb = pb[h];
#pragma unroll
                            for (int g = 0; g < RG; ++g) {
                                mma884(c[g][g8], w[g][k2 + 0], w[g][k2 + 1], xa.x, xa.y);
                                mma884(c[g][g8 + 1], w[g][k2 + 0], w[g][k2 + 1], xb.x, xb.y);
                                mma884(c[g][g8], w[g][k2 + 2], w[g][k2 + 3], xa.z, xa.w);
                                mma884(c[g][g8 + 1], w[g][k2 + 2], w[g][k2 + 3], xb.z, xb.w);
                            }
                        } else {
#pragma unroll
                            for (int g = 0; g < RG; ++g) {
                                mma884(c[g][g8], w[g][k2 + 0], w[g][k2 + 1], xa.x, xa.y);
                                mma884(c[g][g8], w[g][k2 + 2], w[g][k2 + 3], xa.z, xa.w);
                            }
                        }
                    }
                } else {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        uint32_t xa[8], xb[8];
                        ((uint4 *) xa)[0] = pa[2 * h + 0];
                        ((uint4 *) xa)[1] = pa[2 * h + 1];
                        if (has_b) {
                            ((uint4 *) xb)[0] = pb[2 * h + 0];
                            ((uint4 *) xb)[1] = pb[2 * h + 1];
#pragma unroll
                            for (int kk = 0; kk < 4; ++kk) {
                                const int k2 = 2 * (4 * h + kk);
#pragma unroll
                                for (int g = 0; g < RG; ++g) {
                                    mma884(c[g][g8], w[g][k2], w[g][k2 + 1], xa[2 * kk], xa[2 * kk + 1]);
                                    mma884(c[g][g8 + 1], w[g][k2], w[g][k2 + 1], xb[2 * kk], xb[2 * kk + 1]);
                                }
                            }
                        } else {
#pragma unroll
                            for (int kk = 0; kk < 4; ++kk) {
                                const int k2 = 2 * (4 * h + kk);
#pragma unroll
                                for (int g = 0; g < RG; ++g)
                                    mma884(c[g][g8], w[g][k2], w[g][k2 + 1], xa[2 * kk], xa[2 * kk + 1]);
                            }
                        }
                    }
                }
            }
        }
        if (more) {
            fill_store(s + 1, fill);
            if constexpr (kLightRegs) w_load(s + 1, wq_next, ws_next);
            w_unpack(s + 1, wq_next, ws_next, w);
            __syncthreads();
        }
    }
#pragma unroll
    for (int g = 0; g < RG; ++g)
#pragma unroll
        for (int t = 0; t < kGroups; ++t) {
            if (t >= ngrp) break;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                c[g][t][i] += __shfl_xor_sync(0xffffffffu, c[g][t][i], 4);
                c[g][t][i] += __shfl_xor_sync(0xffffffffu, c[g][t][i], 8);
            }
        }
    __syncthreads();
    // Stage raw floats into xs SMEM (Tile * kOutRows * 4 <= 2 * Tile * 136 * 2 for RG <= 2!), then run relu2c +
    // coalesced uint4 (8 halfs = 16 B) stores across ALL 256 threads (4x more SFU throughput for UP_ACT!).
    float * ep_f = (float *) &xs[0][0];
    if (qp == 0) {
#pragma unroll
        for (int g8 = 0; g8 < kGroups; ++g8) {
            if (g8 >= ngrp) break;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int rr = (lane & 1) + (i & 2) + ((lane >> 4) << 2);
                const int tt = g8 * 8 + (i & 4) + (lane & 2) + (i & 1);
                if (tt >= n) continue;
#pragma unroll
                for (int g = 0; g < RG; ++g)
                    ep_f[tt * kOutRows + g * kTcRows + warp * 8 + rr] = c[g][g8][i];
            }
        }
    }
    __syncthreads();
    constexpr int kU4PerTok = kOutRows / 8;   // 8 (RG=1) or 16 (RG=2)
    const int total_u4 = n * kU4PerTok;
    const int row0 = row_blk * kOutRows;
    for (int idx = threadIdx.x; idx < total_u4; idx += 256) {
        const int tt = idx / kU4PerTok;
        const int c8 = idx % kU4PerTok;
        const int r = row0 + c8 * 8;
        if (r + 7 < nrows) {
            const float4 a = *(const float4 *) (ep_f + tt * kOutRows + c8 * 8);
            const float4 b = *(const float4 *) (ep_f + tt * kOutRows + c8 * 8 + 4);
            uint4 out_u;
            if constexpr (UP_ACT) {
                const float4 ra = make_float4(a.x > 0.f ? relu2c(a.x, clamp) : 0.f, a.y > 0.f ? relu2c(a.y, clamp) : 0.f,
                                              a.z > 0.f ? relu2c(a.z, clamp) : 0.f, a.w > 0.f ? relu2c(a.w, clamp) : 0.f);
                const float4 rb = make_float4(b.x > 0.f ? relu2c(b.x, clamp) : 0.f, b.y > 0.f ? relu2c(b.y, clamp) : 0.f,
                                              b.z > 0.f ? relu2c(b.z, clamp) : 0.f, b.w > 0.f ? relu2c(b.w, clamp) : 0.f);
                const uint2 ua = f4_to_h4(ra), ub = f4_to_h4(rb);
                out_u = make_uint4(ua.x, ua.y, ub.x, ub.y);
            } else {
                const uint2 ua = f4_to_h4(a), ub = f4_to_h4(b);
                out_u = make_uint4(ua.x, ua.y, ub.x, ub.y);
            }
            *(uint4 *) (out + (int64_t) (p0 + tt) * ldo + r) = out_u;
        }
    }
}

// Prefill fused gather + weighted sum + RMSNorm(L = 768) -> fp16 straight into gemm.xbuf() (and optional fp32 out).
__global__ void __launch_bounds__(192) k_moe_tc_sum_rmsnorm(const half * __restrict__ dh, const int32_t * __restrict__ inv,
                                                            const float * __restrict__ w, int k, int L,
                                                            const float * __restrict__ lat_norm, float eps,
                                                            float * __restrict__ out_f32, half * __restrict__ out_h) {
    __shared__ float sh[8];
    const int t = blockIdx.x, tid = threadIdx.x;
    const int lane = tid & 31, wp = tid >> 5;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int j = 0; j < k; ++j) {
        const int slot = inv[t * k + j];
        const float wt = w[t * k + j];
        const uint2 raw = ((const uint2 *) (dh + (size_t) slot * L))[tid];
        const float2 a = __half22float2(*(const half2 *) &raw.x);
        const float2 b = __half22float2(*(const half2 *) &raw.y);
        acc.x += wt * a.x;
        acc.y += wt * a.y;
        acc.z += wt * b.x;
        acc.w += wt * b.y;
    }
    if (lat_norm) {
        float ss = acc.x * acc.x + acc.y * acc.y + acc.z * acc.z + acc.w * acc.w;
        ss = wsum(ss);
        if (lane == 0) sh[wp] = ss;
        __syncthreads();
        const float tot = sh[0] + sh[1] + sh[2] + sh[3] + sh[4] + sh[5];
        const float inv_r = rsqrtf(tot / (float) L + eps);
        const float4 g = ((const float4 *) lat_norm)[tid];
        acc = make_float4(acc.x * inv_r * g.x, acc.y * inv_r * g.y, acc.z * inv_r * g.z, acc.w * inv_r * g.w);
    }
    if (out_f32) ((float4 *) (out_f32 + (size_t) t * L))[tid] = acc;
    if (out_h) ((uint2 *) (out_h + (size_t) t * L))[tid] = f4_to_h4(acc);
}

// ------------------------------------------------------------------------------------------------ fallback ggml MoE
template <int NT, int RW, int LPR>
__global__ void __launch_bounds__(256) k_egemv_ggml(const int32_t * pbuf, int P, int n_exp, const int8_t * xq, const float * xd,
                                                    int64_t cols_pad, bool by_slot, int cols, const uint8_t * W, size_t row_bytes,
                                                    int rows_e, float * y) {
    extern __shared__ int32_t sq[];
    float * sd = (float *) (sq + NT * cols / 4);
    const Plan pl = plan_of((int32_t *) pbuf, P, n_exp);
    const int u = blockIdx.y;
    if (u >= *pl.n_u) return;
    constexpr int RPW = 32 / LPR;
    const int lane = threadIdx.x & 31, sub = lane & (LPR - 1), row_in_w = lane / LPR;
    const int r0 = (blockIdx.x * 8 * RPW + (threadIdx.x >> 5) * RPW + row_in_w) * RW;
    const int e = pl.expert[u], s0 = pl.start[u], n = pl.start[u + 1] - s0;
    const int nsb = cols / 32;
    for (int g = 0; g < n; g += NT) {
        const int m = min(NT, n - g);
        __syncthreads();
        for (int i = 0; i < m; ++i) {
            const int src = by_slot ? s0 + g + i : pl.tok[s0 + g + i];
            const int32_t * qr = (const int32_t *) (xq + (size_t) src * cols_pad);
            for (int c = threadIdx.x; c < cols / 4; c += blockDim.x) sq[i * (cols / 4) + c] = qr[c];
            for (int c = threadIdx.x; c < nsb; c += blockDim.x) sd[i * nsb + c] = xd[(size_t) src * (cols_pad / 32) + c];
        }
        __syncthreads();
        for (int rr = 0; rr < RW; ++rr) {
            const int r = r0 + rr;
            if (r >= rows_e) break;
            const uint8_t * row = W + ((size_t) e * rows_e + r) * row_bytes;
            float acc[NT];
#pragma unroll
            for (int i = 0; i < NT; ++i) acc[i] = 0.f;
            for (int sb = sub; sb < nsb; sb += LPR) {
                Unpacked uw;
                unpack_sub<QT_MXFP4>(row, sb, uw);
#pragma unroll
                for (int i = 0; i < NT; ++i) {
                    if (i >= m) break;
                    const int4 * xa = (const int4 *) (sq + i * (cols / 4) + sb * 8);
                    const int4 a = xa[0], b = xa[1];
                    const int s0v = __dp4a(uw.w[0], a.x, __dp4a(uw.w[1], a.y, __dp4a(uw.w[2], a.z, __dp4a(uw.w[3], a.w, 0))));
                    const int s1v = __dp4a(uw.w[4], b.x, __dp4a(uw.w[5], b.y, __dp4a(uw.w[6], b.z, __dp4a(uw.w[7], b.w, 0))));
                    acc[i] += (uw.d0 * (float) s0v + uw.d1 * (float) s1v) * sd[i * nsb + sb];
                }
            }
#pragma unroll
            for (int i = 0; i < NT; ++i) {
                if (i >= m) break;
                float v = acc[i];
#pragma unroll
                for (int o = LPR / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
                if (sub == 0) y[(size_t) (s0 + g + i) * rows_e + r] = v;
            }
        }
    }
}

template <int NT>
void egemv_ggml_nt(const int32_t * pbuf, int P, int n_exp, const ActQ8 & a, bool by_slot, int cols, const uint8_t * W,
                   size_t rb, int rows_e, float * y, int groups, cudaStream_t s) {
    constexpr int RW = 4;
    const size_t sh = (size_t) NT * cols + (size_t) NT * (cols / 32) * 4;
    if (cols / 32 <= 24) {
        const dim3 g((rows_e + 16 * RW - 1) / (16 * RW), groups);
        k_egemv_ggml<NT, RW, 16><<<g, 256, sh, s>>>(pbuf, P, n_exp, a.q, a.d, a.cols_pad, by_slot, cols, W, rb, rows_e, y);
    } else {
        const dim3 g((rows_e + 8 * RW - 1) / (8 * RW), groups);
        k_egemv_ggml<NT, RW, 32><<<g, 256, sh, s>>>(pbuf, P, n_exp, a.q, a.d, a.cols_pad, by_slot, cols, W, rb, rows_e, y);
    }
}

__global__ void k_relu2c_w(const int32_t * pbuf, int P, int n_exp, float * h, int F, float c) {
    const Plan pl = plan_of((int32_t *) pbuf, P, n_exp);
    const int sl = blockIdx.y;
    const float wt = pl.wt[sl];
    for (int f = blockIdx.x * blockDim.x + threadIdx.x; f < F; f += gridDim.x * blockDim.x) {
        float * p = h + (size_t) sl * F + f;
        *p = relu2c(*p, c) * wt;
    }
}

__global__ void k_sum(const int32_t * pbuf, int P, int n_exp, const float * src, int k, int L, float * out) {
    const Plan pl = plan_of((int32_t *) pbuf, P, n_exp);
    const int t = blockIdx.y;
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < L; e += gridDim.x * blockDim.x) {
        float acc = 0.f;
        for (int j = 0; j < k; ++j) acc += src[(size_t) pl.pair_slot[t * k + j] * L + e];
        out[(size_t) t * L + e] = acc;
    }
}

template <int NT, bool DIRECT>
void launch_moe_dec_r(const ChonkMoe & a, int P, int groups, const ActQ8 & aq_in, cudaStream_t s) {
    static bool carved = false;
    if (!carved) {
        // Zero-SMEM down kernel: give full 128 KB to L1 cache for multi-token activation reuse!
        cudaFuncSetAttribute(k_egemv_down_r<NT, DIRECT>, cudaFuncAttributePreferredSharedMemoryCarveout, 0);
        carved = true;
    }
    const ROff ro_up{a.up_off[0], a.up_off[1], a.up_off[2], a.up_off[3], a.up_off[4]};
    const ROff ro_dn{a.down_off[0], a.down_off[1], a.down_off[2], a.down_off[3], a.down_off[4]};
    const size_t sh_up = (size_t) NT * a.L + (size_t) NT * (a.L / 32) * 4 + (size_t) 4 * NT * 32 * 4;
    const dim3 g_up((a.F + 127) / 128, groups);
    k_egemv_up_r_fused<NT, DIRECT><<<g_up, 128, sh_up, s>>>(a.ids, a.plan, P, a.n_exp, aq_in.q, aq_in.d, aq_in.cols_pad,
                                                            a.L, a.up, a.up_rb, ro_up, a.F, a.clamp, a.q, a.qd);
    const dim3 g_dn((a.L + 15) / 16, groups);
    k_egemv_down_r<NT, DIRECT><<<g_dn, 128, 0, s>>>(a.ids, a.plan, P, a.n_exp, a.q, a.qd, a.F, a.F,
                                                    a.down, a.down_rb, ro_dn, a.L, a.y);
    ActQ8 oaq{};
    if (a.out_aq) {
        a.out_aq->T = a.T;
        a.out_aq->cols = a.out_aq->cols_pad = a.L;
        oaq = *a.out_aq;
        if (a.out_h) {
            oaq.q = nullptr;
            oaq.d = nullptr;
            oaq.h = a.out_h;
        }
    } else if (a.out_h) {
        oaq.h = a.out_h;
    }
    k_moe_sum_rmsnorm_quant<DIRECT><<<a.T, 192, 0, s>>>(a.plan, P, a.n_exp, a.w, a.y, a.k, a.L, a.lat_norm, a.eps,
                                                        a.out, oaq);
}

// ---- single-stream MTP fused kernels (E = 3072)
__global__ void __launch_bounds__(768) k_mtp_input_norm_768(const float * __restrict__ emb, const float * __restrict__ ne,
                                                            const float * __restrict__ h, const float * __restrict__ nh,
                                                            int E, float eps, bool swap_eh, ActQ8 aq, half * __restrict__ yh) {
    __shared__ float ra[24], rb[24];
    const int t = blockIdx.x, i = threadIdx.x;
    const int lane = i & 31, wp = i >> 5;
    const float4 ve = ((const float4 *) (emb + (size_t) t * E))[i];
    const float4 vh = ((const float4 *) (h + (size_t) t * E))[i];
    const float sse = wsum(ve.x * ve.x + ve.y * ve.y + ve.z * ve.z + ve.w * ve.w);
    const float ssh = wsum(vh.x * vh.x + vh.y * vh.y + vh.z * vh.z + vh.w * vh.w);
    if (lane == 0) { ra[wp] = sse; rb[wp] = ssh; }
    __syncthreads();
    const float sce = rsqrtf(wsum(lane < 24 ? ra[lane] : 0.f) / (float) E + eps);
    const float sch = rsqrtf(wsum(lane < 24 ? rb[lane] : 0.f) / (float) E + eps);
    const float4 ge = __ldg(((const float4 *) ne) + i);
    const float4 gh = __ldg(((const float4 *) nh) + i);
    const float4 oe = make_float4(ve.x * sce * ge.x, ve.y * sce * ge.y, ve.z * sce * ge.z, ve.w * sce * ge.w);
    const float4 oh = make_float4(vh.x * sch * gh.x, vh.y * sch * gh.y, vh.z * sch * gh.z, vh.w * sch * gh.w);
    const float4 lo = swap_eh ? oh : oe;
    const float4 hi = swap_eh ? oe : oh;
    if (aq.q) {
        const int64_t base = (int64_t) t * (2 * E);
        quant4_store(lo, base + 4 * i, aq);
        quant4_store(hi, base + E + 4 * i, aq);
    }
    if (yh) {
        uint2 * dst = (uint2 *) (yh + (size_t) t * (2 * E));
        dst[i] = f4_to_h4(lo);
        dst[(E >> 2) + i] = f4_to_h4(hi);
    }
}

template <int P>
__global__ void __launch_bounds__(256) k_mtp_input_norm_256(const float * __restrict__ emb, const float * __restrict__ ne,
                                                            const float * __restrict__ h, const float * __restrict__ nh,
                                                            int E, float eps, bool swap_eh, ActQ8 aq, half * __restrict__ yh) {
    const int t = blockIdx.x;
    const float4 * e4 = (const float4 *) (emb + (size_t) t * E);
    const float4 * h4 = (const float4 *) (h + (size_t) t * E);
    float4 ve[P], vh[P];
    float sse = 0.f, ssh = 0.f;
#pragma unroll
    for (int p = 0; p < P; ++p) {
        const int i = threadIdx.x + p * 256;
        ve[p] = e4[i];
        vh[p] = h4[i];
        sse += ve[p].x * ve[p].x + ve[p].y * ve[p].y + ve[p].z * ve[p].z + ve[p].w * ve[p].w;
        ssh += vh[p].x * vh[p].x + vh[p].y * vh[p].y + vh[p].z * vh[p].z + vh[p].w * vh[p].w;
    }
    const float2 ss = bsum2(sse, ssh);
    const float sce = rsqrtf(ss.x / (float) E + eps);
    const float sch = rsqrtf(ss.y / (float) E + eps);
    const float4 * ge4 = (const float4 *) ne;
    const float4 * gh4 = (const float4 *) nh;
    uint2 * hd = yh ? (uint2 *) (yh + (size_t) t * (2 * E)) : nullptr;
#pragma unroll
    for (int p = 0; p < P; ++p) {
        const int i = threadIdx.x + p * 256;
        const float4 ge = ge4[i], gh = gh4[i];
        const float4 oe = make_float4(ve[p].x * sce * ge.x, ve[p].y * sce * ge.y, ve[p].z * sce * ge.z, ve[p].w * sce * ge.w);
        const float4 oh = make_float4(vh[p].x * sch * gh.x, vh[p].y * sch * gh.y, vh[p].z * sch * gh.z, vh[p].w * sch * gh.w);
        const float4 lo = swap_eh ? oh : oe;
        const float4 hi = swap_eh ? oe : oh;
        if (aq.q) {
            const int64_t base = (int64_t) t * (2 * E);
            quant4_store(lo, base + 4 * i, aq);
            quant4_store(hi, base + E + 4 * i, aq);
        }
        if (hd) {
            hd[i] = f4_to_h4(lo);
            hd[(E >> 2) + i] = f4_to_h4(hi);
        }
    }
}

__global__ void __launch_bounds__(768) k_mtp_dual_rmsnorm_768(const float * __restrict__ x, const float * __restrict__ w1,
                                                              float * __restrict__ o1, ActQ8 q1, half * __restrict__ h1,
                                                              const float * __restrict__ w2, float * __restrict__ o2, ActQ8 q2,
                                                              int T, int E, float eps, bool last_only) {
    __shared__ float ra[24];
    const int t = blockIdx.x, i = threadIdx.x;
    const int lane = i & 31, wp = i >> 5;
    const float4 xv = ((const float4 *) (x + (size_t) t * E))[i];
    const float ss = wsum(xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w);
    if (lane == 0) ra[wp] = ss;
    __syncthreads();
    const float sc = rsqrtf(wsum(lane < 24 ? ra[lane] : 0.f) / (float) E + eps);
    const float4 g1 = __ldg(((const float4 *) w1) + i);
    const float4 v1 = make_float4(xv.x * sc * g1.x, xv.y * sc * g1.y, xv.z * sc * g1.z, xv.w * sc * g1.w);
    if (q1.q) quant4_store(v1, (int64_t) t * E + 4 * i, q1);
    if (h1) ((uint2 *) (h1 + (size_t) t * E))[i] = f4_to_h4(v1);
    const bool keep = !last_only || (t == T - 1);
    const int dst_t = last_only ? 0 : t;
    if (o1 && keep) ((float4 *) (o1 + (size_t) dst_t * E))[i] = v1;
    if (w2 && keep) {
        const float4 g2 = __ldg(((const float4 *) w2) + i);
        const float4 v2 = make_float4(xv.x * sc * g2.x, xv.y * sc * g2.y, xv.z * sc * g2.z, xv.w * sc * g2.w);
        if (o2) ((float4 *) (o2 + (size_t) dst_t * E))[i] = v2;
        if (q2.q) quant4_store(v2, (int64_t) dst_t * E + 4 * i, q2);
    }
}

template <int P>
__global__ void __launch_bounds__(256) k_mtp_dual_rmsnorm_256(const float * __restrict__ x, const float * __restrict__ w1,
                                                              float * __restrict__ o1, ActQ8 q1, half * __restrict__ h1,
                                                              const float * __restrict__ w2, float * __restrict__ o2, ActQ8 q2,
                                                              int T, int E, float eps, bool last_only) {
    const int t = blockIdx.x;
    const float4 * x4 = (const float4 *) (x + (size_t) t * E);
    float4 xv[P];
    float ss = 0.f;
#pragma unroll
    for (int p = 0; p < P; ++p) {
        const int i = threadIdx.x + p * 256;
        xv[p] = x4[i];
        ss += xv[p].x * xv[p].x + xv[p].y * xv[p].y + xv[p].z * xv[p].z + xv[p].w * xv[p].w;
    }
    const float sc = rsqrtf(bsum1(ss) / (float) E + eps);
    const float4 * g14 = (const float4 *) w1;
    const float4 * g24 = w2 ? (const float4 *) w2 : nullptr;
    const bool keep = !last_only || (t == T - 1);
    const int dst_t = last_only ? 0 : t;
    float4 * o14 = (o1 && keep) ? (float4 *) (o1 + (size_t) dst_t * E) : nullptr;
    float4 * o24 = (w2 && o2 && keep) ? (float4 *) (o2 + (size_t) dst_t * E) : nullptr;
    uint2 * h14 = h1 ? (uint2 *) (h1 + (size_t) t * E) : nullptr;
#pragma unroll
    for (int p = 0; p < P; ++p) {
        const int i = threadIdx.x + p * 256;
        const float4 g1 = g14[i];
        const float4 v1 = make_float4(xv[p].x * sc * g1.x, xv[p].y * sc * g1.y, xv[p].z * sc * g1.z, xv[p].w * sc * g1.w);
        if (q1.q) quant4_store(v1, (int64_t) t * E + 4 * i, q1);
        if (h14) h14[i] = f4_to_h4(v1);
        if (o14) o14[i] = v1;
        if (g24 && keep) {
            const float4 g2 = g24[i];
            const float4 v2 = make_float4(xv[p].x * sc * g2.x, xv[p].y * sc * g2.y, xv[p].z * sc * g2.z, xv[p].w * sc * g2.w);
            if (o24) o24[i] = v2;
            if (q2.q) quant4_store(v2, (int64_t) dst_t * E + 4 * i, q2);
        }
    }
}

__global__ void __launch_bounds__(768) k_mtp_add_rmsnorm_768(float * __restrict__ x, const float * __restrict__ u1,
                                                             const float * __restrict__ u2, const float * __restrict__ w,
                                                             float * __restrict__ out, ActQ8 aq, int E, float eps) {
    __shared__ float ra[24];
    const int i = threadIdx.x;
    const int lane = i & 31, wp = i >> 5;
    float4 xv = ((float4 *) x)[i];
    const float4 v1 = ((const float4 *) u1)[i];
    xv.x += v1.x; xv.y += v1.y; xv.z += v1.z; xv.w += v1.w;
    if (u2) {
        const float4 v2 = ((const float4 *) u2)[i];
        xv.x += v2.x; xv.y += v2.y; xv.z += v2.z; xv.w += v2.w;
    }
    ((float4 *) x)[i] = xv;
    const float ss = wsum(xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w);
    if (lane == 0) ra[wp] = ss;
    __syncthreads();
    const float sc = rsqrtf(wsum(lane < 24 ? ra[lane] : 0.f) / (float) E + eps);
    const float4 g = __ldg(((const float4 *) w) + i);
    const float4 ov = make_float4(xv.x * sc * g.x, xv.y * sc * g.y, xv.z * sc * g.z, xv.w * sc * g.w);
    if (out) ((float4 *) out)[i] = ov;
    if (aq.q) quant4_store(ov, 4 * i, aq);
}

}  // namespace

// ------------------------------------------------------------------------------------------------ host
void chonk_wide(float * S, int T, int E, const WideWr * ww, const float * u, const float * u2, const WideRd & rd1,
                const float * norm1, float * out1, const WideRd * rd2, const float * norm2, float * out2, float eps,
                cudaStream_t s, ActQ8 * q1, ActQ8 * q2, half * h1, half * h2) {
    if (T <= 0) return;
    const WideWr w0 = ww ? *ww : WideWr{};
    const WideRd r2 = rd2 ? *rd2 : WideRd{};
    const bool do_norm1 = (out1 != nullptr) || (q1 != nullptr) || (h1 != nullptr);
    const bool two = rd2 != nullptr && ((out2 != nullptr) || (q2 != nullptr) || (h2 != nullptr));
    const bool raw1 = (rd2 == nullptr) && (out2 != nullptr);
    if (E == 3072) {
        ActQ8 aq1{}, aq2{};
        if (q1) { q1->T = T; q1->cols = q1->cols_pad = E; aq1 = *q1; }
        if (q2) { q2->T = T; q2->cols = q2->cols_pad = E; aq2 = *q2; }
        if (T <= 16)
            k_wide_v2_768<<<T, 768, 0, s>>>(S, E, w0, ww != nullptr, u, u2, rd1, do_norm1, raw1, norm1, out1, aq1, h1,
                                            r2, two, norm2, out2, aq2, h2, eps);
        else
            k_wide_v2<3><<<T, 256, 0, s>>>(S, E, w0, ww != nullptr, u, u2, rd1, do_norm1, raw1, norm1, out1, aq1, h1,
                                           r2, two, norm2, out2, aq2, h2, eps);
        check_launch("chonk_wide");
        return;
    }
    k_wide_scalar<<<T, 256, 0, s>>>(S, E, w0, ww != nullptr, u, u2, rd1, norm1, out1, r2, two, norm2, out2, eps);
    check_launch("chonk_wide");
}

void chonk_mtp_input_norm(const float * emb, const float * norm_e, const float * h, const float * norm_h, int T, int E,
                          float eps, bool swap_eh, ActQ8 * aq, half * yh, cudaStream_t s) {
    if (T <= 0) return;
    if (E != 3072) throw std::runtime_error("chonk_mtp_input_norm: E == 3072 expected");
    ActQ8 a{};
    if (aq) { aq->T = T; aq->cols = aq->cols_pad = 2 * E; a = *aq; }
    if (T <= 16)
        k_mtp_input_norm_768<<<T, 768, 0, s>>>(emb, norm_e, h, norm_h, E, eps, swap_eh, a, yh);
    else
        k_mtp_input_norm_256<3><<<T, 256, 0, s>>>(emb, norm_e, h, norm_h, E, eps, swap_eh, a, yh);
    check_launch("chonk_mtp_input_norm");
}

void chonk_mtp_dual_rmsnorm(const float * x, const float * w1, float * out1, ActQ8 * aq1, half * h1,
                            const float * w2, float * out2, ActQ8 * aq2, int T, int E, float eps, bool last_only,
                            cudaStream_t s) {
    if (T <= 0) return;
    if (E != 3072) throw std::runtime_error("chonk_mtp_dual_rmsnorm: E == 3072 expected");
    ActQ8 a1{}, a2{};
    if (aq1) { aq1->T = T; aq1->cols = aq1->cols_pad = E; a1 = *aq1; }
    if (aq2) { aq2->T = last_only ? 1 : T; aq2->cols = aq2->cols_pad = E; a2 = *aq2; }
    if (T <= 16)
        k_mtp_dual_rmsnorm_768<<<T, 768, 0, s>>>(x, w1, out1, a1, h1, w2, out2, a2, T, E, eps, last_only);
    else
        k_mtp_dual_rmsnorm_256<3><<<T, 256, 0, s>>>(x, w1, out1, a1, h1, w2, out2, a2, T, E, eps, last_only);
    check_launch("chonk_mtp_dual_rmsnorm");
}

void chonk_mtp_add_rmsnorm(float * x, const float * u1, const float * u2, const float * w, float * out, ActQ8 * aq,
                           int E, float eps, cudaStream_t s) {
    if (E != 3072) throw std::runtime_error("chonk_mtp_add_rmsnorm: E == 3072 expected");
    ActQ8 a{};
    if (aq) { aq->T = 1; aq->cols = aq->cols_pad = E; a = *aq; }
    k_mtp_add_rmsnorm_768<<<1, 768, 0, s>>>(x, u1, u2, w, out, a, E, eps);
    check_launch("chonk_mtp_add_rmsnorm");
}

void chonk_wide_init(const float * x, float * S, int T, int E, cudaStream_t s) {
    if (T <= 0) return;
    k_wide_init<<<T, 256, 0, s>>>(x, S, E);
    check_launch("chonk_wide_init");
}

void chonk_conv_silu(const float * x, int64_t ldx, float * state, const float * w, float * y, int T, int C,
                     cudaStream_t s) {
    if (T <= 0) return;
    k_conv_silu<<<dim3((C + 255) / 256, T), 256, 0, s>>>(x, ldx, state, w, y, T, C);
    k_conv_advance<<<(C + 255) / 256, 256, 0, s>>>(x, ldx, state, T, C);
    check_launch("chonk_conv_silu");
}

void chonk_conv_silu_l2norm(const float * x, int64_t ldx, float * state, float * win_in, bool advance, const float * w,
                            float * y, int T, int C, int n_norm_vecs, int D, float eps, cudaStream_t s) {
    if (T <= 0) return;
    if (D == 128 && C % 128 == 0) {
        if (T >= 64 && advance && !win_in) {
            k_conv_silu_l2norm_tiled<<<dim3(C / 128, (T + 31) / 32), 128, 0, s>>>(x, ldx, state, w, y, T, C, n_norm_vecs, eps);
        } else {
            k_conv_silu_l2norm<<<C / 128, 128, 0, s>>>(x, ldx, state, win_in, advance, w, y, T, C, n_norm_vecs, eps);
        }
        check_launch("chonk_conv_silu_l2norm");
        return;
    }
    chonk_conv_silu(x, ldx, state, w, y, T, C, s);
    chonk_l2norm(y, C, T, n_norm_vecs, D, eps, s);
}

void chonk_conv_advance_multi(const float * const * win_in, float * const * state, int n_layers, int cnt, int C,
                              cudaStream_t s) {
    if (n_layers <= 0 || cnt <= 0) return;
    k_conv_advance_multi<<<dim3((C + 255) / 256, n_layers), 256, 0, s>>>(win_in, state, cnt, C);
    check_launch("chonk_conv_advance_multi");
}

void chonk_ssm_restore_multi(const float * const * state_hist, float * const * state, int n_layers, int snap_idx,
                             size_t elems_per_layer, cudaStream_t s) {
    if (n_layers <= 0) return;
    const size_t n4 = elems_per_layer >> 2;
    const int bx = (int) std::min<size_t>((n4 + 255) / 256, 256);
    k_ssm_restore_multi<<<dim3(bx, n_layers), 256, 0, s>>>(state_hist, state, snap_idx, n4);
    check_launch("chonk_ssm_restore_multi");
}

void chonk_l2norm(float * x, int64_t ld, int T, int n_vec, int D, float eps, cudaStream_t s) {
    if (T <= 0) return;
    k_l2norm<<<T, 256, 0, s>>>(x, ld, n_vec, D, eps);
    check_launch("chonk_l2norm");
}

void chonk_gdp_gates(const float * db, int64_t ld, const float * a_log, const float * dt_bias, float * g, float * beta,
                     int T, int H, int NB, cudaStream_t s) {
    if (T <= 0) return;
    k_gdp_gates<<<T, 128, 0, s>>>(db, ld, a_log, dt_bias, g, beta, H, NB);
    check_launch("chonk_gdp_gates");
}

void chonk_gdp_rec(const float * qkv, int64_t ld, const float * g, const float * beta, float * state, float * out,
                   int T, int H, int K, int V, int NH, cudaStream_t s) {
    if (K != 128 || NH != 3 || V % 8) throw std::runtime_error("chonk_gdp_rec: K 128 and 3 Householder steps only");
    if (T <= 0) return;
    if (T > 16)
        k_gdp_rec_block<128, 3><<<dim3(H, V / 8), 128, 0, s>>>(qkv, ld, nullptr, 0, nullptr, nullptr, g, beta, state,
                                                               nullptr, out, T, H, V);
    else
        k_gdp_rec_warp<128, 3, 8><<<dim3(H, V / 8), 32, 0, s>>>(qkv, ld, nullptr, 0, nullptr, nullptr, g, beta, state,
                                                                nullptr, out, T, H, V);
    check_launch("chonk_gdp_rec");
}

size_t chonk_gdp_wy_scratch_floats(int T, int H, int K, int V) {
    const size_t Nc = (size_t) (T / kWyB);
    // W_buf, U_buf, Q_buf, K_buf are half; M_buf + G_chk are float (~117 MB at T=2048 <= 167.8 MB tc_hh!)
    return (size_t) H * Nc * (((size_t) (2 * kWyM + kWyB) * K + (size_t) kWyM * V) / 2 + (size_t) kWyB * kWyM + 1);
}

void chonk_gdp_rec_fused(const float * qkv, int64_t ld, const float * db, int64_t ld_db, const float * a_log,
                         const float * dt_bias, float * state, float * state_hist, float * out, int T, int H, int K,
                         int V, int NH, cudaStream_t s, float * wy_scratch) {
    if (K != 128 || NH != 3 || V % 8) throw std::runtime_error("chonk_gdp_rec_fused: K 128 and 3 Householder steps only");
    if (T <= 0) return;
    static const bool wy_off = getenv("BNK_CHONK_GDP_WY") && atoi(getenv("BNK_CHONK_GDP_WY")) == 0;
    if (!wy_off && wy_scratch && !state_hist && T >= 64 && V == 64) {
        const int Nc = T / kWyB;
        const int T_wy = Nc * kWyB;
        const size_t hnc = (size_t) H * Nc;
        half * W_buf = (half *) wy_scratch;
        half * U_buf = W_buf + hnc * (kWyM * K);
        half * Q_buf = U_buf + hnc * (kWyM * V);
        half * K_buf = Q_buf + hnc * (kWyB * K);
        float * M_buf = (float *) (K_buf + hnc * (kWyM * K));
        float * G_chk = M_buf + hnc * (kWyB * kWyM);
        k_gdp_wy_prep_tc<<<dim3(H, Nc), 128, 0, s>>>(qkv, ld, db, ld_db, a_log, dt_bias, H, Nc, W_buf, U_buf,
                                                     Q_buf, K_buf, M_buf, G_chk);
        k_gdp_wy_state_tc<<<dim3(H, V / 16), 128, 0, s>>>(W_buf, U_buf, Q_buf, K_buf, M_buf, G_chk, state, out, H, Nc);
        if (T > T_wy) {
            k_gdp_rec_warp<128, 3, 8><<<dim3(H, V / 8), 32, 0, s>>>(
                qkv + (int64_t) T_wy * ld, ld, db + (int64_t) T_wy * ld_db, ld_db, a_log, dt_bias, nullptr, nullptr,
                state, nullptr, out + (int64_t) T_wy * H * V, T - T_wy, H, V);
        }
        check_launch("chonk_gdp_rec_wy");
        return;
    }
    if (T > 16) {
        k_gdp_rec_block<128, 3><<<dim3(H, V / 8), 128, 0, s>>>(qkv, ld, db, ld_db, a_log, dt_bias, nullptr, nullptr, state,
                                                               state_hist, out, T, H, V);
    } else {
        k_gdp_rec_warp<128, 3, 8><<<dim3(H, V / 8), 32, 0, s>>>(qkv, ld, db, ld_db, a_log, dt_bias, nullptr, nullptr, state,
                                                                state_hist, out, T, H, V);
    }
    check_launch("chonk_gdp_rec_fused");
}

void chonk_gated_norm(const float * o, const float * z, int64_t ldz, const float * w, float * y, int T, int H, int V,
                      float eps, cudaStream_t s, ActQ8 * aq, half * yh) {
    if (T <= 0) return;
    if (V == 64) {
        ActQ8 q{};
        if (aq) { aq->T = T; aq->cols = aq->cols_pad = (int64_t) H * V; q = *aq; }
        k_gated_norm_out<<<dim3(T, H), 64, 0, s>>>(o, z, ldz, w, y, q, yh, H, V, eps);
        check_launch("chonk_gated_norm");
        return;
    }
    k_gated_norm_generic<<<dim3(T, H), V, 0, s>>>(o, z, ldz, w, y, H, V, eps);
    check_launch("chonk_gated_norm");
}

void chonk_relu2c(float * x, int64_t ld, int T, int n, float c, cudaStream_t s) {
    if (T <= 0) return;
    k_relu2c<<<dim3(std::min((n + 255) / 256, 64), T), 256, 0, s>>>(x, ld, n, c);
    check_launch("chonk_relu2c");
}

void chonk_relu2c_out(const float * x, int64_t ld, int T, int n, float c, ActQ8 * aq, half * yh, cudaStream_t s) {
    if (T <= 0) return;
    if (aq) {
        aq->T = T;
        aq->cols = n;
        aq->cols_pad = (n + 31) / 32 * 32;
        const int nblk = (int) (T * (aq->cols_pad / 32));
        k_relu2c_quant<<<(nblk * 32 + 255) / 256, 256, 0, s>>>(x, ld, n, c, *aq, nblk);
    } else if (yh) {
        k_relu2c_f16<<<dim3(std::min(((n >> 2) + 255) / 256, 64), T), 256, 0, s>>>(x, ld, n, c, yh);
    }
    check_launch("chonk_relu2c_out");
}

void chonk_kv_store(const float * k, const float * v, int64_t ld, half * K, half * V, const int * pos0_dev, int pos0,
                    int T, int D, cudaStream_t s) {
    if (T <= 0) return;
    k_kv_store<<<T, 256, 0, s>>>(k, v, ld, K, V, pos0_dev, pos0, D);
    check_launch("chonk_kv_store");
}

void chonk_mqa_kv_ik_store(const float * kv_ik, int64_t ld, half * K, half * V, half * IK, const float * ik_w,
                           const float * ik_b, float idx_eps, const int * pos0_dev, int pos0, int T, int D, int ID,
                           cudaStream_t s) {
    if (T <= 0) return;
    if (D == 256 && (!IK || ID == 128)) {
        k_mqa_kv_ik_store<<<T, 256, 0, s>>>(kv_ik, ld, K, V, IK, ik_w, ik_b, idx_eps, pos0_dev, pos0, D, ID, chonk_q8());
        check_launch("chonk_mqa_kv_ik_store");
        return;
    }
    if (chonk_q8()) throw std::runtime_error("Q8 store needs D=256 and ID=128 when indexed");
    if (K && V) chonk_kv_store(kv_ik, kv_ik + D, ld, K, V, pos0_dev, pos0, T, D, s);
}

size_t chonk_moe_plan_ints(int P, int n_exp) { return 1 + (size_t) n_exp * 3 + 1 + (size_t) P * 3; }
int chonk_moe_tc_max_blocks(int P, int n_exp) { return P / kChonkTcTile + n_exp; }

void chonk_moe(const ChonkMoe & a, cudaStream_t s) {
    const int P = a.T * a.k;
    if (a.T <= 0) return;
    if (a.n_exp > 512 || a.k > 32) throw std::runtime_error("chonk_moe: at most 512 experts, 32 per token");

    // ---- Prefill path: Tensor-Core R-layout MXFP4 (T > kMaxGemvRows)
    static const bool tc_off = getenv("BNK_CHONK_MOE_TC") && atoi(getenv("BNK_CHONK_MOE_TC")) == 0;
    if (!tc_off && a.T > kMaxGemvRows && a.up_layout == 1 && a.down_layout == 1 && a.xh && a.hh && a.dh &&
        a.L % 128 == 0 && a.F % 128 == 0) {
        k_route<16><<<(a.T + 7) / 8, 256, 0, s>>>(a.logits, a.bias, a.T, a.n_exp, a.k, a.w_scale, a.ids, a.w);
        f32_to_f16(a.x, a.xh, (int64_t) a.T * a.L, s);
        const ROff ro_up{a.up_off[0], a.up_off[1], a.up_off[2], a.up_off[3], a.up_off[4]};
        const ROff ro_dn{a.down_off[0], a.down_off[1], a.down_off[2], a.down_off[3], a.down_off[4]};
        static const int force_tile = getenv("BNK_CHONK_MOE_TILE") ? atoi(getenv("BNK_CHONK_MOE_TILE")) : 0;
        static const int force_rg = getenv("BNK_CHONK_MOE_RG") ? atoi(getenv("BNK_CHONK_MOE_RG")) : 0;
        const bool wide_tile = force_tile ? (force_tile == 64) : (P >= 28 * a.n_exp);
        const int rg = force_rg ? force_rg : 2;
        if (wide_tile) {
            const int nb_max = std::min(a.max_blocks, P / 64 + a.n_exp);
            k_chonk_tc_plan<64><<<1, 1024, 0, s>>>(a.ids, P, a.k, a.n_exp, a.up, (size_t) a.F * a.up_rb,
                                                   a.down, (size_t) a.L * a.down_rb, a.perm, a.inv,
                                                   a.items_up, a.items_dn, a.blocks, nb_max);
            if (rg == 1) {
                static bool carved = false;
                if (!carved) {
                    cudaFuncSetAttribute(k_chonk_moe_tc<64, 1, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    cudaFuncSetAttribute(k_chonk_moe_tc<64, 1, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    carved = true;
                }
                k_chonk_moe_tc<64, 1, true><<<dim3(a.F / 64, nb_max), 256, 0, s>>>(
                    a.items_up, a.blocks, a.up_rb, a.F, a.L, a.xh, a.L, a.perm, a.hh, a.F, ro_up, a.clamp);
                k_chonk_moe_tc<64, 1, false><<<dim3(a.L / 64, nb_max), 256, 0, s>>>(
                    a.items_dn, a.blocks, a.down_rb, a.L, a.F, a.hh, a.F, nullptr, a.dh, a.L, ro_dn, a.clamp);
            } else {
                k_chonk_moe_tc<64, 2, true><<<dim3(a.F / 128, nb_max), 256, 0, s>>>(
                    a.items_up, a.blocks, a.up_rb, a.F, a.L, a.xh, a.L, a.perm, a.hh, a.F, ro_up, a.clamp);
                k_chonk_moe_tc<64, 2, false><<<dim3(a.L / 128, nb_max), 256, 0, s>>>(
                    a.items_dn, a.blocks, a.down_rb, a.L, a.F, a.hh, a.F, nullptr, a.dh, a.L, ro_dn, a.clamp);
            }
        } else {
            const int nb_max = std::min(a.max_blocks, P / 32 + a.n_exp);
            k_chonk_tc_plan<32><<<1, 1024, 0, s>>>(a.ids, P, a.k, a.n_exp, a.up, (size_t) a.F * a.up_rb,
                                                   a.down, (size_t) a.L * a.down_rb, a.perm, a.inv,
                                                   a.items_up, a.items_dn, a.blocks, nb_max);
            if (rg == 1) {
                k_chonk_moe_tc<32, 1, true><<<dim3(a.F / 64, nb_max), 256, 0, s>>>(
                    a.items_up, a.blocks, a.up_rb, a.F, a.L, a.xh, a.L, a.perm, a.hh, a.F, ro_up, a.clamp);
                k_chonk_moe_tc<32, 1, false><<<dim3(a.L / 64, nb_max), 256, 0, s>>>(
                    a.items_dn, a.blocks, a.down_rb, a.L, a.F, a.hh, a.F, nullptr, a.dh, a.L, ro_dn, a.clamp);
            } else {
                k_chonk_moe_tc<32, 2, true><<<dim3(a.F / 128, nb_max), 256, 0, s>>>(
                    a.items_up, a.blocks, a.up_rb, a.F, a.L, a.xh, a.L, a.perm, a.hh, a.F, ro_up, a.clamp);
                k_chonk_moe_tc<32, 2, false><<<dim3(a.L / 128, nb_max), 256, 0, s>>>(
                    a.items_dn, a.blocks, a.down_rb, a.L, a.F, a.hh, a.F, nullptr, a.dh, a.L, ro_dn, a.clamp);
            }
        }
        k_moe_tc_sum_rmsnorm<<<a.T, 192, 0, s>>>(a.dh, a.inv, a.w, a.k, a.L, a.lat_norm, a.eps, a.out, a.out_h);
        check_launch("chonk_moe_tc");
        return;
    }

    // ---- Decode path: R-layout MXFP4 fused kernels (T <= kMaxGemvRows, L = 768, F = 4096)
    if (a.T <= kMaxGemvRows && a.up_layout == 1 && a.down_layout == 1 && a.L == 768 && a.F % 256 == 0) {
        ActQ8 aq_in{};
        if (a.out_aq) {
            aq_in.q = a.out_aq->q;
            aq_in.d = a.out_aq->d;
        } else {
            aq_in.q = a.q + (size_t) P * a.F;
            aq_in.d = a.qd + (size_t) P * (a.F / 32);
        }
        aq_in.T = a.T;
        aq_in.cols = aq_in.cols_pad = a.L;
        if (a.T == 1) {
            k_route_quant_t1_fast<<<1, 256, 0, s>>>(a.logits, a.bias, a.n_exp, a.k, a.w_scale, a.ids, a.w,
                                                    a.x, a.L, aq_in.q, aq_in.d);
            if (a.F == 4096) {
                const ROff ro_up{a.up_off[0], a.up_off[1], a.up_off[2], a.up_off[3], a.up_off[4]};
                const ROff ro_dn{a.down_off[0], a.down_off[1], a.down_off[2], a.down_off[3], a.down_off[4]};
                k_egemv_up_r_t1<<<dim3(a.F / 64, a.k), 64, 0, s>>>(a.ids, aq_in.q, aq_in.d, a.up, a.up_rb, ro_up,
                                                                   a.F, a.clamp, a.q, a.qd);
                k_egemv_down_r_t1<<<dim3(a.L / 8, a.k), 128, 0, s>>>(a.ids, a.q, a.qd, a.down, a.down_rb, ro_dn,
                                                                     a.L, a.y);
                ActQ8 oaq{};
                if (a.out_aq) { a.out_aq->T = 1; a.out_aq->cols = a.out_aq->cols_pad = a.L; oaq = *a.out_aq; }
                k_moe_sum_rmsnorm_quant<true><<<1, 192, 0, s>>>(a.plan, P, a.n_exp, a.w, a.y, a.k, a.L, a.lat_norm,
                                                                a.eps, a.out, oaq);
            } else {
                launch_moe_dec_r<1, true>(a, P, a.k, aq_in, s);
            }
        } else {
            k_route_plan_quant<16><<<1, 256, 0, s>>>(a.logits, a.bias, a.T, a.n_exp, a.k, a.w_scale, a.ids, a.w, a.plan,
                                                     a.x, a.L, aq_in.q, aq_in.d);
            const int groups = std::min(P, a.n_exp);
            if (a.T == 2) launch_moe_dec_r<2, false>(a, P, groups, aq_in, s);
            else launch_moe_dec_r<4, false>(a, P, groups, aq_in, s);
        }
        check_launch("chonk_moe_dec");
        return;
    }

    // ---- Fallback ggml path
    k_route<16><<<(a.T + 7) / 8, 256, 0, s>>>(a.logits, a.bias, a.T, a.n_exp, a.k, a.w_scale, a.ids, a.w);
    k_plan<<<1, 1024, 0, s>>>(a.ids, a.w, P, a.k, a.n_exp, a.plan);
    ActQ8 aq{};
    aq.q = a.q;
    aq.d = a.qd;
    const int groups = std::min(P, a.n_exp);
    quantize_act(a.x, a.L, a.T, a.L, aq, s);
    if (a.T == 1) egemv_ggml_nt<1>(a.plan, P, a.n_exp, aq, false, a.L, a.up, a.up_rb, a.F, a.h, groups, s);
    else if (a.T == 2) egemv_ggml_nt<2>(a.plan, P, a.n_exp, aq, false, a.L, a.up, a.up_rb, a.F, a.h, groups, s);
    else egemv_ggml_nt<4>(a.plan, P, a.n_exp, aq, false, a.L, a.up, a.up_rb, a.F, a.h, groups, s);
    k_relu2c_w<<<dim3((a.F + 255) / 256, P), 256, 0, s>>>(a.plan, P, a.n_exp, a.h, a.F, a.clamp);
    quantize_act(a.h, a.F, P, a.F, aq, s);
    if (a.T == 1) egemv_ggml_nt<1>(a.plan, P, a.n_exp, aq, true, a.F, a.down, a.down_rb, a.L, a.y, groups, s);
    else if (a.T == 2) egemv_ggml_nt<2>(a.plan, P, a.n_exp, aq, true, a.F, a.down, a.down_rb, a.L, a.y, groups, s);
    else egemv_ggml_nt<4>(a.plan, P, a.n_exp, aq, true, a.F, a.down, a.down_rb, a.L, a.y, groups, s);
    k_sum<<<dim3((a.L + 255) / 256, a.T), 256, 0, s>>>(a.plan, P, a.n_exp, a.y, a.k, a.L, a.out);
    check_launch("chonk_moe");
}

void chonk_moe_routing(const ChonkMoe & a, int32_t * ids_host, float * w_host, cudaStream_t s) {
    cudaMemcpyAsync(ids_host, a.ids, (size_t) a.T * a.k * 4, cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(w_host, a.w, (size_t) a.T * a.k * 4, cudaMemcpyDeviceToHost, s);
    cudaStreamSynchronize(s);
}

// ------------------------------------------------------------------------------------------------ hybrid offload kernels
// Cached-slot R-layout MXFP4 Up GEMV + fused relu2c + int8 quant (skips non-resident experts where d_slot_of[e] < 0)
template <int NT, bool DIRECT>
__global__ void __launch_bounds__(128) k_egemv_up_r_cached(const int32_t * __restrict__ ids, const int32_t * __restrict__ pbuf,
                                                           int P, int n_exp, const int8_t * __restrict__ xq,
                                                           const float * __restrict__ xd, int64_t cols_pad, int cols,
                                                           const uint8_t * __restrict__ vram_buf, size_t blob_bytes,
                                                           const int32_t * __restrict__ d_slot_of,
                                                           size_t row_bytes, ROff ro, int rows_e, float clamp,
                                                           int8_t * __restrict__ out_q, float * __restrict__ out_d) {
    extern __shared__ int32_t sm[];
    const int nsb = cols >> 5;
    int32_t * sq = sm;
    float * sd = (float *) (sq + NT * (cols >> 2));
    float * sout = sd + NT * nsb;
    const int u = blockIdx.y;
    int e, s0, n;
    Plan pl{};
    if constexpr (DIRECT) {
        e = ids[u];
        s0 = u;
        n = 1;
    } else {
        pl = plan_of((int32_t *) pbuf, P, n_exp);
        if (u >= *pl.n_u) return;
        e = pl.expert[u];
        s0 = pl.start[u];
        n = pl.start[u + 1] - s0;
    }
    const int vslot = d_slot_of[e];
    if (vslot < 0) return;
    const uint8_t * W_exp = vram_buf + (size_t) vslot * blob_bytes;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int sub = lane & 7, row_in_w = lane >> 3;
    const int r0_warp = (blockIdx.x * 4 + warp) * 32;
    if (r0_warp >= rows_e) return;
    const int out_nb = rows_e >> 5;
    for (int g = 0; g < n; g += NT) {
        const int m = min(NT, n - g);
        if (m == 1 && cols == 768) {
            const int src = DIRECT ? 0 : pl.tok[s0 + g];
            const int8_t * xr = xq + (size_t) src * cols_pad;
            const float * xdr = xd + (size_t) src * (cols_pad >> 5);
            int4 xa0[3], xa1[3];
            float xds[3];
#pragma unroll
            for (int t = 0; t < 3; ++t) {
                const int sb = sub + 8 * t;
                const int4 * xp = (const int4 *) (xr + sb * 32);
                xa0[t] = __ldg(xp);
                xa1[t] = __ldg(xp + 1);
                xds[t] = __ldg(xdr + sb);
            }
            for (int rr = 0; rr < 8; ++rr) {
                const uint8_t * row = W_exp + (size_t) (r0_warp + rr * 4 + row_in_w) * row_bytes;
                float acc = 0.f;
#pragma unroll
                for (int t = 0; t < 3; ++t) {
                    const int sb = sub + 8 * t;
                    const uint4 qv = __ldg((const uint4 *) (row + ro.a + 16 * sb));
                    const float d0 = e8m0h(__ldg(row + ro.b + sb));
                    const uint32_t xw[4] = {qv.x, qv.y, qv.z, qv.w};
                    int uw[8];
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const int2 v = lut16_fp4(xw[k]);
                        uw[k] = v.x;
                        uw[4 + k] = v.y;
                    }
                    const int4 a = xa0[t], b = xa1[t];
                    int s = __dp4a(uw[0], a.x, 0);
                    s = __dp4a(uw[1], a.y, s);
                    s = __dp4a(uw[2], a.z, s);
                    s = __dp4a(uw[3], a.w, s);
                    s = __dp4a(uw[4], b.x, s);
                    s = __dp4a(uw[5], b.y, s);
                    s = __dp4a(uw[6], b.z, s);
                    s = __dp4a(uw[7], b.w, s);
                    acc += d0 * (float) s * xds[t];
                }
                acc += __shfl_xor_sync(0xffffffffu, acc, 4);
                acc += __shfl_xor_sync(0xffffffffu, acc, 2);
                acc += __shfl_xor_sync(0xffffffffu, acc, 1);
                if (sub == 0) sout[(warp * NT) * 32 + rr * 4 + row_in_w] = acc;
            }
            __syncwarp();
            const float v = relu2c(sout[(warp * NT) * 32 + lane], clamp);
            float amax = v;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const float dd = amax / 127.f;
            const float id = dd > 0.f ? 1.f / dd : 0.f;
            const int slot = s0 + g;
            out_q[(size_t) slot * rows_e + r0_warp + lane] = (int8_t) __float2int_rn(v * id);
            if (lane == 0) out_d[(size_t) slot * out_nb + (r0_warp >> 5)] = dd;
            continue;
        }
        if (g > 0) __syncthreads();
        for (int i = 0; i < m; ++i) {
            const int src = DIRECT ? 0 : pl.tok[s0 + g + i];
            const int32_t * qr = (const int32_t *) (xq + (size_t) src * cols_pad);
            for (int c = threadIdx.x; c < (cols >> 2); c += 128) sq[i * (cols >> 2) + c] = qr[c];
            for (int c = threadIdx.x; c < nsb; c += 128) sd[i * nsb + c] = xd[(size_t) src * (cols_pad >> 5) + c];
        }
        __syncthreads();
        for (int rr = 0; rr < 8; ++rr) {
            const uint8_t * row = W_exp + (size_t) (r0_warp + rr * 4 + row_in_w) * row_bytes;
            float acc[NT];
#pragma unroll
            for (int i = 0; i < NT; ++i) acc[i] = 0.f;
#pragma unroll
            for (int t = 0; t < 3; ++t) {
                const int sb = sub + 8 * t;
                const uint4 qv = __ldg((const uint4 *) (row + ro.a + 16 * sb));
                const float d0 = e8m0h(__ldg(row + ro.b + sb));
                const uint32_t xw[4] = {qv.x, qv.y, qv.z, qv.w};
                int uw[8];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int2 v = lut16_fp4(xw[k]);
                    uw[k] = v.x;
                    uw[4 + k] = v.y;
                }
#pragma unroll
                for (int i = 0; i < NT; ++i) {
                    if (i >= m) break;
                    const int4 * xa = (const int4 *) (sq + i * (cols >> 2) + sb * 8);
                    const int4 a = xa[0], b = xa[1];
                    int s = __dp4a(uw[0], a.x, 0);
                    s = __dp4a(uw[1], a.y, s);
                    s = __dp4a(uw[2], a.z, s);
                    s = __dp4a(uw[3], a.w, s);
                    s = __dp4a(uw[4], b.x, s);
                    s = __dp4a(uw[5], b.y, s);
                    s = __dp4a(uw[6], b.z, s);
                    s = __dp4a(uw[7], b.w, s);
                    acc[i] += d0 * (float) s * sd[i * nsb + sb];
                }
            }
#pragma unroll
            for (int i = 0; i < NT; ++i) {
                if (i >= m) break;
                float v = acc[i];
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                if (sub == 0) sout[(warp * NT + i) * 32 + rr * 4 + row_in_w] = v;
            }
        }
        __syncwarp();
        for (int i = 0; i < m; ++i) {
            const float v = relu2c(sout[(warp * NT + i) * 32 + lane], clamp);
            float amax = v;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const float dd = amax / 127.f;
            const float id = dd > 0.f ? 1.f / dd : 0.f;
            const int slot = s0 + g + i;
            out_q[(size_t) slot * rows_e + r0_warp + lane] = (int8_t) __float2int_rn(v * id);
            if (lane == 0) out_d[(size_t) slot * out_nb + (r0_warp >> 5)] = dd;
        }
    }
}

template <int NT, bool DIRECT>
__global__ void __launch_bounds__(128) k_egemv_down_r_cached(const int32_t * __restrict__ ids, const int32_t * __restrict__ pbuf,
                                                             int P, int n_exp, const int8_t * __restrict__ xq,
                                                             const float * __restrict__ xd, int64_t cols_pad, int cols,
                                                             const uint8_t * __restrict__ vram_buf, size_t blob_bytes,
                                                             size_t up_bytes, const int32_t * __restrict__ d_slot_of,
                                                             size_t row_bytes, ROff ro, int rows_e, float * __restrict__ y) {
    const int nsb = cols >> 5;
    const int xds_stride = (int) (cols_pad >> 5);
    const int u = blockIdx.y;
    int e, s0, n;
    Plan pl{};
    if constexpr (DIRECT) {
        e = ids[u];
        s0 = u;
        n = 1;
    } else {
        pl = plan_of((int32_t *) pbuf, P, n_exp);
        if (u >= *pl.n_u) return;
        e = pl.expert[u];
        s0 = pl.start[u];
        n = pl.start[u + 1] - s0;
    }
    const int vslot = d_slot_of[e];
    if (vslot < 0) return;
    const uint8_t * W_exp = vram_buf + (size_t) vslot * blob_bytes + up_bytes;
    const int lane = threadIdx.x & 31;
    const int r0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 4;
    if (r0 >= rows_e) return;
    for (int g = 0; g < n; g += NT) {
        const int m = min(NT, n - g);
        for (int rr = 0; rr < 4; ++rr) {
            const int r = r0 + rr;
            if (r >= rows_e) break;
            const uint8_t * row = W_exp + (size_t) r * row_bytes;
            float acc[NT];
#pragma unroll
            for (int i = 0; i < NT; ++i) acc[i] = 0.f;
            for (int sb = lane; sb < nsb; sb += 32) {
                const uint4 qv = __ldg((const uint4 *) (row + ro.a + 16 * sb));
                const float d0 = e8m0h(__ldg(row + ro.b + sb));
                const uint32_t xw[4] = {qv.x, qv.y, qv.z, qv.w};
                int uw[8];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int2 v = lut16_fp4(xw[k]);
                    uw[k] = v.x;
                    uw[4 + k] = v.y;
                }
#pragma unroll
                for (int i = 0; i < NT; ++i) {
                    if (i >= m) break;
                    const int src = s0 + g + i;
                    const int4 * xp = (const int4 *) (xq + (size_t) src * cols_pad + sb * 32);
                    const int4 a = __ldg(xp), b = __ldg(xp + 1);
                    int s = __dp4a(uw[0], a.x, 0);
                    s = __dp4a(uw[1], a.y, s);
                    s = __dp4a(uw[2], a.z, s);
                    s = __dp4a(uw[3], a.w, s);
                    s = __dp4a(uw[4], b.x, s);
                    s = __dp4a(uw[5], b.y, s);
                    s = __dp4a(uw[6], b.z, s);
                    s = __dp4a(uw[7], b.w, s);
                    acc[i] += d0 * (float) s * __ldg(xd + (size_t) src * xds_stride + sb);
                }
            }
#pragma unroll
            for (int i = 0; i < NT; ++i) {
                if (i >= m) break;
                const float v = wsum(acc[i]);
                if (lane == 0) y[(size_t) (s0 + g + i) * rows_e + r] = v;
            }
        }
    }
}

template <bool DIRECT>
__global__ void __launch_bounds__(192) k_moe_sum_offload_rmsnorm_quant(
    const int32_t * __restrict__ pbuf, int P, int n_exp, const int32_t * __restrict__ ids,
    const float * __restrict__ w, const float * __restrict__ y, const int32_t * __restrict__ d_slot_of,
    const float * __restrict__ d_cpu_out, int k, int L, const float * __restrict__ lat_norm, float eps,
    float * __restrict__ out_f32, ActQ8 aq) {
    __shared__ float sh[8];
    const int t = blockIdx.x, tid = threadIdx.x;
    const int lane = tid & 31, wp = tid >> 5;
    Plan pl{};
    if constexpr (!DIRECT) pl = plan_of((int32_t *) pbuf, P, n_exp);
    float4 acc = d_cpu_out ? ((const float4 *) (d_cpu_out + (size_t) t * L))[tid] : make_float4(0.f, 0.f, 0.f, 0.f);
    for (int j = 0; j < k; ++j) {
        const int e = ids[t * k + j];
        if (d_slot_of[e] < 0) continue;
        const int slot = DIRECT ? j : pl.pair_slot[t * k + j];
        const float wt = w[t * k + j];
        const float4 v = ((const float4 *) (y + (size_t) slot * L))[tid];
        acc.x += wt * v.x;
        acc.y += wt * v.y;
        acc.z += wt * v.z;
        acc.w += wt * v.w;
    }
    if (lat_norm) {
        float ss = acc.x * acc.x + acc.y * acc.y + acc.z * acc.z + acc.w * acc.w;
        ss = wsum(ss);
        if (lane == 0) sh[wp] = ss;
        __syncthreads();
        const float tot = sh[0] + sh[1] + sh[2] + sh[3] + sh[4] + sh[5];
        const float inv = rsqrtf(tot / (float) L + eps);
        const float4 g = ((const float4 *) lat_norm)[tid];
        acc = make_float4(acc.x * inv * g.x, acc.y * inv * g.y, acc.z * inv * g.z, acc.w * inv * g.w);
    }
    if (out_f32) ((float4 *) (out_f32 + (size_t) t * L))[tid] = acc;
    if (aq.q) quant4_store(acc, (int64_t) t * L + tid * 4, aq);
    else if (aq.h) ((uint2 *) (aq.h + (int64_t) t * L))[tid] = f4_to_h4(acc);
}

template <int NT, bool DIRECT>
static void launch_moe_offload_hits(const ChonkMoe & a, int P, int groups, const ActQ8 & aq_in,
                                    const uint8_t * vram_buf, size_t blob_bytes, size_t up_bytes,
                                    const int32_t * d_slot_of, cudaStream_t s) {
    const ROff ro_up{a.up_off[0], a.up_off[1], a.up_off[2], a.up_off[3], a.up_off[4]};
    const ROff ro_dn{a.down_off[0], a.down_off[1], a.down_off[2], a.down_off[3], a.down_off[4]};
    const size_t sh_up = (size_t) NT * a.L + (size_t) NT * (a.L / 32) * 4 + (size_t) 4 * NT * 32 * 4;
    const dim3 g_up((a.F + 127) / 128, groups);
    k_egemv_up_r_cached<NT, DIRECT><<<g_up, 128, sh_up, s>>>(a.ids, a.plan, P, a.n_exp, aq_in.q, aq_in.d, aq_in.cols_pad,
                                                             a.L, vram_buf, blob_bytes, d_slot_of, a.up_rb, ro_up,
                                                             a.F, a.clamp, a.q, a.qd);
    const dim3 g_dn((a.L + 15) / 16, groups);
    k_egemv_down_r_cached<NT, DIRECT><<<g_dn, 128, 0, s>>>(a.ids, a.plan, P, a.n_exp, a.q, a.qd, a.F, a.F,
                                                           vram_buf, blob_bytes, up_bytes, d_slot_of, a.down_rb, ro_dn,
                                                           a.L, a.y);
}

void chonk_moe_offload_start(const ChonkMoe & a, const uint8_t * vram_buf, size_t blob_bytes, size_t up_bytes,
                             const int32_t * d_slot_of, int32_t * h_ids, float * h_w, float * h_lat,
                             cudaEvent_t ev_route, cudaStream_t s) {
    const int P = a.T * a.k;
    if (a.T <= 0) return;
    if (a.L != 768 || a.F % 256 != 0 || a.n_exp > 512)
        throw std::runtime_error("chonk_moe_offload_start: unsupported MoE dimensions");
    ActQ8 aq_in{};
    if (a.out_aq) {
        aq_in.q = a.out_aq->q;
        aq_in.d = a.out_aq->d;
    } else {
        aq_in.q = a.q + (size_t) P * a.F;
        aq_in.d = a.qd + (size_t) P * (a.F / 32);
    }
    aq_in.T = a.T;
    aq_in.cols = aq_in.cols_pad = a.L;
    if (a.T == 1) {
        k_route_quant_t1_fast<<<1, 256, 0, s>>>(a.logits, a.bias, a.n_exp, a.k, a.w_scale, a.ids, a.w,
                                                a.x, a.L, aq_in.q, aq_in.d);
    } else {
        k_route_plan_quant<16><<<1, 256, 0, s>>>(a.logits, a.bias, a.T, a.n_exp, a.k, a.w_scale, a.ids, a.w, a.plan,
                                                 a.x, a.L, aq_in.q, aq_in.d);
    }
    cudaMemcpyAsync(h_ids, a.ids, (size_t) P * sizeof(int32_t), cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(h_w, a.w, (size_t) P * sizeof(float), cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(h_lat, a.x, (size_t) a.T * a.L * sizeof(float), cudaMemcpyDeviceToHost, s);
    cudaEventRecord(ev_route, s);
    if (vram_buf) {
        if (a.T == 1) launch_moe_offload_hits<1, true>(a, P, a.k, aq_in, vram_buf, blob_bytes, up_bytes, d_slot_of, s);
        else if (a.T == 2) launch_moe_offload_hits<2, false>(a, P, std::min(P, a.n_exp), aq_in, vram_buf, blob_bytes, up_bytes, d_slot_of, s);
        else launch_moe_offload_hits<4, false>(a, P, std::min(P, a.n_exp), aq_in, vram_buf, blob_bytes, up_bytes, d_slot_of, s);
    }
    check_launch("chonk_moe_offload_start");
}

void chonk_moe_offload_combine(const ChonkMoe & a, const int32_t * d_slot_of, const float * d_cpu_out, cudaStream_t s) {
    const int P = a.T * a.k;
    if (a.T <= 0) return;
    ActQ8 oaq{};
    if (a.out_aq) {
        a.out_aq->T = a.T;
        a.out_aq->cols = a.out_aq->cols_pad = a.L;
        oaq = *a.out_aq;
        if (a.out_h) {
            oaq.q = nullptr;
            oaq.d = nullptr;
            oaq.h = a.out_h;
        }
    } else if (a.out_h) {
        oaq.h = a.out_h;
    }
    if (a.T == 1) {
        k_moe_sum_offload_rmsnorm_quant<true><<<1, 192, 0, s>>>(a.plan, P, a.n_exp, a.ids, a.w, a.y, d_slot_of,
                                                                d_cpu_out, a.k, a.L, a.lat_norm, a.eps, a.out, oaq);
    } else {
        k_moe_sum_offload_rmsnorm_quant<false><<<a.T, 192, 0, s>>>(a.plan, P, a.n_exp, a.ids, a.w, a.y, d_slot_of,
                                                                   d_cpu_out, a.k, a.L, a.lat_norm, a.eps, a.out, oaq);
    }
    check_launch("chonk_moe_offload_combine");
}

void chonk_moe_tc_route(const ChonkMoe & a, int32_t * h_ids, cudaStream_t s) {
    if (a.T <= 0) return;
    const int P = a.T * a.k;
    k_route<16><<<(a.T + 7) / 8, 256, 0, s>>>(a.logits, a.bias, a.T, a.n_exp, a.k, a.w_scale, a.ids, a.w);
    f32_to_f16(a.x, a.xh, (int64_t) a.T * a.L, s);
    cudaMemcpyAsync(h_ids, a.ids, (size_t) P * sizeof(int32_t), cudaMemcpyDeviceToHost, s);
    check_launch("chonk_moe_tc_route");
}

void chonk_moe_tc_wave(const ChonkMoe & a, int n_blocks, bool wide_tile, cudaStream_t s) {
    if (n_blocks <= 0) return;
    const ROff ro_up{a.up_off[0], a.up_off[1], a.up_off[2], a.up_off[3], a.up_off[4]};
    const ROff ro_dn{a.down_off[0], a.down_off[1], a.down_off[2], a.down_off[3], a.down_off[4]};
    if (wide_tile) {
        k_chonk_moe_tc<64, 2, true><<<dim3(a.F / 128, n_blocks), 256, 0, s>>>(
            a.items_up, a.blocks, a.up_rb, a.F, a.L, a.xh, a.L, a.perm, a.hh, a.F, ro_up, a.clamp);
        k_chonk_moe_tc<64, 2, false><<<dim3(a.L / 128, n_blocks), 256, 0, s>>>(
            a.items_dn, a.blocks, a.down_rb, a.L, a.F, a.hh, a.F, nullptr, a.dh, a.L, ro_dn, a.clamp);
    } else {
        k_chonk_moe_tc<32, 2, true><<<dim3(a.F / 128, n_blocks), 256, 0, s>>>(
            a.items_up, a.blocks, a.up_rb, a.F, a.L, a.xh, a.L, a.perm, a.hh, a.F, ro_up, a.clamp);
        k_chonk_moe_tc<32, 2, false><<<dim3(a.L / 128, n_blocks), 256, 0, s>>>(
            a.items_dn, a.blocks, a.down_rb, a.L, a.F, a.hh, a.F, nullptr, a.dh, a.L, ro_dn, a.clamp);
    }
    check_launch("chonk_moe_tc_wave");
}

void chonk_moe_tc_finish(const ChonkMoe & a, cudaStream_t s) {
    if (a.T <= 0) return;
    k_moe_tc_sum_rmsnorm<<<a.T, 192, 0, s>>>(a.dh, a.inv, a.w, a.k, a.L, a.lat_norm, a.eps, a.out, a.out_h);
    check_launch("chonk_moe_tc_finish");
}

}  // namespace bnk
