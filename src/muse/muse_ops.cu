#include "muse/muse_ops.h"
#include "kernels/bnkv.h"

#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "core/util.h"
#include "dense/dense_dflash_ops.h"
#include "dense/dense_ops.h"
#include "kernels/actq.cuh"
#include "kernels/gemm.h"
#include "kernels/kvq.cuh"
#include "kernels/mma.cuh"
#include "kernels/ops.h"

namespace bnk {

namespace {

constexpr int kD128 = 128;
constexpr int kRows = 8;
constexpr int kKeys = 32;
constexpr int kKS = kD128 + 8;   // K/V tile row stride (halves): bank-conflict-free 16-byte loads
constexpr float kLog2e = 1.4426950408889634f;

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

__device__ __forceinline__ float bsum(float v, float * sh) {
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    v = wsum(v);
    __syncthreads();
    if (lane == 0) sh[wid] = v;
    __syncthreads();
    const int nw = (blockDim.x + 31) >> 5;
    v = threadIdx.x < nw ? sh[threadIdx.x] : 0.f;
    if (wid == 0) v = wsum(v);
    if (threadIdx.x == 0) sh[0] = v;
    __syncthreads();
    return sh[0];
}

__device__ __forceinline__ float sigmoid_(float x) { return 1.f / (1.f + __expf(-x)); }

__device__ __forceinline__ float4 load_h4(const half * p) {
    const uint2 raw = *(const uint2 *) p;
    const float2 a = __half22float2(*(const half2 *) &raw.x);
    const float2 b = __half22float2(*(const half2 *) &raw.y);
    return make_float4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ void store_h4(half * p, float4 v) {
    uint2 raw;
    const half2 a = __floats2half2_rn(fminf(fmaxf(v.x, -65504.f), 65504.f), fminf(fmaxf(v.y, -65504.f), 65504.f));
    const half2 b = __floats2half2_rn(fminf(fmaxf(v.z, -65504.f), 65504.f), fminf(fmaxf(v.w, -65504.f), 65504.f));
    raw.x = *(const uint32_t *) &a;
    raw.y = *(const uint32_t *) &b;
    *(uint2 *) p = raw;
}

// ------------------------------------------------------------------------------------------------ RMSNorm & Fused Post/Pre-Norm
// OUT_MODE: 0 = f32 only, 1 = f32 + ActQ8, 2 = f16 only
template <int P, int OUT_MODE>
__global__ void muse_rmsnorm_v_k(const float * __restrict__ x, const float * __restrict__ w, float * __restrict__ y,
                                 half * __restrict__ y16, int n, float eps, ActQ8 q) {
    __shared__ float sh[32];
    const int r = blockIdx.x, n4 = n / 4;
    const float4 * xr = (const float4 *) (x + (int64_t) r * n);
    float4 v[P];
    float ss = 0.f;
#pragma unroll
    for (int p = 0; p < P; ++p) {
        const int i = threadIdx.x + p * blockDim.x;
        v[p] = i < n4 ? xr[i] : make_float4(0.f, 0.f, 0.f, 0.f);
        ss += v[p].x * v[p].x + v[p].y * v[p].y + v[p].z * v[p].z + v[p].w * v[p].w;
    }
    ss = bsum(ss, sh);
    const float inv = rsqrtf(ss / (float) n + eps);
    const float4 * wr = w ? (const float4 *) w : nullptr;
    float4 * yr = y ? (float4 *) (y + (int64_t) r * n) : nullptr;
    half * y16r = y16 ? (y16 + (int64_t) r * n) : nullptr;
#pragma unroll
    for (int p = 0; p < P; ++p) {
        const int i = threadIdx.x + p * blockDim.x;
        if (i >= n4) continue;
        const float4 g = wr ? wr[i] : make_float4(1.f, 1.f, 1.f, 1.f);
        const float4 o = make_float4(v[p].x * inv * g.x, v[p].y * inv * g.y, v[p].z * inv * g.z, v[p].w * inv * g.w);
        if constexpr (OUT_MODE == 2) {
            store_h4(y16r + 4 * i, o);
        } else {
            yr[i] = o;
            if constexpr (OUT_MODE == 1) quant4_store(o, (int64_t) r * n + 4 * i, q);
        }
    }
}

// Fused initial embedding scaleless RMSNorm (in-place on res) + layer-0 pre-norm + ActQ8 (OUT_MODE=1) or FP16 (OUT_MODE=2).
template <int P, int OUT_MODE>
__global__ void muse_embd_norm_pre_k(float * __restrict__ res, const float * __restrict__ next_w,
                                     float * __restrict__ next_y, half * __restrict__ next_y16, int n, float eps,
                                     ActQ8 q) {
    __shared__ float sh[32];
    const int r = blockIdx.x, n4 = n / 4;
    float4 * rr = (float4 *) (res + (int64_t) r * n);
    float4 v[P];
    float ss1 = 0.f;
#pragma unroll
    for (int p = 0; p < P; ++p) {
        const int i = threadIdx.x + p * blockDim.x;
        v[p] = i < n4 ? rr[i] : make_float4(0.f, 0.f, 0.f, 0.f);
        ss1 += v[p].x * v[p].x + v[p].y * v[p].y + v[p].z * v[p].z + v[p].w * v[p].w;
    }
    ss1 = bsum(ss1, sh);
    const float inv1 = rsqrtf(ss1 / (float) n + eps);
    float ss2 = 0.f;
#pragma unroll
    for (int p = 0; p < P; ++p) {
        const int i = threadIdx.x + p * blockDim.x;
        if (i >= n4) continue;
        v[p] = make_float4(v[p].x * inv1, v[p].y * inv1, v[p].z * inv1, v[p].w * inv1);
        rr[i] = v[p];
        ss2 += v[p].x * v[p].x + v[p].y * v[p].y + v[p].z * v[p].z + v[p].w * v[p].w;
    }
    ss2 = bsum(ss2, sh);
    const float inv2 = rsqrtf(ss2 / (float) n + eps);
    const float4 * nw = (const float4 *) next_w;
    float4 * yr = next_y ? (float4 *) (next_y + (int64_t) r * n) : nullptr;
    half * y16r = next_y16 ? (next_y16 + (int64_t) r * n) : nullptr;
#pragma unroll
    for (int p = 0; p < P; ++p) {
        const int i = threadIdx.x + p * blockDim.x;
        if (i >= n4) continue;
        const float4 g = nw[i];
        const float4 o = make_float4(v[p].x * inv2 * g.x, v[p].y * inv2 * g.y, v[p].z * inv2 * g.z, v[p].w * inv2 * g.w);
        if constexpr (OUT_MODE == 2) {
            store_h4(y16r + 4 * i, o);
        } else {
            yr[i] = o;
            if constexpr (OUT_MODE == 1) quant4_store(o, (int64_t) r * n + 4 * i, q);
        }
    }
}

// Fused TP reduce + post-norm (eps1) + residual add + optional next pre-norm (eps2) + ActQ8 / FP16.
// PEER_MODE: 0 = x_f32 only, 1 = x_f32 + peer_f32, 2 = x_f32 + peer_f16, 3 = a16 + b16
// NEXT_MODE: 0 = none, 1 = f32 next_y, 2 = f32 next_y + ActQ8, 3 = f16 next_y16
template <int P, int PEER_MODE, int NEXT_MODE>
__global__ void muse_tp_post_pre_norm_k(float * __restrict__ res, const float * __restrict__ x,
                                        const float * __restrict__ peer_f32, const half * __restrict__ a16,
                                        const half * __restrict__ b16, const float * __restrict__ post_w,
                                        const float * __restrict__ next_w, float * __restrict__ next_y,
                                        half * __restrict__ next_y16, int n, float eps1, float eps2, ActQ8 q) {
    __shared__ float sh[32];
    const int r = blockIdx.x, n4 = n / 4;
    const int64_t base = (int64_t) r * n;
    const float4 * xr = x ? (const float4 *) (x + base) : nullptr;
    const float4 * pr = peer_f32 ? (const float4 *) (peer_f32 + base) : nullptr;
    const half * ar = a16 ? (a16 + base) : nullptr;
    const half * br = b16 ? (b16 + base) : nullptr;
    float4 v[P];
    float ss1 = 0.f;
#pragma unroll
    for (int p = 0; p < P; ++p) {
        const int i = threadIdx.x + p * blockDim.x;
        float4 val = make_float4(0.f, 0.f, 0.f, 0.f);
        if (i < n4) {
            if constexpr (PEER_MODE == 0) {
                val = xr[i];
            } else if constexpr (PEER_MODE == 1) {
                const float4 a = xr[i], b = pr[i];
                val = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
            } else if constexpr (PEER_MODE == 2) {
                const float4 a = xr[i], b = load_h4(br + 4 * i);
                val = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
            } else {
                const float4 a = load_h4(ar + 4 * i), b = load_h4(br + 4 * i);
                val = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
            }
        }
        v[p] = val;
        ss1 += val.x * val.x + val.y * val.y + val.z * val.z + val.w * val.w;
    }
    ss1 = bsum(ss1, sh);
    const float inv1 = rsqrtf(ss1 / (float) n + eps1);
    const float4 * pw = (const float4 *) post_w;
    float4 * rr = (float4 *) (res + base);
    float ss2 = 0.f;
#pragma unroll
    for (int p = 0; p < P; ++p) {
        const int i = threadIdx.x + p * blockDim.x;
        if (i >= n4) continue;
        const float4 g = pw[i];
        float4 dst = rr[i];
        dst.x += v[p].x * inv1 * g.x;
        dst.y += v[p].y * inv1 * g.y;
        dst.z += v[p].z * inv1 * g.z;
        dst.w += v[p].w * inv1 * g.w;
        rr[i] = dst;
        if constexpr (NEXT_MODE > 0) {
            v[p] = dst;
            ss2 += dst.x * dst.x + dst.y * dst.y + dst.z * dst.z + dst.w * dst.w;
        }
    }
    if constexpr (NEXT_MODE > 0) {
        ss2 = bsum(ss2, sh);
        const float inv2 = rsqrtf(ss2 / (float) n + eps2);
        const float4 * nw = (const float4 *) next_w;
        float4 * yr = next_y ? (float4 *) (next_y + base) : nullptr;
        half * y16r = next_y16 ? (next_y16 + base) : nullptr;
#pragma unroll
        for (int p = 0; p < P; ++p) {
            const int i = threadIdx.x + p * blockDim.x;
            if (i >= n4) continue;
            const float4 g = nw[i];
            const float4 o =
                make_float4(v[p].x * inv2 * g.x, v[p].y * inv2 * g.y, v[p].z * inv2 * g.z, v[p].w * inv2 * g.w);
            if constexpr (NEXT_MODE == 3) {
                store_h4(y16r + 4 * i, o);
            } else {
                yr[i] = o;
                if constexpr (NEXT_MODE == 2) quant4_store(o, base + 4 * i, q);
            }
        }
    }
}

__global__ void muse_post_norm_add_s_k(float * __restrict__ res, const float * __restrict__ x,
                                       const float * __restrict__ w, int n, float eps) {
    __shared__ float sh[32];
    const int r = blockIdx.x;
    const float * xr = x + (int64_t) r * n;
    float * rr = res + (int64_t) r * n;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xr[i] * xr[i];
    ss = bsum(ss, sh);
    const float inv = rsqrtf(ss / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) rr[i] += xr[i] * inv * w[i];
}

// ------------------------------------------------------------------------------------------------ QK-Norm + NORM RoPE + KV Store
template <int KVMODE>
__global__ void muse_qk_norm_rope_kv_k(float * __restrict__ q, const float * __restrict__ k, const float * __restrict__ v,
                                       const float * __restrict__ qn, const float * __restrict__ kn,
                                       half * __restrict__ kc, half * __restrict__ vc, int H, int Hkv, int D, int n_rot,
                                       float base, const int * __restrict__ pos0p, int ring, int use_rope, float eps) {
    __shared__ float sh[32];
    __shared__ float buf[256];
    const int pos0 = *pos0p;
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int i = threadIdx.x;
    const bool isq = h < H;
    const int hk = h - H;

    const float x = isq ? q[((int64_t) t * H + h) * D + i] : k[((int64_t) t * Hkv + hk) * D + i];
    const float ss = bsum(x * x, sh);
    const float y = x * rsqrtf(ss / (float) D + eps) * (isq ? qn[i] : kn[i]);

    float r = y;
    if (use_rope) {
        buf[i] = y;
        __syncthreads();
        if (i < n_rot) {
            const int p = i >> 1;
            const float theta = (float) (pos0 + t) * powf(base, -2.f * (float) p / (float) n_rot);
            float sn, cs;
            sincosf(theta, &sn, &cs);
            const float a = buf[2 * p], b = buf[2 * p + 1];
            r = (i & 1) ? (a * sn + b * cs) : (a * cs - b * sn);
        }
    }

    if (isq) {
        q[((int64_t) t * H + h) * D + i] = r;
    } else {
        const int cell = ring > 0 ? ((pos0 + t) % ring) : (pos0 + t);
        const int64_t row = (int64_t) cell * Hkv + hk;
        kv_store<KVMODE>(kc, row, D, i, r);
        kv_store<KVMODE>(vc, row, D, i, v[((int64_t) t * Hkv + hk) * D + i]);
    }
}

__global__ void muse_qk_norm_only_k(float * __restrict__ q, float * __restrict__ k, const float * __restrict__ qn,
                                    const float * __restrict__ kn, int H, int Hkv, int D, float eps) {
    __shared__ float sh[32];
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int i = threadIdx.x;
    const bool isq = h < H;
    const int hk = h - H;
    float * ptr = isq ? (q + ((int64_t) t * H + h) * D) : (k + ((int64_t) t * Hkv + hk) * D);
    const float x = ptr[i];
    const float ss = bsum(x * x, sh);
    ptr[i] = x * rsqrtf(ss / (float) D + eps) * (isq ? qn[i] : kn[i]);
}

// ------------------------------------------------------------------------------------------------ Tensor-Core D=128 Attention
struct Pos0 {
    int value;
    const int * dev;
    __device__ __forceinline__ int get() const { return dev ? *dev : value; }
};

// Block: 8 query rows x G warps (one query head per warp) of one KV head (or H_SPLIT sub-groups of a KV head).
// Supports SWA sliding window + ring indexing AND full linear causal attention, FP16 or Q8 KV, fused sigmoid(gate),
// optional direct FP16 output (out16 != nullptr when nsplit == 1).
template <int G, bool Q8, int H_SPLIT = 1>
__global__ void __launch_bounds__(32 * G) muse_attn_tc_k(
    const float * __restrict__ q, const half * __restrict__ kc, const half * __restrict__ vc,
    const float * __restrict__ gate, float * __restrict__ out, half * __restrict__ out16, float * __restrict__ part_o,
    float * __restrict__ part_ml, int N, int H, int Hkv, Pos0 p0, int window, int ring, float scale, int nsplit,
    int k_off = 0, int k_lim = 0) {
    __shared__ __align__(16) half ks[kKeys * kKS];
    __shared__ __align__(16) half vs[kKeys * kKS];
    __shared__ __align__(16) half ps[G][kRows * kKeys];
    constexpr int kThreads = 32 * G;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int qp = (lane >> 2) & 3, j = (lane & 3) | ((lane >> 4) << 2);
    const int hk = blockIdx.y / H_SPLIT;
    const int hsub = blockIdx.y % H_SPLIT;
    const int h = (hk * H_SPLIT + hsub) * G + warp;
    const int split = blockIdx.z;
    const int pos0 = p0.get();
    const int r0 = blockIdx.x * kRows;
    const int my_row = r0 + j;

    const int n_kv_raw = min(pos0 + N, pos0 + r0 + kRows);
    const int n_kv = k_lim > 0 ? min(n_kv_raw, k_lim) : n_kv_raw;
    const int lo = k_lim > 0 ? k_off : (window > 0 ? max(0, pos0 + r0 - window + 1) : 0);
    const int span = max(0, n_kv - lo);
    const bool write_part = (nsplit > 1) || (part_o != nullptr);
    const int per = nsplit > 1 ? ((span + nsplit - 1) / nsplit + kKeys - 1) / kKeys * kKeys : span;
    const int kbeg = lo + split * per;
    const int kend = min(n_kv, kbeg + per);
    if (write_part && kbeg >= kend) {
        if (lane < kRows) {
            const int row = r0 + lane;
            if (row < N) {
                const int64_t th = ((int64_t) split * N + row) * H + h;
                part_ml[th * 2] = -FLT_MAX;
                part_ml[th * 2 + 1] = 0.f;
            }
        }
        return;
    }

    const float scale2 = scale * kLog2e;
    uint32_t qa[16];
    {
        const int rr = min(my_row, N - 1);
        const float * qr = q + ((int64_t) rr * H + h) * kD128 + qp * 32;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 f = *(const float4 *) (qr + 4 * i);
            qa[2 * i] = h2u(__floats2half2_rn(sat_h(f.x * scale2), sat_h(f.y * scale2)));
            qa[2 * i + 1] = h2u(__floats2half2_rn(sat_h(f.z * scale2), sat_h(f.w * scale2)));
        }
    }

    const int crow0 = (lane & 1) + ((lane >> 4) << 2), crow1 = crow0 + 2;
    const int qpos0 = pos0 + r0 + crow0, qpos1 = qpos0 + 2;
    const int maxq = pos0 + r0 + kRows - 1;
    float m0 = -FLT_MAX, m1 = -FLT_MAX, l0 = 0.f, l1 = 0.f;
    float o[4][8];
#pragma unroll
    for (int n = 0; n < 4; ++n)
#pragma unroll
        for (int i = 0; i < 8; ++i) o[n][i] = 0.f;

    for (int k0 = kbeg; k0 < kend; k0 += kKeys) {
        __syncthreads();
        for (int idx = threadIdx.x; idx < kKeys * (kD128 / 8); idx += kThreads) {
            const int key = idx / (kD128 / 8), c8 = idx % (kD128 / 8);
            const int kk = min(k0 + key, kend - 1);
            const int cell = k_lim > 0 ? (kk - k_off) : (ring > 0 ? (kk % ring) : kk);
            const int64_t krow = (int64_t) cell * Hkv + hk;
            *(uint4 *) (ks + key * kKS + c8 * 8) = kv_load8<Q8>(kc, krow, kD128, c8 * 8);
            *(uint4 *) (vs + key * kKS + c8 * 8) = kv_load8<Q8>(vc, krow, kD128, c8 * 8);
        }
        __syncthreads();

        float s[4][8];
#pragma unroll
        for (int st = 0; st < 4; ++st)
#pragma unroll
            for (int i = 0; i < 8; ++i) s[st][i] = 0.f;

#pragma unroll
        for (int st2 = 0; st2 < 4; st2 += 2) {
            const half * kr0 = ks + (st2 * 8 + j) * kKS, * kr1 = kr0 + 8 * kKS;
            uint32_t kb0[16], kb1[16];
            const uint4 * kp0 = (const uint4 *) (kr0 + qp * 32), * kp1 = (const uint4 *) (kr1 + qp * 32);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                ((uint4 *) kb0)[i] = kp0[i];
                ((uint4 *) kb1)[i] = kp1[i];
            }
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                mma884(s[st2], qa[2 * kk], qa[2 * kk + 1], kb0[2 * kk], kb0[2 * kk + 1]);
                mma884(s[st2 + 1], qa[2 * kk], qa[2 * kk + 1], kb1[2 * kk], kb1[2 * kk + 1]);
            }
        }
#pragma unroll
        for (int st = 0; st < 4; ++st)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                s[st][i] += __shfl_xor_sync(0xffffffff, s[st][i], 4);
                s[st][i] += __shfl_xor_sync(0xffffffff, s[st][i], 8);
            }

        const bool need_mask = (k0 + kKeys > pos0 + r0) || (k0 + kKeys > kend) || (window > 0 && maxq - k0 >= window);
        if (need_mask) {
#pragma unroll
            for (int st = 0; st < 4; ++st)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int key = k0 + st * 8 + (i & 4) + (lane & 2) + (i & 1);
                    const int qpos = (i & 2) ? qpos1 : qpos0;
                    const int dist = qpos - key;
                    if (dist < 0 || key >= kend || (window > 0 && dist >= window)) s[st][i] = -FLT_MAX;
                }
        }

        float tm0 = -FLT_MAX, tm1 = -FLT_MAX;
#pragma unroll
        for (int st = 0; st < 4; ++st)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i & 2) tm1 = fmaxf(tm1, s[st][i]); else tm0 = fmaxf(tm0, s[st][i]);
            }
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffff, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffff, tm1, 2));
        const float mn0 = fmaxf(m0, tm0), mn1 = fmaxf(m1, tm1);
        const float c0 = mn0 == -FLT_MAX ? 1.f : exp2f(m0 - mn0), c1 = mn1 == -FLT_MAX ? 1.f : exp2f(m1 - mn1);
        float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
        for (int st = 0; st < 4; ++st)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const bool r1 = (i & 2) != 0;
                const float mn = r1 ? mn1 : mn0;
                const float p = (s[st][i] == -FLT_MAX || mn == -FLT_MAX) ? 0.f : exp2f(s[st][i] - mn);
                s[st][i] = p;
                if (r1) sum1 += p; else sum0 += p;
            }
        sum0 += __shfl_xor_sync(0xffffffff, sum0, 2);
        sum1 += __shfl_xor_sync(0xffffffff, sum1, 2);
        l0 = l0 * c0 + sum0;
        l1 = l1 * c1 + sum1;
        m0 = mn0;
        m1 = mn1;
        if (!__all_sync(0xffffffff, c0 == 1.f && c1 == 1.f)) {
#pragma unroll
            for (int n = 0; n < 4; ++n)
#pragma unroll
                for (int i = 0; i < 8; ++i) o[n][i] *= (i & 2) ? c1 : c0;
        }
        if (qp == 0) {
#pragma unroll
            for (int st = 0; st < 4; ++st)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int rr = (i & 2) ? crow1 : crow0, key = st * 8 + (i & 4) + (lane & 2) + (i & 1);
                    ps[warp][rr * kKeys + key] = __float2half_rn(s[st][i]);
                }
        }
        __syncwarp();

        uint32_t pa[8][2];
#pragma unroll
        for (int sstep = 0; sstep < 8; ++sstep) {
            const uint2 pv = *(const uint2 *) (ps[warp] + j * kKeys + sstep * 4);
            pa[sstep][0] = pv.x;
            pa[sstep][1] = pv.y;
        }
        const int b_row = lane & 3, b_col4 = (lane >> 4) * 4;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int vc0 = (qp + 4 * n) * 8 + b_col4;
#pragma unroll
            for (int sstep = 0; sstep < 8; ++sstep) {
                const uint2 b = *(const uint2 *) (vs + (sstep * 4 + b_row) * kKS + vc0);
                mma884_rr(o[n], pa[sstep][0], pa[sstep][1], b.x, b.y);
            }
        }
    }

    if (!write_part) {
        const float inv0 = l0 > 0.f ? 1.f / l0 : 0.f, inv1 = l1 > 0.f ? 1.f / l1 : 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rr = (i & 2) ? crow1 : crow0;
            const int row = r0 + rr;
            if (row >= N) continue;
            const float inv = (i & 2) ? inv1 : inv0;
            const int64_t off = ((int64_t) row * H + h) * kD128;
            const float * gp = gate ? gate + off : nullptr;
            float * orow = out ? out + off : nullptr;
            half * o16row = out16 ? out16 + off : nullptr;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int d = (qp + 4 * n) * 8 + (i & 4) + (lane & 2) + (i & 1);
                const float val = o[n][i] * inv * (gp ? sigmoid_(gp[d]) : 1.f);
                if (o16row) o16row[d] = __float2half_rn(fminf(fmaxf(val, -65504.f), 65504.f));
                else orow[d] = val;
            }
        }
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rr = (i & 2) ? crow1 : crow0;
            const int row = r0 + rr;
            if (row >= N) continue;
            const int64_t th = ((int64_t) split * N + row) * H + h;
            float * po = part_o + th * kD128;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int d = (qp + 4 * n) * 8 + (i & 4) + (lane & 2) + (i & 1);
                po[d] = o[n][i];
            }
            if (qp == 0 && (lane & 2) == 0 && (i & 5) == 0) {
                part_ml[th * 2] = (i & 2) ? m1 : m0;
                part_ml[th * 2 + 1] = (i & 2) ? l1 : l0;
            }
        }
    }
}

// Vectorized 1-warp-per-(t, h) split-KV combine with dynamic active-split skip + optional fused ActQ8 quantization.
// Each lane handles 4 consecutive dims (float4), so 8 consecutive lanes = 32 dims = 1 Q8_0 block (exact quant4_store).
template <bool Q>
__global__ void muse_attn_combine_v_k(const float * __restrict__ part_o, const float * __restrict__ part_ml,
                                      const float * __restrict__ gate, float * __restrict__ out, int N, int H, Pos0 p0,
                                      int window, int nsplit, ActQ8 act, int q_row0) {
    const int th = blockIdx.x, t = th / H, h = th % H;
    const int lane = threadIdx.x;   // 0..31 -> d = lane * 4 .. lane * 4 + 3 (D = 128)
    const int pos0 = p0.get();
    const int r0 = (t / kRows) * kRows;
    const int n_kv = min(pos0 + N, pos0 + r0 + kRows);
    const int lo = window > 0 ? max(0, pos0 + r0 - window + 1) : 0;
    const int span = max(0, n_kv - lo);
    const int per = ((span + nsplit - 1) / nsplit + kKeys - 1) / kKeys * kKeys;
    const int active = per > 0 ? min(nsplit, (span + per - 1) / per) : 0;

    float M = -FLT_MAX;
    for (int s = 0; s < active; ++s) {
        const int64_t e = ((int64_t) s * N * H + th) * 2;
        if (part_ml[e + 1] > 0.f) M = fmaxf(M, part_ml[e]);
    }
    float L = 0.f;
    float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int s = 0; s < active; ++s) {
        const int64_t e = ((int64_t) s * N * H + th) * 2;
        const float l = part_ml[e + 1];
        if (l == 0.f) continue;
        const float c = exp2f(part_ml[e] - M);
        L += l * c;
        const float4 po = *(const float4 *) (part_o + ((int64_t) s * N * H + th) * kD128 + lane * 4);
        o.x += po.x * c;
        o.y += po.y * c;
        o.z += po.z * c;
        o.w += po.w * c;
    }
    const float inv = L > 0.f ? 1.f / L : 0.f;
    const int64_t off = ((int64_t) t * H + h) * kD128 + lane * 4;
    float4 res;
    if (gate) {
        const float4 g = *(const float4 *) (gate + off);
        res = make_float4(o.x * inv * sigmoid_(g.x), o.y * inv * sigmoid_(g.y), o.z * inv * sigmoid_(g.z),
                          o.w * inv * sigmoid_(g.w));
    } else {
        res = make_float4(o.x * inv, o.y * inv, o.z * inv, o.w * inv);
    }
    if (out) *(float4 *) (out + off) = res;
    if constexpr (Q) {
        const int64_t qoff = ((int64_t) (q_row0 + t) * H + h) * kD128 + lane * 4;
        quant4_store(res, qoff, act);
    }
}

// CUDA-core fallback (one warp per (row, head), supports arbitrary D divisible by 32 and any GQA ratio).
template <int KVMODE>
__global__ void muse_attn_ref_k(const float * __restrict__ q, const half * __restrict__ kc, const half * __restrict__ vc,
                                const float * __restrict__ gate, float * __restrict__ out, half * __restrict__ out16,
                                int N, int H, int Hkv, int D, Pos0 p0, int window, int ring, float scale) {
    const int th = blockIdx.x, t = th / H, h = th % H;
    const int hk = h / (H / Hkv);
    const int lane = threadIdx.x;
    const int qpos = p0.get() + t;
    const int lo = window > 0 ? max(0, qpos - window + 1) : 0;
    const int per_lane = D / 32;
    float qv[8], acc[8];
    const float * qp = q + ((int64_t) t * H + h) * D;
    for (int d = 0; d < per_lane; ++d) {
        qv[d] = qp[lane * per_lane + d] * scale;
        acc[d] = 0.f;
    }
    float m = -FLT_MAX, l = 0.f;
    for (int key = lo; key <= qpos; ++key) {
        const int cell = ring > 0 ? (key % ring) : key;
        const int64_t krow = (int64_t) cell * Hkv + hk;
        float sdot = 0.f;
        for (int d = 0; d < per_lane; d += 4) {
            const int d0 = lane * per_lane + d;
            const int a8 = d0 & ~7;
            const uint4 kraw = kv_load8<KVMODE>(kc, krow, D, a8);
            const half * kh = (const half *) &kraw;
            const int off = d0 - a8;
            for (int j = 0; j < 4; ++j) sdot += qv[d + j] * __half2float(kh[off + j]);
        }
        sdot = wsum(sdot);
        const float mn = fmaxf(m, sdot);
        const float corr = m == -FLT_MAX ? 0.f : __expf(m - mn);
        const float p = __expf(sdot - mn);
        l = l * corr + p;
        for (int d = 0; d < per_lane; d += 4) {
            const int d0 = lane * per_lane + d;
            const int a8 = d0 & ~7;
            const uint4 vraw = kv_load8<KVMODE>(vc, krow, D, a8);
            const half * vh = (const half *) &vraw;
            const int off = d0 - a8;
            for (int j = 0; j < 4; ++j) acc[d + j] = acc[d + j] * corr + p * __half2float(vh[off + j]);
        }
        m = mn;
    }
    const float inv = l > 0.f ? 1.f / l : 0.f;
    const int64_t base = ((int64_t) t * H + h) * D;
    const float * gp = gate ? gate + base : nullptr;
    float * op = out ? out + base : nullptr;
    half * o16p = out16 ? out16 + base : nullptr;
    for (int d = 0; d < per_lane; ++d) {
        const int idx = lane * per_lane + d;
        const float val = acc[d] * inv * (gp ? sigmoid_(gp[idx]) : 1.f);
        if (o16p) o16p[idx] = __float2half_rn(fminf(fmaxf(val, -65504.f), 65504.f));
        else op[idx] = val;
    }
}

template <int G, int H_SPLIT = 1>
bool launch_tc(const float * q, const half * kc, const half * vc, const float * gate, float * out, half * out16,
               float * part_o, float * part_ml, int N, int H, int Hkv, Pos0 p0, int window, int ring, float scale,
               int nsplit, ActQ8 * q_out, int q_row0, cudaStream_t s) {
    const dim3 grid((N + kRows - 1) / kRows, Hkv * H_SPLIT, nsplit);
    if (kv_q8())
        muse_attn_tc_k<G, true, H_SPLIT><<<grid, 32 * G, 0, s>>>(
            q, kc, vc, gate, out, out16, part_o, part_ml, N, H, Hkv, p0, window, ring, scale, nsplit);
    else
        muse_attn_tc_k<G, false, H_SPLIT><<<grid, 32 * G, 0, s>>>(
            q, kc, vc, gate, out, out16, part_o, part_ml, N, H, Hkv, p0, window, ring, scale, nsplit);
    if (nsplit > 1) {
        if (q_out)
            muse_attn_combine_v_k<true><<<N * H, 32, 0, s>>>(part_o, part_ml, gate, out, N, H, p0, window, nsplit,
                                                             *q_out, q_row0);
        else
            muse_attn_combine_v_k<false><<<N * H, 32, 0, s>>>(part_o, part_ml, gate, out, N, H, p0, window, nsplit,
                                                              ActQ8{}, 0);
    } else if (q_out) {
        quantize_act(out, H * kD128, N, H * kD128, *q_out, s);
    }
    return true;
}

bool dispatch_tc(const float * q, const half * kc, const half * vc, const float * gate, float * out, half * out16,
                 float * part_o, float * part_ml, int N, int H, int Hkv, int D, Pos0 p0, int window, int ring,
                 float scale, int nsplit, ActQ8 * q_out, int q_row0, cudaStream_t s) {
    static const bool tc_on = !getenv("BNK_MUSE_ATTN_TC") || atoi(getenv("BNK_MUSE_ATTN_TC")) != 0;
    static const bool use_g16 = !getenv("BNK_MUSE_ATTN_G16") || atoi(getenv("BNK_MUSE_ATTN_G16")) != 0;
    if (!tc_on || D != kD128 || H % Hkv != 0 || N < 1 || (kv_mode() != KV_F16 && kv_mode() != KV_Q8 && !kv_is_bnkv(kv_mode())))
        return false;
    switch (H / Hkv) {
        case 1:
            return launch_tc<1>(q, kc, vc, gate, out, out16, part_o, part_ml, N, H, Hkv, p0, window, ring, scale,
                                nsplit, q_out, q_row0, s);
        case 2:
            return launch_tc<2>(q, kc, vc, gate, out, out16, part_o, part_ml, N, H, Hkv, p0, window, ring, scale,
                                nsplit, q_out, q_row0, s);
        case 4:
            return launch_tc<4>(q, kc, vc, gate, out, out16, part_o, part_ml, N, H, Hkv, p0, window, ring, scale,
                                nsplit, q_out, q_row0, s);
        case 8:
            return launch_tc<8>(q, kc, vc, gate, out, out16, part_o, part_ml, N, H, Hkv, p0, window, ring, scale,
                                nsplit, q_out, q_row0, s);
        case 16:
            // Prefill (nsplit==1) benefits from G=16 (1 CTA shares KV across all 16 heads);
            // Decode (nsplit>1) benefits from G=8, H_SPLIT=2 (2x CTAs at small split counts, lower regs/CTA).
            if (use_g16 && nsplit == 1)
                return launch_tc<16, 1>(q, kc, vc, gate, out, out16, part_o, part_ml, N, H, Hkv, p0, window, ring,
                                        scale, nsplit, q_out, q_row0, s);
            return launch_tc<8, 2>(q, kc, vc, gate, out, out16, part_o, part_ml, N, H, Hkv, p0, window, ring, scale,
                                   nsplit, q_out, q_row0, s);
        default: return false;
    }
}

// ------------------------------------------------------------------------------------------------ Prefill SwiGLU & Logits
__global__ void muse_swiglu_strided_f16_k(const float * __restrict__ gu, half * __restrict__ out16, int N, int FF) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t tot = (int64_t) N * FF;
    if (idx >= tot) return;
    const int r = (int) (idx / FF);
    const int j = (int) (idx % FF);
    const float g = gu[(int64_t) r * (2 * FF) + j];
    const float u = gu[(int64_t) r * (2 * FF) + FF + j];
    const float y = (g / (1.f + __expf(-g))) * u;
    out16[idx] = __float2half_rn(fminf(fmaxf(y, -65504.f), 65504.f));
}

__global__ void muse_logit_scale_softcap_2d_k(float * __restrict__ x, int rows, int64_t cols, int64_t ld, float scale,
                                              float softcap) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t tot = (int64_t) rows * cols;
    if (idx >= tot) return;
    const int r = (int) (idx / cols);
    const int64_t c = idx % cols;
    float * p = x + (int64_t) r * ld + c;
    float v = (*p) * scale;
    if (softcap > 0.f) v = softcap * tanhf(v / softcap);
    *p = v;
}

__global__ void muse_add_f16_pair_k(float * __restrict__ dst, const half * __restrict__ a, const half * __restrict__ b,
                                    int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(a[i]) + __half2float(b[i]);
}

__global__ void muse_f32_to_f16_v_k(const float * __restrict__ src, half * __restrict__ dst, int64_t n4) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) store_h4(dst + 4 * i, ((const float4 *) src)[i]);
}

__global__ void muse_add_f16_inplace_k(float * __restrict__ dst, const half * __restrict__ src16, int64_t n4) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        float4 d = ((const float4 *) dst)[i];
        const float4 s = load_h4(src16 + 4 * i);
        ((float4 *) dst)[i] = make_float4(d.x + s.x, d.y + s.y, d.z + s.z, d.w + s.w);
    }
}

// Quantize contiguous FP16 [rows, cols] straight into ActQ8 (cols % 32 == 0).
// Grid: (rows, cols / 128), block: 32 threads (4 elements per lane -> 8 lanes = 32 elements = 1 Q8_0 block).
__global__ void muse_quantize_f16_act_k(const half * __restrict__ x16, int cols, ActQ8 q) {
    const int r = blockIdx.x;
    const int c0 = blockIdx.y * 128 + threadIdx.x * 4;
    if (c0 >= cols) return;
    const int64_t off = (int64_t) r * cols + c0;
    const float4 v = load_h4(x16 + off);
    quant4_store(v, off, q);
}

// ------------------------------------------------------------------------------------------------ DFlash2 Tensor-Core Attention
constexpr int kDFlashSplits = 4;

// Non-causal sliding-window attention (|q - k| < win, power-of-2 ring, FP16 KV, D=128, G=H/HKV warps/CTA).
template <int G>
__global__ void __launch_bounds__(32 * G) muse_dflash_attn_tc_k(
    const float * __restrict__ q, const half * __restrict__ kr, const half * __restrict__ vr,
    float * __restrict__ part_o, float * __restrict__ part_ml, const DFlashParams * __restrict__ par,
    int R, int H, int HKV, int ring_mask, int win, float scale, int nsplit) {
    __shared__ __align__(16) half ks[kKeys * kKS];
    __shared__ __align__(16) half vs[kKeys * kKS];
    __shared__ __align__(16) half ps[G][kRows * kKeys];
    constexpr int kThreads = 32 * G;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int qp = (lane >> 2) & 3, j = (lane & 3) | ((lane >> 4) << 2);
    const int hk = blockIdx.y;
    const int h = hk * G + warp;
    const int split = blockIdx.z;
    const int r0 = blockIdx.x * kRows;
    const int my_row = r0 + j;

    const int s0 = par->s;
    const int lo = par->lo;
    const int span = par->nkeys;
    const int per = ((span + nsplit - 1) / nsplit + kKeys - 1) / kKeys * kKeys;
    const int kbeg = split * per;
    const int kend = min(span, kbeg + per);
    if (kbeg >= kend) {
        if (lane < kRows) {
            const int row = r0 + lane;
            if (row < R) {
                const int64_t th = ((int64_t) split * R + row) * H + h;
                part_ml[th * 2] = -FLT_MAX;
                part_ml[th * 2 + 1] = 0.f;
            }
        }
        return;
    }

    const float scale2 = scale * kLog2e;
    uint32_t qa[16];
    {
        const int rr = min(my_row, R - 1);
        const float * qr = q + ((int64_t) rr * H + h) * kD128 + qp * 32;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 f = *(const float4 *) (qr + 4 * i);
            qa[2 * i] = h2u(__floats2half2_rn(sat_h(f.x * scale2), sat_h(f.y * scale2)));
            qa[2 * i + 1] = h2u(__floats2half2_rn(sat_h(f.z * scale2), sat_h(f.w * scale2)));
        }
    }

    const int crow0 = (lane & 1) + ((lane >> 4) << 2), crow1 = crow0 + 2;
    const int qpos0 = s0 + r0 + crow0, qpos1 = qpos0 + 2;
    const int maxq = s0 + r0 + kRows - 1;
    float m0 = -FLT_MAX, m1 = -FLT_MAX, l0 = 0.f, l1 = 0.f;
    float o[4][8];
#pragma unroll
    for (int n = 0; n < 4; ++n)
#pragma unroll
        for (int i = 0; i < 8; ++i) o[n][i] = 0.f;

    for (int k0 = kbeg; k0 < kend; k0 += kKeys) {
        __syncthreads();
        for (int idx = threadIdx.x; idx < kKeys * (kD128 / 8); idx += kThreads) {
            const int key = idx / (kD128 / 8), c8 = idx % (kD128 / 8);
            const int kk = min(k0 + key, kend - 1);
            const int cell = (lo + kk) & ring_mask;
            const int64_t krow = (int64_t) cell * HKV + hk;
            *(uint4 *) (ks + key * kKS + c8 * 8) = *(const uint4 *) (kr + krow * kD128 + c8 * 8);
            *(uint4 *) (vs + key * kKS + c8 * 8) = *(const uint4 *) (vr + krow * kD128 + c8 * 8);
        }
        __syncthreads();

        float s[4][8];
#pragma unroll
        for (int st = 0; st < 4; ++st)
#pragma unroll
            for (int i = 0; i < 8; ++i) s[st][i] = 0.f;

#pragma unroll
        for (int st2 = 0; st2 < 4; st2 += 2) {
            const half * kr0 = ks + (st2 * 8 + j) * kKS, * kr1 = kr0 + 8 * kKS;
            uint32_t kb0[16], kb1[16];
            const uint4 * kp0 = (const uint4 *) (kr0 + qp * 32), * kp1 = (const uint4 *) (kr1 + qp * 32);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                ((uint4 *) kb0)[i] = kp0[i];
                ((uint4 *) kb1)[i] = kp1[i];
            }
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                mma884(s[st2], qa[2 * kk], qa[2 * kk + 1], kb0[2 * kk], kb0[2 * kk + 1]);
                mma884(s[st2 + 1], qa[2 * kk], qa[2 * kk + 1], kb1[2 * kk], kb1[2 * kk + 1]);
            }
        }
#pragma unroll
        for (int st = 0; st < 4; ++st)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                s[st][i] += __shfl_xor_sync(0xffffffff, s[st][i], 4);
                s[st][i] += __shfl_xor_sync(0xffffffff, s[st][i], 8);
            }

        const bool need_mask = (k0 + kKeys > kend) || (maxq - (lo + k0) >= win);
        if (need_mask) {
#pragma unroll
            for (int st = 0; st < 4; ++st)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int kk = k0 + st * 8 + (i & 4) + (lane & 2) + (i & 1);
                    const int kp = lo + kk;
                    const int qpos = (i & 2) ? qpos1 : qpos0;
                    const int dist = qpos > kp ? (qpos - kp) : (kp - qpos);
                    if (kk >= kend || dist >= win) s[st][i] = -FLT_MAX;
                }
        }

        float tm0 = -FLT_MAX, tm1 = -FLT_MAX;
#pragma unroll
        for (int st = 0; st < 4; ++st)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i & 2) tm1 = fmaxf(tm1, s[st][i]); else tm0 = fmaxf(tm0, s[st][i]);
            }
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffff, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffff, tm1, 2));
        const float mn0 = fmaxf(m0, tm0), mn1 = fmaxf(m1, tm1);
        const float c0 = mn0 == -FLT_MAX ? 1.f : exp2f(m0 - mn0), c1 = mn1 == -FLT_MAX ? 1.f : exp2f(m1 - mn1);
        float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
        for (int st = 0; st < 4; ++st)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const bool r1 = (i & 2) != 0;
                const float mn = r1 ? mn1 : mn0;
                const float p = (s[st][i] == -FLT_MAX || mn == -FLT_MAX) ? 0.f : exp2f(s[st][i] - mn);
                s[st][i] = p;
                if (r1) sum1 += p; else sum0 += p;
            }
        sum0 += __shfl_xor_sync(0xffffffff, sum0, 2);
        sum1 += __shfl_xor_sync(0xffffffff, sum1, 2);
        l0 = l0 * c0 + sum0;
        l1 = l1 * c1 + sum1;
        m0 = mn0;
        m1 = mn1;
        if (!__all_sync(0xffffffff, c0 == 1.f && c1 == 1.f)) {
#pragma unroll
            for (int n = 0; n < 4; ++n)
#pragma unroll
                for (int i = 0; i < 8; ++i) o[n][i] *= (i & 2) ? c1 : c0;
        }
        if (qp == 0) {
#pragma unroll
            for (int st = 0; st < 4; ++st)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int rr = (i & 2) ? crow1 : crow0, key = st * 8 + (i & 4) + (lane & 2) + (i & 1);
                    ps[warp][rr * kKeys + key] = __float2half_rn(s[st][i]);
                }
        }
        __syncwarp();

        uint32_t pa[8][2];
#pragma unroll
        for (int sstep = 0; sstep < 8; ++sstep) {
            const uint2 pv = *(const uint2 *) (ps[warp] + j * kKeys + sstep * 4);
            pa[sstep][0] = pv.x;
            pa[sstep][1] = pv.y;
        }
        const int b_row = lane & 3, b_col4 = (lane >> 4) * 4;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int vc0 = (qp + 4 * n) * 8 + b_col4;
#pragma unroll
            for (int sstep = 0; sstep < 8; ++sstep) {
                const uint2 b = *(const uint2 *) (vs + (sstep * 4 + b_row) * kKS + vc0);
                mma884_rr(o[n], pa[sstep][0], pa[sstep][1], b.x, b.y);
            }
        }
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int rr = (i & 2) ? crow1 : crow0;
        const int row = r0 + rr;
        if (row >= R) continue;
        const int64_t th = ((int64_t) split * R + row) * H + h;
        float * po = part_o + th * kD128;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int d = (qp + 4 * n) * 8 + (i & 4) + (lane & 2) + (i & 1);
            po[d] = o[n][i];
        }
        if (qp == 0 && (lane & 2) == 0 && (i & 5) == 0) {
            part_ml[th * 2] = (i & 2) ? m1 : m0;
            part_ml[th * 2 + 1] = (i & 2) ? l1 : l0;
        }
    }
}

template <bool Q>
__global__ void muse_dflash_attn_combine_k(const float * __restrict__ part_o, const float * __restrict__ part_ml,
                                           float * __restrict__ out, const DFlashParams * __restrict__ par, int R,
                                           int H, int nsplit, ActQ8 act) {
    const int th = blockIdx.x, t = th / H, h = th % H;
    const int lane = threadIdx.x;
    const int span = par->nkeys;
    const int per = ((span + nsplit - 1) / nsplit + kKeys - 1) / kKeys * kKeys;
    const int active = per > 0 ? min(nsplit, (span + per - 1) / per) : 0;

    float M = -FLT_MAX;
    for (int s = 0; s < active; ++s) {
        const int64_t e = ((int64_t) s * R * H + th) * 2;
        if (part_ml[e + 1] > 0.f) M = fmaxf(M, part_ml[e]);
    }
    float L = 0.f;
    float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int s = 0; s < active; ++s) {
        const int64_t e = ((int64_t) s * R * H + th) * 2;
        const float l = part_ml[e + 1];
        if (l == 0.f) continue;
        const float c = exp2f(part_ml[e] - M);
        L += l * c;
        const float4 po = *(const float4 *) (part_o + ((int64_t) s * R * H + th) * kD128 + lane * 4);
        o.x += po.x * c;
        o.y += po.y * c;
        o.z += po.z * c;
        o.w += po.w * c;
    }
    const float inv = L > 0.f ? 1.f / L : 0.f;
    const float4 res = make_float4(o.x * inv, o.y * inv, o.z * inv, o.w * inv);
    const int64_t off = ((int64_t) t * H + h) * kD128 + lane * 4;
    if (out) *(float4 *) (out + off) = res;
    if constexpr (Q) quant4_store(res, off, act);
}

// DFlash2 rank-256 selector for Muse-Glimmer:
// - Greedy (temp == 0): prob[i] = chosen candidate's softmax share of unary logits (proven cut-off signal).
// - Sampled (temp > 0): prob[i] = max(unary_prob, q_chosen) where q_chosen = softmax(sc / temp)[bl], so
//   selector-boosted sampled tokens do not prematurely trigger min_p cut-off while uncertain steps still stop early.
__global__ void muse_dflash_select_k(const int32_t * __restrict__ cand, const float * __restrict__ unary,
                                     const float * __restrict__ hp, const half * __restrict__ pre,
                                     const half * __restrict__ succ, const DFlashParams * __restrict__ par, int n,
                                     int K, int rank, int32_t * __restrict__ out, float * __restrict__ prob,
                                     float * __restrict__ qout) {
    const int lane = threadIdx.x;
    int prev = par->anchor;
    const float temp = par->temp;
    for (int i = 0; i < n; ++i) {
        float sc = -FLT_MAX;
        int c = -1;
        if (lane < K) {
            c = cand[i * K + lane];
            const half * pp = pre + (size_t) prev * rank;
            const half * sp = succ + (size_t) c * rank;
            const float * hh = hp + (size_t) i * rank;
            float acc = 0.f;
            for (int r = 0; r < rank; ++r) acc += __half2float(pp[r]) * hh[r] * __half2float(sp[r]);
            sc = unary[i * K + lane] + acc;
        }
        float best = sc;
        int bl = lane;
        for (int o = 16; o > 0; o >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffff, best, o);
            const int ol = __shfl_xor_sync(0xffffffff, bl, o);
            if (ob > best || (ob == best && ol < bl)) best = ob, bl = ol;
        }
        float q_chosen = 0.f;
        if (temp > 0.f) {
            const float w = lane < K ? __expf((sc - best) / temp) : 0.f;
            float ws = w;
            for (int o = 16; o > 0; o >>= 1) ws += __shfl_xor_sync(0xffffffff, ws, o);
            float cum = w;
            for (int o = 1; o < 32; o <<= 1) {
                const float t = __shfl_up_sync(0xffffffff, cum, o);
                if (lane >= o) cum += t;
            }
            const float target = par->u[i] * ws;
            const unsigned hit = __ballot_sync(0xffffffff, lane < K && cum >= target);
            bl = hit ? __ffs(hit) - 1 : 0;
            const float qv = w / ws;
            if (lane < K) qout[i * K + lane] = qv;
            q_chosen = __shfl_sync(0xffffffff, qv, bl);
        }
        const float u = lane < K ? unary[i * K + lane] : -FLT_MAX;
        float um = u;
        for (int o = 16; o > 0; o >>= 1) um = fmaxf(um, __shfl_xor_sync(0xffffffff, um, o));
        float e = lane < K ? __expf(u - um) : 0.f;
        for (int o = 16; o > 0; o >>= 1) e += __shfl_xor_sync(0xffffffff, e, o);
        const float uc = __shfl_sync(0xffffffff, u, bl);
        prev = __shfl_sync(0xffffffff, c, bl);
        if (lane == 0) {
            out[i] = prev;
            const float up = __expf(uc - um) / e;
            prob[i] = temp > 0.f ? fmaxf(up, q_chosen) : up;
        }
    }
}

// Helper to dispatch P in {1, 2, 4, 8}
static inline void norm_grid(int E, int & P, int & threads) {
    const int n4 = E / 4;
    P = 1;
    while (P < 8 && (n4 + P - 1) / P > 512) P *= 2;
    threads = ((n4 + P - 1) / P + 31) / 32 * 32;
}

template <int PEER_MODE, int NEXT_MODE>
void launch_tp_post_pre(int P, int rows, int threads, float * res, const float * x, const float * peer_f32,
                        const half * a16, const half * b16, const float * post_w, const float * next_w, float * next_y,
                        half * next_y16, int E, float eps1, float eps2, ActQ8 q, cudaStream_t s) {
    switch (P) {
        case 1:
            muse_tp_post_pre_norm_k<1, PEER_MODE, NEXT_MODE><<<rows, threads, 0, s>>>(
                res, x, peer_f32, a16, b16, post_w, next_w, next_y, next_y16, E, eps1, eps2, q);
            break;
        case 2:
            muse_tp_post_pre_norm_k<2, PEER_MODE, NEXT_MODE><<<rows, threads, 0, s>>>(
                res, x, peer_f32, a16, b16, post_w, next_w, next_y, next_y16, E, eps1, eps2, q);
            break;
        case 4:
            muse_tp_post_pre_norm_k<4, PEER_MODE, NEXT_MODE><<<rows, threads, 0, s>>>(
                res, x, peer_f32, a16, b16, post_w, next_w, next_y, next_y16, E, eps1, eps2, q);
            break;
        default:
            muse_tp_post_pre_norm_k<8, PEER_MODE, NEXT_MODE><<<rows, threads, 0, s>>>(
                res, x, peer_f32, a16, b16, post_w, next_w, next_y, next_y16, E, eps1, eps2, q);
            break;
    }
}

}  // namespace

void muse_rmsnorm(const float * x, const float * w, float * y, int rows, int E, float eps, cudaStream_t s) {
    int P = 1, threads = 32;
    norm_grid(E, P, threads);
    if (E % 4 != 0 || ((uintptr_t) x | (uintptr_t) y | (uintptr_t) w) % 16 != 0 || E > 4 * 1024 * 8) {
        rmsnorm_rows(x, w, y, rows, E, E, E, eps, s);
        return;
    }
    switch (P) {
        case 1: muse_rmsnorm_v_k<1, 0><<<rows, threads, 0, s>>>(x, w, y, nullptr, E, eps, ActQ8{}); break;
        case 2: muse_rmsnorm_v_k<2, 0><<<rows, threads, 0, s>>>(x, w, y, nullptr, E, eps, ActQ8{}); break;
        case 4: muse_rmsnorm_v_k<4, 0><<<rows, threads, 0, s>>>(x, w, y, nullptr, E, eps, ActQ8{}); break;
        default: muse_rmsnorm_v_k<8, 0><<<rows, threads, 0, s>>>(x, w, y, nullptr, E, eps, ActQ8{}); break;
    }
}

void muse_rmsnorm_q(const float * x, const float * w, float * y, int rows, int E, float eps, ActQ8 & q, cudaStream_t s) {
    const int n4 = E / 4;
    int P = 1;
    while (P < 8 && (n4 + P - 1) / P > 512) P *= 2;
    const int threads = (n4 + P - 1) / P;
    if (E % 128 != 0 || threads % 32 != 0 || ((uintptr_t) x | (uintptr_t) y | (uintptr_t) w) % 16 != 0 ||
        getenv("BNK_RMSNORM_SCALAR")) {
        muse_rmsnorm(x, w, y, rows, E, eps, s);
        quantize_act(y, E, rows, E, q, s);
        return;
    }
    q.T = rows;
    q.cols = q.cols_pad = E;
    switch (P) {
        case 1: muse_rmsnorm_v_k<1, 1><<<rows, threads, 0, s>>>(x, w, y, nullptr, E, eps, q); break;
        case 2: muse_rmsnorm_v_k<2, 1><<<rows, threads, 0, s>>>(x, w, y, nullptr, E, eps, q); break;
        case 4: muse_rmsnorm_v_k<4, 1><<<rows, threads, 0, s>>>(x, w, y, nullptr, E, eps, q); break;
        default: muse_rmsnorm_v_k<8, 1><<<rows, threads, 0, s>>>(x, w, y, nullptr, E, eps, q); break;
    }
}

void muse_rmsnorm_f16(const float * x, const float * w, half * y16, int rows, int E, float eps, cudaStream_t s) {
    int P = 1, threads = 32;
    norm_grid(E, P, threads);
    if (E % 4 != 0 || ((uintptr_t) x | (uintptr_t) w) % 16 != 0 || ((uintptr_t) y16) % 8 != 0 || E > 4 * 1024 * 8) {
        fprintf(stderr, "muse_rmsnorm_f16: unsupported alignment/size E=%d\n", E);
        abort();
    }
    switch (P) {
        case 1: muse_rmsnorm_v_k<1, 2><<<rows, threads, 0, s>>>(x, w, nullptr, y16, E, eps, ActQ8{}); break;
        case 2: muse_rmsnorm_v_k<2, 2><<<rows, threads, 0, s>>>(x, w, nullptr, y16, E, eps, ActQ8{}); break;
        case 4: muse_rmsnorm_v_k<4, 2><<<rows, threads, 0, s>>>(x, w, nullptr, y16, E, eps, ActQ8{}); break;
        default: muse_rmsnorm_v_k<8, 2><<<rows, threads, 0, s>>>(x, w, nullptr, y16, E, eps, ActQ8{}); break;
    }
}

void muse_embd_norm_pre_q(float * res, const float * next_w, float * next_y, int rows, int E, float eps, ActQ8 & q,
                          cudaStream_t s) {
    const int n4 = E / 4;
    int P = 1;
    while (P < 8 && (n4 + P - 1) / P > 512) P *= 2;
    const int threads = (n4 + P - 1) / P;
    if (E % 128 != 0 || threads % 32 != 0 || ((uintptr_t) res | (uintptr_t) next_w | (uintptr_t) next_y) % 16 != 0 ||
        getenv("BNK_RMSNORM_SCALAR")) {
        muse_rmsnorm(res, nullptr, res, rows, E, eps, s);
        muse_rmsnorm_q(res, next_w, next_y, rows, E, eps, q, s);
        return;
    }
    q.T = rows;
    q.cols = q.cols_pad = E;
    switch (P) {
        case 1: muse_embd_norm_pre_k<1, 1><<<rows, threads, 0, s>>>(res, next_w, next_y, nullptr, E, eps, q); break;
        case 2: muse_embd_norm_pre_k<2, 1><<<rows, threads, 0, s>>>(res, next_w, next_y, nullptr, E, eps, q); break;
        case 4: muse_embd_norm_pre_k<4, 1><<<rows, threads, 0, s>>>(res, next_w, next_y, nullptr, E, eps, q); break;
        default: muse_embd_norm_pre_k<8, 1><<<rows, threads, 0, s>>>(res, next_w, next_y, nullptr, E, eps, q); break;
    }
}

void muse_embd_norm_pre_f16(float * res, const float * next_w, half * next_y16, int rows, int E, float eps,
                            cudaStream_t s) {
    int P = 1, threads = 32;
    norm_grid(E, P, threads);
    if (E % 4 != 0 || ((uintptr_t) res | (uintptr_t) next_w) % 16 != 0 || ((uintptr_t) next_y16) % 8 != 0 ||
        E > 4 * 1024 * 8) {
        muse_rmsnorm(res, nullptr, res, rows, E, eps, s);
        muse_rmsnorm_f16(res, next_w, next_y16, rows, E, eps, s);
        return;
    }
    switch (P) {
        case 1: muse_embd_norm_pre_k<1, 2><<<rows, threads, 0, s>>>(res, next_w, nullptr, next_y16, E, eps, ActQ8{}); break;
        case 2: muse_embd_norm_pre_k<2, 2><<<rows, threads, 0, s>>>(res, next_w, nullptr, next_y16, E, eps, ActQ8{}); break;
        case 4: muse_embd_norm_pre_k<4, 2><<<rows, threads, 0, s>>>(res, next_w, nullptr, next_y16, E, eps, ActQ8{}); break;
        default: muse_embd_norm_pre_k<8, 2><<<rows, threads, 0, s>>>(res, next_w, nullptr, next_y16, E, eps, ActQ8{}); break;
    }
}

void muse_post_norm_add(float * res, const float * x, const float * w, int rows, int E, float eps, cudaStream_t s) {
    int P = 1, threads = 32;
    norm_grid(E, P, threads);
    if (E % 4 != 0 || ((uintptr_t) res | (uintptr_t) x | (uintptr_t) w) % 16 != 0 || E > 4 * 1024 * 8) {
        muse_post_norm_add_s_k<<<rows, E >= 256 ? 256 : 128, 0, s>>>(res, x, w, E, eps);
        return;
    }
    launch_tp_post_pre<0, 0>(P, rows, threads, res, x, nullptr, nullptr, nullptr, w, nullptr, nullptr, nullptr, E, eps,
                             eps, ActQ8{}, s);
}

void muse_tp_post_pre_norm_q(float * res, const float * x, const float * peer_f32, const half * peer_f16,
                             const float * post_w, const float * next_w, float * next_y, int rows, int E, float eps1,
                             float eps2, ActQ8 * q_out, cudaStream_t s) {
    const int n4 = E / 4;
    int P = 1;
    while (P < 8 && (n4 + P - 1) / P > 512) P *= 2;
    const int exact_threads = (n4 + P - 1) / P;
    const int threads = (exact_threads + 31) / 32 * 32;
    const bool want_q = next_y != nullptr && q_out != nullptr;
    const bool can_q = E % 128 == 0 && exact_threads % 32 == 0 && !getenv("BNK_RMSNORM_SCALAR");
    const bool aligned = E % 4 == 0 && E <= 4 * 1024 * 8 &&
                         ((uintptr_t) res | (uintptr_t) x | (uintptr_t) post_w | (uintptr_t) peer_f32 |
                          (uintptr_t) next_w | (uintptr_t) next_y) % 16 == 0 &&
                         ((uintptr_t) peer_f16) % 8 == 0;
    if (!aligned || (want_q && !can_q)) {
        // Fallback path (e.g., odd test dimensions or BNK_RMSNORM_SCALAR)
        if (peer_f32) add_rows((float *) x, peer_f32, (int64_t) rows * E, s);
        else if (peer_f16) {
            fprintf(stderr, "muse_tp_post_pre_norm_q: unaligned f16 peer fallback unsupported for E=%d\n", E);
            abort();
        }
        muse_post_norm_add(res, x, post_w, rows, E, eps1, s);
        if (next_y) {
            if (q_out) muse_rmsnorm_q(res, next_w, next_y, rows, E, eps2, *q_out, s);
            else muse_rmsnorm(res, next_w, next_y, rows, E, eps2, s);
        }
        return;
    }

    ActQ8 q{};
    if (want_q) {
        q_out->T = rows;
        q_out->cols = q_out->cols_pad = E;
        q = *q_out;
    }
    const int pm = peer_f16 ? 2 : (peer_f32 ? 1 : 0);
    const int nm = next_y ? (want_q ? 2 : 1) : 0;
    const int th = want_q ? exact_threads : threads;
    if (pm == 0 && nm == 0)
        launch_tp_post_pre<0, 0>(P, rows, th, res, x, nullptr, nullptr, nullptr, post_w, nullptr, nullptr, nullptr, E,
                                 eps1, eps2, q, s);
    else if (pm == 0 && nm == 1)
        launch_tp_post_pre<0, 1>(P, rows, th, res, x, nullptr, nullptr, nullptr, post_w, next_w, next_y, nullptr, E,
                                 eps1, eps2, q, s);
    else if (pm == 0 && nm == 2)
        launch_tp_post_pre<0, 2>(P, rows, th, res, x, nullptr, nullptr, nullptr, post_w, next_w, next_y, nullptr, E,
                                 eps1, eps2, q, s);
    else if (pm == 1 && nm == 0)
        launch_tp_post_pre<1, 0>(P, rows, th, res, x, peer_f32, nullptr, nullptr, post_w, nullptr, nullptr, nullptr, E,
                                 eps1, eps2, q, s);
    else if (pm == 1 && nm == 1)
        launch_tp_post_pre<1, 1>(P, rows, th, res, x, peer_f32, nullptr, nullptr, post_w, next_w, next_y, nullptr, E,
                                 eps1, eps2, q, s);
    else if (pm == 1 && nm == 2)
        launch_tp_post_pre<1, 2>(P, rows, th, res, x, peer_f32, nullptr, nullptr, post_w, next_w, next_y, nullptr, E,
                                 eps1, eps2, q, s);
    else if (pm == 2 && nm == 0)
        launch_tp_post_pre<2, 0>(P, rows, th, res, x, nullptr, nullptr, peer_f16, post_w, nullptr, nullptr, nullptr, E,
                                 eps1, eps2, q, s);
    else if (pm == 2 && nm == 1)
        launch_tp_post_pre<2, 1>(P, rows, th, res, x, nullptr, nullptr, peer_f16, post_w, next_w, next_y, nullptr, E,
                                 eps1, eps2, q, s);
    else
        launch_tp_post_pre<2, 2>(P, rows, th, res, x, nullptr, nullptr, peer_f16, post_w, next_w, next_y, nullptr, E,
                                 eps1, eps2, q, s);
}

void muse_pf_post_pre_norm_f16(float * res, const float * x_f32, const half * a16, const half * b16,
                               const float * post_w, const float * next_w, half * next_y16, int rows, int E, float eps1,
                               float eps2, cudaStream_t s) {
    int P = 1, threads = 32;
    norm_grid(E, P, threads);
    const bool use_pair = (a16 != nullptr && b16 != nullptr);
    const bool aligned = E % 4 == 0 && E <= 4 * 1024 * 8 &&
                         ((uintptr_t) res | (uintptr_t) post_w | (uintptr_t) x_f32 | (uintptr_t) next_w) % 16 == 0 &&
                         ((uintptr_t) a16 | (uintptr_t) b16 | (uintptr_t) next_y16) % 8 == 0;
    if (!aligned) {
        if (use_pair) {
            muse_add_f16_pair((float *) x_f32, a16, b16, (int64_t) rows * E, s);
        }
        muse_post_norm_add(res, x_f32, post_w, rows, E, eps1, s);
        if (next_y16) muse_rmsnorm_f16(res, next_w, next_y16, rows, E, eps2, s);
        return;
    }
    if (use_pair) {
        if (next_y16)
            launch_tp_post_pre<3, 3>(P, rows, threads, res, nullptr, nullptr, a16, b16, post_w, next_w, nullptr,
                                     next_y16, E, eps1, eps2, ActQ8{}, s);
        else
            launch_tp_post_pre<3, 0>(P, rows, threads, res, nullptr, nullptr, a16, b16, post_w, nullptr, nullptr,
                                     nullptr, E, eps1, eps2, ActQ8{}, s);
    } else {
        if (next_y16)
            launch_tp_post_pre<0, 3>(P, rows, threads, res, x_f32, nullptr, nullptr, nullptr, post_w, next_w, nullptr,
                                     next_y16, E, eps1, eps2, ActQ8{}, s);
        else
            launch_tp_post_pre<0, 0>(P, rows, threads, res, x_f32, nullptr, nullptr, nullptr, post_w, nullptr, nullptr,
                                     nullptr, E, eps1, eps2, ActQ8{}, s);
    }
}

void muse_qk_norm_rope_kv(float * q, const float * k, const float * v, const float * qn, const float * kn,
                          half * kcache, half * vcache, int T, int H, int Hkv, int D, int n_rot, float base,
                          const int * pos0_dev, int ring, bool use_rope, float eps, cudaStream_t s) {
    if (kv_mode() != KV_F16 && !kv_is_bnkv(kv_mode()) && D % 32 != 0) {
        fprintf(stderr, "muse_qk_norm_rope_kv: quantized KV requires D %% 32 == 0\n");
        abort();
    }
    // Under bnkv/bnkv6, SWA layers stay exact FP16
    const int eff = kv_is_bnkv(kv_mode()) ? KV_F16 : kv_mode();
    kv_dispatch(eff, [&](auto m) {
        muse_qk_norm_rope_kv_k<decltype(m)::value><<<dim3(T, H + Hkv), D, 0, s>>>(
            q, k, v, qn, kn, kcache, vcache, H, Hkv, D, n_rot, base, pos0_dev, ring, use_rope ? 1 : 0, eps);
    });
}

void muse_qk_norm_only(float * q, float * k, const float * qn, const float * kn, int T, int H, int Hkv, int D,
                       float eps, cudaStream_t s) {
    muse_qk_norm_only_k<<<dim3(T, H + Hkv), D, 0, s>>>(q, k, qn, kn, H, Hkv, D, eps);
}

int muse_decode_splits() {
    static const int n = [] {
        const int v = getenv("BNK_MUSE_DEC_SPLITS") ? atoi(getenv("BNK_MUSE_DEC_SPLITS")) : 64;
        return v < 1 ? 1 : v > kMuseDecSplitsMax ? kMuseDecSplitsMax : v;
    }();
    return n;
}

size_t muse_attn_scratch_floats(int T, int H, int D) {
    return (size_t) kMuseDecSplitsMax * T * H * (D + 2);
}

void muse_attn_decode(const float * q, const half * kcache, const half * vcache, const float * gate, float * out,
                      int T, int H, int Hkv, int D, const int * pos0_dev, int window, int ring, float scale,
                      float * scratch, cudaStream_t s, ActQ8 * q_out, int q_row0) {
    const int ns = window > 0 ? std::min(muse_decode_splits(), 8) : muse_decode_splits();
    float * part_o = scratch;
    float * part_ml = scratch + (size_t) ns * T * H * D;
    if (T <= 2 * kRows &&
        dispatch_tc(q, kcache, vcache, gate, out, nullptr, part_o, part_ml, T, H, Hkv, D, Pos0{0, pos0_dev}, window,
                    ring, scale, ns, q_out, q_row0, s))
        return;
    kv_dispatch(kv_mode(), [&](auto m) {
        muse_attn_ref_k<decltype(m)::value><<<T * H, 32, 0, s>>>(
            q, kcache, vcache, gate, out, nullptr, T, H, Hkv, D, Pos0{0, pos0_dev}, window, ring, scale);
    });
    if (q_out) {
        // Fallback quantize for this window's rows
        ActQ8 sub = *q_out;
        const int cols = H * D;
        sub.q = q_out->q + (int64_t) q_row0 * cols;
        sub.d = q_out->d + (int64_t) q_row0 * (cols / 32);
        if (sub.s) sub.s = q_out->s + (int64_t) q_row0 * (cols / 16);
        if (sub.h) sub.h = q_out->h + (int64_t) q_row0 * cols;
        quantize_act(out, cols, T, cols, sub, s);
    }
}

void muse_attn_prefill(const float * q, const half * kcache, const half * vcache, const float * gate, float * out,
                       int N, int H, int Hkv, int D, int pos0, int window, int ring, float scale, cudaStream_t s,
                       half * out16) {
    if (dispatch_tc(q, kcache, vcache, gate, out, out16, nullptr, nullptr, N, H, Hkv, D, Pos0{pos0, nullptr}, window,
                    ring, scale, 1, nullptr, 0, s))
        return;
    kv_dispatch(kv_mode(), [&](auto m) {
        muse_attn_ref_k<decltype(m)::value><<<N * H, 32, 0, s>>>(
            q, kcache, vcache, gate, out, out16, N, H, Hkv, D, Pos0{pos0, nullptr}, window, ring, scale);
    });
}

__global__ void muse_attn_tile_merge_k(float * __restrict__ acc_o, float * __restrict__ acc_ml,
                                       const float * __restrict__ tile_o, const float * __restrict__ tile_ml,
                                       const float * __restrict__ gate, half * __restrict__ out16, int N, int H,
                                       int is_first, int is_last) {
    const int th = blockIdx.x;
    const int lane = threadIdx.x;   // 0..31 -> float4 (D=128)
    const float tm = tile_ml[th * 2];
    const float tl = tile_ml[th * 2 + 1];
    float am = is_first ? -FLT_MAX : acc_ml[th * 2];
    float al = is_first ? 0.f : acc_ml[th * 2 + 1];

    float4 ao = is_first ? make_float4(0.f, 0.f, 0.f, 0.f) : ((const float4 *) (acc_o + (int64_t) th * kD128))[lane];
    if (tl > 0.f) {
        const float4 to = ((const float4 *) (tile_o + (int64_t) th * kD128))[lane];
        if (al == 0.f) {
            am = tm;
            al = tl;
            ao = to;
        } else {
            const float mn = fmaxf(am, tm);
            const float ca = exp2f(am - mn);
            const float ct = exp2f(tm - mn);
            al = al * ca + tl * ct;
            ao = make_float4(ao.x * ca + to.x * ct, ao.y * ca + to.y * ct, ao.z * ca + to.z * ct, ao.w * ca + to.w * ct);
            am = mn;
        }
    }

    if (!is_last) {
        ((float4 *) (acc_o + (int64_t) th * kD128))[lane] = ao;
        if (lane == 0) {
            acc_ml[th * 2] = am;
            acc_ml[th * 2 + 1] = al;
        }
    } else {
        const float inv = al > 0.f ? 1.f / al : 0.f;
        const int64_t off = (int64_t) th * kD128 + lane * 4;
        float4 res;
        if (gate) {
            const float4 g = *(const float4 *) (gate + off);
            res = make_float4(ao.x * inv * sigmoid_(g.x), ao.y * inv * sigmoid_(g.y), ao.z * inv * sigmoid_(g.z),
                              ao.w * inv * sigmoid_(g.w));
        } else {
            res = make_float4(ao.x * inv, ao.y * inv, ao.z * inv, ao.w * inv);
        }
        store_h4(out16 + off, res);
    }
}

void muse_attn_prefill_staged(const float * q, const half * host_k, const half * host_v, half * stage_k, half * stage_v,
                              float * acc_o, float * acc_ml, float * tile_o, float * tile_ml, const float * gate,
                              int N, int H, int Hkv, int D, int pos0, float scale, cudaStream_t s, half * out16,
                              const BnkvLayerBuf * zh_lb) {
    const int tot = pos0 + N;
    const int G = H / Hkv;
    const bool use_zh = zh_lb && zh_lb->needs_dequant_prefill();
    for (int k0 = 0; k0 < tot; k0 += kMusePfStageToks) {
        const int kn = std::min(kMusePfStageToks, tot - k0);
        if (use_zh) {
            bnkv_dequant_to_f16(*zh_lb, Hkv, D, k0, kn, stage_k, stage_v, s);
        } else {
            const size_t bytes = (size_t) kn * Hkv * D * sizeof(half);
            CUDA_CHECK(cudaMemcpyAsync(stage_k, host_k + (size_t) k0 * Hkv * D, bytes, cudaMemcpyHostToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(stage_v, host_v + (size_t) k0 * Hkv * D, bytes, cudaMemcpyHostToDevice, s));
        }
        const bool is_first = (k0 == 0);
        const bool is_last = (k0 + kn >= tot);
        const bool single = is_first && is_last;
        const dim3 grid((N + kRows - 1) / kRows, Hkv, 1);
        float * po = single ? nullptr : tile_o;
        float * pml = single ? nullptr : tile_ml;
        half * o16 = single ? out16 : nullptr;
        if (G == 16) {
            muse_attn_tc_k<16, false, 1><<<grid, 32 * 16, 0, s>>>(
                q, stage_k, stage_v, gate, nullptr, o16, po, pml, N, H, Hkv, Pos0{pos0, nullptr}, 0, 0, scale, 1, k0,
                k0 + kn);
        } else if (G == 8) {
            muse_attn_tc_k<8, false, 1><<<grid, 32 * 8, 0, s>>>(
                q, stage_k, stage_v, gate, nullptr, o16, po, pml, N, H, Hkv, Pos0{pos0, nullptr}, 0, 0, scale, 1, k0,
                k0 + kn);
        } else {
            muse_attn_tc_k<4, false, 1><<<grid, 32 * 4, 0, s>>>(
                q, stage_k, stage_v, gate, nullptr, o16, po, pml, N, H, Hkv, Pos0{pos0, nullptr}, 0, 0, scale, 1, k0,
                k0 + kn);
        }
        if (!single) {
            muse_attn_tile_merge_k<<<N * H, 32, 0, s>>>(acc_o, acc_ml, tile_o, tile_ml, gate, out16, N, H,
                                                        is_first ? 1 : 0, is_last ? 1 : 0);
        }
    }
}

void muse_swiglu_strided_f16(const float * gu, half * out16, int N, int FF, cudaStream_t s) {
    const int64_t tot = (int64_t) N * FF;
    muse_swiglu_strided_f16_k<<<(unsigned) ((tot + 255) / 256), 256, 0, s>>>(gu, out16, N, FF);
}

void muse_logit_scale_softcap_2d(float * logits, int rows, int64_t cols, int64_t ld, float scale, float softcap,
                                 cudaStream_t s) {
    if (scale == 1.f && softcap <= 0.f) return;
    const int64_t tot = (int64_t) rows * cols;
    muse_logit_scale_softcap_2d_k<<<(unsigned) ((tot + 255) / 256), 256, 0, s>>>(logits, rows, cols, ld, scale, softcap);
}

void muse_logit_scale_softcap(float * logits, int64_t n, float scale, float softcap, cudaStream_t s) {
    muse_logit_scale_softcap_2d(logits, 1, n, n, scale, softcap, s);
}

void muse_add_f16_pair(float * dst, const half * a, const half * b, int64_t n, cudaStream_t s) {
    muse_add_f16_pair_k<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(dst, a, b, n);
}

void muse_f32_to_f16_v(const float * src, half * dst, int64_t n, cudaStream_t s) {
    if (n % 4 == 0 && ((uintptr_t) src) % 16 == 0 && ((uintptr_t) dst) % 8 == 0) {
        const int64_t n4 = n / 4;
        muse_f32_to_f16_v_k<<<(unsigned) ((n4 + 255) / 256), 256, 0, s>>>(src, dst, n4);
    } else {
        f32_to_f16(src, dst, n, s);
    }
}

void muse_add_f16_inplace(float * dst, const half * src16, int64_t n, cudaStream_t s) {
    if (n % 4 == 0 && ((uintptr_t) dst) % 16 == 0 && ((uintptr_t) src16) % 8 == 0) {
        const int64_t n4 = n / 4;
        muse_add_f16_inplace_k<<<(unsigned) ((n4 + 255) / 256), 256, 0, s>>>(dst, src16, n4);
    } else {
        fprintf(stderr, "muse_add_f16_inplace: unaligned\n");
        abort();
    }
}

void muse_quantize_f16_act(const half * x16, int rows, int cols, ActQ8 & q, cudaStream_t s) {
    q.T = rows;
    q.cols = q.cols_pad = cols;
    muse_quantize_f16_act_k<<<dim3(rows, (cols + 127) / 128), 32, 0, s>>>(x16, cols, q);
}

size_t muse_dflash_attn_scratch_floats(int R, int H, int D) {
    return (size_t) kDFlashSplits * R * H * (D + 2);
}

void muse_dflash_attn_tc(const float * q, const half * kring, const half * vring, float * scratch, float * out,
                         ActQ8 * q_out, const DFlashParams * par_dev, int R, int H, int HKV, int D, int ring, int win,
                         cudaStream_t s) {
    const int ns = kDFlashSplits;
    const float scale = rsqrtf((float) D);
    float * part_o = scratch;
    float * part_ml = scratch + (size_t) ns * R * H * D;
    const dim3 grid((R + kRows - 1) / kRows, HKV, ns);
    const int G = H / HKV;
    if (D == kD128 && G == 4) {
        muse_dflash_attn_tc_k<4><<<grid, 32 * 4, 0, s>>>(q, kring, vring, part_o, part_ml, par_dev, R, H, HKV, ring - 1,
                                                         win, scale, ns);
    } else if (D == kD128 && G == 8) {
        muse_dflash_attn_tc_k<8><<<grid, 32 * 8, 0, s>>>(q, kring, vring, part_o, part_ml, par_dev, R, H, HKV, ring - 1,
                                                         win, scale, ns);
    } else {
        fprintf(stderr, "muse_dflash_attn_tc: unsupported D=%d G=%d\n", D, G);
        abort();
    }
    if (q_out) {
        q_out->T = R;
        q_out->cols = q_out->cols_pad = H * D;
        muse_dflash_attn_combine_k<true><<<R * H, 32, 0, s>>>(part_o, part_ml, out, par_dev, R, H, ns, *q_out);
    } else {
        muse_dflash_attn_combine_k<false><<<R * H, 32, 0, s>>>(part_o, part_ml, out, par_dev, R, H, ns, ActQ8{});
    }
}

void muse_dflash_select(const int32_t * cand, const float * unary, const float * hp, const half * pre, const half * succ,
                        const DFlashParams * par_dev, int n, int K, int rank, int32_t * out, float * prob, float * qout,
                        cudaStream_t s) {
    muse_dflash_select_k<<<1, 32, 0, s>>>(cand, unary, hp, pre, succ, par_dev, n, K, rank, out, prob, qout);
}

}  // namespace bnk
