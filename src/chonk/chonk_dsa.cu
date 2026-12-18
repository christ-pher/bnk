// Mistral 5 Nano's sparse attention (DSA): vectorized LayerNorm, tensor-core prefill indexer & graph-safe decode
// indexer, 3-pass radix top-k (11+11+10 bits, parallel warp scan, exact tie-breaking), and 8-warp mma.m8n8k4
// tensor-core sparse MQA (16 query heads over 1 KV head of 256, fp16 cache). docs/NEMOCHONK.md.
#include "chonk/chonk_ops.h"

#include <algorithm>
#include <cfloat>
#include <cstdio>
#include <stdexcept>

#include "kernels/actq.cuh"
#include "kernels/gemm.h"
#include "kernels/gemv.h"
#include "kernels/mma.cuh"

namespace bnk {

namespace {

__device__ __forceinline__ float wsum_(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ uint2 f4_to_h4_(float4 v) {
    return make_uint2(h2u(__floats2half2_rn(sat_h(v.x), sat_h(v.y))),
                      h2u(__floats2half2_rn(sat_h(v.z), sat_h(v.w))));
}

// ------------------------------------------------------------------------------------------------ LayerNorm
// Vectorized float4 LayerNorm for n = 3072 (256 threads x P=3 float4s in registers): optional fused ActQ8 / half out.
template <int P>
__global__ void __launch_bounds__(256) k_layernorm_v2(const float * __restrict__ x, int64_t ldx,
                                                      const float * __restrict__ w, const float * __restrict__ b,
                                                      float * __restrict__ y, int64_t ldy, ActQ8 aq, half * __restrict__ yh,
                                                      int n, float eps) {
    __shared__ float red[2][8];
    const int r = blockIdx.x;
    const float4 * xr = (const float4 *) (x + (int64_t) r * ldx);
    float4 vx[P];
    float s = 0.f, ss = 0.f;
#pragma unroll
    for (int p = 0; p < P; ++p) {
        const int i = threadIdx.x + p * 256;
        vx[p] = xr[i];
        s += vx[p].x + vx[p].y + vx[p].z + vx[p].w;
        ss += vx[p].x * vx[p].x + vx[p].y * vx[p].y + vx[p].z * vx[p].z + vx[p].w * vx[p].w;
    }
    s = wsum_(s);
    ss = wsum_(ss);
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    if (lane == 0) { red[0][wp] = s; red[1][wp] = ss; }
    __syncthreads();
    s = lane < 8 ? red[0][lane] : 0.f;
    ss = lane < 8 ? red[1][lane] : 0.f;
    s = wsum_(s);
    ss = wsum_(ss);
    const float mean = s / (float) n;
    const float var = fmaxf(ss / (float) n - mean * mean, 0.f);
    const float inv = rsqrtf(var + eps);
    const float4 * w4 = (const float4 *) w;
    const float4 * b4 = (const float4 *) b;
    float4 * y4 = y ? (float4 *) (y + (int64_t) r * ldy) : nullptr;
    uint2 * yh4 = yh ? (uint2 *) (yh + (int64_t) r * n) : nullptr;
#pragma unroll
    for (int p = 0; p < P; ++p) {
        const int i = threadIdx.x + p * 256;
        const float4 gw = w4[i], gb = b4[i];
        const float4 o = make_float4((vx[p].x - mean) * inv * gw.x + gb.x,
                                     (vx[p].y - mean) * inv * gw.y + gb.y,
                                     (vx[p].z - mean) * inv * gw.z + gb.z,
                                     (vx[p].w - mean) * inv * gw.w + gb.w);
        if (y4) y4[i] = o;
        if (aq.q) quant4_store(o, (int64_t) r * n + 4 * i, aq);
        if (yh4) yh4[i] = f4_to_h4_(o);
    }
}

__global__ void k_layernorm(const float * x, int64_t ldx, const float * w, const float * b, float * y, int64_t ldy, int n,
                            float eps) {
    const int r = blockIdx.x;
    const float * xr = x + (int64_t) r * ldx;
    __shared__ float red[2][32];
    float s = 0.f, ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = xr[i];
        s += v;
        ss += v * v;
    }
    s = wsum_(s);
    ss = wsum_(ss);
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    if (lane == 0) { red[0][wp] = s; red[1][wp] = ss; }
    __syncthreads();
    s = lane < nw ? red[0][lane] : 0.f;
    ss = lane < nw ? red[1][lane] : 0.f;
    s = wsum_(s);
    ss = wsum_(ss);
    const float mean = s / n, var = fmaxf(ss / n - mean * mean, 0.f), inv = rsqrtf(var + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[(int64_t) r * ldy + i] = (xr[i] - mean) * inv * w[i] + b[i];
}

__global__ void k_store_h(const float * x, int64_t ldx, half * dst, const int * pos0_dev, int pos0, int D) {
    const int t = blockIdx.x;
    const int p = (pos0_dev ? *pos0_dev : pos0) + t;
    for (int d = threadIdx.x; d < D; d += blockDim.x) dst[(int64_t) p * D + d] = __float2half_rn(sat_h(x[(int64_t) t * ldx + d]));
}

// ------------------------------------------------------------------------------------------------ Indexer scores
// Decode / graph-safe indexer scores: reads pos0 from pos0_dev when given, grid-strides over keys s < pos0 + t0 + nq,
// vectorized uint4 (8 halves) loads of IK (D = 128).
template <int QB>
__global__ void __launch_bounds__(256) k_idx_scores_vec(const float * __restrict__ q, const float * __restrict__ w,
                                                        float wscale, const half * __restrict__ K, int T, int H, int D,
                                                        const int * pos0_dev, int pos0_val, float * __restrict__ score,
                                                        int64_t ld) {
    extern __shared__ float qs[];   // [QB][H * D], then w [QB][H]
    float * ws = qs + QB * H * D;
    const int pos0 = pos0_dev ? *pos0_dev : pos0_val;
    const int t0 = blockIdx.y * QB, nq = min(QB, T - t0);
    for (int i = threadIdx.x; i < nq * H * D; i += blockDim.x) qs[i] = q[(int64_t) t0 * H * D + i];
    for (int i = threadIdx.x; i < nq * H; i += blockDim.x) ws[i] = w[(int64_t) t0 * H + i] * wscale;
    __syncthreads();
    const int last = pos0 + t0 + nq;
    const int d8_end = D >> 3;
    for (int s = blockIdx.x * blockDim.x + threadIdx.x; s < last; s += gridDim.x * blockDim.x) {
        float acc[QB][4];
#pragma unroll
        for (int i = 0; i < QB; ++i)
#pragma unroll
            for (int h = 0; h < 4; ++h) acc[i][h] = 0.f;
        const uint4 * kr = (const uint4 *) (K + (int64_t) s * D);
        for (int d8 = 0; d8 < d8_end; ++d8) {
            const uint4 raw = __ldg(kr + d8);
            const half2 * h2 = (const half2 *) &raw;
            const float2 f0 = __half22float2(h2[0]);
            const float2 f1 = __half22float2(h2[1]);
            const float2 f2 = __half22float2(h2[2]);
            const float2 f3 = __half22float2(h2[3]);
#pragma unroll
            for (int i = 0; i < QB; ++i) {
                if (i >= nq) break;
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    if (h >= H) break;
                    const float4 * qp = (const float4 *) (qs + (i * H + h) * D + d8 * 8);
                    const float4 qa = qp[0], qb = qp[1];
                    acc[i][h] += qa.x * f0.x + qa.y * f0.y + qa.z * f1.x + qa.w * f1.y +
                                 qb.x * f2.x + qb.y * f2.y + qb.z * f3.x + qb.w * f3.y;
                }
            }
        }
#pragma unroll
        for (int i = 0; i < QB; ++i) {
            if (i >= nq) break;
            if (s <= pos0 + t0 + i) {
                float sc = 0.f;
#pragma unroll
                for (int h = 0; h < 4; ++h)
                    if (h < H) sc += ws[i * H + h] * fmaxf(acc[i][h], 0.f);
                score[(int64_t) (t0 + i) * ld + s] = sc;
            }
        }
    }
}

// Prefill tensor-core indexer reduction: reduces cuBLAS dots [(t * H + h) * count + k] -> score[t * ld + first + k]
__global__ void __launch_bounds__(256) k_idx_reduce_tile(const float * __restrict__ dots, const float * __restrict__ w,
                                                         float wscale, float * __restrict__ score, int first, int count,
                                                         int64_t ld, int H, int pos0) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (k >= count || first + k > pos0 + t) return;
    float sc = 0.f;
    for (int h = 0; h < H; ++h)
        sc += (w[(int64_t) t * H + h] * wscale) * fmaxf(dots[((int64_t) t * H + h) * count + k], 0.f);
    score[(int64_t) t * ld + first + k] = sc;
}

// ------------------------------------------------------------------------------------------------ 3-pass radix top-k
__device__ __forceinline__ uint32_t ord(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// 3-pass radix select (11 + 11 + 10 bits, 2048-bucket SMEM histogram = 8 KB, parallel 32-warp bucket scan, early exit
// on exact bucket match, exact lower-index tie-breaking). Graph-safe via pos0_dev.
__global__ void __launch_bounds__(1024) k_topk_3pass(const float * __restrict__ score, int64_t ld,
                                                     const int * pos0_dev, int pos0_val, int K,
                                                     int32_t * __restrict__ idx, int * __restrict__ cnt) {
    const int t = blockIdx.x;
    const int pos0 = pos0_dev ? *pos0_dev : pos0_val;
    const int n = pos0 + t + 1;
    const float * row = score + (int64_t) t * ld;
    int32_t * out = idx + (int64_t) t * K;
    __shared__ int hist[2048];
    __shared__ int wtot[32];
    __shared__ uint32_t prefix_s;
    __shared__ int need_s, exact_s, eq_taken_s;
    if (n <= K) {
        for (int i = threadIdx.x; i < K; i += blockDim.x) out[i] = i < n ? i : -1;
        if (threadIdx.x == 0) cnt[t] = n;
        return;
    }
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    if (threadIdx.x == 0) { prefix_s = 0; need_s = K; exact_s = 0; }
    __syncthreads();
    constexpr int kShift[3] = {21, 10, 0};
    constexpr int kNB[3] = {2048, 2048, 1024};
    constexpr uint32_t kBMask[3] = {0x7FFu, 0x7FFu, 0x3FFu};
    uint32_t mask = 0;
    for (int pass = 0; pass < 3; ++pass) {
        if (exact_s) break;
        const int shift = kShift[pass], nb = kNB[pass];
        const uint32_t bmask = kBMask[pass];
        for (int i = threadIdx.x; i < nb; i += 1024) hist[i] = 0;
        __syncthreads();
        const uint32_t pre = prefix_s;
        for (int i = threadIdx.x; i < n; i += 1024) {
            const uint32_t v = ord(row[i]);
            if ((v & mask) == pre) atomicAdd(&hist[(v >> shift) & bmask], 1);
        }
        __syncthreads();
        // Parallel 32-warp bucket scan: warp w sums its contiguous range of (nb / 32) buckets
        const int per_w = nb >> 5;   // 64 or 32
        int sum_w = 0;
        for (int j = lane; j < per_w; j += 32) sum_w += hist[wp * per_w + j];
        sum_w = (int) wsum_((float) sum_w);   // exact for counts <= 2^24 (n <= 1M)
        if (lane == 0) wtot[wp] = sum_w;
        __syncthreads();
        if (threadIdx.x == 0) {
            int need = need_s;
            int w = 31;
            for (; w > 0; --w) {
                if (wtot[w] >= need) break;
                need -= wtot[w];
            }
            int b = (w + 1) * per_w - 1;
            for (; b > w * per_w; --b) {
                if (hist[b] >= need) break;
                need -= hist[b];
            }
            const uint32_t next_pre = pre | ((uint32_t) b << shift);
            prefix_s = next_pre;
            if (hist[b] == need) {
                exact_s = 1;   // every element >= next_pre is in the top-K, zero ties to break
                need_s = 0;
            } else {
                need_s = need;
            }
        }
        __syncthreads();
        mask |= bmask << shift;
    }
    const uint32_t thr = prefix_s;
    const int need_eq = need_s;
    const bool exact = exact_s != 0;
    if (threadIdx.x == 0) eq_taken_s = 0;
    __syncthreads();
    int above = 0;
    for (int c0 = 0; c0 < n; c0 += 1024) {
        const int i = c0 + threadIdx.x;
        const bool take = i < n && (exact ? (ord(row[i]) >= thr) : (ord(row[i]) > thr));
        const unsigned bal = __ballot_sync(0xffffffffu, take);
        if (lane == 0) wtot[wp] = __popc(bal);
        __syncthreads();
        int before = __popc(bal & ((1u << lane) - 1u));
        int tot = 0;
        for (int w2 = 0; w2 < 32; ++w2) {
            const int c = wtot[w2];
            if (w2 < wp) before += c;
            tot += c;
        }
        if (take) out[above + before] = i;
        above += tot;
        __syncthreads();
    }
    if (!exact && need_eq > 0) {
        for (int c0 = 0; c0 < n; c0 += 1024) {
            const int base = eq_taken_s;
            if (base >= need_eq) break;
            const int i = c0 + threadIdx.x;
            const bool eq = i < n && ord(row[i]) == thr;
            const unsigned bal = __ballot_sync(0xffffffffu, eq);
            if (lane == 0) wtot[wp] = __popc(bal);
            __syncthreads();
            int before = __popc(bal & ((1u << lane) - 1u));
            for (int w2 = 0; w2 < wp; ++w2) before += wtot[w2];
            if (eq && base + before < need_eq) out[above + base + before] = i;
            __syncthreads();
            if (threadIdx.x == 0) {
                int tot = 0;
                for (int w2 = 0; w2 < 32; ++w2) tot += wtot[w2];
                eq_taken_s = min(need_eq, base + tot);
            }
            __syncthreads();
        }
    }
    if (threadIdx.x == 0) {
        int k = above + eq_taken_s;
        cnt[t] = k;
        for (; k < K; ++k) out[k] = -1;
    }
}

// ------------------------------------------------------------------------------------------------ Tensor-Core Sparse MQA
// 8-warp (256-thread) mma.m8n8k4 sparse MQA for H = 16 query heads over 1 KV head of D = 256 (37.8 KB SMEM -> 2
// blocks/SM on V100). Because MQA has 16 query heads per KV head, Q[16, 256] x K[32, 256]^T and P[16, 32] x V[32, 256]
// are full M=16 tensor-core GEMMs even for T = 1 single-token decode.
constexpr int kD = 256, kTile = 32;
constexpr int kKS = kD + 8, kVS = kTile + 4;

__global__ void __launch_bounds__(256, 2) k_sparse_attn_tc(const float * __restrict__ q, int64_t ldq,
                                                           const half * __restrict__ Kc, const half * __restrict__ Vc,
                                                           const int32_t * __restrict__ idx, const int * __restrict__ cnt,
                                                           int Ksel, float scale, float * __restrict__ out,
                                                           float * __restrict__ part, int nsplit) {
    __shared__ __align__(16) half ks[kTile * kKS];      // [32][264] = 16896 B
    __shared__ __align__(16) half vs[kTile * kKS];      // [32][264] = 16896 B (row-major V, zero transpose!)
    __shared__ float ss[16][kTile];                     // S scores [16 heads][32 keys]
    __shared__ __align__(16) half ps[16][kTile];        // P weights [16 heads][32 keys]
    __shared__ int ks_idx[2][kTile];
    __shared__ float m_smem[16], l_smem[16], corr_smem[16];

    const int t = blockIdx.x, split = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int hg = warp & 1, w4 = warp >> 1;            // hg: 0..1 (8 heads each), w4: 0..3
    const int qp = (lane >> 2) & 3, j = (lane & 3) | ((lane >> 4) << 2);
    const int crow0 = (lane & 1) + ((lane >> 4) << 2), crow1 = crow0 + 2;

    const int n = cnt[t];
    const int per = ((n + nsplit - 1) / nsplit + kTile - 1) / kTile * kTile;
    const int k0 = split * per, k1 = min(n, k0 + per);

    if (tid < 16) { m_smem[tid] = -FLT_MAX; l_smem[tid] = 0.f; corr_smem[tid] = 1.f; }
    if (nsplit > 1 && k0 >= k1) {
        if (tid < 16) {
            float * pr = part + (((int64_t) split * gridDim.x + t) * 16 + tid) * (kD + 2);
            pr[kD] = -FLT_MAX;
            pr[kD + 1] = 0.f;
        }
        return;
    }

    // Load Q fragments for head (hg * 8 + j), dims (qp + 4*b)*32 .. +31, scaled by scale * log2(e)
    const float sc2 = scale * 1.4426950408889634f;
    uint32_t qa[2][16];
    {
        const float * qr = q + (int64_t) t * ldq + (hg * 8 + j) * kD;
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const int d0 = (qp + 4 * b) * 32;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float4 f = *(const float4 *) (qr + d0 + 4 * i);
                qa[b][2 * i] = h2u(__floats2half2_rn(sat_h(f.x * sc2), sat_h(f.y * sc2)));
                qa[b][2 * i + 1] = h2u(__floats2half2_rn(sat_h(f.z * sc2), sat_h(f.w * sc2)));
            }
        }
    }

    float o[2][8];   // output column tiles (w4 * 8 + qp + 4 * n) for heads hg*8 + crow0/crow1
#pragma unroll
    for (int nn = 0; nn < 2; ++nn)
#pragma unroll
        for (int i = 0; i < 8; ++i) o[nn][i] = 0.f;

    const int32_t * sel = idx + (int64_t) t * Ksel;
    if (k0 < k1 && tid < kTile) ks_idx[0][tid] = tid < min(kTile, k1 - k0) ? sel[k0 + tid] : -1;
    __syncthreads();
    int tile_i = 0;
    for (int base = k0; base < k1; base += kTile, ++tile_i) {
        const int nk = min(kTile, k1 - base);
        const int cur = tile_i & 1, nxt = cur ^ 1;
        // Coalesced 16-byte loads of K and V straight into row-major ks / vs (zero scalar transpose!)
        for (int i = tid; i < kTile * (kD / 8); i += 256) {
            const int key = i >> 5, c8 = (i & 31) * 8;
            const int s = ks_idx[cur][key];
            uint4 kv = make_uint4(0u, 0u, 0u, 0u), vv = make_uint4(0u, 0u, 0u, 0u);
            if (s >= 0) {
                kv = __ldg((const uint4 *) (Kc + (int64_t) s * kD + c8));
                vv = __ldg((const uint4 *) (Vc + (int64_t) s * kD + c8));
            }
            *(uint4 *) (ks + key * kKS + c8) = kv;
            *(uint4 *) (vs + key * kKS + c8) = vv;
        }
        // Preload next tile's indices before this barrier (eliminates 1 __syncthreads() per tile!)
        if (base + kTile < k1 && tid < kTile) {
            const int nk_n = min(kTile, k1 - (base + kTile));
            ks_idx[nxt][tid] = tid < nk_n ? sel[base + kTile + tid] : -1;
        }
        __syncthreads();

        // ---- S = Q K^T: warp (hg, w4) computes [8 heads x 8 keys (w4*8 .. w4*8+7)]
        float sv[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) sv[i] = 0.f;
        const half * kr = ks + (w4 * 8 + j) * kKS;
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            uint32_t kb[16];
            const uint4 * kp = (const uint4 *) (kr + (qp + 4 * b) * 32);
#pragma unroll
            for (int i = 0; i < 4; ++i) ((uint4 *) kb)[i] = kp[i];
#pragma unroll
            for (int kk = 0; kk < 8; ++kk)
                mma884(sv, qa[b][2 * kk], qa[b][2 * kk + 1], kb[2 * kk], kb[2 * kk + 1]);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            sv[i] += __shfl_xor_sync(0xffffffffu, sv[i], 4);
            sv[i] += __shfl_xor_sync(0xffffffffu, sv[i], 8);
        }
        if (qp == 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int hh = hg * 8 + ((i & 2) ? crow1 : crow0);
                const int kk = w4 * 8 + (i & 4) + (lane & 2) + (i & 1);
                ss[hh][kk] = sv[i];
            }
        }
        __syncthreads();

        // ---- Online softmax: 16 heads x 16 lanes/head (each lane holds keys sl and sl + 16)
        {
            const int sh_h = tid >> 4, sl = tid & 15;
            const int ka = sl, kb = sl + 16;
            const float va = ka < nk ? ss[sh_h][ka] : -FLT_MAX;
            const float vb = kb < nk ? ss[sh_h][kb] : -FLT_MAX;
            float mt = fmaxf(va, vb);
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, off));
            const float m_old = m_smem[sh_h];
            const float mn = fmaxf(m_old, mt);
            const float corr = mn == -FLT_MAX ? 1.f : exp2f(m_old - mn);
            const float pa = (ka < nk && mn != -FLT_MAX) ? exp2f(va - mn) : 0.f;
            const float pb = (kb < nk && mn != -FLT_MAX) ? exp2f(vb - mn) : 0.f;
            ps[sh_h][ka] = __float2half_rn(pa);
            ps[sh_h][kb] = __float2half_rn(pb);
            float ls = pa + pb;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) ls += __shfl_xor_sync(0xffffffffu, ls, off);
            if (sl == 0) {
                m_smem[sh_h] = mn;
                l_smem[sh_h] = l_smem[sh_h] * corr + ls;
                corr_smem[sh_h] = corr;
            }
        }
        __syncthreads();

        // ---- O = O * corr + P V via mma884_rr (row-major V, zero transpose!):
        //      warp (hg, w4) owns output columns (w4*8 + qp + 4*nn)*8
        {
            const float c0 = corr_smem[hg * 8 + crow0], c1 = corr_smem[hg * 8 + crow1];
            if (!__all_sync(0xffffffffu, c0 == 1.f && c1 == 1.f)) {
#pragma unroll
                for (int nn = 0; nn < 2; ++nn)
#pragma unroll
                    for (int i = 0; i < 8; ++i) o[nn][i] *= (i & 2) ? c1 : c0;
            }
            uint32_t pa[8][2];
            const uint2 * pp = (const uint2 *) &ps[hg * 8 + j][0];
#pragma unroll
            for (int sstep = 0; sstep < 8; ++sstep) {
                const uint2 v = pp[sstep];
                pa[sstep][0] = v.x;
                pa[sstep][1] = v.y;
            }
            const int b_row = lane & 3, b_col4 = (lane >> 4) * 4;
#pragma unroll
            for (int nn = 0; nn < 2; ++nn) {
                const int col_tile = w4 * 8 + qp + 4 * nn;
                const int vc0 = col_tile * 8 + b_col4;
#pragma unroll
                for (int sstep = 0; sstep < 8; ++sstep) {
                    const uint2 b = *(const uint2 *) (vs + (sstep * 4 + b_row) * kKS + vc0);
                    mma884_rr(o[nn], pa[sstep][0], pa[sstep][1], b.x, b.y);
                }
            }
        }
        __syncthreads();
    }

    // ---- Store result
    if (nsplit == 1) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int hh = hg * 8 + ((i & 2) ? crow1 : crow0);
            const float lv = l_smem[hh];
            const float inv = lv > 0.f ? 1.f / lv : 0.f;
            float * orow = out + ((int64_t) t * 16 + hh) * kD;
#pragma unroll
            for (int nn = 0; nn < 2; ++nn) {
                const int d = (w4 * 8 + qp + 4 * nn) * 8 + (i & 4) + (lane & 2) + (i & 1);
                orow[d] = o[nn][i] * inv;
            }
        }
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int hh = hg * 8 + ((i & 2) ? crow1 : crow0);
            float * pr = part + (((int64_t) split * gridDim.x + t) * 16 + hh) * (kD + 2);
#pragma unroll
            for (int nn = 0; nn < 2; ++nn) {
                const int d = (w4 * 8 + qp + 4 * nn) * 8 + (i & 4) + (lane & 2) + (i & 1);
                pr[d] = o[nn][i];
            }
            if (w4 == 0 && qp == 0 && (lane & 2) == 0 && (i & 5) == 0) {
                pr[kD] = m_smem[hh];
                pr[kD + 1] = l_smem[hh];
            }
        }
    }
}

// Combine splits (optionally writing ActQ8 directly so decode skips quantize_act before attn_out!)
__global__ void __launch_bounds__(256) k_sparse_combine(const float * __restrict__ part, int T, int H, int nsplit,
                                                        float * __restrict__ out, ActQ8 aq) {
    const int th = blockIdx.x, d = threadIdx.x;
    const int t = th / H, h = th % H;
    float M = -FLT_MAX;
    for (int s = 0; s < nsplit; ++s) {
        const float * pr = part + ((int64_t) s * T * H + th) * (kD + 2);
        if (pr[kD + 1] > 0.f) M = fmaxf(M, pr[kD]);
    }
    float L = 0.f, o = 0.f;
    for (int s = 0; s < nsplit; ++s) {
        const float * pr = part + ((int64_t) s * T * H + th) * (kD + 2);
        if (pr[kD + 1] == 0.f) continue;
        const float c = exp2f(pr[kD] - M);
        L += pr[kD + 1] * c;
        o += pr[d] * c;
    }
    const float v = L > 0.f ? o / L : 0.f;
    if (out) out[(int64_t) th * kD + d] = v;
    if (aq.q) {
        const int lane = d & 31;
        float amax = fabsf(v);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        const float dd = amax / 127.f;
        const float id = dd > 0.f ? 1.f / dd : 0.f;
        const int64_t col = (int64_t) h * kD + d;
        aq.q[(int64_t) t * aq.cols_pad + col] = (int8_t) __float2int_rn(v * id);
        if (aq.h) aq.h[(int64_t) t * aq.cols_pad + col] = __float2half_rn(sat_h(v));
        if (lane == 0) aq.d[(int64_t) t * (aq.cols_pad >> 5) + (col >> 5)] = dd;
    }
}

// Generic CUDA-core fallback if H != 16
__global__ void __launch_bounds__(512) k_sparse_attn_generic(const float * q, int64_t ldq, const half * Kc, const half * Vc,
                                                             const int32_t * idx, const int * cnt, int Ksel, int H,
                                                             float scale, float * out, float * part, int nsplit) {
    __shared__ __align__(16) half kt[kD][kTile + 2];
    __shared__ __align__(16) half vt[kTile][kD];
    __shared__ int ks[kTile];
    const int t = blockIdx.x, split = blockIdx.y;
    const int lane = threadIdx.x & 31, h = threadIdx.x >> 5;
    const int n = cnt[t];
    const int per = ((n + nsplit - 1) / nsplit + kTile - 1) / kTile * kTile;
    const int k0 = split * per, k1 = min(n, k0 + per);
    float qv[8];
    const float sc2 = scale * 1.4426950408889634f;
    if (h < H) {
        const float * qr = q + (int64_t) t * ldq + h * kD + lane * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) qv[i] = qr[i] * sc2;
    }
    float m = -FLT_MAX, l = 0.f, o[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) o[i] = 0.f;
    const int32_t * sel = idx + (int64_t) t * Ksel;
    for (int base = k0; base < k1; base += kTile) {
        const int nk = min(kTile, k1 - base);
        __syncthreads();
        if (threadIdx.x < kTile) ks[threadIdx.x] = threadIdx.x < nk ? sel[base + threadIdx.x] : -1;
        __syncthreads();
        for (int i = threadIdx.x; i < kTile * (kD / 8); i += blockDim.x) {
            const int key = i / (kD / 8), c8 = (i % (kD / 8)) * 8;
            const int s = ks[key];
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (s >= 0) {
                kv = *(const uint4 *) (Kc + (int64_t) s * kD + c8);
                vv = *(const uint4 *) (Vc + (int64_t) s * kD + c8);
            }
            const half * kh = (const half *) &kv;
#pragma unroll
            for (int j = 0; j < 8; ++j) kt[c8 + j][key] = kh[j];
            *(uint4 *) &vt[key][c8] = vv;
        }
        __syncthreads();
        if (h >= H) continue;
        float sco = 0.f;
#pragma unroll 4
        for (int src = 0; src < 32; ++src) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float qq = __shfl_sync(0xffffffffu, qv[i], src);
                sco += qq * __half2float(kt[src * 8 + i][lane]);
            }
        }
        if (lane >= nk) sco = -FLT_MAX;
        float mt = sco;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, off));
        const float mn = fmaxf(m, mt);
        const float corr = exp2f(m - mn);
        const float p = lane < nk ? exp2f(sco - mn) : 0.f;
        l = l * corr + wsum_(p);
#pragma unroll
        for (int i = 0; i < 8; ++i) o[i] *= corr;
        for (int key = 0; key < nk; ++key) {
            const float pk = __shfl_sync(0xffffffffu, p, key);
            const half * vr = &vt[key][lane * 8];
#pragma unroll
            for (int i = 0; i < 8; ++i) o[i] += pk * __half2float(vr[i]);
        }
        m = mn;
    }
    if (h >= H) return;
    if (nsplit == 1) {
        const float inv = l > 0.f ? 1.f / l : 0.f;
        float * orow = out + ((int64_t) t * H + h) * kD + lane * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) orow[i] = o[i] * inv;
    } else {
        float * pr = part + (((int64_t) split * gridDim.x + t) * H + h) * (kD + 2);
#pragma unroll
        for (int i = 0; i < 8; ++i) pr[lane * 8 + i] = o[i];
        if (lane == 0) { pr[kD] = m; pr[kD + 1] = l; }
    }
}

}  // namespace

void chonk_layernorm(const float * x, int64_t ldx, const float * w, const float * b, float * y, int64_t ldy, int rows, int n,
                     float eps, cudaStream_t s, ActQ8 * aq, half * yh) {
    if (rows <= 0) return;
    if (n == 3072 && (ldx & 3) == 0 && (!y || (ldy & 3) == 0)) {
        ActQ8 q{};
        if (aq) { aq->T = rows; aq->cols = aq->cols_pad = n; q = *aq; }
        k_layernorm_v2<3><<<rows, 256, 0, s>>>(x, ldx, w, b, y, ldy, q, yh, n, eps);
        check_launch("chonk_layernorm");
        return;
    }
    k_layernorm<<<rows, 256, 0, s>>>(x, ldx, w, b, y, ldy, n, eps);
    check_launch("chonk_layernorm");
}

void chonk_store_h(const float * x, int64_t ldx, half * dst, const int * pos0_dev, int pos0, int T, int D, cudaStream_t s) {
    if (T <= 0) return;
    k_store_h<<<T, 128, 0, s>>>(x, ldx, dst, pos0_dev, pos0, D);
    check_launch("chonk_store_h");
}

void chonk_dsa_select(const float * q, const float * w, float wscale, const half * IK, int T, int H, int D, int pos0, int topk,
                      float * score, int64_t ld, int32_t * idx, int * cnt, cudaStream_t s,
                      const int * pos0_dev, int max_keys) {
    if (T <= 0) return;
    if (H > 4 || D % 8) throw std::runtime_error("chonk_dsa_select: at most 4 indexer heads, D multiple of 8");
    // Fixed grid when pos0_dev != nullptr (CUDA graph capture): grid-stride over all keys up to *pos0_dev + T.
    const int n_keys = pos0_dev ? (max_keys > 0 ? max_keys : (int) ld) : (pos0 + T);
    const int gx = pos0_dev ? 144 : std::min((n_keys + 255) / 256, 288);
    if (T == 1) {
        constexpr int QB = 1;
        const size_t sh = (size_t) QB * H * D * 4 + (size_t) QB * H * 4;
        k_idx_scores_vec<QB><<<dim3(gx, 1), 256, sh, s>>>(q, w, wscale, IK, T, H, D, pos0_dev, pos0, score, ld);
    } else {
        constexpr int QB = 4;
        const size_t sh = (size_t) QB * H * D * 4 + (size_t) QB * H * 4;
        k_idx_scores_vec<QB><<<dim3(gx, (T + QB - 1) / QB), 256, sh, s>>>(q, w, wscale, IK, T, H, D, pos0_dev, pos0, score, ld);
    }
    k_topk_3pass<<<T, 1024, 0, s>>>(score, ld, pos0_dev, pos0, topk, idx, cnt);
    check_launch("chonk_dsa_select");
}

void chonk_dsa_select_tc(Gemm & gemm, const float * q, const float * w, float wscale, const half * IK, int T, int H, int D,
                         int pos0, int topk, float * score, int64_t ld, half * qh_scratch, float * dots_scratch,
                         int dots_cap_floats, int32_t * idx, int * cnt, cudaStream_t s) {
    if (T <= 0) return;
    const int n_keys = pos0 + T;
    const int tile = std::max(256, (dots_cap_floats / (T * H)) / 128 * 128);
    f32_to_f16(q, qh_scratch, (int64_t) T * H * D, s);
    for (int first = 0; first < n_keys; first += tile) {
        const int count = std::min(tile, n_keys - first);
        gemm.raw(IK + (int64_t) first * D, count, D, qh_scratch, D, T * H, dots_scratch, count, 0.f);
        k_idx_reduce_tile<<<dim3((count + 255) / 256, T), 256, 0, s>>>(dots_scratch, w, wscale, score, first, count, ld, H, pos0);
    }
    k_topk_3pass<<<T, 1024, 0, s>>>(score, ld, nullptr, pos0, topk, idx, cnt);
    check_launch("chonk_dsa_select_tc");
}

size_t chonk_sparse_attn_scratch_floats(int T, int H, int nsplit) { return (size_t) nsplit * T * H * (kD + 2); }

void chonk_sparse_attn(const float * q, const half * K, const half * V, const int32_t * idx, const int * cnt, int Ksel,
                       int T, int H, int D, float scale, float * out, float * scratch, int nsplit, cudaStream_t s,
                       int64_t ldq, ActQ8 * aq) {
    if (T <= 0) return;
    if (D != kD || H > 16) throw std::runtime_error("chonk_sparse_attn: head dim 256, at most 16 heads");
    if (ldq <= 0) ldq = (int64_t) H * D;
    static const bool tc_off = getenv("BNK_CHONK_DSA_TC") && atoi(getenv("BNK_CHONK_DSA_TC")) == 0;
    if (!tc_off && H == 16) {
        static bool carved[8] = {};
        int dev = 0;
        cudaGetDevice(&dev);
        if (dev >= 0 && dev < 8 && !carved[dev]) {
            cudaFuncSetAttribute(k_sparse_attn_tc, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            carved[dev] = true;
        }
        k_sparse_attn_tc<<<dim3(T, nsplit), 256, 0, s>>>(q, ldq, K, V, idx, cnt, Ksel, scale, out, scratch, nsplit);
    } else {
        k_sparse_attn_generic<<<dim3(T, nsplit), 32 * H, 0, s>>>(q, ldq, K, V, idx, cnt, Ksel, H, scale, out, scratch, nsplit);
    }
    if (nsplit > 1) {
        ActQ8 qout{};
        if (aq) { aq->T = T; aq->cols = aq->cols_pad = (int64_t) H * D; qout = *aq; }
        k_sparse_combine<<<T * H, kD, 0, s>>>(scratch, T, H, nsplit, out, qout);
    }
    check_launch("chonk_sparse_attn");
}

}  // namespace bnk
