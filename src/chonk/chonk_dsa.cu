// Mistral 5 Nano's sparse attention (DSA): vectorized LayerNorm, tensor-core prefill indexer & graph-safe decode
// indexer, 3-pass radix top-k (11+11+10 bits, parallel warp scan, exact tie-breaking), and 8-warp mma.m8n8k4
// tensor-core sparse MQA (16 query heads over 1 KV head of 256, fp16 cache). docs/NEMOCHONK.md.
#include "chonk/chonk_ops.h"
#include "kernels/bnkv.h"
#include "chonk/chonk_cache.cuh"
#include "core/util.h"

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
__device__ __forceinline__ uint32_t ord(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

constexpr int kDsaCandCap = 32768;
constexpr int kDsaMetaInts = 8;   // [0]=pre0, [1]=need0, [2]=bucket_cnt, [3]=exact0, [4]=out_pos, [5]=cand_pos, [6]=n, [7]=pad
constexpr int kDsaRowScratchInts = 2048 + kDsaMetaInts + 2 * kDsaCandCap;

__global__ void __launch_bounds__(256) k_dsa_init_hist(int32_t * __restrict__ scratch, int T) {
    const int t = blockIdx.x;
    uint32_t * base = (uint32_t *) (scratch + (size_t) t * kDsaRowScratchInts);
    for (int i = threadIdx.x; i < 2048 + kDsaMetaInts; i += 256) base[i] = 0u;
}

// Coalesced 16-lanes-per-key decode indexer (H = 4, D = 128) with fused Pass-0 11-bit histogram!
// Lanes 0..15 read K[s0][0..127] (256 contiguous bytes = 2 cache lines), lanes 16..31 read K[s1][0..127];
// all query weights sit in registers (zero SMEM reads in inner loop); block-local SMEM histogram flushed once at exit.
template <int QB>
__global__ void __launch_bounds__(256) k_idx_scores_coop_hist(bool q8, const float * __restrict__ q, const float * __restrict__ w,
                                                              float wscale, const half * __restrict__ K, int T,
                                                              const int * pos0_dev, int pos0_val,
                                                              float * __restrict__ score, int64_t ld,
                                                              int32_t * __restrict__ scratch) {
    __shared__ uint32_t shist[QB][2048];
    const int pos0 = pos0_dev ? *pos0_dev : pos0_val;
    const int t0 = blockIdx.y * QB, nq = min(QB, T - t0);
    for (int i = 0; i < QB; ++i)
        for (int b = threadIdx.x; b < 2048; b += 256) shist[i][b] = 0u;
    const int lane = threadIdx.x & 31;
    const int d8 = lane & 15;   // 0..15 -> 8 dims per lane = 128 dims across 16 lanes
    float qr[QB][4][8];
    float wr[QB][4];
#pragma unroll
    for (int i = 0; i < QB; ++i) {
        if (i < nq) {
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                const float4 * qp = (const float4 *) (q + ((int64_t) (t0 + i) * 4 + h) * 128 + d8 * 8);
                const float4 qa = __ldg(qp), qb = __ldg(qp + 1);
                qr[i][h][0] = qa.x; qr[i][h][1] = qa.y; qr[i][h][2] = qa.z; qr[i][h][3] = qa.w;
                qr[i][h][4] = qb.x; qr[i][h][5] = qb.y; qr[i][h][6] = qb.z; qr[i][h][7] = qb.w;
                wr[i][h] = __ldg(w + (int64_t) (t0 + i) * 4 + h) * wscale;
            }
        }
    }
    __syncthreads();
    const int last = pos0 + t0 + nq;
    const int key_in_blk = threadIdx.x >> 4;   // 0..15 (16 keys per block per iteration)
    for (int s0 = blockIdx.x * 16; s0 < last; s0 += gridDim.x * 16) {
        const int s = s0 + key_in_blk;
        const uint4 raw = s < last ? cache_get8<128>(K, s, d8 * 8, q8) : make_uint4(0u, 0u, 0u, 0u);
        const half2 * h2 = (const half2 *) &raw;
        const float2 f0 = __half22float2(h2[0]);
        const float2 f1 = __half22float2(h2[1]);
        const float2 f2 = __half22float2(h2[2]);
        const float2 f3 = __half22float2(h2[3]);
#pragma unroll
        for (int i = 0; i < QB; ++i) {
            if (i >= nq) break;
            float acc[4];
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                float a = qr[i][h][0] * f0.x + qr[i][h][1] * f0.y + qr[i][h][2] * f1.x + qr[i][h][3] * f1.y +
                          qr[i][h][4] * f2.x + qr[i][h][5] * f2.y + qr[i][h][6] * f3.x + qr[i][h][7] * f3.y;
                a += __shfl_xor_sync(0xffffffffu, a, 8);
                a += __shfl_xor_sync(0xffffffffu, a, 4);
                a += __shfl_xor_sync(0xffffffffu, a, 2);
                a += __shfl_xor_sync(0xffffffffu, a, 1);
                acc[h] = a;
            }
            if (d8 == 0 && s <= pos0 + t0 + i) {
                const float sc = wr[i][0] * fmaxf(acc[0], 0.f) + wr[i][1] * fmaxf(acc[1], 0.f) +
                                 wr[i][2] * fmaxf(acc[2], 0.f) + wr[i][3] * fmaxf(acc[3], 0.f);
                score[(int64_t) (t0 + i) * ld + s] = sc;
                atomicAdd(&shist[i][ord(sc) >> 21], 1u);
            }
        }
    }
    __syncthreads();
    for (int i = 0; i < nq; ++i) {
        uint32_t * gh = (uint32_t *) (scratch + (size_t) (t0 + i) * kDsaRowScratchInts);
        for (int b = threadIdx.x; b < 2048; b += 256) {
            const uint32_t c = shist[i][b];
            if (c) atomicAdd(&gh[b], c);
        }
    }
}

// Generic fallback decode indexer when H != 4 or D != 128 or no topk_scratch
template <int QB>
__global__ void __launch_bounds__(256) k_idx_scores_vec(bool q8, const float * __restrict__ q, const float * __restrict__ w,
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
        for (int d8 = 0; d8 < d8_end; ++d8) {
            const uint4 raw = q8 ? cache_get8<128>(K, s, d8 * 8, true)
                                 : __ldg((const uint4 *)(K + (int64_t)s * D) + d8);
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

// Fused Prefill Tensor-Core Indexer (H = 4, D = 128): computes Q[16*4, 128] * IK[32, 128]^T in FP32 via mma884,
// applies ReLU + weighted 4-head reduction in 1 warp shuffle (lane ^ 1 holds the paired head!), skips future causal
// blocks, and writes FP32 score directly — ZERO dots_scratch HBM traffic (saves 68.7 GB/chunk at 128K)!
__global__ void __launch_bounds__(256, 3) k_idx_scores_tc_fused(bool q8, const half * __restrict__ qh, const float * __restrict__ w,
                                                                float wscale, const half * __restrict__ IK, int T, int pos0,
                                                                float * __restrict__ score, int64_t ld) {
    constexpr int kQT = 16, kKT = 32, kD_idx = 128, kLd = kD_idx + 8;   // 136 halves = 272 B (bank-conflict-free)
    const int t0 = blockIdx.y * kQT;
    const int k0 = blockIdx.x * kKT;
    const int nt = min(kQT, T - t0);
    const int max_key = pos0 + t0 + nt - 1;
    if (k0 > max_key) return;   // entire tile is strictly causal-future -> skip!
    const int nk = min(kKT, max_key + 1 - k0);
    __shared__ __align__(16) half sq[kQT * 4][kLd];   // 64 * 136 * 2 = 17,408 B
    __shared__ __align__(16) half sk[kKT][kLd];       // 32 * 136 * 2 =  8,704 B (total 26.1 KB -> 3 blocks/SM!)
    __shared__ float sw[kQT][4];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int qp = (lane >> 2) & 3, j = (lane & 3) | ((lane >> 4) << 2);
    // Coalesced uint4 loads of qh (nt*4 rows x 16 uint4s) and IK (nk rows x 16 uint4s)
    const int q_u4 = nt * 4 * 16;
    for (int idx = tid; idx < q_u4; idx += 256) {
        const int r = idx >> 4, c8 = (idx & 15) * 8;
        *(uint4 *) (sq[r] + c8) = __ldg((const uint4 *) (qh + (int64_t) (t0 * 4 + r) * kD_idx + c8));
    }
    const int k_u4 = nk * 16;
    for (int idx = tid; idx < k_u4; idx += 256) {
        const int r = idx >> 4, c8 = (idx & 15) * 8;
        *(uint4 *) (sk[r] + c8) = cache_get8<128>(IK, k0 + r, c8, q8);
    }
    if (tid < nt * 4) sw[0][tid] = __ldg(w + (int64_t) t0 * 4 + tid) * wscale;
    __syncthreads();

    // Warp w owns 8 head rows = 2 tokens: tok0 = t0 + 2*w (rows 0..3), tok1 = t0 + 2*w + 1 (rows 4..7)
    if (warp * 2 >= nt) return;
    const half * ra = sq[warp * 8 + j] + qp * 32;
    uint32_t af[16];
#pragma unroll
    for (int i = 0; i < 4; ++i) ((uint4 *) af)[i] = ((const uint4 *) ra)[i];

    // Preload weights for the 2 heads owned by this lane (even lane: heads 0,2; odd lane: heads 1,3)
    const int local_tok = warp * 2 + (lane >> 4);
    const int tok = t0 + local_tok;
    const int h_lo = lane & 1;
    const float w_lo = local_tok < nt ? sw[local_tok][h_lo] : 0.f;
    const float w_hi = local_tok < nt ? sw[local_tok][h_lo + 2] : 0.f;

    const int nkt = (nk + 7) >> 3;
    for (int kt = 0; kt < nkt; ++kt) {
        const half * rb = sk[kt * 8 + j] + qp * 32;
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
        // In qp == 0: lane^1 holds the other 2 heads of the exact same (tok, col) for each of the 4 columns!
        // Col mapping for i in {0,1,4,5} (pair with i+2 = {2,3,6,7}): col = kt*8 + (i&4) + (lane&2) + (i&1)
        const float p0 = w_lo * fmaxf(acc[0], 0.f) + w_hi * fmaxf(acc[2], 0.f);
        const float p1 = w_lo * fmaxf(acc[1], 0.f) + w_hi * fmaxf(acc[3], 0.f);
        const float p2 = w_lo * fmaxf(acc[4], 0.f) + w_hi * fmaxf(acc[6], 0.f);
        const float p3 = w_lo * fmaxf(acc[5], 0.f) + w_hi * fmaxf(acc[7], 0.f);
        const float s0 = p0 + __shfl_xor_sync(0xffffffffu, p0, 1);
        const float s1 = p1 + __shfl_xor_sync(0xffffffffu, p1, 1);
        const float s2 = p2 + __shfl_xor_sync(0xffffffffu, p2, 1);
        const float s3 = p3 + __shfl_xor_sync(0xffffffffu, p3, 1);
        if (qp == 0 && h_lo == 0 && local_tok < nt) {
            const int c_base = k0 + kt * 8 + (lane & 2);
            const int klim = pos0 + tok;
            float * srow = score + (int64_t) tok * ld;
            if (c_base + 0 <= klim) srow[c_base + 0] = s0;
            if (c_base + 1 <= klim) srow[c_base + 1] = s1;
            if (c_base + 4 <= klim) srow[c_base + 4] = s2;
            if (c_base + 5 <= klim) srow[c_base + 5] = s3;
        }
    }
}

// Prefill tensor-core indexer reduction fallback (used only if H != 4 or D != 128)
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

// ------------------------------------------------------------------------------------------------ Multi-block exact top-k (decode)
__global__ void __launch_bounds__(1024) k_topk_pass0_scan(const int * pos0_dev, int pos0_val, int K,
                                                          int32_t * __restrict__ scratch) {
    const int t = blockIdx.x;
    const int pos0 = pos0_dev ? *pos0_dev : pos0_val;
    const int n = pos0 + t + 1;
    uint32_t * gh = (uint32_t *) (scratch + (size_t) t * kDsaRowScratchInts);
    uint32_t * meta = gh + 2048;
    if (n <= K) {
        if (threadIdx.x == 0) meta[6] = (uint32_t) n;
        return;
    }
    __shared__ uint32_t hist[2048];
    __shared__ uint32_t wtot[32];
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    for (int i = threadIdx.x; i < 2048; i += 1024) hist[i] = gh[i];
    __syncthreads();
    uint32_t sum_w = 0u;
    for (int j = lane; j < 64; j += 32) sum_w += hist[wp * 64 + j];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum_w += __shfl_xor_sync(0xffffffffu, sum_w, o);
    if (lane == 0) wtot[wp] = sum_w;
    __syncthreads();
    if (threadIdx.x == 0) {
        int need = K;
        int w = 31;
        for (; w > 0; --w) {
            if ((int) wtot[w] >= need) break;
            need -= (int) wtot[w];
        }
        int b = (w + 1) * 64 - 1;
        for (; b > w * 64; --b) {
            if ((int) hist[b] >= need) break;
            need -= (int) hist[b];
        }
        const uint32_t bcnt = hist[b];
        meta[0] = (uint32_t) b << 21;
        meta[1] = (bcnt == (uint32_t) need) ? 0u : (uint32_t) need;
        meta[2] = bcnt;
        meta[3] = (bcnt == (uint32_t) need) ? 1u : 0u;
        meta[6] = (uint32_t) n;
    }
}

__global__ void __launch_bounds__(256) k_topk_filter(const float * __restrict__ score, int64_t ld, int K,
                                                     int32_t * __restrict__ scratch,
                                                     int32_t * __restrict__ idx, int * __restrict__ cnt) {
    const int t = blockIdx.y;
    uint32_t * gh = (uint32_t *) (scratch + (size_t) t * kDsaRowScratchInts);
    uint32_t * meta = gh + 2048;
    const int n = (int) meta[6];
    int32_t * out = idx + (int64_t) t * K;
    if (n <= K) {
        if (blockIdx.x == 0) {
            for (int i = threadIdx.x; i < K; i += 256) out[i] = i < n ? i : -1;
            if (threadIdx.x == 0) cnt[t] = n;
        }
        return;
    }
    const uint32_t pre0 = meta[0];
    const uint32_t bcnt = meta[2];
    const bool exact0 = meta[3] != 0u;
    const bool collect = !exact0 && bcnt <= (uint32_t) kDsaCandCap;
    uint32_t * cand_ord = meta + kDsaMetaInts;
    int32_t * cand_idx = (int32_t *) (cand_ord + kDsaCandCap);
    const float * row = score + (int64_t) t * ld;
    const int lane = threadIdx.x & 31;
    const unsigned lmask = (1u << lane) - 1u;
    const int n4 = (((uintptr_t) row & 15) == 0) ? (n >> 2) : 0;
    const float4 * row4 = (const float4 *) row;
    const int stride4 = gridDim.x * 256;
    for (int q0 = blockIdx.x * 256; q0 < n4; q0 += stride4) {
        const int q = q0 + threadIdx.x;
        const bool q_ok = q < n4;
        const float4 v4 = q_ok ? __ldg(row4 + q) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float vals[4] = {v4.x, v4.y, v4.z, v4.w};
        const int base_i = q << 2;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint32_t ov = q_ok ? ord(vals[c]) : 0u;
            const uint32_t hi = ov & 0xFFE00000u;
            const bool take = q_ok && (exact0 ? (hi >= pre0) : (hi > pre0));
            const unsigned bal = __ballot_sync(0xffffffffu, take);
            if (bal) {
                uint32_t wp_base = 0u;
                if (lane == 0) wp_base = atomicAdd(&meta[4], (uint32_t) __popc(bal));
                wp_base = __shfl_sync(0xffffffffu, wp_base, 0);
                if (take) {
                    const uint32_t p = wp_base + (uint32_t) __popc(bal & lmask);
                    if ((int) p < K) out[p] = base_i + c;
                }
            }
            if (collect) {
                const bool is_c = q_ok && (hi == pre0);
                const unsigned cbal = __ballot_sync(0xffffffffu, is_c);
                if (cbal) {
                    uint32_t cp_base = 0u;
                    if (lane == 0) cp_base = atomicAdd(&meta[5], (uint32_t) __popc(cbal));
                    cp_base = __shfl_sync(0xffffffffu, cp_base, 0);
                    if (is_c) {
                        const uint32_t cp = cp_base + (uint32_t) __popc(cbal & lmask);
                        if (cp < (uint32_t) kDsaCandCap) {
                            cand_ord[cp] = ov;
                            cand_idx[cp] = base_i + c;
                        }
                    }
                }
            }
        }
    }
    // Tail elements (n % 4, or full scalar scan if row is unaligned)
    for (int i0 = (n4 << 2) + blockIdx.x * 256; i0 < n; i0 += gridDim.x * 256) {
        const int i = i0 + threadIdx.x;
        const bool in_r = i < n;
        const uint32_t ov = in_r ? ord(__ldg(row + i)) : 0u;
        const uint32_t hi = ov & 0xFFE00000u;
        const bool take = in_r && (exact0 ? (hi >= pre0) : (hi > pre0));
        const unsigned bal = __ballot_sync(0xffffffffu, take);
        if (bal) {
            uint32_t wp_base = 0u;
            if (lane == 0) wp_base = atomicAdd(&meta[4], (uint32_t) __popc(bal));
            wp_base = __shfl_sync(0xffffffffu, wp_base, 0);
            if (take) {
                const uint32_t p = wp_base + (uint32_t) __popc(bal & lmask);
                if ((int) p < K) out[p] = i;
            }
        }
        if (collect) {
            const bool is_c = in_r && (hi == pre0);
            const unsigned cbal = __ballot_sync(0xffffffffu, is_c);
            if (cbal) {
                uint32_t cp_base = 0u;
                if (lane == 0) cp_base = atomicAdd(&meta[5], (uint32_t) __popc(cbal));
                cp_base = __shfl_sync(0xffffffffu, cp_base, 0);
                if (is_c) {
                    const uint32_t cp = cp_base + (uint32_t) __popc(cbal & lmask);
                    if (cp < (uint32_t) kDsaCandCap) {
                        cand_ord[cp] = ov;
                        cand_idx[cp] = i;
                    }
                }
            }
        }
    }
}

// Finishes exact Pass 1 + Pass 2 + lowest-index tie-breaking on compacted candidates (typically 200-4K items, <5 us!)
// and runs an 11-stage in-SMEM bitonic sort on the <=2048 outputs so indices are strictly ascending & 100% deterministic.
__global__ void __launch_bounds__(1024) k_topk_finish(const float * __restrict__ score, int64_t ld, int K,
                                                      int32_t * __restrict__ scratch,
                                                      int32_t * __restrict__ idx, int * __restrict__ cnt) {
    const int t = blockIdx.x;
    uint32_t * gh = (uint32_t *) (scratch + (size_t) t * kDsaRowScratchInts);
    uint32_t * meta = gh + 2048;
    const int n = (int) meta[6];
    if (n <= K) return;
    int32_t * out = idx + (int64_t) t * K;
    const uint32_t pre0 = meta[0];
    const int need0 = (int) meta[1];
    const uint32_t bcnt = meta[2];
    const bool exact0 = meta[3] != 0u;
    int above = (int) meta[4];

    __shared__ int hist[2048];
    __shared__ int wtot[32];
    __shared__ uint32_t prefix_s;
    __shared__ int need_s, exact_s, eq_taken_s;
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;

    if (!exact0) {
        if (bcnt <= (uint32_t) kDsaCandCap) {
            uint32_t * cand_ord = meta + kDsaMetaInts;
            int32_t * cand_idx = (int32_t *) (cand_ord + kDsaCandCap);
            const int cn = (int) meta[5];
            if (threadIdx.x == 0) { prefix_s = pre0; need_s = need0; exact_s = 0; }
            __syncthreads();
            constexpr int kShift[2] = {10, 0};
            constexpr int kNB[2] = {2048, 1024};
            constexpr uint32_t kBMask[2] = {0x7FFu, 0x3FFu};
            uint32_t mask = 0xFFE00000u;
            for (int pass = 0; pass < 2; ++pass) {
                if (exact_s) break;
                const int shift = kShift[pass], nb = kNB[pass];
                const uint32_t bmask = kBMask[pass];
                for (int i = threadIdx.x; i < nb; i += 1024) hist[i] = 0;
                __syncthreads();
                const uint32_t pre = prefix_s;
                for (int i = threadIdx.x; i < cn; i += 1024) {
                    const uint32_t v = cand_ord[i];
                    if ((v & mask) == pre) atomicAdd(&hist[(v >> shift) & bmask], 1);
                }
                __syncthreads();
                const int per_w = nb >> 5;
                int sum_w = 0;
                for (int j = lane; j < per_w; j += 32) sum_w += hist[wp * per_w + j];
                sum_w = (int) wsum_((float) sum_w);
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
                    if (hist[b] == need) { exact_s = 1; need_s = 0; }
                    else { need_s = need; }
                }
                __syncthreads();
                mask |= bmask << shift;
            }
            const uint32_t thr = prefix_s;
            const int need_eq = need_s;
            const bool exact = exact_s != 0;
            // Append strictly-above (or >= if exact) candidates to out[above..]
            for (int c0 = 0; c0 < cn; c0 += 1024) {
                const int i = c0 + threadIdx.x;
                const bool take = i < cn && (exact ? (cand_ord[i] >= thr) : (cand_ord[i] > thr));
                const unsigned bal = __ballot_sync(0xffffffffu, take);
                if (lane == 0) wtot[wp] = __popc(bal);
                __syncthreads();
                int wpre = lane < 32 ? wtot[lane] : 0;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const int up = __shfl_up_sync(0xffffffffu, wpre, o);
                    if (lane >= o) wpre += up;
                }
                const int before = __shfl_sync(0xffffffffu, wpre, wp) - wtot[wp] + __popc(bal & ((1u << lane) - 1u));
                const int tot = __shfl_sync(0xffffffffu, wpre, 31);
                if (take && above + before < K) out[above + before] = cand_idx[i];
                above += tot;
                __syncthreads();
            }
            // Exact lowest-index tie-breaking when cand has multiple bit-identical scores at thr
            if (!exact && need_eq > 0) {
                // Compact tied indices into cand_ord (reused as eq_idx[])
                int eq_n = 0;
                for (int c0 = 0; c0 < cn; c0 += 1024) {
                    const int i = c0 + threadIdx.x;
                    const bool eq = i < cn && cand_ord[i] == thr;
                    const unsigned bal = __ballot_sync(0xffffffffu, eq);
                    if (lane == 0) wtot[wp] = __popc(bal);
                    __syncthreads();
                    int wpre = lane < 32 ? wtot[lane] : 0;
#pragma unroll
                    for (int o = 1; o < 32; o <<= 1) {
                        const int up = __shfl_up_sync(0xffffffffu, wpre, o);
                        if (lane >= o) wpre += up;
                    }
                    const int before = __shfl_sync(0xffffffffu, wpre, wp) - wtot[wp] + __popc(bal & ((1u << lane) - 1u));
                    const int tot = __shfl_sync(0xffffffffu, wpre, 31);
                    if (eq) cand_ord[eq_n + before] = (uint32_t) cand_idx[i];
                    eq_n += tot;
                    __syncthreads();
                }
                if (eq_n <= need_eq) {
                    for (int i = threadIdx.x; i < eq_n; i += 1024)
                        if (above + i < K) out[above + i] = (int32_t) cand_ord[i];
                    above += eq_n;
                } else {
                    // 2-pass ascending radix select (11 + 10 bits, covers idx up to 2^21 = 2M) for exact lowest indices!
                    if (threadIdx.x == 0) { prefix_s = 0u; need_s = need_eq; exact_s = 0; }
                    __syncthreads();
                    uint32_t imask = 0u;
                    constexpr int iShift[2] = {10, 0};
                    constexpr int iNB[2] = {2048, 1024};
                    constexpr uint32_t iBMask[2] = {0x7FFu, 0x3FFu};
                    for (int pass = 0; pass < 2; ++pass) {
                        if (exact_s) break;
                        const int shift = iShift[pass], nb = iNB[pass];
                        const uint32_t bmask = iBMask[pass];
                        for (int i = threadIdx.x; i < nb; i += 1024) hist[i] = 0;
                        __syncthreads();
                        const uint32_t pre = prefix_s;
                        for (int i = threadIdx.x; i < eq_n; i += 1024) {
                            const uint32_t v = cand_ord[i];
                            if ((v & imask) == pre) atomicAdd(&hist[(v >> shift) & bmask], 1);
                        }
                        __syncthreads();
                        const int per_w = nb >> 5;
                        int sum_w = 0;
                        for (int j = lane; j < per_w; j += 32) sum_w += hist[wp * per_w + j];
                        sum_w = (int) wsum_((float) sum_w);
                        if (lane == 0) wtot[wp] = sum_w;
                        __syncthreads();
                        if (threadIdx.x == 0) {
                            int need = need_s;
                            int w = 0;
                            for (; w < 31; ++w) {
                                if (wtot[w] >= need) break;
                                need -= wtot[w];
                            }
                            int b = w * per_w;
                            for (; b < (w + 1) * per_w - 1; ++b) {
                                if (hist[b] >= need) break;
                                need -= hist[b];
                            }
                            prefix_s = pre | ((uint32_t) b << shift);
                            if (hist[b] == need) { exact_s = 1; need_s = 0; }
                            else { need_s = need; }
                        }
                        __syncthreads();
                        imask |= bmask << shift;
                    }
                    const uint32_t ithr = prefix_s;
                    for (int c0 = 0; c0 < eq_n; c0 += 1024) {
                        const int i = c0 + threadIdx.x;
                        const bool take = i < eq_n && cand_ord[i] <= ithr;
                        const unsigned bal = __ballot_sync(0xffffffffu, take);
                        if (lane == 0) wtot[wp] = __popc(bal);
                        __syncthreads();
                        int wpre = lane < 32 ? wtot[lane] : 0;
#pragma unroll
                        for (int o = 1; o < 32; o <<= 1) {
                            const int up = __shfl_up_sync(0xffffffffu, wpre, o);
                            if (lane >= o) wpre += up;
                        }
                        const int before = __shfl_sync(0xffffffffu, wpre, wp) - wtot[wp] + __popc(bal & ((1u << lane) - 1u));
                        const int tot = __shfl_sync(0xffffffffu, wpre, 31);
                        if (take && above + before < K) out[above + before] = (int32_t) cand_ord[i];
                        above += tot;
                        __syncthreads();
                    }
                }
            }
        } else {
            // Fallback when bucket_cnt > kDsaCandCap (e.g. >32K identical 0.0f scores): scan score[t] restricted to pre0
            const float * row = score + (int64_t) t * ld;
            if (threadIdx.x == 0) { prefix_s = pre0; need_s = need0; exact_s = 0; eq_taken_s = 0; }
            __syncthreads();
            constexpr int kShift[2] = {10, 0};
            constexpr int kNB[2] = {2048, 1024};
            constexpr uint32_t kBMask[2] = {0x7FFu, 0x3FFu};
            uint32_t mask = 0xFFE00000u;
            for (int pass = 0; pass < 2; ++pass) {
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
                const int per_w = nb >> 5;
                int sum_w = 0;
                for (int j = lane; j < per_w; j += 32) sum_w += hist[wp * per_w + j];
                sum_w = (int) wsum_((float) sum_w);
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
                    if (hist[b] == need) { exact_s = 1; need_s = 0; }
                    else { need_s = need; }
                }
                __syncthreads();
                mask |= bmask << shift;
            }
            const uint32_t thr = prefix_s;
            const int need_eq = need_s;
            const bool exact = exact_s != 0;
            for (int c0 = 0; c0 < n; c0 += 1024) {
                const int i = c0 + threadIdx.x;
                const uint32_t ov = i < n ? ord(row[i]) : 0u;
                const bool take = i < n && (ov & 0xFFE00000u) == pre0 && (exact ? (ov >= thr) : (ov > thr));
                const unsigned bal = __ballot_sync(0xffffffffu, take);
                if (lane == 0) wtot[wp] = __popc(bal);
                __syncthreads();
                int wpre = lane < 32 ? wtot[lane] : 0;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const int up = __shfl_up_sync(0xffffffffu, wpre, o);
                    if (lane >= o) wpre += up;
                }
                const int before = __shfl_sync(0xffffffffu, wpre, wp) - wtot[wp] + __popc(bal & ((1u << lane) - 1u));
                const int tot = __shfl_sync(0xffffffffu, wpre, 31);
                if (take && above + before < K) out[above + before] = i;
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
                    int wpre = lane < 32 ? wtot[lane] : 0;
#pragma unroll
                    for (int o = 1; o < 32; o <<= 1) {
                        const int up = __shfl_up_sync(0xffffffffu, wpre, o);
                        if (lane >= o) wpre += up;
                    }
                    const int before = __shfl_sync(0xffffffffu, wpre, wp) - wtot[wp] + __popc(bal & ((1u << lane) - 1u));
                    const int tot = __shfl_sync(0xffffffffu, wpre, 31);
                    if (eq && base + before < need_eq && above + base + before < K) out[above + base + before] = i;
                    __syncthreads();
                    if (threadIdx.x == 0) eq_taken_s = min(need_eq, base + tot);
                    __syncthreads();
                }
                above += eq_taken_s;
            }
        }
    }

    const int total = min(above, K);
    // Deterministic ascending bitonic sort in SMEM (reusing hist[2048]) for K <= 2048:
    // guarantees bit-exact identical index order to k_topk_3pass AND improves KV L2 locality in k_sparse_attn_tc!
    if (K <= 2048) {
        __syncthreads();
        hist[threadIdx.x] = threadIdx.x < total ? out[threadIdx.x] : 0x7fffffff;
        hist[threadIdx.x + 1024] = (threadIdx.x + 1024) < total ? out[threadIdx.x + 1024] : 0x7fffffff;
        __syncthreads();
        for (int k = 2; k <= 2048; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                const int block_i = threadIdx.x / j;
                const int lo = block_i * 2 * j + (threadIdx.x % j);
                const int hi = lo + j;
                const int a = hist[lo], b = hist[hi];
                const bool asc = ((lo & k) == 0);
                if ((a > b) == asc) { hist[lo] = b; hist[hi] = a; }
                __syncthreads();
            }
        }
        if (threadIdx.x < K) out[threadIdx.x] = threadIdx.x < total ? hist[threadIdx.x] : -1;
        if (threadIdx.x + 1024 < K) out[threadIdx.x + 1024] = (threadIdx.x + 1024) < total ? hist[threadIdx.x + 1024] : -1;
    } else {
        for (int i = total + threadIdx.x; i < K; i += 1024) out[i] = -1;
    }
    if (threadIdx.x == 0) cnt[t] = total;
}

// ------------------------------------------------------------------------------------------------ 3-pass radix top-k (prefill)
// 3-pass radix select (11 + 11 + 10 bits, 2048-bucket SMEM histogram = 8 KB, vectorized float4 loads + warp-coalesced
// __match_any_sync histogram updates + warp-shuffle scan, exact lower-index tie-breaking). Graph-safe via pos0_dev.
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
    const int n4 = (((uintptr_t) row & 15) == 0) ? (n >> 2) : 0;
    const float4 * row4 = (const float4 *) row;
    uint32_t mask = 0;
    for (int pass = 0; pass < 3; ++pass) {
        if (exact_s) break;
        const int shift = kShift[pass], nb = kNB[pass];
        const uint32_t bmask = kBMask[pass];
        for (int i = threadIdx.x; i < nb; i += 1024) hist[i] = 0;
        __syncthreads();
        const uint32_t pre = prefix_s;
        auto hist_add = [&](uint32_t v, bool active) {
            const unsigned amask = __ballot_sync(0xffffffffu, active);
            if (!amask) return;
            const uint32_t b = active ? ((v >> shift) & bmask) : 0xffffffffu;
            const unsigned same = __match_any_sync(0xffffffffu, b) & amask;
            if (active && lane == (__ffs(same) - 1)) atomicAdd(&hist[b], __popc(same));
        };
        for (int q0 = 0; q0 < n4; q0 += 1024) {
            const int q = q0 + threadIdx.x;
            const bool q_ok = q < n4;
            const float4 v4 = q_ok ? __ldg(row4 + q) : make_float4(0.f, 0.f, 0.f, 0.f);
            const uint32_t o0 = ord(v4.x), o1 = ord(v4.y), o2 = ord(v4.z), o3 = ord(v4.w);
            hist_add(o0, q_ok && (o0 & mask) == pre);
            hist_add(o1, q_ok && (o1 & mask) == pre);
            hist_add(o2, q_ok && (o2 & mask) == pre);
            hist_add(o3, q_ok && (o3 & mask) == pre);
        }
        // Tail elements (n % 4, or full scalar scan if row is unaligned)
        for (int c0 = n4 << 2; c0 < n; c0 += 1024) {
            const int i = c0 + threadIdx.x;
            const bool in_r = i < n;
            const uint32_t v = in_r ? ord(__ldg(row + i)) : 0u;
            hist_add(v, in_r && ((v & mask) == pre));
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
        const bool take = i < n && (exact ? (ord(__ldg(row + i)) >= thr) : (ord(__ldg(row + i)) > thr));
        const unsigned bal = __ballot_sync(0xffffffffu, take);
        if (lane == 0) wtot[wp] = __popc(bal);
        __syncthreads();
        int wpre = lane < 32 ? wtot[lane] : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, wpre, o);
            if (lane >= o) wpre += up;
        }
        const int before = __shfl_sync(0xffffffffu, wpre, wp) - wtot[wp] + __popc(bal & ((1u << lane) - 1u));
        const int tot = __shfl_sync(0xffffffffu, wpre, 31);
        if (take) out[above + before] = i;
        above += tot;
        __syncthreads();
    }
    if (!exact && need_eq > 0) {
        for (int c0 = 0; c0 < n; c0 += 1024) {
            const int base = eq_taken_s;
            if (base >= need_eq) break;
            const int i = c0 + threadIdx.x;
            const bool eq = i < n && ord(__ldg(row + i)) == thr;
            const unsigned bal = __ballot_sync(0xffffffffu, eq);
            if (lane == 0) wtot[wp] = __popc(bal);
            __syncthreads();
            int wpre = lane < 32 ? wtot[lane] : 0;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int up = __shfl_up_sync(0xffffffffu, wpre, o);
                if (lane >= o) wpre += up;
            }
            const int before = __shfl_sync(0xffffffffu, wpre, wp) - wtot[wp] + __popc(bal & ((1u << lane) - 1u));
            const int tot = __shfl_sync(0xffffffffu, wpre, 31);
            if (eq && base + before < need_eq) out[above + base + before] = i;
            __syncthreads();
            if (threadIdx.x == 0) eq_taken_s = min(need_eq, base + tot);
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

__global__ void __launch_bounds__(256, 2) k_sparse_attn_tc(bool q8, const float * __restrict__ q, int64_t ldq,
                                                           const half * __restrict__ Kc, const half * __restrict__ Vc,
                                                           const int32_t * __restrict__ idx, const int * __restrict__ cnt,
                                                           int Ksel, float scale, float * __restrict__ out,
                                                           half * __restrict__ out_h,
                                                           float * __restrict__ part, int nsplit) {
    __shared__ __align__(16) half ks[kTile * kKS];          // [32][264] = 16896 B
    __shared__ __align__(16) half vs[kTile * kKS];          // [32][264] = 16896 B (row-major V, zero transpose!)
    __shared__ float ss[16][kTile + 1];                     // S scores [16 heads][33] (bank-conflict-free)
    __shared__ __align__(16) half ps[16][kTile + 4];        // P weights [16 heads][36] (8-byte aligned, bank-conflict-free)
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
                kv = cache_get8<256>(Kc, s, c8, q8);
                vv = cache_get8<256>(Vc, s, c8, q8);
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
            float * orow = out ? out + ((int64_t) t * 16 + hh) * kD : nullptr;
            half * hrow = out_h ? out_h + ((int64_t) t * 16 + hh) * kD : nullptr;
#pragma unroll
            for (int nn = 0; nn < 2; ++nn) {
                const int d = (w4 * 8 + qp + 4 * nn) * 8 + (i & 4) + (lane & 2) + (i & 1);
                const float val = o[nn][i] * inv;
                if (orow) orow[d] = val;
                if (hrow) hrow[d] = __float2half_rn(sat_h(val));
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

// Combine splits (precomputes per-split softmax weights once in SMEM; optionally writes ActQ8 directly!)
__global__ void __launch_bounds__(256) k_sparse_combine(const float * __restrict__ part, int T, int H, int nsplit,
                                                        float * __restrict__ out, ActQ8 aq) {
    __shared__ float cs[64];
    __shared__ float inv_L_s;
    const int th = blockIdx.x, d = threadIdx.x;
    const int t = th / H, h = th % H;
    const int64_t stride = (int64_t) T * H * (kD + 2);
    const float * pbase = part + (int64_t) th * (kD + 2);
    if (nsplit <= 64) {
        if (d < 32) {
            float M = -FLT_MAX;
            for (int s = d; s < nsplit; s += 32) {
                const float * pr = pbase + (int64_t) s * stride;
                if (pr[kD + 1] > 0.f) M = fmaxf(M, pr[kD]);
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, off));
            float L = 0.f;
            for (int s = d; s < nsplit; s += 32) {
                const float * pr = pbase + (int64_t) s * stride;
                const float ls = pr[kD + 1];
                const float c = ls > 0.f ? exp2f(pr[kD] - M) : 0.f;
                cs[s] = c;
                L += ls * c;
            }
            L = wsum_(L);
            if (d == 0) inv_L_s = L > 0.f ? 1.f / L : 0.f;
        }
        __syncthreads();
        float o = 0.f;
        for (int s = 0; s < nsplit; ++s) {
            const float c = cs[s];
            if (c != 0.f) o += __ldg(pbase + (int64_t) s * stride + d) * c;
        }
        const float v = o * inv_L_s;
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
        } else if (aq.h) {
            const int64_t col = (int64_t) h * kD + d;
            aq.h[(int64_t) t * aq.cols_pad + col] = __float2half_rn(sat_h(v));
        }
        return;
    }
    float M = -FLT_MAX;
    for (int s = 0; s < nsplit; ++s) {
        const float * pr = pbase + (int64_t) s * stride;
        if (pr[kD + 1] > 0.f) M = fmaxf(M, pr[kD]);
    }
    float L = 0.f, o = 0.f;
    for (int s = 0; s < nsplit; ++s) {
        const float * pr = pbase + (int64_t) s * stride;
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
    } else if (aq.h) {
        const int64_t col = (int64_t) h * kD + d;
        aq.h[(int64_t) t * aq.cols_pad + col] = __float2half_rn(sat_h(v));
    }
}

// Generic CUDA-core fallback if H != 16
__global__ void __launch_bounds__(512) k_sparse_attn_generic(bool q8, const float * q, int64_t ldq, const half * Kc, const half * Vc,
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
                kv = cache_get8<256>(Kc, s, c8, q8);
                vv = cache_get8<256>(Vc, s, c8, q8);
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

size_t chonk_dsa_topk_scratch_ints(int max_T) { return (size_t) std::max(1, max_T) * kDsaRowScratchInts; }

void chonk_dsa_select(const float * q, const float * w, float wscale, const half * IK, int T, int H, int D, int pos0, int topk,
                      float * score, int64_t ld, int32_t * idx, int * cnt, cudaStream_t s,
                      const int * pos0_dev, int max_keys, int32_t * topk_scratch) {
    if (T <= 0) return;
    if (H > 4 || D % 8) throw std::runtime_error("chonk_dsa_select: at most 4 indexer heads, D multiple of 8");
    if (chonk_q8() && D != 128) throw std::runtime_error("Q8 indexer needs D=128");
    static const bool mb_off = getenv("BNK_CHONK_DSA_MB") && atoi(getenv("BNK_CHONK_DSA_MB")) == 0;
    if (!mb_off && topk_scratch && H == 4 && D == 128) {
        k_dsa_init_hist<<<T, 256, 0, s>>>(topk_scratch, T);
        if (T == 1) {
            constexpr int QB = 1;
            const int gx = pos0_dev ? 160 : std::min(std::max(1, (pos0 + T + 15) / 16), 320);
            k_idx_scores_coop_hist<QB><<<dim3(gx, 1), 256, 0, s>>>(chonk_q8(), q, w, wscale, IK, T, pos0_dev, pos0, score, ld, topk_scratch);
        } else {
            constexpr int QB = 2;
            const int gy = (T + QB - 1) / QB;
            const int gx = pos0_dev ? std::max(16, 160 / gy) : std::min(std::max(1, (pos0 + T + 15) / 16), std::max(16, 320 / gy));
            k_idx_scores_coop_hist<QB><<<dim3(gx, gy), 256, 0, s>>>(chonk_q8(), q, w, wscale, IK, T, pos0_dev, pos0, score, ld, topk_scratch);
        }
        k_topk_pass0_scan<<<T, 1024, 0, s>>>(pos0_dev, pos0, topk, topk_scratch);
        const int gx_f = T == 1 ? 160 : (T <= 4 ? 80 : 32);
        k_topk_filter<<<dim3(gx_f, T), 256, 0, s>>>(score, ld, topk, topk_scratch, idx, cnt);
        k_topk_finish<<<T, 1024, 0, s>>>(score, ld, topk, topk_scratch, idx, cnt);
        check_launch("chonk_dsa_select");
        return;
    }
    // Fixed grid when pos0_dev != nullptr (CUDA graph capture): grid-stride over all keys up to *pos0_dev + T.
    const int n_keys = pos0_dev ? (max_keys > 0 ? max_keys : (int) ld) : (pos0 + T);
    const int gx = pos0_dev ? 160 : std::min((n_keys + 255) / 256, 320);
    if (T == 1) {
        constexpr int QB = 1;
        const size_t sh = (size_t) QB * H * D * 4 + (size_t) QB * H * 4;
        k_idx_scores_vec<QB><<<dim3(gx, 1), 256, sh, s>>>(chonk_q8(), q, w, wscale, IK, T, H, D, pos0_dev, pos0, score, ld);
    } else {
        constexpr int QB = 4;
        const size_t sh = (size_t) QB * H * D * 4 + (size_t) QB * H * 4;
        k_idx_scores_vec<QB><<<dim3(gx, (T + QB - 1) / QB), 256, sh, s>>>(chonk_q8(), q, w, wscale, IK, T, H, D, pos0_dev, pos0, score, ld);
    }
    k_topk_3pass<<<T, 1024, 0, s>>>(score, ld, pos0_dev, pos0, topk, idx, cnt);
    check_launch("chonk_dsa_select");
}

void chonk_dsa_select_tc(Gemm & gemm, const float * q, const float * w, float wscale, const half * IK, int T, int H, int D,
                         int pos0, int topk, float * score, int64_t ld, half * qh_scratch, float * dots_scratch,
                         int dots_cap_floats, int32_t * idx, int * cnt, cudaStream_t s) {
    if (T <= 0) return;
    const int n_keys = pos0 + T;
    if (chonk_q8() && (D != 128 || H != 4)) throw std::runtime_error("Q8 fused indexer needs 4x128");
    f32_to_f16(q, qh_scratch, (int64_t) T * H * D, s);
    static const bool fused_off = getenv("BNK_CHONK_DSA_FUSED_IDX") && atoi(getenv("BNK_CHONK_DSA_FUSED_IDX")) == 0;
    if ((!fused_off || chonk_q8()) && H == 4 && D == 128) {
        const dim3 grid((n_keys + 31) / 32, (T + 15) / 16);
        k_idx_scores_tc_fused<<<grid, 256, 0, s>>>(chonk_q8(), qh_scratch, w, wscale, IK, T, pos0, score, ld);
    } else {
        const int tile = std::max(256, (dots_cap_floats / (T * H)) / 128 * 128);
        for (int first = 0; first < n_keys; first += tile) {
            const int count = std::min(tile, n_keys - first);
            gemm.raw(IK + (int64_t) first * D, count, D, qh_scratch, D, T * H, dots_scratch, count, 0.f);
            k_idx_reduce_tile<<<dim3((count + 255) / 256, T), 256, 0, s>>>(dots_scratch, w, wscale, score, first, count, ld, H, pos0);
        }
    }
    k_topk_3pass<<<T, 1024, 0, s>>>(score, ld, nullptr, pos0, topk, idx, cnt);
    check_launch("chonk_dsa_select_tc");
}

size_t chonk_sparse_attn_scratch_floats(int T, int H, int nsplit) { return (size_t) nsplit * T * H * (kD + 2); }

// Compact each query row's selected indices falling in [k_lo, k_hi) into [0, k_hi - k_lo) for VRAM-staged prefill.
__global__ void __launch_bounds__(256) k_filter_sel_tile(const int32_t * __restrict__ idx, const int * __restrict__ cnt,
                                                         int Ksel, int k_lo, int k_hi,
                                                         int32_t * __restrict__ tile_idx, int * __restrict__ tile_cnt) {
    __shared__ int wtot[8];
    const int t = blockIdx.x;
    const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    const int n = cnt[t];
    const int32_t * src = idx + (int64_t) t * Ksel;
    int32_t * dst = tile_idx + (int64_t) t * Ksel;
    int out_n = 0;
    for (int base = 0; base < n; base += 256) {
        const int i = base + tid;
        const int s = i < n ? src[i] : -1;
        const bool take = (i < n && s >= k_lo && s < k_hi);
        const unsigned bal = __ballot_sync(0xffffffffu, take);
        if (lane == 0) wtot[wp] = __popc(bal);
        __syncthreads();
        int wpre = 0;
        if (wp > 0) {
#pragma unroll
            for (int j = 0; j < 8; ++j)
                if (j < wp) wpre += wtot[j];
        }
        int tot = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) tot += wtot[j];
        if (take) {
            const int pos = out_n + wpre + __popc(bal & ((1u << lane) - 1u));
            dst[pos] = s - k_lo;
        }
        out_n += tot;
        __syncthreads();
    }
    if (tid == 0) tile_cnt[t] = out_n;
}

// Tile-accumulating variant of k_sparse_attn_tc for VRAM-staged exact FP16 bnkv prefill when n_tot > kChonkBnkvStageToks.
__global__ void __launch_bounds__(256, 2) k_sparse_attn_tc_staged(const float * __restrict__ q, int64_t ldq,
                                                                  const half * __restrict__ Kc, const half * __restrict__ Vc,
                                                                  const int32_t * __restrict__ idx, const int * __restrict__ cnt,
                                                                  int Ksel, float scale, float * __restrict__ acc_part,
                                                                  float * __restrict__ out, half * __restrict__ out_h,
                                                                  int is_first, int is_last) {
    __shared__ __align__(16) half ks[kTile * kKS];
    __shared__ __align__(16) half vs[kTile * kKS];
    __shared__ float ss[16][kTile + 1];
    __shared__ __align__(16) half ps[16][kTile + 4];
    __shared__ int ks_idx[2][kTile];
    __shared__ float m_smem[16], l_smem[16], corr_smem[16];

    const int t = blockIdx.x;
    const int n = cnt[t];
    if (!is_first && !is_last && n == 0) return;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int hg = warp & 1, w4 = warp >> 1;
    const int qp = (lane >> 2) & 3, j = (lane & 3) | ((lane >> 4) << 2);
    const int crow0 = (lane & 1) + ((lane >> 4) << 2), crow1 = crow0 + 2;

    float o[2][8];
    if (is_first) {
        if (tid < 16) { m_smem[tid] = -FLT_MAX; l_smem[tid] = 0.f; corr_smem[tid] = 1.f; }
#pragma unroll
        for (int nn = 0; nn < 2; ++nn)
#pragma unroll
            for (int i = 0; i < 8; ++i) o[nn][i] = 0.f;
    } else {
        if (tid < 16) {
            const float * pr = acc_part + ((int64_t) t * 16 + tid) * (kD + 2);
            m_smem[tid] = pr[kD];
            l_smem[tid] = pr[kD + 1];
            corr_smem[tid] = 1.f;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int hh = hg * 8 + ((i & 2) ? crow1 : crow0);
            const float * pr = acc_part + ((int64_t) t * 16 + hh) * (kD + 2);
#pragma unroll
            for (int nn = 0; nn < 2; ++nn) {
                const int d = (w4 * 8 + qp + 4 * nn) * 8 + (i & 4) + (lane & 2) + (i & 1);
                o[nn][i] = pr[d];
            }
        }
    }

    uint32_t qa[2][16];
    if (n > 0) {
        const float sc2 = scale * 1.4426950408889634f;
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

    const int32_t * sel = idx + (int64_t) t * Ksel;
    if (n > 0 && tid < kTile) ks_idx[0][tid] = tid < min(kTile, n) ? sel[tid] : -1;
    __syncthreads();
    int tile_i = 0;
    for (int base = 0; base < n; base += kTile, ++tile_i) {
        const int nk = min(kTile, n - base);
        const int cur = tile_i & 1, nxt = cur ^ 1;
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
        if (base + kTile < n && tid < kTile) {
            const int nk_n = min(kTile, n - (base + kTile));
            ks_idx[nxt][tid] = tid < nk_n ? sel[base + kTile + tid] : -1;
        }
        __syncthreads();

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

    if (is_last) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int hh = hg * 8 + ((i & 2) ? crow1 : crow0);
            const float lv = l_smem[hh];
            const float inv = lv > 0.f ? 1.f / lv : 0.f;
            float * orow = out ? out + ((int64_t) t * 16 + hh) * kD : nullptr;
            half * hrow = out_h ? out_h + ((int64_t) t * 16 + hh) * kD : nullptr;
#pragma unroll
            for (int nn = 0; nn < 2; ++nn) {
                const int d = (w4 * 8 + qp + 4 * nn) * 8 + (i & 4) + (lane & 2) + (i & 1);
                const float val = o[nn][i] * inv;
                if (orow) orow[d] = val;
                if (hrow) hrow[d] = __float2half_rn(sat_h(val));
            }
        }
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int hh = hg * 8 + ((i & 2) ? crow1 : crow0);
            float * pr = acc_part + ((int64_t) t * 16 + hh) * (kD + 2);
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

void chonk_sparse_attn(const float * q, const half * K, const half * V, const int32_t * idx, const int * cnt, int Ksel,
                       int T, int H, int D, float scale, float * out, float * scratch, int nsplit, cudaStream_t s,
                       int64_t ldq, ActQ8 * aq, half * out_h, bool q8_rows) {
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
        k_sparse_attn_tc<<<dim3(T, nsplit), 256, 0, s>>>(q8_rows, q, ldq, K, V, idx, cnt, Ksel, scale, out, out_h, scratch, nsplit);
    } else {
        k_sparse_attn_generic<<<dim3(T, nsplit), 32 * H, 0, s>>>(q8_rows, q, ldq, K, V, idx, cnt, Ksel, H, scale, out, scratch, nsplit);
    }
    if (nsplit > 1) {
        ActQ8 qout{};
        if (aq) { aq->T = T; aq->cols = aq->cols_pad = (int64_t) H * D; qout = *aq; }
        else if (out_h) { qout.T = T; qout.cols = qout.cols_pad = (int64_t) H * D; qout.h = out_h; }
        k_sparse_combine<<<T * H, kD, 0, s>>>(scratch, T, H, nsplit, out, qout);
    }
    check_launch("chonk_sparse_attn");
}

void chonk_sparse_attn_staged(const float * q, const half * host_k, const half * host_v, half * stage_k, half * stage_v,
                              const int32_t * idx, const int * cnt, int32_t * tile_idx, int * tile_cnt,
                              float * acc_part, int Ksel, int n_tot, int T, int H, int D, float scale, float * out,
                              cudaStream_t s, int64_t ldq, half * out_h, const BnkvLayerBuf * zh_lb) {
    if (T <= 0 || n_tot <= 0) return;
    const bool use_zh = zh_lb && zh_lb->needs_dequant_prefill();
    if (D != kD || H != 16) {
        if (use_zh) throw std::runtime_error("chonk_sparse_attn_staged: zero-host requires D=256, H=16");
        chonk_sparse_attn(q, host_k, host_v, idx, cnt, Ksel, T, H, D, scale, out, acc_part, 1, s, ldq, nullptr, out_h, false);
        return;
    }
    if (ldq <= 0) ldq = (int64_t) H * D;
    const size_t row_bytes = (size_t) D * sizeof(half);
    if (n_tot <= kChonkBnkvStageToks) {
        if (use_zh) {
            bnkv_dequant_to_f16(*zh_lb, 1, D, 0, n_tot, stage_k, stage_v, s);
        } else {
            CUDA_CHECK(cudaMemcpyAsync(stage_k, host_k, (size_t) n_tot * row_bytes, cudaMemcpyHostToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(stage_v, host_v, (size_t) n_tot * row_bytes, cudaMemcpyHostToDevice, s));
        }
        chonk_sparse_attn(q, stage_k, stage_v, idx, cnt, Ksel, T, H, D, scale, out, acc_part, 1, s, ldq, nullptr, out_h, false);
        return;
    }
    static bool carved_s[8] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 0 && dev < 8 && !carved_s[dev]) {
        cudaFuncSetAttribute(k_sparse_attn_tc_staged, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        carved_s[dev] = true;
    }
    for (int k_lo = 0; k_lo < n_tot; k_lo += kChonkBnkvStageToks) {
        const int k_cnt = std::min(kChonkBnkvStageToks, n_tot - k_lo);
        const int k_hi = k_lo + k_cnt;
        if (use_zh) {
            bnkv_dequant_to_f16(*zh_lb, 1, D, k_lo, k_cnt, stage_k, stage_v, s);
        } else {
            CUDA_CHECK(cudaMemcpyAsync(stage_k, host_k + (size_t) k_lo * D, (size_t) k_cnt * row_bytes, cudaMemcpyHostToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(stage_v, host_v + (size_t) k_lo * D, (size_t) k_cnt * row_bytes, cudaMemcpyHostToDevice, s));
        }
        k_filter_sel_tile<<<T, 256, 0, s>>>(idx, cnt, Ksel, k_lo, k_hi, tile_idx, tile_cnt);
        k_sparse_attn_tc_staged<<<T, 256, 0, s>>>(q, ldq, stage_k, stage_v, tile_idx, tile_cnt, Ksel, scale, acc_part,
                                                  out, out_h, k_lo == 0 ? 1 : 0, k_hi >= n_tot ? 1 : 0);
    }
    check_launch("chonk_sparse_attn_staged");
}

}  // namespace bnk
